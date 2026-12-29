# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _index_add_bounds_kernel(
    index, valid, count, upper_bound, BLOCK: tl.constexpr, SINGLE_PROGRAM: tl.constexpr
):
    pid = tle.program_id(0).to(tl.int64)
    all_valid = tl.full((), 1, tl.int32)
    for start in range(pid * BLOCK, count, tl.num_programs(0).to(tl.int64) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        active = offsets < count
        values = tl.load(index + offsets, active, other=0)
        within_bounds = (~active) | ((values >= 0) & (values < upper_bound))
        all_valid = tl.minimum(all_valid, tl.min(within_bounds.to(tl.int32), 0))
    if SINGLE_PROGRAM:
        tl.store(valid, all_valid)
    else:
        tl.atomic_min(valid, all_valid, sem="relaxed")


@libentry()
@triton.jit
def index_add_kernel(
    inp_ptr,
    out_ptr,
    index_ptr,
    src_ptr,
    M,
    N,
    alpha,
    inp_len,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tle.program_id(axis=0)
    pid_n = tle.program_id(axis=1)

    rows_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]

    rows_mask = rows_offset < M
    cols_mask = cols_offset < N
    block_mask = rows_mask & cols_mask

    cur_indices = tl.load(index_ptr + cols_offset, mask=cols_mask, other=0)

    inp_off = rows_offset * inp_len + cur_indices
    cur_inp = tl.load(inp_ptr + inp_off, mask=block_mask, other=0.0)

    src_off = rows_offset * N + cols_offset
    cur_src = tl.load(src_ptr + src_off, mask=block_mask, other=0.0)

    result = cur_inp + alpha * cur_src
    tl.store(out_ptr + inp_off, result, mask=block_mask)


@libentry()
@triton.jit
def _index_add_contiguous_suffix_kernel(
    out,
    index,
    src,
    row_count,
    index_len,
    out_dim,
    suffix_size,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_BLOCKS_PER_PROGRAM: tl.constexpr,
    FULL_COLUMNS: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    pid_row_group = tle.program_id(axis=0)
    pid_n = tle.program_id(axis=1)

    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < suffix_size
    active_group = pid_row_group > 0

    # Contiguous tensors are viewed as [prefix, index_len, suffix].
    # Row grouping keeps Ascend launch axes within the device limit.  The first
    # row-group is intentionally unused; it absorbs repeated program-0 execution
    # seen during Ascend lowering while preserving atomic-add semantics.
    for block_offset in tl.static_range(0, ROW_BLOCKS_PER_PROGRAM):
        pid_row = (pid_row_group - 1) * ROW_BLOCKS_PER_PROGRAM + block_offset
        # Keep each atomic update one-dimensional.  The Ascend lowering of a
        # [BLOCK_M, BLOCK_N] atomic tile is substantially slower for wide suffixes.
        for row_offset in tl.static_range(0, BLOCK_M):
            row = pid_row * BLOCK_M + row_offset
            row_mask = active_group & (row < row_count)

            # A masked load still needs a valid base address: the unused first
            # row-group has pid_row == -1, so `row` is negative there and both
            # `index + src_dim_idx` and `src + src_offsets` would be computed
            # below the allocation. Masking the lanes does not help, because the
            # Ascend lowering issues the scalar base address regardless and the
            # core traps with
            #   errorStr: The scalar instruction accesses an invalid GM address
            # once that address is not mapped. Whether it is mapped depends on
            # what the caching allocator placed before `src`, which is why this
            # only fired after a larger index_add in the same process. Sanitize
            # the coordinate before decoding, as the flat kernel below does.
            safe_row = tl.where(row_mask, row, 0)

            src_dim_idx = safe_row % index_len
            prefix_idx = safe_row // index_len
            dst_dim_idx = tl.load(index + src_dim_idx, mask=row_mask, other=0).to(
                tl.int64
            )
            valid = row_mask & (dst_dim_idx >= 0) & (dst_dim_idx < out_dim)

            safe_cols = cols
            if not FULL_COLUMNS:
                safe_cols = tl.minimum(cols, suffix_size - 1)
            src_offsets = safe_row * suffix_size + safe_cols
            # Keep the base scalar so complete columns retain vector stores.
            # Masked atomics may still issue zero updates after Ascend lowering.
            out_row = tl.where(valid, prefix_idx * out_dim + dst_dim_idx, 0)
            out_offsets = out_row * suffix_size + safe_cols
            values = tl.load(src + src_offsets, mask=row_mask & col_mask, other=0.0)
            if ACCUMULATE_FP32:
                values = values.to(tl.float32)
            tl.atomic_add(
                out + out_offsets,
                values * alpha,
                mask=valid & col_mask,
                sem="relaxed",
            )


@libentry()
@triton.jit
def _index_add_contiguous_suffix_flat_kernel(
    out,
    index,
    src,
    total_count,
    index_len: tl.constexpr,
    out_dim,
    suffix_size,
    alpha,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    pid_group = tle.program_id(axis=0)

    # A 1D layout handles tiny-suffix updates.  Program 0
    # is a no-op for the same reason as the row-tiled kernel above.
    active_group = pid_group > 0
    for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
        pid = (pid_group - 1) * BLOCKS_PER_PROGRAM + block_offset
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = active_group & (offsets < total_count)

        # A neutral atomic update still needs a valid address. Sanitize the
        # logical coordinate before decoding rows and columns, including pid 0.
        safe_offsets = tl.where(mask, offsets, 0)
        cols = safe_offsets % suffix_size
        rows = safe_offsets // suffix_size
        src_dim_idx = rows % index_len
        prefix_idx = rows // index_len
        dst_dim_idx = tl.load(index + src_dim_idx, mask=mask, other=0).to(tl.int64)
        valid = mask & (dst_dim_idx >= 0) & (dst_dim_idx < out_dim)

        src_offsets = rows * suffix_size + cols
        safe_dst_dim_idx = tl.minimum(tl.maximum(dst_dim_idx, 0), out_dim - 1)
        out_offsets = (prefix_idx * out_dim + safe_dst_dim_idx) * suffix_size + cols
        values = tl.load(src + src_offsets, mask=mask, other=0.0)
        if ACCUMULATE_FP32:
            values = values.to(tl.float32)
        tl.atomic_add(out + out_offsets, values * alpha, mask=valid, sem="relaxed")


@libentry()
@triton.jit
def _index_add_short_kernel(
    out,
    index,
    src,
    count,
    out_dim,
    alpha,
    INDEX_LEN: tl.constexpr,
    SUFFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each program owns disjoint [prefix, suffix] coordinates. Resolve the
    # duplicate-index case before storing, so no atomic operation is needed.
    pid = tle.program_id(0)
    index0 = tl.load(index).to(tl.int64)
    valid0 = (index0 >= 0) & (index0 < out_dim)
    if INDEX_LEN == 2:
        index1 = tl.load(index + 1).to(tl.int64)
        valid1 = (index1 >= 0) & (index1 < out_dim)
        duplicate = index0 == index1
    output_dtype = out.dtype.element_ty
    for start in range(
        ((pid - 1) * BLOCK).to(tl.int64),
        count,
        (tl.num_programs(0) - 1) * BLOCK,
    ):
        offsets = start + tl.arange(0, BLOCK)
        mask = (pid > 0) & (offsets < count)
        prefix = offsets // SUFFIX
        col = offsets % SUFFIX
        src0 = (prefix * INDEX_LEN) * SUFFIX + col
        dst0 = (prefix * out_dim + index0) * SUFFIX + col
        value0 = tl.load(src + src0, mask, other=0).to(output_dtype)
        old0 = tl.load(out + dst0, mask & valid0, other=0)
        result0 = (old0 + value0 * alpha).to(output_dtype)
        if INDEX_LEN == 2:
            value1 = tl.load(src + src0 + SUFFIX, mask, other=0).to(output_dtype)
            dst1 = (prefix * out_dim + index1) * SUFFIX + col
            old1 = tl.load(out + dst1, mask & valid1 & ~duplicate, other=0)
            result1 = (old1 + value1 * alpha).to(output_dtype)
            combined = (result0 + value1 * alpha).to(output_dtype)
            result0 = tl.where(duplicate, combined, result0)
            tl.store(out + dst1, result1, mask & valid1 & ~duplicate)
        tl.store(out + dst0, result0, mask & valid0)


def _get_block_config(M, N):
    BLOCK_M = 4 if M < 4096 else 8
    BLOCK_N = max(4, min(512, triton.next_power_of_2(N)))
    return BLOCK_M, BLOCK_N


def _volume(shape):
    value = 1
    for item in shape:
        value *= int(item)
    return value


def _assert_index_in_bounds(index, upper_bound, *, error_type=AssertionError):
    # Keep index_add's historical error type. index_put requests IndexError.
    # Neither check may disappear under python -O.
    # Capture cannot synchronize device values back to Python. The suffix kernels
    # mask every index on each execution, including replays with new indices.
    # Keep eager validation before scatter to preserve the input on failure.
    if index.device.type != "cpu":
        with torch_device_fn.device(index.device):
            if torch_device_fn.is_current_stream_capturing():
                return
    if index.device.type == "cpu" or index.numel() <= 2:
        # One small transfer avoids a reduction and two scalar synchronizations.
        values = index.cpu().tolist()
        if not all(0 <= value < upper_bound for value in values):
            raise error_type("0 <= index < self.size(dim)")
        return
    with torch_device_fn.device(index.device):
        count = index.numel()
        # Spread the scan. Sending the whole index to one program saves a
        # reduction and one scalar read back, but it also serializes the scan
        # onto a single core, and that costs far more than it saves: scanning
        # 4096 indices on grid (1,) measures 258.8 us, which is 7x the add
        # kernel this is guarding (35.1 us for a 4096-wide fp16 row) and 10x
        # the same scan spread over 32 programs (11.0 us). Past 8192 indices
        # the 1024-element block already reaches enough programs and a smaller
        # one stops helping (262144 indices: 460.7 us at 1024, 479.1 at 128).
        block = 128 if count <= 8192 else 1024
        grid = (max(1, min(triton.cdiv(count, block), 65535)),)
        single_program = grid[0] == 1
        if single_program:
            valid = torch.empty((), dtype=torch.int32, device=index.device)
        else:
            valid = torch.ones((), dtype=torch.int32, device=index.device)
        _index_add_bounds_kernel[grid](
            index,
            valid,
            count,
            upper_bound,
            BLOCK=block,
            SINGLE_PROGRAM=single_program,
        )
    if valid.item() == 0:
        raise error_type("0 <= index < self.size(dim)")


def _can_use_contiguous_suffix_path(inp, dim, index, src):
    if src.numel() == 0:
        return False
    if not (
        inp.ndim == src.ndim
        and 0 <= dim < inp.ndim
        and index.ndim == 1
        and index.dtype in (torch.int32, torch.int64)
        and inp.dtype == src.dtype
        and index.numel() == src.size(dim)
        and inp.is_contiguous()
        and src.is_contiguous()
        and all(inp.size(i) == src.size(i) for i in range(inp.ndim) if i != dim)
    ):
        return False
    # A unit suffix includes 1-D counters and final-dimension updates. They also
    # require atomic accumulation when an index occurs more than once.
    return _volume(src.shape[dim + 1 :]) >= 1


def _flat_contiguous_suffix_block_config(total_count):
    block_size = min(128, triton.next_power_of_2(total_count))
    blocks = triton.cdiv(total_count, block_size)
    blocks_per_program = 1
    if blocks > 65535:
        blocks_per_program = triton.next_power_of_2(triton.cdiv(blocks, 65535))
        if blocks_per_program > 16:
            return None
    return block_size, blocks, blocks_per_program


def _run_contiguous_suffix_flat_path(out, dim, index, src, alpha):
    suffix_size = _volume(src.shape[dim + 1 :])
    row_count = _volume(src.shape[:dim]) * index.numel()
    total_count = row_count * suffix_size
    config = _flat_contiguous_suffix_block_config(total_count)
    if config is None:
        return False

    block_size, blocks, blocks_per_program = config
    grid = (triton.cdiv(blocks, blocks_per_program) + 1,)
    with torch_device_fn.device(out.device):
        _index_add_contiguous_suffix_flat_kernel[grid](
            out,
            index,
            src,
            total_count,
            index.numel(),
            out.size(dim),
            suffix_size,
            alpha,
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PROGRAM=blocks_per_program,
            ACCUMULATE_FP32=(
                out.dtype == torch.float32 and src.dtype == torch.bfloat16
            ),
        )
    return True


# A column block wider than this buys nothing measurable: an 8192-wide fp32
# index_add runs at 29.3 us with 16 KiB column blocks and 28.1 us with 32 KiB,
# and UB is 192 KiB in total, so the block stops growing with the row here.
_SUFFIX_BLOCK_BYTES = 32 * 1024


def _contiguous_suffix_block_config(row_count, suffix_size, element_size):
    block_m = 16
    # BLOCK_N must divide the row. Where it does not, the kernel clamps its
    # column vector to the last element of the row, which makes the column
    # addresses non-affine and loses the contiguous vector access for every
    # row, not just the ragged one: a 768-wide fp16 index_add measures
    # 15728.8 us clamped against 72.2 us on a dividing block, and 640-wide
    # 12968.4 us against 27.7 us for the 512-wide row either side of it.
    # The largest power of two dividing the row is always such a block, and it
    # is never slower than the 512-element cap that used to be taken -- for a
    # row that is itself a power of two it makes the row one single column
    # block, worth a further 1.7x at 1024 wide fp32 (54.7 -> 32.2 us) and 5.5x
    # at 4096 wide fp16 (194.6 -> 35.1 us), because every extra column block
    # re-reads the index and re-derives the same addresses.
    block_n = min(
        suffix_size & (-suffix_size), max(1, _SUFFIX_BLOCK_BYTES // element_size)
    )
    if triton.cdiv(suffix_size, block_n) > 65535:
        # Only reachable for a row whose power-of-two divisor is tiny, i.e. an
        # odd row above 65535 elements. Those get the dim_compress path.
        return None

    row_blocks = triton.cdiv(row_count, block_m)
    row_blocks_per_program = 1
    if row_blocks > 65535:
        row_blocks_per_program = triton.next_power_of_2(triton.cdiv(row_blocks, 65535))
        if row_blocks_per_program > 16:
            return None
    return block_m, block_n, row_blocks, row_blocks_per_program


def _run_contiguous_suffix_path(out, dim, index, src, alpha):
    suffix_size = _volume(src.shape[dim + 1 :])
    if index.numel() <= 2:
        count = _volume(src.shape[:dim]) * suffix_size
        # A scalar update needs no masked vector lanes. Keep existing row tiles.
        block = 1 if count == 1 else 256
        grid = (min(triton.cdiv(count, block), 65534) + 1,)
        with torch_device_fn.device(out.device):
            _index_add_short_kernel[grid](
                out,
                index,
                src,
                count,
                out.size(dim),
                alpha,
                INDEX_LEN=index.numel(),
                SUFFIX=suffix_size,
                BLOCK=block,
                enable_fp_fusion=False,
            )
        return True
    if suffix_size < 16:
        return _run_contiguous_suffix_flat_path(out, dim, index, src, alpha)

    row_count = _volume(src.shape[:dim]) * index.numel()
    config = _contiguous_suffix_block_config(row_count, suffix_size, out.element_size())
    if config is None:
        return False

    block_m, block_n, row_blocks, row_blocks_per_program = config

    grid = (
        triton.cdiv(row_blocks, row_blocks_per_program) + 1,
        triton.cdiv(suffix_size, block_n),
    )
    with torch_device_fn.device(out.device):
        _index_add_contiguous_suffix_kernel[grid](
            out,
            index,
            src,
            row_count,
            index.numel(),
            out.size(dim),
            suffix_size,
            alpha,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            ROW_BLOCKS_PER_PROGRAM=row_blocks_per_program,
            # Always true for a block_n from _contiguous_suffix_block_config,
            # which picks a power-of-two divisor of the row precisely so the
            # clamped branch is not taken. Left as the real predicate so the
            # kernel stays correct if it is ever launched with another config.
            FULL_COLUMNS=(suffix_size % block_n == 0),
            ACCUMULATE_FP32=(
                out.dtype == torch.float32 and src.dtype == torch.bfloat16
            ),
        )
    return True


def _index_add_generic(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_ASCEND INDEX_ADD")

    inp = inp.contiguous()
    index = index.contiguous()
    src = src.contiguous()

    dim = dim % inp.ndim
    inp_len = inp.size(dim)
    N = index.numel()
    if N == 0:
        return inp.clone()
    M = src.numel() // N

    normalized_dim = dim % inp.ndim if -inp.ndim <= dim < inp.ndim else dim
    if _can_use_contiguous_suffix_path(inp, normalized_dim, index, src):
        _assert_index_in_bounds(index, inp.size(dim))
        accumulate_fp32 = inp.dtype == torch.bfloat16
        out = inp.float() if accumulate_fp32 else inp.clone()
        if _run_contiguous_suffix_path(out, normalized_dim, index, src, alpha):
            return out.to(inp.dtype) if accumulate_fp32 else out

    final_dim = inp.ndim - 1
    if dim != final_dim:
        inp = dim_compress(inp, dim)
        src = dim_compress(src, dim)

    out = inp.clone()

    BLOCK_M, BLOCK_N = _get_block_config(M, N)
    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(N, BLOCK_N),
    )

    with torch_device_fn.device(inp.device):
        index_add_kernel[grid](
            inp,
            out,
            index,
            src,
            M,
            N,
            alpha,
            inp_len,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

    if dim != final_dim:
        order = list(range(out.ndim - 1))
        order.insert(dim, final_dim)
        return out.permute(order).contiguous()
    else:
        return out


def _index_add__generic(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_ASCEND INDEX_ADD_")

    index = index.contiguous()
    src = src.contiguous()

    dim = dim % inp.ndim
    inp_len = inp.size(dim)
    N = index.numel()
    if N == 0:
        return inp
    M = src.numel() // N

    normalized_dim = dim % inp.ndim if -inp.ndim <= dim < inp.ndim else dim
    if _can_use_contiguous_suffix_path(inp, normalized_dim, index, src):
        _assert_index_in_bounds(index, inp.size(dim))
        accumulate_fp32 = inp.dtype == torch.bfloat16
        out = inp.float() if accumulate_fp32 else inp
        if _run_contiguous_suffix_path(out, normalized_dim, index, src, alpha):
            if accumulate_fp32:
                inp.copy_(out)
            return inp

    final_dim = inp.ndim - 1

    if dim != final_dim:
        inp_work = dim_compress(inp.clone().contiguous(), dim)
        src_work = dim_compress(src, dim)
        out_work = inp_work.clone()

        BLOCK_M, BLOCK_N = _get_block_config(M, N)
        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
        )

        with torch_device_fn.device(inp.device):
            index_add_kernel[grid](
                inp_work,
                out_work,
                index,
                src_work,
                M,
                N,
                alpha,
                inp_len,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )

        order = list(range(out_work.ndim - 1))
        order.insert(dim, final_dim)
        inp_work = out_work.permute(order).contiguous()
        inp.copy_(inp_work)
    else:
        inp_contig = inp.contiguous()
        out_contig = inp_contig.clone()

        BLOCK_M, BLOCK_N = _get_block_config(M, N)
        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
        )

        with torch_device_fn.device(inp.device):
            index_add_kernel[grid](
                inp_contig,
                out_contig,
                index,
                src,
                M,
                N,
                alpha,
                inp_len,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )

        if inp.is_contiguous():
            inp.copy_(out_contig)
        else:
            inp.copy_(out_contig)

    return inp


# ---------------------------------------------------------------------------
# No TensorView fast path here, deliberately.
#
# Two TensorView forms were measured on 910B4-1 (CANN 9.1.0, flagtree 3.5.1)
# against the kernel above, each kernel timed on its own with do_bench_npu, no
# range check and no clone in the measured region:
#
#   * gather the addressed rows through a GatherScatterView, add, scatter back
#     through the same view: 32.9 us / 42.8 us / 56.9 us on 65536x128 fp16,
#     32768x1024 fp32 and 151936x4096 fp16 with 4096 indices.
#   * load the source rows through a PartitionView and atomic_add the tile
#     straight to GM: 25.4 / 30.7 / 36.8 us on the same three.
#
# The second form is the faster of the two and needs no unique-index check at
# all, which the first one does (two tiles holding the same row each read it
# before either writes back, and torch.index_add explicitly permits repeats).
# It is still not a reason to use TensorView here: the identical kernel with
# the source loaded by an ordinary 2-D tl.load instead of a block DMA measures
# 25.6 / 30.8 / 36.9 us, i.e. the same to within 1%. This operator is bound by
# the scattered atomic accumulate into GM, and the view only addresses the
# load side, so there is nothing for it to win. That is unlike index_select,
# index_copy_ and index_put, where the gather or scatter addressing itself is
# what the view replaces.
#
# What did cost this operator its time was the launch config of the kernel
# above, and that is fixed in _contiguous_suffix_block_config and
# _assert_index_in_bounds -- see their comments. On the production entry point
# that took 151936x4096 fp16 with 4096 indices from 458.9 us to 48.3 us and
# 32768x768 fp16 from 15991.8 us to 84.2 us. Kernel against kernel on the
# first of those, the retuned one runs at 35.1 us against the 36.8 us of the
# better TensorView form, which is the other reason not to add one.
# ---------------------------------------------------------------------------
class IndexAddOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, index, src, alpha):
        ctx.dim = dim
        ctx.index = index
        ctx.alpha = alpha
        return _index_add_generic(inp, dim, index, src, alpha)

    @staticmethod
    def backward(ctx, grad_output):
        from flag_gems.ops.index_add import index_add_backward

        grad_src = index_add_backward(grad_output, ctx.dim, ctx.index, ctx.alpha)
        return grad_output, None, None, grad_src, None


def index_add(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_ASCEND INDEX_ADD")
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return IndexAddOpFunction.apply(inp, dim, index, src, alpha)
    return _index_add_generic(inp, dim, index, src, alpha)


index_add_ = _index_add__generic
