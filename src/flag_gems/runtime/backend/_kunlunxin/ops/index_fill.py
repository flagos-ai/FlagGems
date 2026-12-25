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
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Contiguous fast-path constants.
# The flat clone kernel is memory-bound; a large block keeps the number of
# programs low and saturates bandwidth on XPU (1024 -> ~150 GB/s, 8192 ->
# ~1 TB/s). Capped so the materialized tile stays small.
_COPY_BLOCK = 8192
# Inner fill block for the "contiguous slice" path (indexed dim is not the
# innermost, so every selected position is a contiguous run of `inner_size`
# elements). Capped to keep the materialized tile small and avoid IR explosion.
_SLICE_BLOCK = 4096
# Scatter block for the "indexed dim is the innermost" path. 1-D (one position
# per lane): the 2-D tile is mis-lowered on XPU when outer < BLOCK_M (drops
# lanes) and 1-D is slightly faster (7-20%).
_SCATTER_BLOCK = 256
# Threshold below which the "indexed dim is not innermost" path switches from
# the per-position slice kernel to a position-blocked kernel. For short inner
# runs (e.g. shape [200, 40999, 3], dim=1 -> inner=3) the slice kernel launches
# outer * index_len programs and becomes launch-bound (8.2M programs, ~480 ms);
# blocking positions amortizes the launch cost (~22x). The static inner loop is
# unrolled, so the threshold caps the unroll to avoid IR explosion.
_SMALL_INNER_LIMIT = 32
# Position block for the small-inner kernel. 512 beats 128 under cold-cache
# do_bench (fewer programs: ~16k vs ~64k); the 128 advantage only shows in
# hot-cache micro-benchmarks, an artifact.
_SMALL_INNER_BLOCK = 512

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _native_clone(inp):
    # Clone without re-dispatching into FlagGems-registered ops.
    return torch.ops.aten.clone.default.redispatch(_FALLBACK_KEYSET, inp)


@libentry()
@triton.jit
def index_fill_copy_kernel(out, inp, N, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    # i64 offsets: i32 `pid * BLOCK` wraps for numel > 2^31 (OOB store).
    offsets = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    tl.store(out + offsets, tl.load(inp + offsets, mask=mask), mask=mask)


@libentry()
@triton.jit
def index_fill_slice_kernel(
    out,
    index,
    value,
    index_len,
    dim_size,
    inner_size,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (outer, index) slice. Each slice writes a contiguous run
    # of `inner_size` elements: out[o, idx[j], :] = value. The store base is a
    # scalar per program, so the per-iteration address is just `out + cols`,
    # which OffsetAnalysis can prove contiguous -> block DMA.
    pid = tl.program_id(axis=0)
    o = pid // index_len
    j = pid % index_len
    idx = tl.load(index + j).to(tl.int64)
    valid = (idx >= -dim_size) & (idx < dim_size)
    idx = tl.where(idx < 0, idx + dim_size, idx)
    # Clamp out-of-range indices so the pointer arithmetic below never leaves
    # the buffer; the store mask still skips them (see `eff` below).
    idx = tl.maximum(idx, 0)
    idx = tl.minimum(idx, dim_size - 1)
    if VALUE_IS_TENSOR:
        fill = tl.load(value)
    else:
        fill = value
    out += o.to(tl.int64) * dim_size * inner_size + idx * inner_size
    for c in range(0, inner_size, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        # Fold the per-slice validity into the column index instead of AND-ing
        # a scalar `valid` into the store mask: `mask & valid` (vector & scalar
        # i1) is mis-lowered on XPU and turns the whole remainder of the buffer
        # into a contiguous store. `tl.where` keeps the mask a pure vector.
        eff = tl.where(valid, cols, inner_size + 1)
        mask = eff < inner_size
        tl.store(out + cols, fill, mask=mask)


@libentry()
@triton.jit
def index_fill_small_inner_kernel(
    out,
    index,
    value,
    total_pos,
    index_len,
    dim_size,
    INNER: tl.constexpr,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Indexed dim is not innermost but the inner run is short (<=
    # _SMALL_INNER_LIMIT). A per-position program (slice kernel) becomes
    # launch-bound when outer * index_len is large, so block over positions:
    # each lane writes the short contiguous inner run via a static unrolled
    # loop of 1-D stores (no 2-D offset tile, which mis-lowers on XPU).
    pid = tl.program_id(axis=0)
    m_offsets = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    # Clamp the position read instead of using a masked load: a masked load with
    # other=0 is lowered unreliably on XPU when the load mask differs from the
    # store mask. (i32 positions; i64 is applied below at the `base` multiply.)
    m_clamped = tl.minimum(m_offsets, total_pos - 1)
    outer_coord = m_clamped // index_len
    index_coord = m_clamped % index_len
    raw = tl.load(index + index_coord).to(tl.int64)
    valid = (raw >= -dim_size) & (raw < dim_size)
    idx = tl.where(raw < 0, raw + dim_size, raw)
    # Clamp out-of-range indices so the pointer arithmetic below never leaves
    # the buffer; the store mask still skips them (via `valid`).
    idx = tl.maximum(idx, 0)
    idx = tl.minimum(idx, dim_size - 1)
    if VALUE_IS_TENSOR:
        fill = tl.load(value)
    else:
        fill = value
    base = outer_coord.to(tl.int64) * dim_size * INNER + idx * INNER
    # OOB entries are clamped in-bounds and skipped by `valid`. Non-uniform
    # masked stores mis-lower on XPU (the tl.where alternative drops valid lanes).
    store_mask = (m_offsets < total_pos) & valid
    for c in tl.static_range(INNER):
        tl.store(out + base + c, fill, mask=store_mask)


@libentry()
@triton.jit
def index_fill_scatter_kernel(
    out,
    index,
    value,
    total_pos,
    index_len,
    dim_size,
    VALUE_IS_TENSOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Indexed dim is the innermost: out[o, idx[j]] = value. One position per
    # lane, 1-D gather-store (a 2-D tile mis-lowers on XPU when outer < BLOCK_M).
    pid = tl.program_id(axis=0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    # Clamp the position instead of a masked load (other=0 is unreliable on XPU
    # when load/store masks differ). i32 pos; i64 is applied at `base` below.
    pos_clamped = tl.minimum(pos, total_pos - 1)
    o = pos_clamped // index_len
    j = pos_clamped % index_len
    idx = tl.load(index + j).to(tl.int64)
    valid = (idx >= -dim_size) & (idx < dim_size)
    idx = tl.where(idx < 0, idx + dim_size, idx)
    # Clamp out-of-range indices so pointer arithmetic stays in-bounds; the
    # store mask skips them via `valid`.
    idx = tl.maximum(idx, 0)
    idx = tl.minimum(idx, dim_size - 1)
    if VALUE_IS_TENSOR:
        fill = tl.load(value)
    else:
        fill = value
    base = o.to(tl.int64) * dim_size + idx
    # OOB handling: out-of-range entries are clamped in-bounds and skipped by
    # `valid`. Non-uniform masked stores mis-lower on XPU, so an OOB entry may
    # leak `value` to its clamped position (still UB: CPU raises, xdnn garbage).
    tl.store(out + base, fill, mask=(pos < total_pos) & valid)


def _fill_contiguous(out, dim, index, value, value_is_tensor):
    dim_size = out.size(dim)
    inner_size = 1
    for i in range(dim + 1, out.ndim):
        inner_size *= out.shape[i]
    outer = out.numel() // (dim_size * inner_size)

    if inner_size == 1:
        total_pos = outer * index.numel()
        grid = (triton.cdiv(total_pos, _SCATTER_BLOCK),)
        index_fill_scatter_kernel[grid](
            out,
            index,
            value,
            total_pos,
            index.numel(),
            dim_size,
            VALUE_IS_TENSOR=value_is_tensor,
            BLOCK=_SCATTER_BLOCK,
            num_warps=4,
        )
    elif inner_size <= _SMALL_INNER_LIMIT:
        total_pos = outer * index.numel()
        grid = (triton.cdiv(total_pos, _SMALL_INNER_BLOCK),)
        index_fill_small_inner_kernel[grid](
            out,
            index,
            value,
            total_pos,
            index.numel(),
            dim_size,
            INNER=inner_size,
            VALUE_IS_TENSOR=value_is_tensor,
            BLOCK_M=_SMALL_INNER_BLOCK,
            num_warps=8,
        )
    else:
        n_slices = outer * index.numel()
        block = min(triton.next_power_of_2(inner_size), _SLICE_BLOCK)
        grid = (n_slices,)
        index_fill_slice_kernel[grid](
            out,
            index,
            value,
            index.numel(),
            dim_size,
            inner_size,
            VALUE_IS_TENSOR=value_is_tensor,
            BLOCK=block,
            num_warps=8,
        )


def _prepare_index(inp, dim, index):
    if inp.ndim == 0:
        raise IndexError("index_fill expects self to have at least one dimension")
    if dim < -inp.ndim or dim >= inp.ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-inp.ndim}, {inp.ndim - 1}], but got {dim})"
        )
    dim = dim % inp.ndim

    if index.dtype != torch.long:
        raise IndexError("index_fill_(): Expected dtype int64 for index.")
    if index.device != inp.device:
        raise RuntimeError(
            "Expected all tensors to be on the same device, but found at least "
            f"two devices, {inp.device} and {index.device}!"
        )
    if index.ndim > 1:
        raise IndexError("index_fill_(): Index is supposed to be a vector")
    if index.ndim == 0:
        index = index.reshape(1)

    return dim, index


def _prepare_tensor_value(inp, value):
    if value.ndim != 0:
        raise RuntimeError(
            "index_fill_ only supports a 0-dimensional value tensor, "
            f"but got tensor with {value.ndim} dimension(s)."
        )
    if value.device.type == "cpu":
        return False, value.item()
    if value.device != inp.device:
        raise RuntimeError(
            "Expected all tensors to be on the same device, but found at least "
            f"two devices, {inp.device} and {value.device}!"
        )
    return True, value


def _fill_index_fill_master(inp, dim, index, value, value_is_tensor):
    """Established master path: used for non-contiguous and rank > 8 inputs."""
    if inp.is_contiguous():
        out = torch.empty_like(inp)
        with torch_device_fn.device(inp.device):
            grid = (triton.cdiv(out.numel(), _COPY_BLOCK),)
            index_fill_copy_kernel[grid](out, inp, out.numel(), BLOCK=_COPY_BLOCK)
    else:
        out = inp.contiguous()

    with torch_device_fn.device(inp.device):
        _fill_contiguous(out, dim, index, value, value_is_tensor)
    return out


def _index_fill_impl(inp, dim, index, value):
    dim, index = _prepare_index(inp, dim, index)
    if isinstance(value, torch.Tensor):
        value_is_tensor, value = _prepare_tensor_value(inp, value)
    else:
        value_is_tensor = False

    if inp.numel() == 0 or index.numel() == 0:
        return _native_clone(inp)

    # The fused kernels are validated for contiguous tensors up to rank 8 with
    # int32 flat offsets. Non-contiguous, higher-rank and >2**31-element tensors
    # keep the established master path, which also preserves its output-layout
    # behavior and uses int64 offsets.
    if not inp.is_contiguous() or inp.dim() > _CAND_MAX_RANK or inp.numel() >= 2**31:
        return _fill_index_fill_master(inp, dim, index, value, value_is_tensor)

    with torch_device_fn.device(inp.device):
        return _cand_run(inp, dim, index, value)


class _IndexFillFunction(torch.autograd.Function):
    """Make the Kunlunxin functional forward differentiable.

    The fused forward writes into a fresh output with Triton kernels, which
    autograd cannot see. The generic ``index_fill`` wraps its forward in the
    same way (``IndexFillOpFunction``); the vendor override preserves that
    contract by reusing the generic backward, which only calls
    ``index_fill``/``index_select`` and therefore keeps the empty-index case
    (grad_input is a clone of grad_output, grad_value is zero) correct.
    """

    @staticmethod
    def forward(ctx, inp, dim, index, value):
        ctx.dim = dim
        ctx.value_is_tensor = isinstance(value, torch.Tensor)
        ctx.save_for_backward(index)
        return _index_fill_impl(inp, dim, index, value)

    @staticmethod
    def backward(ctx, grad_output):
        # Lazy import avoids a cycle during flag_gems backend initialization.
        from flag_gems.ops.index_fill import index_fill_backward

        (index,) = ctx.saved_tensors
        grad_input, grad_value = index_fill_backward(
            grad_output, ctx.dim, index, ctx.value_is_tensor
        )
        return grad_input, None, None, grad_value


def index_fill(inp, dim, index, value):
    logger.debug("GEMS_KUNLUNXIN INDEX_FILL")
    return _IndexFillFunction.apply(inp, dim, index, value)


def index_fill_(inp, dim, index, value):
    logger.debug("GEMS_KUNLUNXIN INDEX_FILL_")
    dim, index = _prepare_index(inp, dim, index)
    if isinstance(value, torch.Tensor):
        value_is_tensor, value = _prepare_tensor_value(inp, value)
    else:
        value_is_tensor = False

    if inp.numel() == 0 or index.numel() == 0:
        return inp

    if inp.is_contiguous():
        with torch_device_fn.device(inp.device):
            _fill_contiguous(inp, dim, index, value, value_is_tensor)
        return inp

    # Strided in-place path: materialize a contiguous copy, fill it, write back.
    contig = inp.contiguous()
    with torch_device_fn.device(inp.device):
        _fill_contiguous(contig, dim, index, value, value_is_tensor)
    torch.ops.aten.copy_.default.redispatch(_FALLBACK_KEYSET, inp, contig, False)
    return inp


# ---------------------------------------------------------------------------
# Repaired functional index_fill candidate (Kunlunxin).
#
# Original frozen candidate SHA256
#   c1ee511e80652d02d2200de4c2167718ff8f516eef50cb50cbe7ae510b8df13b
# This block keeps the candidate's kernel structure and measurements; the
# acceptance repair is limited to four independently evidenced defects:
#   1. EMULATE removed: negative index entries normalize (raw + S) and select
#      the row in every outer slice, matching documented torch / CPU semantics
#      and the master tests. The device-native aten reference's negative-index
#      last-slice bug is NOT reproduced.
#   2. I==1 fast-path grid and tile agree: the launch is ceil(N / BLOCK) with
#      BLOCK == _CAND_ROW_BLOCK, so the whole output is written (the original
#      launched ceil(N / 8192) programs writing 2048 elements each).
#   3. Scatter positions are bounded by total_pos (O*K) before the // and %
#      arithmetic, so ceil(total_pos/pb)*pb surplus lanes cannot write OOB.
#   4. The scatter launch is skipped when total_pos == 0 (empty index), which
#      also removes the K == 0 division.
# The mask is a single merged region (non-negative and negative entries are
# normalized to the same [0, S) row), which drops the split-region threshold.
#
# With the logical 3-D view [O, S, I] of self around `dim`
#   S = self.shape[dim], O = prod(shape[:dim]), I = prod(shape[dim+1:]),
#   out[o, s, i] = value if s (normalized) is in the index set else self[o, s, i].
# This path is used only for contiguous tensors of rank <= _CAND_MAX_RANK;
# other layouts keep the established master kernels below.
# ---------------------------------------------------------------------------

_CAND_ROW_BLOCK = 2048
# The mask-free copy has no mask read, so it tolerates a longer tile than the
# fused row kernel (which pays a byte of mask traffic per element).
_CAND_COPY_BLOCK = 16384
_CAND_MASK_BLOCK = 2048
_CAND_MASK_KBLOCK = 1024
_CAND_GENERIC_BLOCK = 256
_CAND_MAX_RANK = 8
# Tiles below this are degenerate here (too few elements per thread mis-lower).
_CAND_MIN_TILE = 128


@triton.jit
def _cand_fill_value(val_ptr, value, dtype: tl.constexpr, HAS_VAL_PTR: tl.constexpr):
    """Fill scalar as a [1] tile held in the element dtype (no wide promotion)."""
    if HAS_VAL_PTR:
        fv = tl.load(val_ptr)
    else:
        fv = value
    return (tl.zeros((1,), dtype=dtype) + fv).to(dtype)


@triton.jit
def _cand_mask_zero_kernel(m_ptr, S2, BS: tl.constexpr):
    """Zero the PATLEN selection-mask buffer, one program per slice."""
    pid = tl.program_id(0)
    s = pid * BS + tl.arange(0, BS)
    tl.store(m_ptr + s, tl.zeros((BS,), dtype=tl.int8), mask=s < S2)


@triton.jit
def _cand_mask_set_kernel(
    m_ptr, idx_ptr, S, PATLEN, K, idx_stride, PATREP: tl.constexpr, BK: tl.constexpr
):
    """Mark the selected rows of the PATLEN mask buffer.

    Negative entries are normalized to raw + S, so both signs mark the same
    single region and the fill kernel can read a whole tile-length slice as one
    contiguous vector.  The buffer holds the PATLEN/S-fold repetition of the row
    mask.  Duplicate entries store the same byte, so no atomics and no ordering
    are needed; the buffer was zeroed by the preceding launch."""
    pid = tl.program_id(0)
    kj = pid * BK + tl.arange(0, BK)
    km = kj < K
    raw = tl.load(idx_ptr + kj * idx_stride, mask=km, other=0)
    kv = tl.where(raw < 0, raw + S, raw)
    keep = km & (kv >= 0) & (kv < S)
    kv = tl.minimum(tl.maximum(kv, 0), S - 1)
    one = tl.zeros((BK,), dtype=tl.int8) + 1
    for r in tl.static_range(PATREP):
        tl.store(m_ptr + kv + r * S, one, mask=keep)


@triton.jit
def _cand_flat_row_kernel(
    out_ptr,
    in_ptr,
    m_ptr,
    val_ptr,
    value,
    N,
    SMASK,
    HAS_VAL_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """I == 1 fast path: a tile is BLOCK consecutive rows, and its mask slice is a
    contiguous BLOCK-byte read of the pre-expanded mask."""
    pid = tl.program_id(0)
    base = pid * BLOCK
    lanes = tl.arange(0, BLOCK)
    off = base + lanes
    m = off < N
    cols = (base & SMASK) + lanes
    sel = tl.load(m_ptr + cols, mask=m, other=0) != 0
    x = tl.load(in_ptr + off, mask=m, other=0)
    y = tl.where(sel, _cand_fill_value(val_ptr, value, x.dtype, HAS_VAL_PTR), x)
    tl.store(out_ptr + off, y, mask=m)


@triton.jit
def _cand_copy_flat_kernel(out_ptr, in_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    tl.store(out_ptr + off, tl.load(in_ptr + off, mask=m, other=0), mask=m)


@triton.jit
def _cand_scatter_kernel(
    out_ptr,
    idx_ptr,
    val_ptr,
    value,
    S,
    K,
    total_pos,
    idx_stride,
    HAS_VAL_PTR: tl.constexpr,
    PB: tl.constexpr,
    BI: tl.constexpr,
):
    """PB (outer, index) positions per program; each writes one contiguous inner
    run.  Per-program cost dominates, so positions are batched.  Positions at or
    beyond total_pos are clamped for address arithmetic and skipped by `keep`."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BI)
    fv = _cand_fill_value(val_ptr, value, out_ptr.dtype.element_ty, HAS_VAL_PTR)
    for r in tl.static_range(PB):
        pos = pid * PB + r
        valid = pos < total_pos
        pc = tl.minimum(pos, total_pos - 1)
        o = pc // K
        j = pc % K
        raw = tl.load(idx_ptr + j * idx_stride)
        kv = tl.where(raw < 0, raw + S, raw)
        keep = valid & (kv >= 0) & (kv < S)
        kv = tl.minimum(tl.maximum(kv, 0), S - 1)
        base = o * (S * BI) + kv * BI
        # Fold the scalar validity into the vector index so the store mask stays a
        # pure vector compare (a vector-AND-scalar mask is mis-lowered here).
        eff = tl.where(keep, cols, BI + 1)
        tl.store(out_ptr + base + cols, fv, mask=eff < BI)


@triton.jit
def _cand_generic_fill_kernel(
    out_ptr,
    in_ptr,
    m_ptr,
    val_ptr,
    value,
    N,
    sh0,
    sh1,
    sh2,
    sh3,
    sh4,
    sh5,
    sh6,
    sh7,
    st0,
    st1,
    st2,
    st3,
    st4,
    st5,
    st6,
    st7,
    DIM: tl.constexpr,
    RANK: tl.constexpr,
    HAS_VAL_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Layout-agnostic contiguous path: decode the logical coordinate along DIM
    per element.  Shape/stride slots arrive in reverse axis order (last, fastest
    axis first)."""
    pid = tl.program_id(0)
    lin = pid * BLOCK + tl.arange(0, BLOCK)
    m = lin < N
    off = tl.zeros((BLOCK,), dtype=tl.int32)
    coord = tl.zeros((BLOCK,), dtype=tl.int32)
    cur = lin
    shapes = (sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7)
    strides = (st0, st1, st2, st3, st4, st5, st6, st7)
    for t in tl.static_range(RANK):
        size = shapes[t]
        c = cur % size
        cur = cur // size
        off += c * strides[t]
        if t == DIM:
            coord = c

    sel = tl.load(m_ptr + coord, mask=m, other=0) != 0
    x = tl.load(in_ptr + off, mask=m, other=0)
    y = tl.where(sel, _cand_fill_value(val_ptr, value, x.dtype, HAS_VAL_PTR), x)
    tl.store(out_ptr + off, y, mask=m)


def _cand_is_pow2(x):
    return x > 0 and (x & (x - 1)) == 0


def _cand_pow2(x):
    if x <= 1:
        return 1
    return triton.next_power_of_2(x)


def _cand_split_value(value, is_bool):
    """Return (has_ptr, device_ptr_or_scalar) for the fill value."""
    if isinstance(value, torch.Tensor):
        if value.device.type == "cpu":
            value = value.item()
        else:
            if is_bool:
                return True, value.view(torch.int8)
            return True, value
    if is_bool:
        return False, 1 if bool(value) else 0
    return False, value


def _cand_build_mask(S, patlen, patrep, K, index, idx_stride, device):
    """Single merged selection mask of `patlen` bytes (pattern repeats every S)."""
    mask = torch.empty(patlen, dtype=torch.int8, device=device)
    bs = min(_CAND_MASK_BLOCK, _cand_pow2(patlen))
    _cand_mask_zero_kernel[(max(1, -(-patlen // bs)),)](
        mask, patlen, BS=bs, num_warps=4
    )
    if K > 0:
        bk = min(_CAND_MASK_KBLOCK, _cand_pow2(K))
        _cand_mask_set_kernel[(max(1, -(-K // bk)),)](
            mask,
            index,
            S,
            patlen,
            K,
            idx_stride,
            PATREP=patrep,
            BK=bk,
            num_warps=4,
        )
    return mask


def _cand_run(self, dim, index, value):
    """Repaired functional index_fill for a contiguous tensor (rank <= 8)."""
    nd = self.dim()
    d = dim % nd

    shape = self.shape
    S = shape[d]
    outer = 1
    for t in range(d):
        outer *= shape[t]
    inner = 1
    for t in range(d + 1, nd):
        inner *= shape[t]

    if index.dim() != 1:
        index = index.reshape(-1)
    K = index.shape[0]
    idx_stride = index.stride(0) if index.dim() == 1 else 1

    is_bool = self.dtype == torch.bool
    has_ptr, fill = _cand_split_value(value, is_bool)

    out = torch.empty_like(self)
    if is_bool:
        in_t = self.view(torch.int8)
        out_t = out.view(torch.int8)
    else:
        in_t = self
        out_t = out

    N = self.numel()
    val_ptr = fill if has_ptr else out_t
    scalar = 0.0 if has_ptr else fill
    contig = _cand_is_pow2(S)

    # ---- I == 1: single fused pass, pre-expanded mask, contiguous reads ----
    if contig and inner == 1 and S >= _CAND_MIN_TILE and N > 0:
        blk = _CAND_ROW_BLOCK
        patrep = max(1, blk // S)
        patlen = patrep * S
        mask = _cand_build_mask(S, patlen, patrep, K, index, idx_stride, self.device)
        _cand_flat_row_kernel[(max(1, -(-N // blk)),)](
            out_t,
            in_t,
            mask,
            val_ptr,
            scalar,
            N,
            S - 1,
            HAS_VAL_PTR=has_ptr,
            BLOCK=blk,
            num_warps=8,
        )
        return out

    # ---- I > 1: mask-free copy followed by a scatter fill ----
    if contig and inner > 1 and _cand_is_pow2(inner) and inner <= 4096 and N > 0:
        _cand_copy_flat_kernel[(max(1, -(-N // _CAND_COPY_BLOCK)),)](
            out_t, in_t, N, BLOCK=_CAND_COPY_BLOCK, num_warps=8
        )
        total_pos = outer * K
        if total_pos > 0:
            pb = max(1, min(16, -(-total_pos // 128)))
            _cand_scatter_kernel[(max(1, -(-total_pos // pb)),)](
                out_t,
                index,
                val_ptr,
                scalar,
                S,
                K,
                total_pos,
                idx_stride,
                HAS_VAL_PTR=has_ptr,
                PB=pb,
                BI=inner,
                num_warps=max(1, min(8, inner // 128)),
            )
        return out

    # ---- Layout-agnostic fallback (odd extents, tiny S, large I) ----
    if N == 0 or S <= 0:
        return out
    mask = _cand_build_mask(S, S, 1, K, index, idx_stride, self.device)
    sh = list(shape)[::-1]
    st = list(self.stride())[::-1]
    rank = len(sh)
    for t in range(rank, _CAND_MAX_RANK):
        sh.append(1)
        st.append(0)
    blk = _CAND_GENERIC_BLOCK
    _cand_generic_fill_kernel[(max(1, -(-N // blk)),)](
        out_t,
        in_t,
        mask,
        val_ptr,
        scalar,
        N,
        sh[0],
        sh[1],
        sh[2],
        sh[3],
        sh[4],
        sh[5],
        sh[6],
        sh[7],
        st[0],
        st[1],
        st[2],
        st[3],
        st[4],
        st[5],
        st[6],
        st[7],
        DIM=rank - 1 - d,
        RANK=rank,
        HAS_VAL_PTR=has_ptr,
        BLOCK=blk,
        num_warps=4,
    )
    return out
