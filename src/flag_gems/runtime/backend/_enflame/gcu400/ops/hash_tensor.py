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

import functools
import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _xor_combine(a, b):
    return a ^ b


@triton.jit
def _f32_to_f64_bits(x):
    """IEEE-754 double bit pattern of a float32 value, in integer arithmetic.

    gcu400 has no fp64 support: ``x.to(tl.float64)`` fails to legalize
    ("Pipeline run failed") and takes the compiler down with a segfault for
    this kernel, so the exact widening is rebuilt from the fp32 fields.  The
    result is bit-identical to a real float32 -> float64 conversion for every
    value, including subnormals, inf and NaN.
    """
    b = x.to(tl.uint32, bitcast=True)
    sign = (b >> 31).to(tl.uint64) << 63
    exp32 = (b >> 23) & 0xFF
    frac32 = b & 0x7FFFFF

    # 1 <= exp32 <= 254: re-bias the exponent (127 -> 1023); frac32 << 29 and
    # 896 << 52 land in disjoint fields, so the plain add cannot carry.
    normal = sign | ((b & 0x7FFFFFFF).to(tl.uint64) << 29)
    normal = normal + (tl.full((), 896, tl.uint64) << 52)

    # exp32 == 255: inf/NaN keep their payload with the exponent saturated.  A
    # real widening conversion quiets signalling NaNs (sets payload bit 22,
    # which lands on the double quiet bit), so mirror that here.
    payload = tl.where(frac32 == 0, frac32, frac32 | 0x400000)
    inf_nan = (
        sign | (tl.full((), 0x7FF, tl.uint64) << 52) | (payload.to(tl.uint64) << 29)
    )

    # exp32 == 0: +-0 keeps just the sign; subnormals (value = frac32 * 2^-149)
    # become normal doubles and need the highest set bit of frac32, found by
    # the shift-count loop below (at most 23 steps).
    m = frac32
    e = tl.full((), 897, tl.uint32)  # 1023 - 149 + 23
    for _ in tl.static_range(23):
        shift = (m != 0) & (m < (1 << 23))
        m = tl.where(shift, m << 1, m)
        e = tl.where(shift, e - 1, e)
    sub = tl.where(
        m == 0,
        sign,
        sign | (e.to(tl.uint64) << 52) | ((m & 0x7FFFFF).to(tl.uint64) << 29),
    )

    return tl.where(exp32 == 0, sub, tl.where(exp32 == 255, inf_nan, normal))


@triton.jit
def _to_u64(val, dtype_code: tl.constexpr):
    # Widen each element to a 64-bit pattern, then reinterpret as uint64.
    # Float types: the float64 bit pattern of the value (see
    # _f32_to_f64_bits -- gcu400 cannot compute in fp64).
    # Integer types: sign-extend to int64, then bitcast to uint64.
    # uint8/bool: zero-extend to uint64.
    if dtype_code == 0:  # float32 -> float64 bits
        u = _f32_to_f64_bits(val)
    elif dtype_code == 1:  # float16 -> float64 bits
        u = _f32_to_f64_bits(val.to(tl.float32))
    elif dtype_code == 2:  # bfloat16 -> float64 bits
        u = _f32_to_f64_bits(val.to(tl.float32))
    elif dtype_code == 3:  # float64 bits
        u = val.to(tl.uint64, bitcast=True)
    elif dtype_code == 4:  # int64 bits
        u = val.to(tl.uint64, bitcast=True)
    elif dtype_code == 5:  # int32 -> sign-extend int64 -> bits
        u = val.to(tl.int64).to(tl.uint64, bitcast=True)
    elif dtype_code == 6:  # int16 -> sign-extend int64 -> bits
        u = val.to(tl.int64).to(tl.uint64, bitcast=True)
    elif dtype_code == 7:  # int8 -> sign-extend int64 -> bits
        u = val.to(tl.int64).to(tl.uint64, bitcast=True)
    elif dtype_code == 8:  # uint8 -> zero-extend
        u = val.to(tl.uint64)
    elif dtype_code == 9:  # bool -> zero-extend
        u = val.to(tl.uint64)
    else:  # 10: uint64 partials passthrough
        u = val
    return u


@libentry()
@triton.jit
def hash_tiled_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    row_stride,
    col_stride,
    n_split_size,
    out_row_stride,
    dtype_code: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """XOR-reduce a logical (M, N) matrix along N. Each program handles a
    BLOCK_M block of output rows and an [pid_s*n_split_size, +n_split_size)
    slice of the reduction dim, producing one uint64 partial per row."""
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)

    m_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M

    n_start = pid_s * n_split_size
    n_stop = n_start + n_split_size

    acc = tl.zeros([BLOCK_M], dtype=tl.uint64)
    for n0 in range(n_start, n_stop, BLOCK_N):
        n_idx = n0 + tl.arange(0, BLOCK_N)
        # Bound by both the tensor extent and this split's own slice.
        n_mask = (n_idx < N) & (n_idx < n_stop)
        offs = m_idx[:, None] * row_stride + n_idx[None, :] * col_stride
        mask = m_mask[:, None] & n_mask[None, :]
        v = tl.load(x_ptr + offs, mask=mask, other=0)
        u = _to_u64(v, dtype_code)
        u = tl.where(mask, u, 0)
        acc ^= tl.reduce(u, 1, _xor_combine)

    out_off = m_idx * out_row_stride + pid_s
    tl.store(out_ptr + out_off, acc, mask=m_mask)


@functools.lru_cache(maxsize=1024)
def _tile_shape(M, N, row_contig, elem_size):
    """Select tile size from the problem shape and input element width.

    Tuned by sweeping representative shapes. Every element is widened to 64 bits
    inside the kernel, so narrow inputs can afford a wider tile for the same
    register budget. Cached because it is a pure function of its arguments and
    small shapes are launch-bound.
    """
    np2 = triton.next_power_of_2
    # Reduce contiguous N (common case): wide BLOCK_N for coalescing, small
    # BLOCK_M to keep occupancy high and register pressure low.
    if not row_contig:
        if N >= 8192:
            # 1- and 2-byte inputs take the wider tile; 4- and 8-byte inputs
            # would spill, so they halve it.
            block_n = 2048 if elem_size <= 2 else 1024
            block_m = 2
        elif N >= 1024:
            block_n = 1024
            block_m = 1 if M >= 1024 else 2
        else:
            block_n = min(np2(N), 256)
            # 8 rows, not 4: measured faster on (4096,256) 0.129ms vs 0.261ms at
            # 2 rows, and 4 rows is exactly the height that fails to link (see
            # the guarded block below).
            block_m = min(np2(M), 8)
    else:
        # Row-contiguous (M coalesced): wider M tiles, moderate N.
        block_m = min(np2(M), 128)
        block_n = max(1, min(np2(N), 1024))
    # gcu400 caps grid.x at 65535 and on-chip (DSM) memory at 917504 bytes;
    # every element is widened to 64 bits (plus a uint64 accumulator per row),
    # so a tile must hold at most ~32768 elements.  A 128x1024 tile asked for
    # 1.46 MiB and a 1-row tile overflowed grid.x, so size BLOCK_M for the grid
    # and then shrink BLOCK_N to fit the tile budget.
    need_m = np2(max(1, (M + 65534) // 65535))
    block_m = max(block_m, need_m)
    # gcu400: a 4-row tile lowers the axis-1 uint64 xor reduce to a call of
    # tops_redxor_v*_ui64 (ICALL) whose relocation ld.lld rejects with
    # R_DTU_ADDR16_LO_ICALL, so the kernel fails to link.  1, 2, 8, 16, ... rows
    # link, so lift 4 to 8.  Checked across BLOCK_N 64..512 and num_warps 1..16.
    if block_m == 4:
        block_m = 8
    tile_budget = 32768
    if block_m * block_n > tile_budget:
        block_n = np2(max(1, tile_budget // block_m))
    return block_m, block_n


def hash_tensor(x, dim, keepdim=False, mode=0):
    """Compute hash_tensor: XOR reduction of 64-bit bit patterns along specified dimensions.

    Args:
        x: Input tensor
        dim: Dimensions to reduce over (int, list of ints, or empty list for full reduction)
        keepdim: Whether to keep reduced dimensions with size 1
        mode: Hash mode (must be 0)

    Returns:
        Tensor with dtype uint64 containing XOR hash values
    """
    logger.debug("GEMS_ENFLAME_GCU400 HASH_TENSOR")

    dtype = x.dtype
    device = x.device

    dtype_map = {
        torch.float32: 0,
        torch.float16: 1,
        torch.bfloat16: 2,
        torch.float64: 3,
        torch.int64: 4,
        torch.int32: 5,
        torch.int16: 6,
        torch.int8: 7,
        torch.uint8: 8,
        torch.bool: 9,
    }
    dtype_code = dtype_map[dtype]

    # Normalize dim.
    if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
        dim = list(range(x.ndim))
    elif isinstance(dim, int):
        dim = [dim]
    else:
        dim = list(dim)

    if x.ndim == 0:
        dim = []

    dim = [(d % x.ndim) if x.ndim > 0 else 0 for d in dim]
    dim = sorted(set(dim))

    # Output shape.
    output_shape = []
    for i in range(x.ndim):
        if i not in dim:
            output_shape.append(x.shape[i])
        elif keepdim:
            output_shape.append(1)

    reduce_size = 1
    for d in dim:
        reduce_size *= x.shape[d]

    output_numel = 1
    for s in output_shape:
        output_numel *= s

    M = output_numel
    N = reduce_size

    # Logical (M, N) matrix: kept axes -> rows, reduced axes -> cols.
    # reshape returns a view when collapsible (e.g. trailing- or leading-dim
    # reductions, including transposes), avoiding a full contiguous copy; it
    # only materializes a copy for non-collapsible multi-axis reductions.
    perm = [i for i in range(x.ndim) if i not in dim] + dim
    # Skip the permute when it is already the identity (the common case of
    # reducing over trailing dims), so contiguous inputs reshape directly.
    xperm = x if perm == list(range(x.ndim)) else x.permute(perm)
    xr = xperm.reshape(M, N)
    row_stride = xr.stride(0)
    col_stride = xr.stride(1)

    output = torch.empty(M, dtype=torch.uint64, device=device)

    if M > 0:
        row_contig = row_stride == 1 and col_stride != 1
        BLOCK_M, BLOCK_N = _tile_shape(M, N, row_contig, x.element_size())

        num_m_tiles = (M + BLOCK_M - 1) // BLOCK_M
        max_splits = (N + BLOCK_N - 1) // BLOCK_N
        # Split the reduction dimension for very large N to increase parallelism.
        # Empirically, split=16 is effective for N >= 32K shapes.
        if N >= 32768 and max_splits >= 16:
            num_n_splits = 16
        else:
            num_n_splits = 1

        if num_n_splits > 1:
            n_split_size = (N + num_n_splits - 1) // num_n_splits
            partials = torch.empty(M * num_n_splits, dtype=torch.uint64, device=device)
            grid = (num_m_tiles, num_n_splits)
            hash_tiled_kernel[grid](
                xr,
                partials,
                M,
                N,
                row_stride,
                col_stride,
                n_split_size,
                num_n_splits,
                dtype_code,
                BLOCK_M,
                BLOCK_N,
            )

            # Stage 2: XOR-combine the num_n_splits partials per output row.
            M2, N2 = M, num_n_splits
            # Stage 2 reduces the uint64 partials, so its elements are 8 bytes.
            BLOCK_M2, BLOCK_N2 = _tile_shape(M2, N2, False, 8)
            num_m_tiles2 = (M2 + BLOCK_M2 - 1) // BLOCK_M2
            grid2 = (num_m_tiles2, 1)
            hash_tiled_kernel[grid2](
                partials,
                output,
                M2,
                N2,
                num_n_splits,
                1,
                N2,
                1,
                10,
                BLOCK_M2,
                BLOCK_N2,
            )
        else:
            grid = (num_m_tiles, 1)
            hash_tiled_kernel[grid](
                xr,
                output,
                M,
                N,
                row_stride,
                col_stride,
                N,
                1,
                dtype_code,
                BLOCK_M,
                BLOCK_N,
            )

    if len(output_shape) == 0:
        output = output.reshape([])
    else:
        output = output.reshape(output_shape)

    return output
