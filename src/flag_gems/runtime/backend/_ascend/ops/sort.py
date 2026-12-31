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
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flag_gems.ops.sort import index_autograd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.sort_utils import validate_sort_extent
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .argsort import _MAX_BATCH_PROGRAMS, _argsort_impl

logger = logging.getLogger(__name__)


@triton.jit
def _sort_key(values, DESC: tl.constexpr):
    BITS: tl.constexpr = values.dtype.primitive_bitwidth
    if values.dtype.is_floating():
        if BITS == 16:
            raw = values.to(tl.uint16, bitcast=True).to(tl.uint32)
        else:
            raw = values.to(tl.uint32, bitcast=True)
        raw = tl.where(values == 0, 0, raw)
        mask: tl.constexpr = (1 << BITS) - 1
        sign: tl.constexpr = 1 << (BITS - 1)
        key = raw ^ tl.where((raw & sign) != 0, mask, sign).to(tl.uint32)
        key = tl.where(values != values, mask, key)
    else:
        mask: tl.constexpr = (1 << BITS) - 1
        key = values.to(tl.uint32) & mask
        if values.dtype.is_int_signed():
            key = key ^ (1 << (BITS - 1))
    if DESC:
        key = key ^ mask
    return key


@libentry()
@triton.jit
def _sort_rows_kernel(
    X,
    Y,
    indices_out,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    AXIS: tl.constexpr,
    OUT_AXIS: tl.constexpr,
    B: tl.constexpr,
    LOG_B: tl.constexpr,
    R: tl.constexpr,
    DESC: tl.constexpr,
):
    for row_start in range(tl.program_id(0) * R, ROWS, tl.num_programs(0) * R):
        row = row_start + tl.arange(0, R)
        remaining = row.to(tl.int64)
        src = tl.full((R,), 0, tl.int64)
        dst = tl.full((R,), 0, tl.int64)
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            coord = remaining % SHAPE[axis]
            remaining = remaining // SHAPE[axis]
            src += coord * STRIDES[axis]
            dst += coord * OUT_STRIDES[axis]
        lane = tl.arange(0, B)
        valid = (row[:, None] < ROWS) & (lane[None, :] < N)
        values = tl.load(X + src[:, None] + lane[None, :] * AXIS, valid, other=0)
        key = _sort_key(values, DESC)
        permutation = tl.broadcast_to(lane[None, :], (R, B))
        for step in tl.static_range(triton.cdiv(values.dtype.primitive_bitwidth, 16)):
            digit = ((key >> (step * 16)) & 65535).to(tl.int32).to(tl.float32)
            if step > 0:
                digit = tl.gather(digit, permutation, axis=1)
            code = (digit.to(tl.int32) << LOG_B) | lane[None, :]
            code = tl.where(valid, code, 1 << (16 + LOG_B))
            # Encode bounded integer keys as positive normal FP32 bits, avoiding
            # numeric rounding while using Ascend's native Vector sort.
            encoded = (code + 8388608).to(tl.float32, bitcast=True)
            ordered = al.sort(encoded, dim=-1, descending=False)
            current = (ordered.to(tl.int32, bitcast=True) - 8388608) & (B - 1)
            if step == 0:
                permutation = current
            else:
                permutation = tl.gather(permutation.to(tl.float32), current, axis=1).to(
                    tl.int32
                )
        if values.dtype.primitive_bitwidth == 16:
            raw = values.to(tl.int16, bitcast=True).to(tl.float32)
            result = (
                tl.gather(raw, permutation, axis=1)
                .to(tl.int16)
                .to(values.dtype, bitcast=True)
            )
        else:
            raw = values.to(tl.float32, bitcast=True)
            result = tl.gather(raw, permutation, axis=1).to(values.dtype, bitcast=True)
        offsets = dst[:, None] + lane[None, :] * OUT_AXIS
        tl.store(Y + offsets, result, valid)
        tl.store(indices_out + offsets, permutation.to(tl.int64), valid)


@triton.jit
def _sort_tiles_kernel(X, Keys, Indices, N, B: tl.constexpr, DESC: tl.constexpr):
    task = tl.program_id(0)
    tiles = tl.cdiv(N, B)
    start = task % tiles * B
    lane = tl.arange(0, B)
    offset = task // tiles * N + start + lane
    valid = start + lane < N
    values = tl.load(X + offset, valid, other=0).to(tl.float32)
    # Sort by canonical values. The final pass restores original zeros and NaNs.
    raw = values.to(tl.int32, bitcast=True)
    mag = raw & 0x7FFFFFFF
    raw = tl.where(mag == 0, 0, raw)
    raw = tl.where(mag > 0x7F800000, 0x7FC00000, raw)
    bits = tl.where(valid, raw, -0x00800000 if DESC else 0x7FC00000)
    # A 16-bit digit and the lane fit in the finite positive FP32 bit range.
    # Sorting the low digit first makes each high-digit tie stable.
    key = bits ^ tl.where(bits < 0, -1, -2147483648)
    if DESC:
        key = key ^ -1
    low = (key & 65535).to(tl.int32) * B + lane
    first = al.sort((low + 8388608).to(tl.float32, bitcast=True))
    perm = first.to(tl.int32, bitcast=True) & (B - 1)
    high = tl.gather(((key >> 16) & 65535).to(tl.float32), perm, 0)
    code = high.to(tl.int32) * B + lane
    second = al.sort((code + 8388608).to(tl.float32, bitcast=True))
    order = second.to(tl.int32, bitcast=True) & (B - 1)
    perm = tl.gather(perm.to(tl.float32), order, 0).to(tl.int32)
    ordered = tl.gather(bits.to(tl.float32, bitcast=True), perm, 0)
    tl.store(Keys + offset, ordered, valid)
    tl.store(Indices + offset, start + perm, valid)


@triton.jit
def _ordered_bits(value):
    # Signed integer order, including the canonical NaN after positive infinity.
    bits = value.to(tl.int32, bitcast=True)
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


@libentry()
@triton.jit
def _sort_partition_kernel(K, C, N, RUN, B: tl.constexpr, DESC: tl.constexpr):
    task = tl.program_id(0)
    tiles = tl.cdiv(N, B)
    start = task % tiles * B
    diag = start % (2 * RUN)
    pair = start - diag
    base = task // tiles * N + pair
    size = tl.maximum(0, tl.minimum(RUN, N - pair - RUN))
    lo = tl.maximum(0, diag - size)
    hi = tl.minimum(diag, RUN)
    # The scalar search reads only the two boundary keys. Ties prefer
    # the left run so equal values retain their original order.
    while lo < hi:
        m = (lo + hi) // 2
        a = tl.load(K + base + m)
        b = tl.load(K + base + RUN + diag - m - 1)
        if DESC:
            take = _ordered_bits(a) >= _ordered_bits(b)
        else:
            take = _ordered_bits(a) <= _ordered_bits(b)
        lo = tl.where(take, m + 1, lo)
        hi = tl.where(take, hi, m)
    tl.store(C + task, lo)


@triton.jit
def _sort_merge_kernel(
    K,
    indices_in,
    C,
    KO,
    IO,
    X,
    N,
    RUN,
    B: tl.constexpr,
    DESC: tl.constexpr,
    FINAL: tl.constexpr,
):
    TILES = tl.cdiv(N, B)
    lane = tl.arange(0, B)
    task = tl.program_id(0)
    row = (task // TILES).to(tl.int32)
    tile = (task % TILES).to(tl.int32)
    start = tile * B
    pair = start // (2 * RUN) * (2 * RUN)
    alen = tl.minimum(RUN, N - pair)
    bs = pair + RUN
    blen = tl.maximum(0, tl.minimum(RUN, N - bs))
    diag = start - pair
    count = tl.minimum(B, alen + blen - diag)
    a0 = tl.load(C + row.to(tl.int64) * TILES + tile)
    last = diag + count == alen + blen
    cached = tl.load(
        C + row.to(tl.int64) * TILES + tile + 1,
        (~last) & (tile + 1 < TILES),
        other=0,
    )
    a1 = tl.where(last, alen, cached)
    b0 = diag - a0
    na = a1 - a0
    nb = count - na
    base = row * N
    ak = tl.load(K + base + pair + a0 + lane, lane < na, other=0)
    bk = tl.load(K + base + bs + b0 + lane, lane < nb, other=0)
    ai = tl.load(indices_in + base + pair + a0 + lane, lane < na, other=0)
    bi = tl.load(indices_in + base + bs + b0 + lane, lane < nb, other=0)
    shifted = tl.minimum(tl.maximum(lane - na, 0), B - 1)
    key = tl.where(
        lane < na,
        ak.to(tl.int32, bitcast=True),
        tl.gather(bk, shifted, 0).to(tl.int32, bitcast=True),
    )
    # Gather indices as raw words so they survive without numeric conversions.
    index = tl.where(
        lane < na,
        ai.to(tl.float32, bitcast=True),
        tl.gather(bi.to(tl.float32, bitcast=True), shifted, 0),
    )
    valid = lane < count
    bits = tl.where(valid, key, -0x00800000 if DESC else 0x7FC00000)
    # Use the same two stable digits as the initial tiles. Keep this inline
    # because CANN 9.0 cannot lower a helper returning the permutation tensor.
    key = bits ^ tl.where(bits < 0, -1, -2147483648)
    if DESC:
        key = key ^ -1
    low = (key & 65535).to(tl.int32) * B + lane
    first = al.sort((low + 8388608).to(tl.float32, bitcast=True))
    perm = first.to(tl.int32, bitcast=True) & (B - 1)
    high = tl.gather(((key >> 16) & 65535).to(tl.float32), perm, 0)
    code = high.to(tl.int32) * B + lane
    second = al.sort((code + 8388608).to(tl.float32, bitcast=True))
    order = second.to(tl.int32, bitcast=True) & (B - 1)
    perm = tl.gather(perm.to(tl.float32), order, 0).to(tl.int32)
    ordered = tl.gather(bits.to(tl.float32, bitcast=True), perm, 0)
    original = tl.gather(index, perm, 0).to(tl.int32, bitcast=True)
    dest = base + start + lane
    if FINAL:
        converted = ordered.to(X.dtype.element_ty).to(KO.dtype.element_ty, bitcast=True)
        special = ((ordered == 0) | (ordered != ordered)) & valid
        if tl.sum(special.to(tl.int32), 0) > 0:
            prior = tl.load(X + base + original, special, other=0).to(
                converted.dtype, bitcast=True
            )
            restored = tl.where(special, prior, converted)
        else:
            restored = converted
        tl.store(KO + dest, restored, valid)
        tl.store(IO + dest, original.to(tl.int64), valid)
    else:
        tl.store(KO + dest, ordered, valid)
        tl.store(IO + dest, original, valid)


@libentry()
@triton.jit
def sort_gather_kernel(
    inp,
    indices,
    out,
    TOTAL: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    INDEX_STRIDES: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for start in range(tl.program_id(0) * BLOCK, TOTAL, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        valid = offsets < TOTAL
        remaining = offsets.to(tl.int64)
        source = tl.full((BLOCK,), 0, tl.int64)
        index_offset = tl.full((BLOCK,), 0, tl.int64)
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            coordinate = remaining % SHAPE[axis]
            remaining = remaining // SHAPE[axis]
            index_offset += coordinate * INDEX_STRIDES[axis]
            if axis != DIM:
                source += coordinate * STRIDES[axis]
        index = tl.load(indices + index_offset, valid, other=0)
        if len(SHAPE) > 0:
            source += index * STRIDES[DIM]
        value = tl.load(inp + source, valid, other=0)
        tl.store(out + offsets, value, valid)


@libentry()
@triton.jit
def _sort_singleton_kernel(
    X,
    Y,
    I,
    TOTAL: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    offsets = start + tl.arange(0, BLOCK)
    # Write both halves of each zero INT64 index contiguously.
    words = 2 * start + tl.arange(0, 2 * BLOCK)
    if len(SHAPE) == 0 and TOTAL % BLOCK == 0:
        value = tl.load(X + offsets)
        tl.store(I + words, 0)
        tl.store(Y + offsets, value)
    else:
        remaining = offsets.to(tl.int64)
        source = tl.full((BLOCK,), 0, tl.int64)
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            source += remaining % SHAPE[axis] * STRIDES[axis]
            remaining = remaining // SHAPE[axis]
        value = tl.load(X + source, offsets < TOTAL, other=0)
        tl.store(Y + offsets, value, offsets < TOTAL)
        tl.store(I + words, 0, words < 2 * TOTAL)


@lru_cache(maxsize=1)
def _tle_long_sort():
    # CANN 9.0 can import the TLE package but cannot lower hivm.hir.custom.
    # Load the optional kernels only on a compatible stack.
    try:
        from packaging.version import Version
        from torch_npu.utils import get_cann_version

        if Version(get_cann_version(module="CANN")) < Version("9.2.1"):
            return None
        import triton.experimental.tle as tle_api

        if not tle_api.is_tle_supported(
            ("dsa.alloc", "dsa.copy", "dsa.subview", "dsa.to_tensor")
        ):
            return None

        from ._sort_tle import sort_long_rows

        return sort_long_rows
    except (
        ImportError,
        AttributeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        logger.debug("Ascend TLE sort unavailable: %s", exc)
        return None


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_ASCEND SORT")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable, dim=-1, descending=False):
    logger.debug("GEMS_ASCEND SORT_STABLE")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def _sort_impl(inp, dim, descending):
    rank = inp.ndim
    if dim < -max(rank, 1) or dim >= max(rank, 1):
        raise IndexError("Dimension out of range")
    dim %= max(rank, 1)
    n = inp.shape[dim] if rank else 1
    if inp.numel() > 0:
        validate_sort_extent(n, inp.numel() // n)
    # _sort_long_rows tiles the row in 2048-wide blocks and merges in fixed
    # passes, so its memory use does not grow with n; the generic merge sorter
    # falls over on long rows (argsort_tiles uint32->uint64 cast on Ascend), so
    # route every long row through it.
    if (
        inp.numel() > 0
        and n > 2048
        and dim == rank - 1
        and inp.is_contiguous()
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        with torch_device_fn.device(inp.device):
            if n > 4096:
                tle_sort = _tle_long_sort()
                if tle_sort is not None:
                    return tle_sort(inp, descending)
            return _sort_long_rows(inp, descending)
    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if inp.numel() == 0:
        return out, torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
    if n == 1 and inp.numel() <= 32768 * 1024:
        indices = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
        # An aligned contiguous copy needs no coordinate reconstruction.
        block = 512 if inp.numel() <= 4096 else 1024
        flat = inp.is_contiguous() and inp.numel() % block == 0
        if not flat and inp.numel() <= 4096:
            block = 64
        with torch_device_fn.device(inp.device):
            _sort_singleton_kernel[(triton.cdiv(inp.numel(), block),)](
                inp,
                out,
                StridedBuffer(
                    indices,
                    shape=(2 * indices.numel(),),
                    strides=(1,),
                    dtype=torch.int32,
                ),
                inp.numel(),
                () if flat else tuple(inp.shape),
                tuple(inp.stride()),
                block,
                num_warps=4,
            )
        return out, indices
    if (
        2 <= n <= 2048
        and dim == rank - 1
        and inp.is_contiguous()
        and inp.dtype
        in (torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32)
    ):
        indices = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
        rows = inp.numel() // n
        block = max(32, triton.next_power_of_2(n))
        batch = min(8, 2048 // block, max(1, rows // 16))
        batch = 1 << (batch.bit_length() - 1)
        with torch_device_fn.device(inp.device):
            _sort_rows_kernel[(min(triton.cdiv(rows, batch), 32768),)](
                inp,
                out,
                indices,
                n,
                rows,
                tuple(inp.shape[:-1]),
                tuple(inp.stride()[:-1]),
                tuple(out.stride()[:-1]),
                1,
                1,
                block,
                block.bit_length() - 1,
                batch,
                descending,
                num_warps=4,
                num_stages=1,
            )
        return out, indices
    # The argsort kernels cannot take i1 storage (the TritonToLinalg store
    # verifier rejects i1 stores), so sort bools as uint8 and restore the bool
    # output view.
    bool_input = inp.dtype == torch.bool
    work_inp = inp.view(torch.uint8) if bool_input else inp
    # A stable ordering also satisfies the unstable interface. Keep both entry
    # points on the existing Ascend argsort paths, including their tie handling.
    indices = _argsort_impl(work_inp, dim, descending, allow_ascendc=False)
    with torch_device_fn.device(inp.device):
        sort_gather_kernel[(min(triton.cdiv(inp.numel(), 1024), 32768),)](
            work_inp,
            indices,
            out.view(torch.uint8) if bool_input else out,
            inp.numel(),
            tuple(inp.shape),
            tuple(inp.stride()),
            tuple(indices.stride()),
            dim,
            1024,
            num_warps=4,
        )
    return out, indices


def _sort_long_rows(x, descending):
    n = x.shape[-1]
    rows = x.numel() // n
    block = 2048
    tiles = triton.cdiv(n, block)
    batch = min(
        rows, max(1, _MAX_BATCH_PROGRAMS // triton.cdiv(triton.next_power_of_2(n), 256))
    )
    y = torch.empty_like(x)
    indices = torch.empty_like(x, dtype=torch.int64)
    # Alternate the packed output storage and one batch of scratch. The last
    # pass must always read scratch so it can write final INT64 indices safely.
    workspace = torch.empty((2, batch * n), device=x.device, dtype=torch.float32)
    tmp = workspace[0], workspace[1].view(torch.int32)
    cuts = torch.empty((batch, tiles), dtype=torch.int32, device=x.device)
    for first in range(0, rows, batch):
        size = min(rows - first, batch)
        src = x.view(-1, n)[first : first + size]
        dst = y.view(-1, n)[first : first + size]
        out = indices.view(-1, n)[first : first + size]
        words = out.view(torch.float32).view(2, -1)
        packed = words[0], words[1].view(torch.int32)
        keys, spare = (tmp, packed) if (tiles - 1).bit_length() % 2 else (packed, tmp)
        grid = (size * tiles,)
        _sort_tiles_kernel[grid](
            src, *keys, n, block, descending, num_warps=4, num_stages=1
        )
        run = block
        while run < n:
            final = 2 * run >= n
            _sort_partition_kernel[grid](
                keys[0], cuts, n, run, block, descending, num_warps=4, num_stages=1
            )
            outputs = (
                (dst.view(torch.int16 if x.element_size() == 2 else torch.int32), out)
                if final
                else spare
            )
            _sort_merge_kernel[grid](
                *keys,
                cuts,
                *outputs,
                src,
                n,
                run,
                block,
                descending,
                final,
                num_warps=4,
                num_stages=1,
            )
            keys, spare = spare, keys
            run *= 2
    return y, indices
