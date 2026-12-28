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

"""Ascend TLE implementation of row_indices_copy and shared copy helpers."""

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_CORE_CACHE = {}
_SMALL_TILE_BYTES = 4096
_MEDIUM_SMALL_TILE_BYTES = 8192
_MED_TILE_BYTES = 16384
_LARGE_TILE_BYTES = 32768
_SMALL_BYTES_LIMIT = 8192
_MEDIUM_SMALL_BYTES_LIMIT = 32768
_MED_BYTES_LIMIT = 131072
_STRIDED_BLOCK = 1024
_STRIDED_RANK = 8
_IDX_LIMIT = 2**31 - 1


def _vector_core_num(device_index):
    """Query Ascend vector core count at runtime without hardcoding."""
    cached = _CORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    num = 0
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        num = int(props.get("num_vectorcore") or 0)
    except Exception:
        num = 0
    if num <= 0:
        try:
            get_limit = getattr(torch_device_fn, "get_device_limit", None)
            if callable(get_limit):
                num = int(get_limit(device_index).get("vector_core_num") or 0)
        except Exception:
            num = 0
    if num <= 0:
        num = 1
    _CORE_CACHE[device_index] = num
    return num


def _device_index(tensor):
    idx = tensor.device.index
    if idx is not None:
        return idx
    try:
        return int(torch_device_fn.current_device())
    except Exception:
        return 0


def _contiguous_strides(shape):
    strides = []
    acc = 1
    for size in reversed(tuple(shape)):
        strides.append(acc)
        acc *= int(size)
    strides.reverse()
    return tuple(strides)


def _select_tile_elems(n, itemsize):
    """Select power-of-2 UB tile elements from continuous byte-capacity tiers."""
    total_bytes = n * itemsize
    if total_bytes <= _SMALL_BYTES_LIMIT:
        tile_bytes = _SMALL_TILE_BYTES
    elif total_bytes <= _MEDIUM_SMALL_BYTES_LIMIT:
        tile_bytes = _MEDIUM_SMALL_TILE_BYTES
    elif total_bytes <= _MED_BYTES_LIMIT:
        tile_bytes = _MED_TILE_BYTES
    else:
        tile_bytes = _LARGE_TILE_BYTES
    return tile_bytes // itemsize


def _coalesce_dims(shape, src_strides, dst_strides):
    """Collapse unit and mutually contiguous dimensions before strided copy."""
    c_shape = []
    c_sst = []
    c_dst = []
    for sz, ss, ds in zip(shape, src_strides, dst_strides):
        sz = int(sz)
        ss = int(ss)
        ds = int(ds)
        if sz == 1:
            continue
        if c_shape and c_sst[-1] == ss * sz and c_dst[-1] == ds * sz:
            c_shape[-1] *= sz
            c_sst[-1] = ss
            c_dst[-1] = ds
        else:
            c_shape.append(sz)
            c_sst.append(ss)
            c_dst.append(ds)
    if not c_shape:
        return [1], [0], [0]
    return c_shape, c_sst, c_dst


def _needs_wide_index(sizes, strides, n):
    total = int(n) - 1
    for size, stride in zip(sizes, strides):
        span = (int(size) - 1) * abs(int(stride))
        if span > total:
            total = span
    return total > _IDX_LIMIT


@libentry()
@triton.jit(do_not_specialize=["n", "nfull"])
def _row_indices_copy_direct_tle_kernel(
    src,
    dst,
    n,
    nfull,
    TILE: tl.constexpr,
):
    """Single-wave direct TLE DMA copy for contiguous buffers (n >= TILE)."""
    pid = tl.program_id(0)
    base = tl.where(pid < nfull, pid * TILE, n - TILE)
    lanes = tl.arange(0, TILE)
    ub = tle.dsa.alloc(
        [TILE], dtype=src.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    tle.dsa.copy((src + base) + lanes, ub, [TILE])
    tle.dsa.copy(ub, (dst + base) + lanes, [TILE])


@libentry()
@triton.jit(do_not_specialize=["n", "nfull"])
def _row_indices_copy_pipelined_tle_kernel(
    src,
    dst,
    n,
    nfull,
    TILE: tl.constexpr,
):
    """Persistent multi-wave ping-pong TLE DMA copy for arbitrarily large buffers."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    q = nfull // nprog
    r = nfull - q * nprog
    start_t = pid * q + tl.minimum(pid, r)
    nit = q + tl.where(pid < r, 1, 0)
    lanes = tl.arange(0, TILE)

    ub0 = tle.dsa.alloc(
        [TILE], dtype=src.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    ub1 = tle.dsa.alloc(
        [TILE], dtype=src.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )

    if nit > 0:
        base0 = start_t * TILE
        tle.dsa.copy((src + base0) + lanes, ub0, [TILE])
        i = 1
        while i < nit:
            base_cur = (start_t + i) * TILE
            base_prev = (start_t + i - 1) * TILE
            if (i & 1) == 1:
                tle.dsa.copy((src + base_cur) + lanes, ub1, [TILE])
                tle.dsa.copy(ub0, (dst + base_prev) + lanes, [TILE])
            else:
                tle.dsa.copy((src + base_cur) + lanes, ub0, [TILE])
                tle.dsa.copy(ub1, (dst + base_prev) + lanes, [TILE])
            i += 1
        base_last = (start_t + nit - 1) * TILE
        if ((nit - 1) & 1) == 0:
            tle.dsa.copy(ub0, (dst + base_last) + lanes, [TILE])
        else:
            tle.dsa.copy(ub1, (dst + base_last) + lanes, [TILE])

    if (pid == 0) and (nfull * TILE < n):
        base_tail = n - TILE
        tle.dsa.copy((src + base_tail) + lanes, ub0, [TILE])
        tle.dsa.copy(ub0, (dst + base_tail) + lanes, [TILE])


@libentry()
@triton.jit(
    do_not_specialize=[
        "n",
        "sz0",
        "sz1",
        "sz2",
        "sz3",
        "sz4",
        "sz5",
        "sz6",
        "sz7",
        "ss0",
        "ss1",
        "ss2",
        "ss3",
        "ss4",
        "ss5",
        "ss6",
        "ss7",
        "ds0",
        "ds1",
        "ds2",
        "ds3",
        "ds4",
        "ds5",
        "ds6",
        "ds7",
    ]
)
def _row_indices_copy_strided_kernel(
    src,
    dst,
    n,
    sz0,
    sz1,
    sz2,
    sz3,
    sz4,
    sz5,
    sz6,
    sz7,
    ss0,
    ss1,
    ss2,
    ss3,
    ss4,
    ss5,
    ss6,
    ss7,
    ds0,
    ds1,
    ds2,
    ds3,
    ds4,
    ds5,
    ds6,
    ds7,
    BLOCK: tl.constexpr,
    IDX64: tl.constexpr,
):
    """Dynamic strided / small-buffer masked copy supporting up to 8 coalesced dims."""
    sizes = [sz0, sz1, sz2, sz3, sz4, sz5, sz6, sz7]
    sst = [ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7]
    dst_ = [ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7]
    pid = tl.program_id(0).to(tl.int64) if IDX64 else tl.program_id(0)
    nprog = tl.num_programs(0).to(tl.int64) if IDX64 else tl.num_programs(0)
    step = nprog * BLOCK
    start = pid * BLOCK
    while start < n:
        flat = start + tl.arange(0, BLOCK)
        m = flat < n
        rem = tl.minimum(flat, n - 1)
        if IDX64:
            sof = tl.zeros([BLOCK], dtype=tl.int64)
            dof = tl.zeros([BLOCK], dtype=tl.int64)
        else:
            sof = tl.zeros([BLOCK], dtype=tl.int32)
            dof = tl.zeros([BLOCK], dtype=tl.int32)
        for d in tl.static_range(7, -1, -1):
            c = rem % sizes[d]
            rem = rem // sizes[d]
            if IDX64:
                sof += c.to(tl.int64) * sst[d]
                dof += c.to(tl.int64) * dst_[d]
            else:
                sof += c * sst[d]
                dof += c * dst_[d]
        vals = tl.load(src + sof, mask=m)
        tl.store(dst + dof, vals, mask=m)
        start += step


def _row_indices_copy_impl(
    self: torch.Tensor, out: torch.Tensor = None
) -> torch.Tensor:
    """Shared Ascend implementation for row_indices_copy and row_indices_copy_out."""
    if not isinstance(self, torch.Tensor):
        raise TypeError("row_indices_copy(): self must be a torch.Tensor")

    layout = self.layout
    if layout is not torch.sparse_csc and layout is not torch.sparse_bsc:
        raise RuntimeError(
            "row_indices expected sparse column compressed tensor layout but got "
            f"{str(layout).replace('torch.', '')}"
        )

    src = self.row_indices()

    if out is None:
        shape = tuple(src.shape)
        dst = torch.empty_strided(
            shape,
            _contiguous_strides(shape),
            dtype=src.dtype,
            device=src.device,
        )
    else:
        if not isinstance(out, torch.Tensor):
            raise TypeError("row_indices_copy(): out must be a torch.Tensor")
        if out.dtype != src.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {src.dtype}, "
                f"but got {out.dtype} instead"
            )
        if out.device != src.device:
            raise RuntimeError(
                f"Expected out tensor on device {src.device}, "
                f"but got {out.device} instead"
            )
        if out.numel() != src.numel() or out.shape != src.shape:
            out.resize_(src.shape)
        dst = out

    n = src.numel()
    if n == 0:
        return dst

    if dst.data_ptr() == src.data_ptr() and dst.stride() == src.stride():
        return dst

    dev_idx = _device_index(src)
    ncores = _vector_core_num(dev_idx)

    with torch_device_fn.device(src.device):
        if src.is_contiguous() and dst.is_contiguous():
            tile = _select_tile_elems(n, src.element_size())
            if n >= tile:
                nfull = n // tile
                ngrid = nfull + (1 if (n - nfull * tile) else 0)
                if ngrid <= ncores and n <= _IDX_LIMIT:
                    _row_indices_copy_direct_tle_kernel[(ngrid,)](
                        src, dst, n, nfull, TILE=tile, multibuffer=False
                    )
                else:
                    pgrid = min(nfull, ncores)
                    _row_indices_copy_pipelined_tle_kernel[(pgrid,)](
                        src, dst, n, nfull, TILE=tile
                    )
                return dst

        c_shape, c_sst, c_dst = _coalesce_dims(src.shape, src.stride(), dst.stride())
        rank = len(c_shape)
        if rank > _STRIDED_RANK:
            raise RuntimeError(
                f"row_indices_copy(): coalesced rank {rank} exceeds supported limit {_STRIDED_RANK}"
            )
        sizes = [1] * _STRIDED_RANK
        sst = [0] * _STRIDED_RANK
        dst_st = [0] * _STRIDED_RANK
        sizes[_STRIDED_RANK - rank :] = c_shape
        sst[_STRIDED_RANK - rank :] = c_sst
        dst_st[_STRIDED_RANK - rank :] = c_dst

        wide = _needs_wide_index(sizes, sst, n) or _needs_wide_index(sizes, dst_st, n)
        grid = (min(triton.cdiv(n, _STRIDED_BLOCK), ncores),)
        _row_indices_copy_strided_kernel[grid](
            src,
            dst,
            n,
            sizes[0],
            sizes[1],
            sizes[2],
            sizes[3],
            sizes[4],
            sizes[5],
            sizes[6],
            sizes[7],
            sst[0],
            sst[1],
            sst[2],
            sst[3],
            sst[4],
            sst[5],
            sst[6],
            sst[7],
            dst_st[0],
            dst_st[1],
            dst_st[2],
            dst_st[3],
            dst_st[4],
            dst_st[5],
            dst_st[6],
            dst_st[7],
            BLOCK=_STRIDED_BLOCK,
            IDX64=wide,
        )
    return dst


def row_indices_copy(self: torch.Tensor) -> torch.Tensor:
    """Return a contiguous copy of the row_indices buffer of a CSC/BSC sparse tensor."""
    logger.debug("GEMS_ASCEND ROW_INDICES_COPY")
    return _row_indices_copy_impl(self)
