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
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_VECTOR_CORE_CACHE: dict[int, int] = {}

# Continuous power-of-2 UB tile byte tiers (ping-pong double-buffered <= 64 KiB <= 192 KiB UB)
_SMALL_BYTES_THRESHOLD = 16 * 1024
_MEDIUM_BYTES_THRESHOLD = 128 * 1024
_SMALL_TILE_BYTES = 4 * 1024
_MEDIUM_TILE_BYTES = 16 * 1024
_LARGE_TILE_BYTES = 32 * 1024
_MIN_TILE_ELEMS = 256
_MAX_TILE_ELEMS = 16384

# Same-width integer views unify compilation caches across dtypes and avoid
# BiShengHIR hivm.hir.load restrictions on f64 and i1.
_SAME_WIDTH_INT_DTYPES = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}


def _num_vector_cores(device_index: int) -> int:
    cores = _VECTOR_CORE_CACHE.get(device_index)
    if cores is None:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        cores = int(props.get("num_vectorcore") or props.get("num_aicore") or 1)
        _VECTOR_CORE_CACHE[device_index] = cores
    return cores


@triton.jit
def _apply_neg_mode(v, NEG_MODE: tl.constexpr):
    if NEG_MODE == 1:
        return -v
    if NEG_MODE == 2:
        sign_mask = tl.full([], 1, tl.int64) << 63
        return v ^ sign_mask
    return v


@libentry()
@triton.jit(do_not_specialize=["n", "nfull", "base_tiles", "extra", "rem"])
def _detach_copy_flat_tle_kernel(
    x_ptr,
    out_ptr,
    n,
    nfull,
    base_tiles,
    extra,
    rem,
    TILE: tl.constexpr,
    NEG_MODE: tl.constexpr,
):
    """High-bandwidth 1-D contiguous copy using explicit TLE UB ping-pong DMA."""
    pid = tl.program_id(0).to(tl.int64)
    bt = base_tiles.to(tl.int64)
    ex = extra.to(tl.int64)
    my_tiles = (bt + tl.where(pid < ex, 1, 0)).to(tl.int32)
    start_tile = pid * bt + tl.minimum(pid, ex)
    lane = tl.arange(0, TILE)

    if my_tiles > 0:
        ub0 = tle.dsa.alloc(
            [TILE], dtype=x_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
        )
        ub1 = tle.dsa.alloc(
            [TILE], dtype=x_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
        )
        px = x_ptr + start_tile * TILE
        po = out_ptr + start_tile * TILE

        if NEG_MODE != 0:
            for i in tle.dsa.pipeline(0, my_tiles, 1, num_stages=2):
                off = i.to(tl.int64) * TILE
                tle.dsa.copy((px + off) + lane, ub0, [TILE])
                v = _apply_neg_mode(tle.dsa.to_tensor(ub0), NEG_MODE)
                out_ub = tle.dsa.to_buffer(v, bind_buffer=ub1)
                tle.dsa.copy(out_ub, (po + off) + lane, [TILE])
        else:
            # Explicit ping-pong double buffering to overlap MTE2 (GM->UB) and MTE3 (UB->GM).
            tle.dsa.copy(px + lane, ub0, [TILE])

            i = 0
            while i + 2 < my_tiles:
                tle.dsa.copy((px + TILE) + lane, ub1, [TILE])
                tle.dsa.copy(ub0, po + lane, [TILE])

                tle.dsa.copy((px + 2 * TILE) + lane, ub0, [TILE])
                tle.dsa.copy(ub1, (po + TILE) + lane, [TILE])
                px += 2 * TILE
                po += 2 * TILE
                i += 2

            if i + 1 < my_tiles:
                tle.dsa.copy((px + TILE) + lane, ub1, [TILE])
                tle.dsa.copy(ub0, po + lane, [TILE])
                tle.dsa.copy(ub1, (po + TILE) + lane, [TILE])
            else:
                tle.dsa.copy(ub0, po + lane, [TILE])

    if (pid == 0) and (rem > 0):
        tail_base = nfull.to(tl.int64) * TILE
        mask = lane < rem
        v = tl.load((x_ptr + tail_base) + lane, mask=mask)
        v = _apply_neg_mode(v, NEG_MODE)
        tl.store((out_ptr + tail_base) + lane, v, mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "total_work",
        "m_tiles",
        "n_tiles",
        "M",
        "N",
        "in_stride_n",
        "out_stride_m",
        "od1",
        "od2",
        "is0",
        "is1",
        "is2",
        "os0",
        "os1",
        "os2",
        "base_work",
        "extra_work",
    ]
)
def _detach_copy_2d_tile_kernel(
    x_ptr,
    out_ptr,
    total_work,
    m_tiles,
    n_tiles,
    M,
    N,
    in_stride_n,
    out_stride_m,
    od1,
    od2,
    is0,
    is1,
    is2,
    os0,
    os1,
    os2,
    base_work,
    extra_work,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_TRANSPOSE: tl.constexpr,
    NEG_MODE: tl.constexpr,
):
    """Strided copy with unit-stride locality: row-contiguous TLE DMA or 2-D UB transpose."""
    pid = tl.program_id(0).to(tl.int64)
    bw = base_work.to(tl.int64)
    ew = extra_work.to(tl.int64)
    my_work = (bw + tl.where(pid < ew, 1, 0)).to(tl.int32)
    start_work = pid * bw + tl.minimum(pid, ew)

    od1_64 = od1.to(tl.int64)
    od2_64 = od2.to(tl.int64)
    is0_64 = is0.to(tl.int64)
    is1_64 = is1.to(tl.int64)
    is2_64 = is2.to(tl.int64)
    os0_64 = os0.to(tl.int64)
    os1_64 = os1.to(tl.int64)
    os2_64 = os2.to(tl.int64)

    if IS_TRANSPOSE:
        mt = m_tiles.to(tl.int64)
        nt = n_tiles.to(tl.int64)
        mn_tiles = mt * nt
        m64 = M.to(tl.int64)
        n64 = N.to(tl.int64)
        isn = in_stride_n.to(tl.int64)
        osm = out_stride_m.to(tl.int64)
        rm = tl.arange(0, BM).to(tl.int64)
        rn = tl.arange(0, BN).to(tl.int64)

        for idx in range(0, my_work):
            tid = start_work + idx.to(tl.int64)
            b = tid // mn_tiles
            rem_mn = tid % mn_tiles
            tm = rem_mn // nt
            tn = rem_mn % nt

            c2 = b % od2_64
            btmp = b // od2_64
            c1 = btmp % od1_64
            c0 = btmp // od1_64

            in_base = c0 * is0_64 + c1 * is1_64 + c2 * is2_64
            out_base = c0 * os0_64 + c1 * os1_64 + c2 * os2_64

            m_offs = tm * BM + rm
            n_offs = tn * BN + rn
            m_mask = m_offs < m64
            n_mask = n_offs < n64

            in_ptrs = x_ptr + in_base + n_offs[:, None] * isn + m_offs[None, :]
            tile = tl.load(in_ptrs, mask=n_mask[:, None] & m_mask[None, :])
            tile = _apply_neg_mode(tile, NEG_MODE)
            tile_t = tl.trans(tile)
            out_ptrs = out_ptr + out_base + m_offs[:, None] * osm + n_offs[None, :]
            tl.store(out_ptrs, tile_t, mask=m_mask[:, None] & n_mask[None, :])
    else:
        rl = N.to(tl.int64)
        nfull = (rl // BN).to(tl.int32)
        rem = rl - nfull.to(tl.int64) * BN
        lane = tl.arange(0, BN)
        ub = tle.dsa.alloc(
            [BN], dtype=x_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
        )

        for r in range(0, my_work):
            rid = start_work + r.to(tl.int64)
            c2 = rid % od2_64
            rtmp = rid // od2_64
            c1 = rtmp % od1_64
            c0 = rtmp // od1_64
            in_row_off = c0 * is0_64 + c1 * is1_64 + c2 * is2_64
            out_row_off = rid * rl
            px = x_ptr + in_row_off
            po = out_ptr + out_row_off
            for t in range(0, nfull):
                off = t.to(tl.int64) * BN
                tle.dsa.copy((px + off) + lane, ub, [BN])
                if NEG_MODE != 0:
                    v = _apply_neg_mode(tle.dsa.to_tensor(ub), NEG_MODE)
                    out_ub = tle.dsa.to_buffer(v, bind_buffer=ub)
                    tle.dsa.copy(out_ub, (po + off) + lane, [BN])
                else:
                    tle.dsa.copy(ub, (po + off) + lane, [BN])
            if rem > 0:
                off = nfull.to(tl.int64) * BN
                mask = lane < rem
                v = tl.load((px + off) + lane, mask=mask)
                v = _apply_neg_mode(v, NEG_MODE)
                tl.store((po + off) + lane, v, mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "n",
        "out_stride",
        "ndim",
        "d0",
        "d1",
        "d2",
        "d3",
        "s0",
        "s1",
        "s2",
        "s3",
        "base_tiles",
        "extra",
    ]
)
def _detach_copy_strided_kernel(
    x_ptr,
    out_ptr,
    meta_ptr,
    n,
    out_stride,
    ndim,
    d0,
    d1,
    d2,
    d3,
    s0,
    s1,
    s2,
    s3,
    base_tiles,
    extra,
    TILE: tl.constexpr,
    USE_META: tl.constexpr,
    NEG_MODE: tl.constexpr,
):
    """General dynamic strided copy supporting arbitrary ranks, broadcasts, and output stride."""
    pid = tl.program_id(0).to(tl.int64)
    bt = base_tiles.to(tl.int64)
    ex = extra.to(tl.int64)
    my_tiles = (bt + tl.where(pid < ex, 1, 0)).to(tl.int32)
    start_tile = pid * bt + tl.minimum(pid, ex)
    lane = tl.arange(0, TILE).to(tl.int64)
    n64 = n.to(tl.int64)
    os64 = out_stride.to(tl.int64)

    d1_64 = d1.to(tl.int64)
    d2_64 = d2.to(tl.int64)
    d3_64 = d3.to(tl.int64)
    s0_64 = s0.to(tl.int64)
    s1_64 = s1.to(tl.int64)
    s2_64 = s2.to(tl.int64)
    s3_64 = s3.to(tl.int64)

    for i in range(0, my_tiles):
        idx = (start_tile + i.to(tl.int64)) * TILE + lane
        mask = idx < n64
        rem = tl.where(mask, idx, 0)
        if USE_META:
            in_off = tl.zeros([TILE], dtype=tl.int64)
            k = ndim - 1
            while k >= 0:
                dim_k = tl.load(meta_ptr + 2 * k).to(tl.int64)
                st_k = tl.load(meta_ptr + 2 * k + 1).to(tl.int64)
                coord = rem % dim_k
                rem = rem // dim_k
                in_off += coord * st_k
                k -= 1
        else:
            c3 = rem % d3_64
            rem = rem // d3_64
            c2 = rem % d2_64
            rem = rem // d2_64
            c1 = rem % d1_64
            c0 = rem // d1_64
            in_off = c0 * s0_64 + c1 * s1_64 + c2 * s2_64 + c3 * s3_64

        v = tl.load(x_ptr + in_off, mask=mask)
        v = _apply_neg_mode(v, NEG_MODE)
        tl.store(out_ptr + idx * os64, v, mask=mask)


def _prepare_kernel_views(
    src: torch.Tensor, dst: torch.Tensor, neg: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Reinterpret tensors as same-width integers when bit-exact, returning (sv, dv, neg_mode)."""
    if not neg:
        bit_dt = _SAME_WIDTH_INT_DTYPES.get(src.element_size())
        if bit_dt is not None and src.dtype != bit_dt:
            return src.view(bit_dt), dst.view(bit_dt), 0
        return src, dst, 0
    if src.dtype == torch.float64:
        return src.view(torch.int64), dst.view(torch.int64), 2
    return src, dst, 1


def _coalesce_shape_stride(
    shape: tuple[int, ...], stride: tuple[int, ...]
) -> tuple[list[int], list[int]]:
    """Drop size-1 dims and merge adjacent dims that are contiguous in memory."""
    dims = []
    strides = []
    for d, s in zip(shape, stride):
        if d == 1:
            continue
        if dims and strides[-1] == d * s:
            dims[-1] *= d
            strides[-1] = s
        else:
            dims.append(int(d))
            strides.append(int(s))
    if not dims:
        return [1], [1]
    return dims, strides


def _select_flat_tile_and_grid(
    n_work: int, esize: int, max_cores: int
) -> tuple[int, int, int, int, int, int]:
    """Choose a power-of-2 UB tile tier and balanced persistent grid."""
    total_bytes = n_work * esize
    if total_bytes <= _SMALL_BYTES_THRESHOLD:
        tile_bytes = _SMALL_TILE_BYTES
    elif total_bytes <= _MEDIUM_BYTES_THRESHOLD:
        tile_bytes = _MEDIUM_TILE_BYTES
    else:
        tile_bytes = _LARGE_TILE_BYTES
    tile = max(_MIN_TILE_ELEMS, min(_MAX_TILE_ELEMS, tile_bytes // esize))
    nfull = n_work // tile
    rem = n_work - nfull * tile
    if nfull == 0:
        return tile, 0, rem, 1, 0, 0
    # Aim for >= 2 full tiles/core on larger tensors to engage ping-pong MTE2/MTE3 overlap.
    g_cap = min(max_cores, max(1, nfull // 2)) if nfull >= 16 else min(max_cores, nfull)
    max_t = (nfull + g_cap - 1) // g_cap
    grid = (nfull + max_t - 1) // max_t
    bt = nfull // grid
    ex = nfull % grid
    return tile, nfull, rem, grid, bt, ex


def _launch_flat_tle(
    src_1d: torch.Tensor, dst_1d: torch.Tensor, neg: bool, max_cores: int
) -> None:
    n = src_1d.numel()
    if not neg:
        nbytes = n * src_1d.element_size()
        if (
            nbytes >= 4
            and (nbytes & 3) == 0
            and (src_1d.data_ptr() & 3) == 0
            and (dst_1d.data_ptr() & 3) == 0
        ):
            sv = src_1d.view(torch.uint8).view(torch.int32)
            dv = dst_1d.view(torch.uint8).view(torch.int32)
            n_work = nbytes // 4
            esize = 4
        else:
            sv = src_1d.view(torch.uint8)
            dv = dst_1d.view(torch.uint8)
            n_work = nbytes
            esize = 1
        neg_mode = 0
    else:
        sv, dv, neg_mode = _prepare_kernel_views(src_1d, dst_1d, True)
        n_work = n
        esize = sv.element_size()

    tile, nfull, rem, grid, bt, ex = _select_flat_tile_and_grid(
        n_work, esize, max_cores
    )
    _detach_copy_flat_tle_kernel[(grid,)](
        sv, dv, n_work, nfull, bt, ex, rem, TILE=tile, NEG_MODE=neg_mode
    )


def _launch_general_strided(
    src: torch.Tensor,
    dst: torch.Tensor,
    c_shape: list[int],
    c_stride: list[int],
    neg: bool,
    out_stride: int,
    max_cores: int,
) -> None:
    n = src.numel()
    sv, dv, neg_mode = _prepare_kernel_views(src, dst, neg)
    tile = 1024 if sv.element_size() <= 4 else 512
    ntiles = triton.cdiv(n, tile)
    max_t = (ntiles + max_cores - 1) // max_cores
    grid = (ntiles + max_t - 1) // max_t
    bt = ntiles // grid
    ex = ntiles % grid

    nd = len(c_shape)
    if nd <= 4:
        sh = [1] * (4 - nd) + c_shape
        st = [0] * (4 - nd) + c_stride
        _detach_copy_strided_kernel[(grid,)](
            sv,
            dv,
            sv,  # unused when USE_META=False
            n,
            out_stride,
            nd,
            sh[0],
            sh[1],
            sh[2],
            sh[3],
            st[0],
            st[1],
            st[2],
            st[3],
            bt,
            ex,
            TILE=tile,
            USE_META=False,
            NEG_MODE=neg_mode,
        )
    else:
        meta = torch.tensor(
            [v for s, st_v in zip(c_shape, c_stride) for v in (s, st_v)],
            dtype=torch.int64,
            device=sv.device,
        )
        _detach_copy_strided_kernel[(grid,)](
            sv,
            dv,
            meta,
            n,
            out_stride,
            nd,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            bt,
            ex,
            TILE=tile,
            USE_META=True,
            NEG_MODE=neg_mode,
        )


def _copy_real_tensor(
    src: torch.Tensor, dst: torch.Tensor, neg: bool, max_cores: int
) -> None:
    """Copy a real-valued tensor with no lazy bits into a contiguous destination."""
    c_shape, c_stride = _coalesce_shape_stride(src.shape, src.stride())
    nd = len(c_shape)

    # Path 1: Contiguous (including coalesced contiguous views, 0-D, and 1-element tensors).
    if nd == 1 and c_stride[0] == 1:
        n = src.numel()
        src_1d = torch.as_strided(src, (n,), (1,), src.storage_offset())
        dst_1d = dst.reshape(-1)
        _launch_flat_tle(src_1d, dst_1d, neg, max_cores)
        return

    # Path 2A: Innermost dimension is contiguous (stride == 1) and outer rank <= 3.
    if c_stride[-1] == 1 and nd - 1 <= 3:
        row_len = c_shape[-1]
        outer_dims = c_shape[:-1]
        outer_strides = c_stride[:-1]
        n_rows = src.numel() // row_len
        sv, dv, neg_mode = _prepare_kernel_views(src, dst, neg)
        od = [1] * (3 - len(outer_dims)) + outer_dims
        ost = [0] * (3 - len(outer_strides)) + outer_strides
        esize = sv.element_size()
        bn = max(256, min(4096, (16 * 1024) // esize))
        max_r = (n_rows + max_cores - 1) // max_cores
        grid = (n_rows + max_r - 1) // max_r
        br = n_rows // grid
        er = n_rows % grid
        _detach_copy_2d_tile_kernel[(grid,)](
            sv,
            dv,
            n_rows,
            1,
            1,
            1,
            row_len,
            0,
            0,
            od[1],
            od[2],
            ost[0],
            ost[1],
            ost[2],
            0,
            0,
            0,
            br,
            er,
            BM=1,
            BN=bn,
            IS_TRANSPOSE=False,
            NEG_MODE=neg_mode,
        )
        return

    # Path 2B: Some outer dimension k has unit stride -> 2-D UB-tiled transpose copy.
    unit_k = -1
    for k in range(nd - 1):
        if c_stride[k] == 1:
            unit_k = k
            break

    if unit_k >= 0 and nd - 2 <= 3 and c_stride[-1] != 0:
        sv, dv, neg_mode = _prepare_kernel_views(src, dst, neg)
        out_strides = [1] * nd
        for i in range(nd - 2, -1, -1):
            out_strides[i] = out_strides[i + 1] * c_shape[i + 1]

        m_dim = c_shape[unit_k]
        n_dim = c_shape[-1]
        in_stride_n = c_stride[-1]
        out_stride_m = out_strides[unit_k]

        other_dims = []
        other_in_s = []
        other_out_s = []
        batch_size = 1
        for i in range(nd - 1):
            if i == unit_k:
                continue
            other_dims.append(c_shape[i])
            other_in_s.append(c_stride[i])
            other_out_s.append(out_strides[i])
            batch_size *= c_shape[i]

        od = [1] * (3 - len(other_dims)) + other_dims
        ois = [0] * (3 - len(other_in_s)) + other_in_s
        oos = [0] * (3 - len(other_out_s)) + other_out_s

        bm = 64 if sv.element_size() <= 4 else 32
        bn = 64
        m_tiles = triton.cdiv(m_dim, bm)
        n_tiles = triton.cdiv(n_dim, bn)
        total_tiles = batch_size * m_tiles * n_tiles
        max_t = (total_tiles + max_cores - 1) // max_cores
        grid = (total_tiles + max_t - 1) // max_t
        bt = total_tiles // grid
        ex = total_tiles % grid

        _detach_copy_2d_tile_kernel[(grid,)](
            sv,
            dv,
            total_tiles,
            m_tiles,
            n_tiles,
            m_dim,
            n_dim,
            in_stride_n,
            out_stride_m,
            od[1],
            od[2],
            ois[0],
            ois[1],
            ois[2],
            oos[0],
            oos[1],
            oos[2],
            bt,
            ex,
            BM=bm,
            BN=bn,
            IS_TRANSPOSE=True,
            NEG_MODE=neg_mode,
        )
        return

    # Path 3: General dynamic strided copy (broadcasts, non-unit strides, deep rank).
    _launch_general_strided(src, dst, c_shape, c_stride, neg, 1, max_cores)


def detach_copy(self: torch.Tensor) -> torch.Tensor:
    """Return a copy of ``self`` detached from the autograd graph on Ascend NPU.

    Mirrors ``aten::detach_copy(Tensor self) -> Tensor``: allocates fresh,
    dense, contiguous storage (never aliasing ``self``) with ``requires_grad``
    cleared, and resolves any lazy negative or conjugate view bits in-kernel.
    """
    logger.debug("GEMS_ASCEND DETACH_COPY")

    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if self.numel() == 0:
        return out

    is_neg_fn = getattr(self, "is_neg", None)
    has_neg = bool(is_neg_fn()) if is_neg_fn is not None else False
    has_conj = bool(self.is_conj())

    raw = self._neg_view() if has_neg else self
    if has_conj:
        raw = raw.conj()

    device_index = raw.device.index if raw.device.index is not None else 0
    max_cores = _num_vector_cores(device_index)

    with torch_device_fn.device(raw.device):
        if raw.dtype.is_complex:
            raw_r = torch.view_as_real(raw)
            out_r = torch.view_as_real(out)
            if not has_conj:
                _copy_real_tensor(raw_r, out_r, has_neg, max_cores)
            else:
                re_src = raw_r[..., 0]
                im_src = raw_r[..., 1]
                re_dst = out_r[..., 0]
                im_dst = out_r[..., 1]
                re_sh, re_st = _coalesce_shape_stride(re_src.shape, re_src.stride())
                im_sh, im_st = _coalesce_shape_stride(im_src.shape, im_src.stride())
                _launch_general_strided(
                    re_src, re_dst, re_sh, re_st, has_neg, 2, max_cores
                )
                _launch_general_strided(
                    im_src, im_dst, im_sh, im_st, not has_neg, 2, max_cores
                )
        else:
            _copy_real_tensor(raw, out, has_neg, max_cores)

    return out
