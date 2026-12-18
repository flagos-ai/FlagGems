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

"""Ascend TLE implementation of ``aten::_prelu_kernel(self, weight)``.

Semantics (verified against CPU ATen ``torch.ops.aten._prelu_kernel``):
    out = where(x > 0, x, x * weight)

with bidirectional NumPy/PyTorch broadcasting between ``self`` and ``weight``.
Native ``aclnnPrelu`` on Ascend only accepts scalar or per-channel 1-D weights
and only supports float16/float32/bfloat16, raising error 161002 on same-shape
weights and integer dtypes such as int16.

Active dynamic kernel set (3 kernels, zero shape/stride constexpr):
  1. ``_prelu_contig_tle_kernel``: flat 1-D contiguous same-shape and scalar-
     weight path using ``tle.dsa`` explicit UB allocation, double-buffered
     ``tle.dsa.pipeline`` and ``tle.dsa.copy`` DMA (with a masked affine tile
     only when ``numel < 1024`` because ``tle.dsa.copy`` has no mask).
  2. ``_prelu_bcast2d_kernel``: contiguous-inner 2-D/3-D row-broadcast
     (TLE UB-cached weight) and channel-broadcast (2-D tile) fast path.
  3. ``_prelu_strided_kernel``: general N-D broadcast, non-contiguous layout,
     and mixed-dtype fallback using runtime collapsed shape/stride metadata.
"""

import logging

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_NCORES = {}
_MIN_TLE_BLOCK = 1024
_STRIDED_BLOCK = 2048

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
    torch.int8: tl.int8,
    torch.uint8: tl.uint8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
}

_MAX_UB_BLOCK = {
    torch.float16: 16384,
    torch.bfloat16: 8192,
    torch.float32: 8192,
    torch.int8: 8192,
    torch.uint8: 8192,
    torch.int16: 8192,
    torch.int32: 8192,
    torch.int64: 4096,
}

_NARROW_INT_DTYPES = frozenset({torch.int8, torch.uint8, torch.int16})


def _vector_cores(device):
    dev = device.index
    if dev is None:
        dev = torch.npu.current_device()
    n = _NCORES.get(dev)
    if n is None:
        n = 0
        try:
            n = int(torch.npu.get_device_properties(dev).vector_core_num or 0)
        except Exception:
            n = 0
        if n <= 0:
            try:
                props = triton.runtime.driver.active.utils.get_device_properties(dev)
                n = int(props.get("num_vectorcore", props.get("num_aicore", 0)) or 0)
            except Exception:
                n = 0
        if n <= 0:
            n = 20
        _NCORES[dev] = n
    return n


@libentry()
@triton.jit(do_not_specialize=["n"])
def _prelu_contig_tle_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALAR_W: tl.constexpr,
    SMALL: tl.constexpr,
    CAST_F32: tl.constexpr,
    CAST_I32: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK)
    if SMALL:
        mask = lanes < n
        x = tl.load(x_ptr + lanes, mask=mask, other=0)
        if SCALAR_W:
            w = tl.load(w_ptr)
        else:
            w = tl.load(w_ptr + lanes, mask=mask, other=0)
        if CAST_F32:
            xf = x.to(tl.float32)
            wf = w.to(tl.float32)
            y = tl.where(xf > 0.0, xf, xf * wf).to(DT)
        elif CAST_I32:
            xi = x.to(tl.int32)
            wi = w.to(tl.int32)
            y = tl.where(xi > 0, xi, xi * wi).to(DT)
        else:
            y = tl.where(x > 0, x, x * w)
        tl.store(out_ptr + lanes, y, mask=mask)
        return

    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n64 = n.to(tl.int64)
    ntiles = (n64 + BLOCK - 1) // BLOCK
    last = n64 - BLOCK
    q = ntiles // nprog
    rem = ntiles % nprog
    start_tile = pid * q + tl.minimum(pid, rem)
    cnt = q + tl.where(pid < rem, 1, 0)

    x_ub = tle.dsa.alloc([BLOCK], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
    if SCALAR_W:
        w_raw = tl.load(w_ptr)
        if CAST_F32:
            alpha = w_raw.to(tl.float32)
        elif CAST_I32:
            alpha = w_raw.to(tl.int32)
        else:
            alpha = w_raw
    else:
        w_ub = tle.dsa.alloc([BLOCK], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)

    for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
        tile_id = start_tile + i.to(tl.int64)
        base = tl.minimum(tile_id * BLOCK, last)
        xp = (x_ptr + base) + lanes
        op = (out_ptr + base) + lanes
        if SCALAR_W:
            tle.dsa.copy(xp, x_ub, [BLOCK])
            x = tle.dsa.to_tensor(x_ub, writable=False)
            if CAST_F32:
                xf = x.to(tl.float32)
                y = tl.where(xf > 0.0, xf, xf * alpha).to(DT)
            elif CAST_I32:
                xi = x.to(tl.int32)
                y = tl.where(xi > 0, xi, xi * alpha).to(DT)
            else:
                y = tl.where(x > 0, x, x * alpha)
        else:
            wp = (w_ptr + base) + lanes
            with tle.dsa.hint(inter_no_alias=True):
                tle.dsa.copy(xp, x_ub, [BLOCK])
                tle.dsa.copy(wp, w_ub, [BLOCK])
            x = tle.dsa.to_tensor(x_ub, writable=False)
            w = tle.dsa.to_tensor(w_ub, writable=False)
            if CAST_F32:
                xf = x.to(tl.float32)
                wf = w.to(tl.float32)
                y = tl.where(xf > 0.0, xf, xf * wf).to(DT)
            elif CAST_I32:
                xi = x.to(tl.int32)
                wi = w.to(tl.int32)
                y = tl.where(xi > 0, xi, xi * wi).to(DT)
            else:
                y = tl.where(x > 0, x, x * w)
        out_buf = tle.dsa.to_buffer(y, tle.dsa.ascend.UB)
        tle.dsa.copy(out_buf, op, [BLOCK])


@libentry()
@triton.jit(do_not_specialize=["rows", "cols", "c_mod", "w_stride"])
def _prelu_bcast2d_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    cols,
    c_mod,
    w_stride,
    DT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW_BCAST: tl.constexpr,
    CAST_F32: tl.constexpr,
    CAST_I32: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    c64 = c_mod.to(tl.int64)
    ws64 = w_stride.to(tl.int64)

    if ROW_BCAST:
        lanes = tl.arange(0, BLOCK_C)
        x_ub = tle.dsa.alloc([BLOCK_C], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        w_ub = tle.dsa.alloc([BLOCK_C], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        nt_full = cols64 // BLOCK_C
        rem_c = cols64 - nt_full * BLOCK_C
        q = rows64 // nprog
        rem = rows64 % nprog
        r_start = pid * q + tl.minimum(pid, rem)
        r_cnt = q + tl.where(pid < rem, 1, 0)
        for ct in range(0, nt_full):
            c_base = ct.to(tl.int64) * BLOCK_C
            tle.dsa.copy((w_ptr + c_base) + lanes, w_ub, [BLOCK_C])
            w = tle.dsa.to_tensor(w_ub, writable=False)
            if CAST_F32:
                wf = w.to(tl.float32)
            elif CAST_I32:
                wi = w.to(tl.int32)
            for ri in tle.dsa.pipeline(0, r_cnt, 1, num_stages=2):
                base = (r_start + ri.to(tl.int64)) * cols64 + c_base
                tle.dsa.copy((x_ptr + base) + lanes, x_ub, [BLOCK_C])
                x = tle.dsa.to_tensor(x_ub, writable=False)
                if CAST_F32:
                    xf = x.to(tl.float32)
                    y = tl.where(xf > 0.0, xf, xf * wf).to(DT)
                elif CAST_I32:
                    xi = x.to(tl.int32)
                    y = tl.where(xi > 0, xi, xi * wi).to(DT)
                else:
                    y = tl.where(x > 0, x, x * w)
                out_buf = tle.dsa.to_buffer(y, tle.dsa.ascend.UB)
                tle.dsa.copy(out_buf, (out_ptr + base) + lanes, [BLOCK_C])
        if rem_c > 0:
            c_base = nt_full * BLOCK_C
            c_mask = lanes < rem_c
            w = tl.load((w_ptr + c_base) + lanes, mask=c_mask, other=0)
            if CAST_F32:
                wf = w.to(tl.float32)
            elif CAST_I32:
                wi = w.to(tl.int32)
            for ri in range(0, r_cnt):
                base = (r_start + ri.to(tl.int64)) * cols64 + c_base
                x = tl.load((x_ptr + base) + lanes, mask=c_mask, other=0)
                if CAST_F32:
                    xf = x.to(tl.float32)
                    y = tl.where(xf > 0.0, xf, xf * wf).to(DT)
                elif CAST_I32:
                    xi = x.to(tl.int32)
                    y = tl.where(xi > 0, xi, xi * wi).to(DT)
                else:
                    y = tl.where(x > 0, x, x * w)
                tl.store((out_ptr + base) + lanes, y, mask=c_mask)
    else:
        nr_tiles = (rows64 + BLOCK_R - 1) // BLOCK_R
        nc_tiles = (cols64 + BLOCK_C - 1) // BLOCK_C
        total_tiles = nr_tiles * nc_tiles
        q = total_tiles // nprog
        rem = total_tiles % nprog
        t_start = pid * q + tl.minimum(pid, rem)
        t_cnt = q + tl.where(pid < rem, 1, 0)
        r_lanes = tl.arange(0, BLOCK_R)
        c_lanes = tl.arange(0, BLOCK_C)
        for i in range(0, t_cnt):
            tid = t_start + i.to(tl.int64)
            rt = tid // nc_tiles
            ct = tid - rt * nc_tiles
            r_idx = rt * BLOCK_R + r_lanes
            c_idx = ct * BLOCK_C + c_lanes
            r_mask = r_idx < rows64
            c_mask = c_idx < cols64
            mask = r_mask[:, None] & c_mask[None, :]
            offs = r_idx[:, None] * cols64 + c_idx[None, :]
            x = tl.load(x_ptr + offs, mask=mask, other=0)
            w = tl.load(w_ptr + (r_idx % c64) * ws64, mask=r_mask, other=0)[:, None]
            if CAST_F32:
                xf = x.to(tl.float32)
                wf = w.to(tl.float32)
                y = tl.where(xf > 0.0, xf, xf * wf).to(DT)
            elif CAST_I32:
                xi = x.to(tl.int32)
                wi = w.to(tl.int32)
                y = tl.where(xi > 0, xi, xi * wi).to(DT)
            else:
                y = tl.where(x > 0, x, x * w)
            tl.store(out_ptr + offs, y, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n"])
def _prelu_strided_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    meta_ptr,
    n,
    NDIM: tl.constexpr,
    OUT_DT: tl.constexpr,
    CAST_F32: tl.constexpr,
    CAST_I32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """General N-D broadcast, non-contiguous, and mixed-dtype dynamic kernel."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    n64 = n.to(tl.int64)
    ntiles = (n64 + BLOCK - 1) // BLOCK
    q = ntiles // nprog
    rem = ntiles % nprog
    t_start = pid * q + tl.minimum(pid, rem)
    t_cnt = q + tl.where(pid < rem, 1, 0)
    lanes = tl.arange(0, BLOCK).to(tl.int64)

    for i in range(0, t_cnt):
        idx = (t_start + i.to(tl.int64)) * BLOCK + lanes
        mask = idx < n64
        lin = tl.where(mask, idx, 0)
        oa = tl.zeros([BLOCK], dtype=tl.int64)
        ob = tl.zeros([BLOCK], dtype=tl.int64)
        for d in tl.static_range(NDIM - 1, -1, -1):
            shp = tl.load(meta_ptr + d)
            sa = tl.load(meta_ptr + NDIM + d)
            sb = tl.load(meta_ptr + 2 * NDIM + d)
            coord = lin % shp
            lin = lin // shp
            oa += coord * sa
            ob += coord * sb
        a = tl.load(a_ptr + oa, mask=mask, other=0)
        b = tl.load(b_ptr + ob, mask=mask, other=0)
        if CAST_F32:
            af = a.to(tl.float32)
            bf = b.to(tl.float32)
            y = tl.where(af > 0.0, af, af * bf).to(OUT_DT)
        elif CAST_I32:
            ai = a.to(tl.int32)
            bi = b.to(tl.int32)
            y = tl.where(ai > 0, ai, ai * bi).to(OUT_DT)
        else:
            ac = a.to(OUT_DT)
            bc = b.to(OUT_DT)
            y = tl.where(ac > 0, ac, ac * bc)
        tl.store(out_ptr + idx, y, mask=mask)


def _broadcast_strides(shape, stride, out_shape):
    offset = len(out_shape) - len(shape)
    out = []
    for i, out_dim in enumerate(out_shape):
        in_i = i - offset
        if in_i < 0 or shape[in_i] == 1:
            out.append(0)
        else:
            out.append(int(stride[in_i]))
    return out


def _collapse_dims(shape, sa, sb):
    dims = [i for i, s in enumerate(shape) if s != 1]
    if not dims:
        return [1], [0], [0]
    cs = [int(shape[dims[-1]])]
    ca = [int(sa[dims[-1]])]
    cb = [int(sb[dims[-1]])]
    for j in range(len(dims) - 2, -1, -1):
        idx = dims[j]
        s_cur = int(shape[idx])
        if sa[idx] == ca[-1] * cs[-1] and sb[idx] == cb[-1] * cs[-1]:
            cs[-1] *= s_cur
        else:
            cs.append(s_cur)
            ca.append(int(sa[idx]))
            cb.append(int(sb[idx]))
    cs.reverse()
    ca.reverse()
    cb.reverse()
    return cs, ca, cb


def _prelu_kernel(A, B):
    logger.debug("GEMS_ASCEND _PRELU_KERNEL")
    out_dtype = torch.result_type(A, B)
    tl_dtype = _TL_DTYPE.get(out_dtype)
    if tl_dtype is None:
        raise TypeError(f"_prelu_kernel: unsupported dtype {out_dtype}")

    out_shape = tuple(torch.broadcast_shapes(A.shape, B.shape))
    out = torch.empty(out_shape, dtype=out_dtype, device=A.device)
    n = out.numel()
    if n == 0:
        return out

    cast_f32 = out_dtype == torch.bfloat16
    cast_i32 = out_dtype in _NARROW_INT_DTYPES
    ncores = _vector_cores(A.device)
    same_dtype = A.dtype == out_dtype and B.dtype == out_dtype

    with torch_device_fn.device(A.device):
        # Fast path 1: contiguous same-shape or contiguous input with scalar weight
        if same_dtype and A.is_contiguous() and A.shape == out_shape:
            is_same_contig = B.shape == out_shape and B.is_contiguous()
            is_scalar_w = B.numel() == 1
            if is_same_contig or is_scalar_w:
                max_blk = _MAX_UB_BLOCK[out_dtype]
                if n < _MIN_TLE_BLOCK:
                    blk = _MIN_TLE_BLOCK
                    small = True
                    grid = (1,)
                else:
                    small = False
                    blk = max_blk if n >= ncores * max_blk else _MIN_TLE_BLOCK
                    grid = (min((n + blk - 1) // blk, ncores),)
                _prelu_contig_tle_kernel[grid](
                    A,
                    B,
                    out,
                    n,
                    DT=tl_dtype,
                    BLOCK=blk,
                    SCALAR_W=is_scalar_w,
                    SMALL=small,
                    CAST_F32=cast_f32,
                    CAST_I32=cast_i32,
                )
                return out

        sa = _broadcast_strides(A.shape, A.stride(), out_shape)
        sb = _broadcast_strides(B.shape, B.stride(), out_shape)
        cs, ca, cb = _collapse_dims(out_shape, sa, sb)

        # Fast path 2: collapsed contiguous-inner 2-D row or 3-D channel broadcast
        if same_dtype and A.is_contiguous() and A.shape == out_shape:
            if (
                len(cs) == 2
                and cb[0] == 0
                and cb[1] == 1
                and cs[0] >= ncores
                and cs[1] >= _MIN_TLE_BLOCK
            ):
                blk_c = 4096 if cs[1] >= 4096 else _MIN_TLE_BLOCK
                _prelu_bcast2d_kernel[(ncores,)](
                    A,
                    B,
                    out,
                    cs[0],
                    cs[1],
                    cs[1],
                    1,
                    DT=tl_dtype,
                    BLOCK_R=1,
                    BLOCK_C=blk_c,
                    ROW_BCAST=True,
                    CAST_F32=cast_f32,
                    CAST_I32=cast_i32,
                )
                return out

            if len(cs) == 2 and cb[1] == 0 and cb[0] > 0 and cs[1] >= 64:
                rows, cols, c_mod, w_stride = cs[0], cs[1], cs[0], cb[0]
                blk_r = 16 if out_dtype.itemsize <= 2 else 8
                blk_c = 512
                nt = ((rows + blk_r - 1) // blk_r) * ((cols + blk_c - 1) // blk_c)
                _prelu_bcast2d_kernel[(min(nt, ncores),)](
                    A,
                    B,
                    out,
                    rows,
                    cols,
                    c_mod,
                    w_stride,
                    DT=tl_dtype,
                    BLOCK_R=blk_r,
                    BLOCK_C=blk_c,
                    ROW_BCAST=False,
                    CAST_F32=cast_f32,
                    CAST_I32=cast_i32,
                )
                return out

            if len(cs) == 3 and cb[0] == 0 and cb[1] > 0 and cb[2] == 0 and cs[2] >= 64:
                rows = cs[0] * cs[1]
                cols = cs[2]
                blk_r = 16 if out_dtype.itemsize <= 2 else 8
                blk_c = 512
                nt = ((rows + blk_r - 1) // blk_r) * ((cols + blk_c - 1) // blk_c)
                _prelu_bcast2d_kernel[(min(nt, ncores),)](
                    A,
                    B,
                    out,
                    rows,
                    cols,
                    cs[1],
                    cb[1],
                    DT=tl_dtype,
                    BLOCK_R=blk_r,
                    BLOCK_C=blk_c,
                    ROW_BCAST=False,
                    CAST_F32=cast_f32,
                    CAST_I32=cast_i32,
                )
                return out

        # General dynamic path: arbitrary N-D broadcast, non-contiguous, mixed dtype
        ndim = len(cs)
        meta = torch.tensor(cs + ca + cb, dtype=torch.int64, device=A.device)
        ntiles = (n + _STRIDED_BLOCK - 1) // _STRIDED_BLOCK
        grid = (min(ntiles, ncores),)
        _prelu_strided_kernel[grid](
            A,
            B,
            out,
            meta,
            n,
            NDIM=ndim,
            OUT_DT=tl_dtype,
            CAST_F32=cast_f32,
            CAST_I32=cast_i32,
            BLOCK=_STRIDED_BLOCK,
        )
    return out
