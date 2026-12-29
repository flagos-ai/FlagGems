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

"""Kunlunxin (XPU) first-order backward for ``linalg_eigh``.

The shared backward stages several dot products in one kernel and relies on
transposes; on this backend a kernel with more than one dot does not build and
transposes are not lowered.  This module evaluates the same closed form with
one product per kernel, explicit transposed indices, zero-padded mask-free
operands and a flat elementwise inner-matrix pass, plus a single-kernel 2x2
fast path.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.linalg_eigh import _as_2d, _as_3d
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# The padded order is a multiple of this tile, so the flat inner-matrix pass
# uses a block that divides ``order * order`` exactly and needs no mask.
_EIGH_BWD_TILE_KLX = 16
_EIGH_BWD_ELEMS_KLX = 256


@libentry()
@triton.jit
def _eigh_bwd_2x2_kernel(
    V,
    W,
    GV,
    GW,
    GA,
    IS_F64: tl.constexpr,
    HAS_GV: tl.constexpr,
    HAS_GW: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * 4
    acc = tl.float64 if IS_F64 else tl.float32
    v00 = tl.load(V + base + 0).to(acc)
    v01 = tl.load(V + base + 1).to(acc)
    v10 = tl.load(V + base + 2).to(acc)
    v11 = tl.load(V + base + 3).to(acc)
    zero = tl.full((), 0.0, acc)
    y00 = zero
    y01 = zero
    y11 = zero
    if HAS_GW:
        y00 = tl.load(GW + pid * 2 + 0).to(acc)
        y11 = tl.load(GW + pid * 2 + 1).to(acc)
    if HAS_GV:
        g00 = tl.load(GV + base + 0).to(acc)
        g01 = tl.load(GV + base + 1).to(acc)
        g10 = tl.load(GV + base + 2).to(acc)
        g11 = tl.load(GV + base + 3).to(acc)
        x01 = v00 * g01 + v10 * g11
        x10 = v01 * g00 + v11 * g10
        w0 = tl.load(W + pid * 2 + 0).to(acc)
        w1 = tl.load(W + pid * 2 + 1).to(acc)
        y01 = 0.5 * (x01 - x10) / (w1 - w0)
    m00 = v00 * y00 + v01 * y01
    m01 = v00 * y01 + v01 * y11
    m10 = v10 * y00 + v11 * y01
    m11 = v10 * y01 + v11 * y11
    c00 = m00 * v00 + m01 * v01
    c01 = m00 * v10 + m01 * v11
    c10 = m10 * v00 + m11 * v01
    c11 = m10 * v10 + m11 * v11
    c01 = 0.5 * (c01 + c10)
    c10 = c01
    if VEC:
        idx = tl.arange(0, 4)
        out = tl.where(
            idx == 0,
            c00,
            tl.where(idx == 1, c01, tl.where(idx == 2, c10, c11)),
        )
        tl.store(GA + idx, out)
    else:
        tl.store(GA + base + 0, c00)
        tl.store(GA + base + 1, c01)
        tl.store(GA + base + 2, c10)
        tl.store(GA + base + 3, c11)


@libentry()
@triton.jit
def _eigh_bwd_mm_kernel(
    A,
    B,
    C,
    N: tl.constexpr,
    ASB: tl.constexpr,
    ASR: tl.constexpr,
    ASC: tl.constexpr,
    BSB: tl.constexpr,
    BSR: tl.constexpr,
    BSC: tl.constexpr,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    ri = pid_i * BLOCK + tl.arange(0, BLOCK)
    rj = pid_j * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float64 if IS_F64 else tl.float32)
    base = pid_b * N * N
    abase = pid_b * ASB
    bbase = pid_b * BSB
    for k0 in range(0, N, BLOCK):
        kk = k0 + rk
        if TRANS_A:
            a = tl.load(A + abase + kk[None, :] * ASR + ri[:, None] * ASC)
        else:
            a = tl.load(A + abase + ri[:, None] * ASR + kk[None, :] * ASC)
        if TRANS_B:
            b = tl.load(B + bbase + rj[None, :] * BSR + kk[:, None] * BSC)
        else:
            b = tl.load(B + bbase + kk[:, None] * BSR + rj[None, :] * BSC)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + base + ri[:, None] * N + rj[None, :], acc)


@libentry()
@triton.jit
def _eigh_bwd_t_pack_kernel(
    V,
    Y,
    A,
    B,
    N: tl.constexpr,
    SVB: tl.constexpr,
    SVM: tl.constexpr,
    SVN: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    ri = pid_i * BLOCK + tl.arange(0, BLOCK)
    rj = pid_j * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float64 if IS_F64 else tl.float32)
    base = pid_b * N * N
    vbase = pid_b * SVB
    for k0 in range(0, N, BLOCK):
        kk = k0 + rk
        v_ik = tl.load(V + vbase + ri[:, None] * SVM + kk[None, :] * SVN)
        y_kj = tl.load(Y + base + kk[:, None] * N + rj[None, :])
        acc += tl.dot(v_ik, y_kj, input_precision="ieee")
    v_ij = tl.load(V + vbase + ri[:, None] * SVM + rj[None, :] * SVN)
    stride = 2 * N
    pbase = pid_b * N * stride
    off_i = ri[:, None] * stride
    off_j = rj[None, :]
    tl.store(A + pbase + off_i + off_j, acc)
    tl.store(B + pbase + off_i + N + off_j, acc)
    tl.store(A + pbase + off_i + N + off_j, v_ij)
    tl.store(B + pbase + off_i + off_j, v_ij)


@libentry()
@triton.jit
def _eigh_bwd_sym_mm_kernel(
    A,
    B,
    C,
    N: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    ri = pid_i * BLOCK + tl.arange(0, BLOCK)
    rj = pid_j * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float64 if IS_F64 else tl.float32)
    stride = 2 * N
    pbase = pid_b * N * stride
    for k0 in range(0, 2 * N, BLOCK):
        kk = k0 + rk
        a = tl.load(A + pbase + ri[:, None] * stride + kk[None, :])
        b = tl.load(B + pbase + rj[None, :] * stride + kk[:, None])
        acc += tl.dot(a, b, input_precision="ieee")
    cbase = pid_b * N * N
    tl.store(C + cbase + ri[:, None] * N + rj[None, :], 0.5 * acc)


@libentry()
@triton.jit
def _eigh_bwd_y_kernel(
    X,
    W,
    GW,
    Y,
    N: tl.constexpr,
    REAL_N: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    IS_F64: tl.constexpr,
    HAS_GV: tl.constexpr,
    HAS_GW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_e = tl.program_id(1)
    o = pid_e * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    acc = tl.float64 if IS_F64 else tl.float32
    base = pid_b * N * N
    i = o // N
    j = o % N
    valid = (i < REAL_N) & (j < REAL_N)
    i_w = tl.where(valid, i, 0)
    j_w = tl.where(valid, j, 0)
    y = tl.zeros((BLOCK_ELEMS,), dtype=acc)
    if HAS_GV:
        x_ij = tl.load(X + base + o).to(acc)
        x_ji = tl.load(X + base + j * N + i).to(acc)
        w_i = tl.load(W + pid_b * REAL_N + i_w).to(acc)
        w_j = tl.load(W + pid_b * REAL_N + j_w).to(acc)
        guard = valid & (i != j)
        gap = w_j - w_i
        f = tl.where(guard, 1.0 / tl.where(guard, gap, 1.0), 0.0)
        y = tl.where(valid, 0.5 * f * (x_ij - x_ji), 0.0)
    if HAS_GW:
        gw = tl.load(GW + pid_b * REAL_N + i_w).to(acc)
        y += tl.where((i == j) & valid, gw, 0.0)
    tl.store(Y + base + o, y)


@libentry()
@triton.jit
def _eigh_bwd_pad_kernel(
    SV,
    SGV,
    DST,
    N: tl.constexpr,
    ORDER: tl.constexpr,
    BATCH: tl.constexpr,
    SVB: tl.constexpr,
    SVM: tl.constexpr,
    SVN: tl.constexpr,
    SGB: tl.constexpr,
    SGM: tl.constexpr,
    SGN: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    acc = tl.float64 if IS_F64 else tl.float32
    i = o // ORDER
    j = o % ORDER
    ok = (i < N) & (j < N)
    si = tl.where(ok, i, 0)
    sj = tl.where(ok, j, 0)
    src_v = b * SVB + si * SVM + sj * SVN
    src_g = b * SGB + si * SGM + sj * SGN
    f = tl.where(ok, 1.0, 0.0).to(acc)
    v = tl.load(SV + src_v).to(acc) * f
    gv = tl.load(SGV + src_g).to(acc) * f
    lim = ORDER * ORDER
    dst = b * lim + o
    tl.store(DST + dst, v)
    tl.store(DST + BATCH * lim + dst, gv)


def _eigh_backward_launch(grad_w, grad_v, w, v):
    """First-order gradient of ``linalg_eigh`` on device.

    ``grad_A = V Y V^T`` with ``Y = diag(grad_w) + F * (X - X^T) / 2`` and
    ``X = V^T grad_v``.  Every product is a separate single-dot kernel with
    explicit transposed indices; padded buffers keep all loads mask-free.
    """
    n = v.shape[-1]
    out_dtype = v.dtype
    if v.numel() == 0:
        return torch.empty_like(v)
    batch = v.numel() // (n * n)
    work = torch.float64 if out_dtype == torch.float64 else torch.float32
    is_f64 = work == torch.float64
    # Use zero-copy views when contiguous; non-contiguous eigenvector views
    # (e.g. stride (1, n) from the forward kernel) are packed by the Triton
    # stride-aware pad kernel below instead of a slow host-side native copy.
    if v.is_contiguous():
        flat_v = v.view(batch, n, n) if v.shape != (batch, n, n) else v
        v_is_contig = True
    else:
        flat_v = v
        v_is_contig = False
    if w.is_contiguous():
        flat_w = w.view(batch, n) if w.shape != (batch, n) else w
    else:
        flat_w = w.contiguous()
    work_v = flat_v if out_dtype == work else flat_v.to(work)
    work_w = flat_w if out_dtype == work else flat_w.to(work)
    grad_w_use = _as_2d(grad_w, batch, n) if grad_w is not None else None
    grad_v_use = _as_3d(grad_v, batch, n) if grad_v is not None else None
    if grad_w_use is not None and grad_w_use.dtype != work:
        grad_w_use = grad_w_use.to(work)
    if grad_v_use is not None and grad_v_use.dtype != work:
        grad_v_use = grad_v_use.to(work)

    if n == 2:
        if not v_is_contig:
            flat_v = flat_v.contiguous()
            work_v = flat_v if out_dtype == work else flat_v.to(work)
        grad_a = torch.empty((batch, 2, 2), dtype=work, device=v.device)
        with torch_device_fn.device(v.device):
            _eigh_bwd_2x2_kernel[(batch,)](
                work_v,
                work_w,
                grad_v_use if grad_v_use is not None else work_v,
                grad_w_use if grad_w_use is not None else work_w,
                grad_a,
                IS_F64=is_f64,
                HAS_GV=grad_v_use is not None,
                HAS_GW=grad_w_use is not None,
                VEC=batch == 1,
            )
        return grad_a.reshape(v.shape).to(out_dtype)

    block = _EIGH_BWD_TILE_KLX
    order = triton.cdiv(n, block) * block
    lim = order * order

    def _strides3(t):
        if t.ndim == 3:
            return t.stride(0), t.stride(1), t.stride(2)
        return 0, t.stride(0), t.stride(1)

    v_src = flat_v.to(work) if flat_v.dtype != work else flat_v
    gv_src = grad_v_use if grad_v_use is not None else v_src
    svb, svm, svn = _strides3(v_src)
    sgb, sgm, sgn = _strides3(gv_src)

    with torch_device_fn.device(v.device):
        if order != n:
            buf = torch.empty((2 * batch * lim,), dtype=work, device=v.device)
            _eigh_bwd_pad_kernel[(batch, lim // _EIGH_BWD_ELEMS_KLX)](
                v_src,
                gv_src,
                buf,
                N=n,
                ORDER=order,
                BATCH=batch,
                SVB=svb,
                SVM=svm,
                SVN=svn,
                SGB=sgb,
                SGM=sgm,
                SGN=sgn,
                IS_F64=is_f64,
                BLOCK=_EIGH_BWD_ELEMS_KLX,
            )
            v_pad = buf[: batch * lim].view(batch, order, order)
            v_str = (order * order, order, 1)
            if grad_v_use is not None:
                gv_pad = buf[batch * lim :].view(batch, order, order)
                gv_str = (order * order, order, 1)
            else:
                gv_pad = None
                gv_str = v_str
        else:
            # Direct strided reads: no host copy or extra pack launch needed.
            v_pad = v_src
            v_str = (svb, svm, svn)
            gv_pad = grad_v_use
            if gv_pad is not None:
                gv_str = _strides3(gv_pad)
            else:
                gv_str = v_str

        tiles = order // block
        grid = (batch, tiles, tiles)
        if gv_pad is not None:
            x_mat = torch.empty((batch, order, order), dtype=work, device=v.device)
            _eigh_bwd_mm_kernel[grid](
                v_pad,
                gv_pad,
                x_mat,
                N=order,
                ASB=v_str[0],
                ASR=v_str[1],
                ASC=v_str[2],
                BSB=gv_str[0],
                BSR=gv_str[1],
                BSC=gv_str[2],
                TRANS_A=True,
                TRANS_B=False,
                IS_F64=is_f64,
                BLOCK=block,
            )
        else:
            x_mat = v_pad
        y_mat = torch.empty((batch, order, order), dtype=work, device=v.device)
        _eigh_bwd_y_kernel[(batch, lim // _EIGH_BWD_ELEMS_KLX)](
            x_mat,
            work_w,
            grad_w_use if grad_w_use is not None else work_w,
            y_mat,
            N=order,
            REAL_N=n,
            BLOCK_ELEMS=_EIGH_BWD_ELEMS_KLX,
            IS_F64=is_f64,
            HAS_GV=gv_pad is not None,
            HAS_GW=grad_w_use is not None,
        )
        stride = 2 * order
        half = batch * order * stride
        packed = torch.empty((2 * half,), dtype=work, device=v.device)
        a_mat = packed[:half].view(batch, order, stride)
        b_mat = packed[half:].view(batch, order, stride)
        _eigh_bwd_t_pack_kernel[grid](
            v_pad,
            y_mat,
            a_mat,
            b_mat,
            N=order,
            SVB=v_str[0],
            SVM=v_str[1],
            SVN=v_str[2],
            IS_F64=is_f64,
            BLOCK=block,
        )
        c_mat = torch.empty((batch, order, order), dtype=work, device=v.device)
        _eigh_bwd_sym_mm_kernel[grid](
            a_mat,
            b_mat,
            c_mat,
            N=order,
            IS_F64=is_f64,
            BLOCK=block,
        )
    if order != n:
        c_mat = c_mat[:, :n, :n]
    return c_mat.reshape(v.shape).to(out_dtype)


def linalg_eigh_backward(grad_w, grad_v, w, v):
    """Return the first-order matrix gradient from real eigenvalues/eigenvectors."""
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGH_BACKWARD")
    if any(t is not None and t.is_complex() for t in (w, v, grad_w, grad_v)):
        raise NotImplementedError("linalg_eigh_backward only supports real tensors")
    if grad_v is not None and grad_v.numel() == 0:
        grad_v = None
    if grad_w is None and grad_v is None:
        return None
    return _eigh_backward_launch(grad_w, grad_v, w, v)
