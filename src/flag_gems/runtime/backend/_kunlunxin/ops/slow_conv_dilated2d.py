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

# Kunlunxin (XPU) specialization of aten::slow_conv_dilated2d.
#
# The generic implementation (src/flag_gems/ops/slow_conv_dilated2d.py) runs
# every non-fp64 path as an implicit GEMM over ``tl.dot`` with a gathered
# (im2col-free) input operand.  On this backend that routes to the SDNN matrix
# engine and crashes with an illegal memory access (``sdnn-cluster unsafe
# exception`` / ``axi rresp error``, status 700) for every tile and dtype we
# tried — the gathered operand layout is not one SDNN accepts.  The same
# ``tl.dot``-on-SDNN defect is documented in ``_slow_conv2d_forward.py``.
#
# This override takes the compliant route for fp16/bf16/fp32:
#
#   1. ``_scd2d_im2col_xpu_kernel`` materialises the GEMM-B transpose
#      A^T[k, m] = x[n, ci, ih, iw] (k = C_in * kH * kW taps, m =
#      N * H_out * W_out positions) as a dense contiguous operand with a
#      cluster SIMT kernel (no ``tl.dot``), using clamped addresses and
#      ``tl.where`` win-bound masks (the ``adaptive_max_pool3d`` vendor
#      pattern — XPU ignores the ``other`` value of data-dependent load
#      masks);
#   2. the weight reshaped to (C_out, K) is a free view in k-major order and
#      ``_scd2d_gemm_xpu_kernel`` — a fixed-config dense GEMM whose operands
#      are both contiguous, so the ``tl.dot`` routes to the SDNN engine safely
#      (the gathered-operand dot of the generic kernel is what crashes) —
#      computes out^T (C_out, M); a bias is folded in as one extra all-ones
#      K-row / weight column so no bias kernel is needed;
#   3. the NCHW output is the transposed view of the GEMM result, written in
#      place by the vendor native strided-copy engine — on this target the
#      native copy runs ~18x faster than a triton data-movement kernel
#      (measured 1430 GB/s vs ~80 GB/s for a plain triton copy), so the
#      layout fix does not pay for a triton transpose kernel.
#
# The GEMM deliberately reuses flag_gems.mm's kernel shape but is launched
# with a fixed, bounded tile config instead of the mm libtuner: the vendor
# ``tune_configs.yaml`` "mm" entries carry a ``SPLIT_K`` key that
# ``mm_kernel_general`` does not accept, and calling ``flag_gems.mm`` from a
# workload where other kernels compiled first reproducibly dies in the tuner
# with ``KeyError: Keyword argument SPLIT_K was specified but unrecognised``.
# A self-contained kernel keeps the override deterministic and benchmark-safe.
#
# fp64 keeps the broadcast-FMA kernel below: Triton has no tensor-core dot for
# fp64 on this target, and fp64 is absent from the benchmark matrix, so the
# correctness-only path stays on the tap-loop outer product.
#
# Dilation is handled by the tap decomposition ``ih = oh * S_H - P_H +
# kh * D_H`` (and the matching ``iw``), exactly as in the generic kernel.  The
# host-side validation and unbatched ``.out`` handling are reused from the
# generic module unchanged.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cat import cat as gems_cat
from flag_gems.ops.slow_conv_dilated2d import _validate

logger = logging.getLogger(__name__)

# Tile the flattened (N * H_out * W_out) positions and the output channels for
# the fp64 broadcast-FMA kernel.
BLOCK_M = 16
BLOCK_N = 16

# im2col / GEMM path tiles: a (tap rows, flattened positions) gather tile for
# the im2col kernel and a (channels, positions) dense-GEMM tile.  The write-
# back into NCHW is a native strided copy (see ``_launch``): the vendor copy
# engine runs ~18x faster than a triton data-movement kernel on this target,
# so the transposed store does not pay for a triton transpose kernel.
IM2COL_BLOCK_M = 2048
GEMM_BLOCK_M = 64
GEMM_BLOCK_N = 64
GEMM_BLOCK_K = 32
GEMM_GROUP_M = 8


@triton.jit
def _scd2d_fwd_fma_xpu_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
    N,
    C_IN,
    C_OUT,
    H,
    W,
    H_OUT,
    W_OUT,
    M,
    XSN,
    XSC,
    XSH,
    XSW,
    W_SKH,
    W_SKW,
    W_SK,
    W_SN,
    B_SN,
    OSN,
    OSC,
    OSH,
    OSW,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    n = offs_m // (H_OUT * W_OUT)
    rem = offs_m % (H_OUT * W_OUT)
    oh = rem // W_OUT
    ow = rem % W_OUT

    offs_co = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_co = offs_co < C_OUT

    if IS_F64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Clamp every decomposed index so the tail lanes of the M tile produce
    # in-bounds addresses even before their mask is applied; the win-bound
    # mask is applied with tl.where after an unmasked load.
    nc = tl.minimum(n, N - 1)
    ohc = tl.minimum(oh, H_OUT - 1)
    owc = tl.minimum(ow, W_OUT - 1)

    for kh in tl.static_range(K_H):
        for kw in tl.static_range(K_W):
            ih = ohc * S_H - P_H + kh * D_H
            iw = owc * S_W - P_W + kw * D_W
            m_ok = mask_m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            ihc = tl.maximum(tl.minimum(ih, H - 1), 0)
            iwc = tl.maximum(tl.minimum(iw, W - 1), 0)
            x_base = x_ptr + nc * XSN + ihc * XSH + iwc * XSW
            w_base = w_ptr + kh * W_SKH + kw * W_SKW + offs_co * W_SN
            for ci in range(0, C_IN):
                a = tl.load(x_base + ci * XSC)
                a = tl.where(m_ok, a, 0.0)
                b = tl.load(w_base + ci * W_SK, mask=mask_co, other=0.0)
                if IS_F64:
                    acc += a[:, None] * b[None, :]
                else:
                    acc += a.to(tl.float32)[:, None] * b.to(tl.float32)[None, :]

    if HAS_BIAS:
        bv = tl.load(b_ptr + offs_co * B_SN, mask=mask_co, other=0.0)
        if IS_F64:
            acc += bv[None, :]
        else:
            acc += bv.to(tl.float32)[None, :]

    o_ptrs = (
        o_ptr
        + nc[:, None] * OSN
        + offs_co[None, :] * OSC
        + ohc[:, None] * OSH
        + owc[:, None] * OSW
    )
    tl.store(
        o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_co[None, :]
    )


@triton.jit
def _scd2d_im2col_xpu_kernel(
    x_ptr,
    a_ptr,
    N,
    C_IN,
    H,
    W,
    H_OUT,
    W_OUT,
    M,
    XSN,
    XSC,
    XSH,
    XSW,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    NEED_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Materialise the GEMM-B transpose A^T[k, m] = x[n, ci, ih, iw].

    Grid: (k_tot, ceil(M / BLOCK_M)).  One tap row per program over a
    contiguous block of flattened positions; the (k, n, oh, ow) decomposition
    is computed per lane but the load stays a regular gather over the input's
    spatial axes (contiguous for unit stride) and the store is contiguous.
    (The earlier (m, k)-major layout made the tap axis stride the input
    channel axis, XSC = H*W, so every element was a separate cache line.)
    ``ih``/``iw`` are clamped so the unmasked load stays in bounds; the
    win-bound mask is applied with ``tl.where`` (XPU ignores the ``other``
    value of data-dependent load masks).
    """
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)

    ci = pid_k // (K_H * K_W)
    kk = pid_k % (K_H * K_W)
    kh = kk // K_W
    kw = kk % K_W

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    nc = tl.minimum(offs_m // (H_OUT * W_OUT), N - 1)
    rem = offs_m % (H_OUT * W_OUT)
    ohc = tl.minimum(rem // W_OUT, H_OUT - 1)
    owc = tl.minimum(rem % W_OUT, W_OUT - 1)

    ih = ohc * S_H - P_H + kh * D_H
    iw = owc * S_W - P_W + kw * D_W
    m_ok = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    ihc = tl.maximum(tl.minimum(ih, H - 1), 0)
    iwc = tl.maximum(tl.minimum(iw, W - 1), 0)

    val = tl.load(x_ptr + nc * XSN + ci * XSC + ihc * XSH + iwc * XSW)
    val = tl.where(m_ok, val, 0.0)
    if NEED_MASK:
        tl.store(a_ptr + pid_k * M + offs_m, val, mask=offs_m < M)
    else:
        tl.store(a_ptr + pid_k * M + offs_m, val)


@triton.jit
def _scd2d_gemm_xpu_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    CAST_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Dense (M, K) @ (K, N) -> (M, N) with fp32 accumulation.

    Both operands are dense contiguous matrices, so the ``tl.dot`` is the
    same SDNN-safe shape flag_gems.mm's kernel uses — the gathered operand of
    the generic slow_conv implicit GEMM is what the SDNN engine rejects, not
    the dot itself.  The config is fixed and bounded (see module docstring).
    ``CAST_FP32`` upcasts bf16 operands before the dot: the XPU bf16
    tensor-core dot accumulates in reduced precision, which fails the fp32
    accuracy tolerance for the conv's longer tap chains.
    """
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask_k = rk < K
        a = tl.load(
            a_ptr + rm[:, None] * K + rk[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + rk[:, None] * N + rn[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if CAST_FP32:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
    tl.store(
        c_ptr + rm[:, None] * N + rn[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _gems_gemm(a, b):
    """(M, K) @ (K, N) with a fixed bounded tile; see module docstring."""
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    block_m = min(GEMM_BLOCK_M, max(16, triton.next_power_of_2(m)))
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, GEMM_BLOCK_N),)
    _scd2d_gemm_xpu_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        CAST_FP32=a.dtype == torch.bfloat16,
        BLOCK_M=block_m,
        BLOCK_N=GEMM_BLOCK_N,
        BLOCK_K=GEMM_BLOCK_K,
        GROUP_M=GEMM_GROUP_M,
        num_warps=4,
        num_stages=3,
    )
    return c


def _launch_fma(x, weight, bias, out, dims):
    """fp64 path: broadcast-FMA tap loop (see module docstring)."""
    k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w, h_out, w_out, _unbatched = dims
    n, c_in, h, w = x.shape
    c_out = weight.shape[0]
    m = n * h_out * w_out

    x_sn, x_sc, x_sh, x_sw = x.stride()
    # Permute weight to (kH, kW, C_in, C_out) so the tap loop strides the
    # contiguous channel axis of both operands.
    wp = weight.permute(2, 3, 1, 0)
    w_skh, w_skw, w_sk, w_sn = wp.stride()
    b_sn = bias.stride(0) if bias is not None else 0
    b_arg = bias if bias is not None else x
    o_sn, o_sc, o_sh, o_sw = out.stride()
    has_bias = bias is not None
    is_f64 = x.dtype == torch.float64

    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(c_out, BLOCK_N))
    _scd2d_fwd_fma_xpu_kernel[grid](
        x,
        wp,
        b_arg,
        out,
        n,
        c_in,
        c_out,
        h,
        w,
        h_out,
        w_out,
        m,
        x_sn,
        x_sc,
        x_sh,
        x_sw,
        w_skh,
        w_skw,
        w_sk,
        w_sn,
        b_sn,
        o_sn,
        o_sc,
        o_sh,
        o_sw,
        K_H=k_h,
        K_W=k_w,
        S_H=s_h,
        S_W=s_w,
        P_H=p_h,
        P_W=p_w,
        D_H=d_h,
        D_W=d_w,
        HAS_BIAS=has_bias,
        IS_F64=is_f64,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out


def _launch(x, weight, bias, out, dims):
    k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w, h_out, w_out, _unbatched = dims
    n, c_in, h, w = x.shape
    c_out = weight.shape[0]
    m = n * h_out * w_out

    if x.dtype == torch.float64:
        return _launch_fma(x, weight, bias, out, dims)

    # im2col(A^T) -> dense GEMM -> native strided copy into NCHW.
    k_tot = c_in * k_h * k_w
    has_bias = bias is not None
    # A^T[k, m]: one tap row per program over contiguous position blocks.
    # With a bias the tap space is extended by an all-ones row so the bias is
    # folded into the GEMM's K dimension (fp32 accumulation, matching the FMA
    # kernel's final rounding), avoiding a separate bias kernel.
    at = torch.empty((k_tot + int(has_bias), m), device=x.device, dtype=x.dtype)
    if has_bias:
        at[k_tot, :].fill_(1.0)
    x_sn, x_sc, x_sh, x_sw = x.stride()
    grid = (k_tot, triton.cdiv(m, IM2COL_BLOCK_M))
    _scd2d_im2col_xpu_kernel[grid](
        x,
        at,
        n,
        c_in,
        h,
        w,
        h_out,
        w_out,
        m,
        x_sn,
        x_sc,
        x_sh,
        x_sw,
        K_H=k_h,
        K_W=k_w,
        S_H=s_h,
        S_W=s_w,
        P_H=p_h,
        P_W=p_w,
        D_H=d_h,
        D_W=d_w,
        NEED_MASK=(m % IM2COL_BLOCK_M) != 0,
        BLOCK_M=IM2COL_BLOCK_M,
        num_warps=8,
    )
    # Weight (C_out, C_in, kH, kW) reshaped to (C_out, K) is a free view in
    # k-major order (k = (ci * kH + kh) * kW + kw, matching the tap rows), so
    # the GEMM is out^T (C_out, M) = W (C_out, K) @ A^T (K, M).  With a bias
    # the tap space is extended by one: the all-ones row of A^T (filled
    # above) times a bias column appended to W via the in-tree cat operator.
    w2 = weight.reshape(c_out, k_tot)
    if has_bias:
        w2 = gems_cat([w2, bias.unsqueeze(1)], dim=1)
    tmp = _gems_gemm(w2, at)
    # NCHW write-back: out (N, C_out, H, W) is the transposed view of the
    # (C_out, M) GEMM result; the vendor native strided-copy engine performs
    # this transpose ~18x faster than a triton data-movement kernel on this
    # target (measured 1430 GB/s vs ~80 GB/s for a plain triton copy), so the
    # layout fix rides on the native engine instead of a triton kernel.
    out.copy_(tmp.view(c_out, n, h_out, w_out).permute(1, 0, 2, 3))
    return out


def _run(self, weight, kernel_size, bias, stride, padding, dilation, out):
    """Shared body of the value-returning and ``.out`` entry points.

    Mirrors the generic ``_run`` (defaults, validation, unbatched handling)
    and dispatches to ``_launch`` (im2col+GEMM, fp64 on the FMA kernel).
    """
    x = self
    if stride is None:
        stride = [1, 1]
    if padding is None:
        padding = [0, 0]
    if dilation is None:
        dilation = [1, 1]
    dims = _validate(x, weight, kernel_size, bias, stride, padding, dilation, out)
    (
        _k_h,
        _k_w,
        _s_h,
        _s_w,
        _p_h,
        _p_w,
        _d_h,
        _d_w,
        h_out,
        w_out,
        unbatched,
    ) = dims

    caller_out = None
    if unbatched:
        x = x.unsqueeze(0)
        if out is not None:
            caller_out = out
            out = out.unsqueeze(0)

    if out is None:
        out = torch.empty(
            (x.shape[0], weight.shape[0], h_out, w_out),
            device=x.device,
            dtype=x.dtype,
        )
    result = out if out.numel() == 0 else _launch(x, weight, bias, out, dims)
    if not unbatched:
        return result
    if caller_out is not None:
        if result.data_ptr() != caller_out.data_ptr():
            raise RuntimeError("out buffer was not written in place")
        return caller_out
    return result.squeeze(0)


def slow_conv_dilated2d(
    self,
    weight,
    kernel_size,
    bias=None,
    stride=None,
    padding=None,
    dilation=None,
    out=None,
):
    """Compute ``slow_conv_dilated2d``; see ``_run`` for the argument defaults."""
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_DILATED2D")
    return _run(self, weight, kernel_size, bias, stride, padding, dilation, out)


def slow_conv_dilated2d_out(
    self,
    weight,
    kernel_size,
    bias=None,
    stride=None,
    padding=None,
    dilation=None,
    *,
    out,
):
    """``aten::slow_conv_dilated2d.out``: write into ``out`` and return it."""
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_DILATED2D_OUT")
    return _run(self, weight, kernel_size, bias, stride, padding, dilation, out)
