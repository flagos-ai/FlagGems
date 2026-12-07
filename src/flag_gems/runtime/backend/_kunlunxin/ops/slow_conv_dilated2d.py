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

"""Kunlunxin override for ``slow_conv_dilated2d``.

The generic implementation gathers the input taps straight into the
``tl.dot`` operand tile and stores the accumulator through a per-pixel
address.  On this backend two of those shapes are not usable: a gather whose
address carries clamps or a div/mod decomposition silently mangles the tile,
and a strided store of an accumulator tile is not addressable either.  Both
symptom classes show up as a wrong result or a failed launch.

This override keeps the arithmetic but reshapes the memory movement:

  * ``_scd2d_im2col_kernel`` materialises the tap column of one input plane
    into a packed ``(K_pad, N * M_pad)`` buffer.  Each tap is a single 1-D
    load from the input followed by a contiguous store, which stays on the
    regular path.
  * ``_scd2d_packw_kernel`` packs the weight into a zero-padded
    ``(C_pad, K_pad)`` matrix.
  * ``_scd2d_gemm_kernel`` is a plain ``tl.dot`` over the packed operands.
    The contraction is a single block, so the accumulator is never fed back
    into another ``tl.dot``.
  * ``_scd2d_scatter_kernel`` writes the accumulator into the caller's
    destination, honouring whatever strides it carries, and folds in the
    bias.

``float64`` has no tensor-core ``tl.dot``; it keeps a broadcast-FMA loop.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.slow_conv_dilated2d import (
    _as_pair,
    _validate,
)

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

# Pixel block of the column materialisation.  Wide enough that each tap is a
# bulk 1-D transfer.
_IM2COL_BLOCK = 1024
_GEMM_BLOCK_M = 64
_GEMM_BLOCK_N = 32
_SCATTER_BLOCK_M = 64
_SCATTER_BLOCK_N = 16
_MIN_DOT = 16


@triton.jit
def _scd2d_im2col_kernel(
    x_ptr,
    a_ptr,
    H,
    W,
    HW,
    W_OUT,
    K_TOT,
    A_SN,
    A_SK,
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
    C_IN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HW
    sc = tl.minimum(offs, HW - 1)
    oh = sc // W_OUT
    ow = sc - oh * W_OUT

    for kh in tl.static_range(K_H):
        for kw in tl.static_range(K_W):
            ih = oh * S_H - P_H + kh * D_H
            iw = ow * S_W - P_W + kw * D_W
            keep = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            ihc = tl.maximum(tl.minimum(ih, H - 1), 0)
            iwc = tl.maximum(tl.minimum(iw, W - 1), 0)
            x_base = x_ptr + n * XSN + ihc * XSH + iwc * XSW
            for ci in range(0, C_IN):
                val = tl.load(x_base + ci * XSC)
                val = tl.where(keep, val, 0.0)
                tap = ci * (K_H * K_W) + kh * K_W + kw
                tl.store(
                    a_ptr + n * A_SN + tap * A_SK + offs,
                    val.to(a_ptr.dtype.element_ty),
                )


@triton.jit
def _scd2d_packw_kernel(
    w_ptr,
    b_ptr,
    K_TOT,
    C_OUT,
    K_PAD,
    W_SN,
    W_SC,
    W_SKH,
    W_SKW,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    C_IN: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    ci = offs_k // (K_H * K_W)
    rem = offs_k - ci * (K_H * K_W)
    kh = rem // K_W
    kw = rem - kh * K_W
    cic = tl.minimum(ci, C_IN - 1)
    ccc = tl.minimum(offs_c, C_OUT - 1)

    keep = (offs_k < K_TOT)[:, None] & (offs_c < C_OUT)[None, :]
    val = tl.load(
        w_ptr
        + ccc[None, :] * W_SN
        + cic[:, None] * W_SC
        + kh[:, None] * W_SKH
        + kw[:, None] * W_SKW
    )
    val = tl.where(keep, val, 0.0)
    tl.store(
        b_ptr + offs_c[None, :] * K_PAD + offs_k[:, None],
        val.to(b_ptr.dtype.element_ty),
    )


@triton.jit
def _scd2d_gemm_kernel(
    a_ptr,
    b_ptr,
    t_ptr,
    ND,
    K_TOT,
    K_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, K_PAD)

    b = tl.load(b_ptr + offs_n[:, None] * K_PAD + offs_k[None, :])
    a = tl.load(
        a_ptr + offs_k[:, None] * ND + offs_m[None, :],
        mask=(offs_k < K_TOT)[:, None],
        other=0.0,
    )
    if IEEE:
        acc = tl.dot(b, a, input_precision="ieee")
    else:
        acc = tl.dot(b, a)
    tl.store(t_ptr + offs_n[:, None] * ND + offs_m[None, :], acc)


@triton.jit
def _scd2d_scatter_kernel(
    t_ptr,
    o_ptr,
    bias_ptr,
    N,
    C_OUT,
    HW,
    HWP,
    W_OUT,
    T_SN,
    OSN,
    OSC,
    OSH,
    OSW,
    B_SN,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    total = N * HW
    mask_m = offs_m < total
    nc = offs_m // HW
    nc = tl.minimum(nc, N - 1)
    rem = offs_m - nc * HW
    rem = tl.where(mask_m, rem, 0)
    oh = rem // W_OUT
    ow = rem - oh * W_OUT

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C_OUT
    cc = tl.minimum(offs_c, C_OUT - 1)

    row = nc * HWP + rem
    val = tl.load(
        t_ptr + cc[:, None] * T_SN + row[None, :], mask=mask_m[None, :], other=0.0
    )
    if HAS_BIAS:
        bv = tl.load(bias_ptr + cc * B_SN)
        val = val + bv.to(tl.float32)[:, None]
    tl.store(
        o_ptr
        + nc[None, :] * OSN
        + cc[:, None] * OSC
        + oh[None, :] * OSH
        + ow[None, :] * OSW,
        val.to(o_ptr.dtype.element_ty),
        mask=mask_m[None, :] & mask_c[:, None],
    )


@triton.jit
def _scd2d_f64_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
    H,
    W,
    HW,
    W_OUT,
    XSN,
    XSC,
    XSH,
    XSW,
    W_SN,
    W_SC,
    W_SKH,
    W_SKW,
    OSN,
    OSC,
    OSH,
    OSW,
    B_SN,
    N,
    C_OUT,
    C_IN,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    total = N * HW
    mask_m = offs_m < total
    nc = offs_m // HW
    nc = tl.minimum(nc, N - 1)
    rem = offs_m - nc * HW
    rem = tl.where(mask_m, rem, 0)
    ohc = rem // W_OUT
    owc = rem - ohc * W_OUT

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C_OUT
    cc = tl.minimum(offs_c, C_OUT - 1)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float64)
    for kh in tl.static_range(K_H):
        for kw in tl.static_range(K_W):
            ih = ohc * S_H - P_H + kh * D_H
            iw = owc * S_W - P_W + kw * D_W
            keep = mask_m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            ihc = tl.maximum(tl.minimum(ih, H - 1), 0)
            iwc = tl.maximum(tl.minimum(iw, W - 1), 0)
            x_base = x_ptr + nc * XSN + ihc * XSH + iwc * XSW
            w_base = w_ptr + cc * W_SN + kh * W_SKH + kw * W_SKW
            for ci in range(0, C_IN):
                av = tl.load(x_base + ci * XSC)
                av = tl.where(keep, av, 0.0)
                bv = tl.load(w_base + ci * W_SC, mask=mask_c, other=0.0)
                acc += av[:, None] * bv[None, :]

    if HAS_BIAS:
        bv = tl.load(b_ptr + cc * B_SN, mask=mask_c, other=0.0)
        acc += bv[None, :]

    tl.store(
        o_ptr
        + nc[:, None] * OSN
        + cc[None, :] * OSC
        + ohc[:, None] * OSH
        + owc[:, None] * OSW,
        acc.to(o_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_c[None, :],
    )


def _launch_f64(x, weight, bias, out, dims):
    k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w, h_out, w_out, _ = dims
    n, c_in, h, w = x.shape
    c_out = weight.shape[0]
    hw = h_out * w_out
    x_sn, x_sc, x_sh, x_sw = x.stride()
    w_sn, w_sc, w_skh, w_skw = weight.stride()
    o_sn, o_sc, o_sh, o_sw = out.stride()
    has_bias = bias is not None
    b_sn = bias.stride(0) if has_bias else 0
    b_arg = bias if has_bias else x
    block_c = min(64, max(_MIN_DOT, triton.next_power_of_2(c_out)))
    grid = (triton.cdiv(n * hw, _SCATTER_BLOCK_M), triton.cdiv(c_out, block_c))
    _scd2d_f64_kernel[grid](
        x,
        weight,
        b_arg,
        out,
        h,
        w,
        hw,
        w_out,
        x_sn,
        x_sc,
        x_sh,
        x_sw,
        w_sn,
        w_sc,
        w_skh,
        w_skw,
        o_sn,
        o_sc,
        o_sh,
        o_sw,
        b_sn,
        n,
        c_out,
        c_in,
        K_H=k_h,
        K_W=k_w,
        S_H=s_h,
        S_W=s_w,
        P_H=p_h,
        P_W=p_w,
        D_H=d_h,
        D_W=d_w,
        HAS_BIAS=has_bias,
        BLOCK_M=_SCATTER_BLOCK_M,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def _launch(x, weight, bias, out, dims):
    if x.dtype == torch.float64:
        return _launch_f64(x, weight, bias, out, dims)

    k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w, h_out, w_out, _ = dims
    n, c_in, h, w = x.shape
    c_out = weight.shape[0]
    hw = h_out * w_out
    k_tot = c_in * k_h * k_w

    m_pad = triton.cdiv(hw, _IM2COL_BLOCK) * _IM2COL_BLOCK
    k_pad = max(_MIN_DOT, triton.next_power_of_2(k_tot))
    c_pad = triton.cdiv(c_out, _GEMM_BLOCK_N) * _GEMM_BLOCK_N
    m_total = n * m_pad

    col = torch.empty((k_pad, m_total), dtype=x.dtype, device=x.device)
    packed_w = torch.empty((c_pad, k_pad), dtype=x.dtype, device=x.device)
    acc = torch.empty((c_pad, m_total), dtype=torch.float32, device=x.device)

    x_sn, x_sc, x_sh, x_sw = x.stride()
    w_sn, w_sc, w_skh, w_skw = weight.stride()

    _scd2d_im2col_kernel[(triton.cdiv(m_pad, _IM2COL_BLOCK), n)](
        x,
        col,
        h,
        w,
        hw,
        w_out,
        k_tot,
        m_pad,
        m_total,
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
        C_IN=c_in,
        BLOCK=_IM2COL_BLOCK,
        num_warps=4,
    )
    _scd2d_packw_kernel[(triton.cdiv(c_pad, _GEMM_BLOCK_N), 1)](
        weight,
        packed_w,
        k_tot,
        c_out,
        k_pad,
        w_sn,
        w_sc,
        w_skh,
        w_skw,
        K_H=k_h,
        K_W=k_w,
        C_IN=c_in,
        BLOCK_C=_GEMM_BLOCK_N,
        BLOCK_K=k_pad,
        num_warps=4,
    )
    _scd2d_gemm_kernel[(triton.cdiv(m_total, _GEMM_BLOCK_M), triton.cdiv(c_pad, _GEMM_BLOCK_N))](
        col,
        packed_w,
        acc,
        m_total,
        k_tot,
        K_PAD=k_pad,
        BLOCK_M=_GEMM_BLOCK_M,
        BLOCK_N=_GEMM_BLOCK_N,
        IEEE=(x.dtype == torch.float32),
        num_warps=4,
        num_stages=3,
    )

    o_sn, o_sc, o_sh, o_sw = out.stride()
    has_bias = bias is not None
    b_sn = bias.stride(0) if has_bias else 0
    b_arg = bias if has_bias else x
    grid = (
        triton.cdiv(n * hw, _SCATTER_BLOCK_M),
        triton.cdiv(c_out, _SCATTER_BLOCK_N),
    )
    _scd2d_scatter_kernel[grid](
        acc,
        out,
        b_arg,
        n,
        c_out,
        hw,
        m_pad,
        w_out,
        m_total,
        o_sn,
        o_sc,
        o_sh,
        o_sw,
        b_sn,
        BLOCK_M=_SCATTER_BLOCK_M,
        BLOCK_C=_SCATTER_BLOCK_N,
        HAS_BIAS=has_bias,
        num_warps=4,
    )
    return out


def _run(x, weight, kernel_size, bias, stride, padding, dilation, out):
    if stride is None:
        stride = [1, 1]
    if padding is None:
        padding = [0, 0]
    if dilation is None:
        dilation = [1, 1]
    dims = _validate(x, weight, kernel_size, bias, stride, padding, dilation, out)
    h_out, w_out = dims[8], dims[9]
    unbatched = dims[10]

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

    if out.numel() == 0:
        result = out
    else:
        result = _launch(x, weight, bias, out, dims)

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
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_DILATED2D_OUT")
    return _run(self, weight, kernel_size, bias, stride, padding, dilation, out)


def _install():
    """Wire the override into the direct-import entry point.

    ``tests/test_slow_conv_dilated2d.py`` calls the op through the
    ``flag_gems.ops`` namespace, which ``SpecOpRegistrar`` does not rewrite
    (it only patches the top-level ``flag_gems`` globals).  Replace the
    attribute on the already-imported module, mirroring
    ``_kunlunxin.ops._ctc_loss._install``.
    """
    import sys

    mod = sys.modules.get("flag_gems.ops")
    if mod is not None:
        mod.slow_conv_dilated2d = slow_conv_dilated2d
        mod.slow_conv_dilated2d_out = slow_conv_dilated2d_out


_install()
