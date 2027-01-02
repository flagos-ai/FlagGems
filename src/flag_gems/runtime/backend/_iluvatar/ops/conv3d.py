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
"""Iluvatar Conv3D forward: NDHWC layout + K-merged implicit GEMM.

The generic FlagGems ``conv3d_forward_kernel`` tiles the flattened output
spatial axis as the outer dimension of the ``(BLOCK_SPATIAL, BLOCK_CI)`` dot
operand.  Along that outer axis consecutive lanes walk the contiguous W axis,
while the contracted inner axis (``BLOCK_CI``) jumps by the channel stride;
every element of an input tile is therefore a separate strided scalar load
(no vectorisation possible) and the dot contracts only over a single tap's
channels (K = 16..64) per call.  On BI-V150 the resulting kernel reaches only
3-6 TFLOPS against the vendor library's 20-37 TFLOPS (mean 0.37x).

This implementation follows the layout strategy the iluvatar ``conv2d``
override uses:

* Convert the NCDHW input into a zero-padded NDHWC buffer
  ``(N, groups, Dp, Hp, Wp, CI_PAD)`` so that adjacent channels and adjacent
  ``W`` pixels (``kw * CI_PAD + ci``) are contiguous in memory.
* Pack the filter as ``(groups * KD * KH, K_ROW_PAD, CO_PAD)`` so the
  contracted dimension is K-merged over ``kw * C`` (K = KW * CI_PAD) and the
  inner tile loads are contiguous.
* Run an implicit GEMM over output positions: the tile is
  ``(BM spatial positions, BN output channels)`` with K = ``KW * CI_PAD`` per
  ``(kd, kh)`` tap, giving tensor-core-friendly dot shapes and coalesced tile
  loads.  Output is written straight into the NCDHW tensor.

The first (generic) implicit GEMM scatters the flattened ``(od, oh, ow)``
index along the tile rows, so the input tile address is not affine in the row
index.  On BI-V150 the compiler then cannot lower the input tile load to the
hardware SME async copy and emits a synchronous load plus a register->shared
round trip, capping the kernel at ~17 TFLOPS.  Two further kernels keep the
program coordinates scalar and vary only the output column along the tile
rows, which makes the input tile address affine (evaluated with
``num_stages=1``; see the comments on each kernel):

* ``conv3d_ndhwc_rowreuse_kernel`` for ``out_width >= 32``: each program
  covers ``BH`` output rows x ``BW`` columns and loads each padded input row
  once, reusing it across every ``(output row, kh)`` pair.
* ``conv3d_ndhwc_flat_kernel`` for smaller ``out_width`` (``stride_w == 1``):
  a flat tile over the padded ``(oh, iw)`` plane.

Dilation in W is not expressible as a contiguous K-merged window, so that case
falls back to a per-``kw`` tap loop (K = ``CI_PAD``) in the generic kernel.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._iluvatar.ops.conv2d import _disable_aabs
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["conv3d"]


# ---------------------------------------------------------------------------
# Layout / weight packing kernels
# ---------------------------------------------------------------------------


@triton.jit
def _to_ndhwc_pad_kernel(
    src,
    dst,
    s_n,
    s_c,
    s_d,
    s_h,
    s_w,
    WC: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    GROUPS: tl.constexpr,
    CI_PAD: tl.constexpr,
    Dp: tl.constexpr,
    Hp: tl.constexpr,
    Wp: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    BLOCK_SP: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """NCDHW (arbitrary strides) -> zero-padded NDHWC (N, groups, Dp, Hp, Wp, CI_PAD).

    Every element of the destination is written (zero outside the interior), so
    the caller can allocate with ``torch.empty`` and skip a separate memset.
    """
    pid_sp = tl.program_id(0)
    pid_nc = tl.program_id(1)
    g = pid_nc % GROUPS
    n = (pid_nc // GROUPS).to(tl.int64)
    sp = pid_sp * BLOCK_SP + tl.arange(0, BLOCK_SP)
    DHW: tl.constexpr = Dp * Hp * Wp
    ok = sp < DHW
    ow = sp % Wp
    t = sp // Wp
    oh = t % Hp
    od = t // Hp
    id_ = od - PD
    ih = oh - PH
    iw = ow - PW
    in_ok = ok & (id_ >= 0) & (id_ < D) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    src_sp = id_ * s_d + ih * s_h + iw * s_w

    for c0 in tl.static_range(0, CI_PAD, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_ok = c < WC
        vals = tl.load(
            src + n * s_n + (g * WC + c)[None, :] * s_c + src_sp[:, None],
            mask=in_ok[:, None] & c_ok[None, :],
            other=0.0,
        )
        dst_base = ((n * GROUPS + g) * DHW + sp)[:, None] * CI_PAD + c[None, :]
        tl.store(dst + dst_base, vals, mask=ok[:, None])


@triton.jit
def _pack_weight_kernel(
    src,
    dst,
    per_group_c,
    weight_c,
    w_n_stride,
    w_c_stride,
    w_d_stride,
    w_h_stride,
    w_w_stride,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    CI_PAD: tl.constexpr,
    K_ROW_PAD: tl.constexpr,
    CO_PAD: tl.constexpr,
    IS_DILW: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """Pack weight (OC, WC, KD, KH, KW) into (groups * TAPS, K_ROW_PAD, CO_PAD).

    ``IS_DILW == 0``: tap = kd * KH + kh and k = kw * CI_PAD + ci (K-merged).
    ``IS_DILW != 0``: tap = (kd * KH + kh) * KW + kw and k = ci (dilated W).
    """
    KSPLIT: tl.constexpr = 1 if IS_DILW == 0 else KW
    TAPS_G: tl.constexpr = KD * KH * KSPLIT
    pid_tg = tl.program_id(0)
    g = pid_tg // TAPS_G
    t = pid_tg % TAPS_G
    if IS_DILW == 0:
        kd = t // KH
        kh = t % KH
        kw_off = 0
    else:
        kw_off = t % KW
        t2 = t // KW
        kd = t2 // KH
        kh = t2 % KH

    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    co = tl.program_id(2) * BLOCK_CO + tl.arange(0, BLOCK_CO)
    src_co = g * per_group_c + co
    if IS_DILW == 0:
        kw = k // CI_PAD
        ci = k % CI_PAD
        k_row = KW * CI_PAD
    else:
        kw = kw_off + tl.zeros_like(k)
        ci = k
        k_row = CI_PAD
    valid = (
        (co[:, None] < per_group_c) & (k[None, :] < k_row) & (ci[None, :] < weight_c)
    )
    off = (
        src_co[:, None].to(tl.int64) * w_n_stride
        + ci[None, :].to(tl.int64) * w_c_stride
        + kd * w_d_stride
        + kh * w_h_stride
        + kw[None, :] * w_w_stride
    )
    v = tl.load(src + off, mask=valid, other=0.0)
    tl.store(
        dst + pid_tg * (K_ROW_PAD * CO_PAD) + k[:, None] * CO_PAD + co[None, :],
        v.T,
        mask=(k[:, None] < K_ROW_PAD) & (co[None, :] < CO_PAD),
    )


# ---------------------------------------------------------------------------
# Implicit GEMM
# ---------------------------------------------------------------------------


def _prune_configs(configs, named_args, **kwargs):
    required = ("out_c", "groups", "k_row")
    if any(k not in named_args for k in required):
        return configs
    out_per_group_c = named_args["out_c"] // named_args["groups"]
    k_row = named_args["k_row"]
    max_co = max(16, triton.next_power_of_2(out_per_group_c))
    max_k = max(16, triton.next_power_of_2(k_row))
    pruned = []
    for cfg in configs:
        if cfg.kwargs["BN"] > max_co:
            continue
        if cfg.kwargs["BK"] > max_k:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:4]


_CONFIGS = [
    triton.Config({"BM": 128, "BN": 16, "BK": 32}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 32, "BK": 32}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 32, "BK": 16}, num_warps=8, num_stages=2),
    triton.Config({"BM": 64, "BN": 32, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 16, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 256, "BN": 32, "BK": 32}, num_warps=8, num_stages=2),
    triton.Config({"BM": 256, "BN": 32, "BK": 16}, num_warps=8, num_stages=3),
    triton.Config({"BM": 256, "BN": 16, "BK": 32}, num_warps=8, num_stages=2),
]


@libentry()
@triton.autotune(
    configs=_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "input_depth",
        "input_height",
        "input_width",
        "out_c",
        "out_depth",
        "out_height",
        "out_width",
        "weight_depth",
        "weight_height",
        "weight_width",
        "stride_depth",
        "stride_height",
        "stride_width",
        "padding_depth",
        "padding_height",
        "padding_width",
        "groups",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def conv3d_ndhwc_forward_kernel(
    xp,
    wp,
    out,
    bias_,
    in_n: tl.constexpr,
    input_depth: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    out_c: tl.constexpr,
    out_depth: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    Dp: tl.constexpr,
    Hp: tl.constexpr,
    Wp: tl.constexpr,
    CI_PAD: tl.constexpr,
    x_n_stride,
    w_tap_stride,
    w_k_stride,
    w_co_stride,
    out_n_stride,
    out_c_stride,
    out_d_stride,
    out_h_stride,
    out_w_stride,
    weight_c: tl.constexpr,
    weight_depth: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_depth: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    padding_depth: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    dilation_depth: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    k_row: tl.constexpr,
    k_row_pad: tl.constexpr,
    co_pad: tl.constexpr,
    KMERGE_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)

    OPG: tl.constexpr = out_c // groups
    out_hw: tl.constexpr = out_height * out_width
    out_sp: tl.constexpr = out_depth * out_hw
    BLK_PER_IMG: tl.constexpr = (out_sp + BM - 1) // BM
    n = (pid_m // BLK_PER_IMG).to(tl.int64)
    m_offs = (pid_m % BLK_PER_IMG) * BM + tl.arange(0, BM)
    od = m_offs // out_hw
    rem = m_offs % out_hw
    oh = rem // out_width
    ow = rem % out_width
    m_ok = m_offs < out_sp
    EVEN_M: tl.constexpr = out_sp % BM == 0

    co = pid_n * BN + tl.arange(0, BN)
    EVEN_CO: tl.constexpr = OPG % BN == 0
    co_ok = co < OPG
    EVEN_K: tl.constexpr = k_row % BK == 0

    KSPLIT: tl.constexpr = 1 if KMERGE_W else weight_width
    TAPS: tl.constexpr = weight_depth * weight_height * KSPLIT

    # Output (od, oh, ow) reads padded input at
    # ((od * SD + kd * DD), (oh * SH + kh * DH), (ow * SW + kw * DW)).
    sp_base = (od * stride_depth * Hp + oh * stride_height) * Wp + ow * stride_width
    x_base = xp + n * x_n_stride + pid_g * (Dp * Hp * Wp * CI_PAD)
    w_base = wp + pid_g * TAPS * w_tap_stride

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    NK: tl.constexpr = (k_row + BK - 1) // BK

    for tap in range(TAPS):
        if KSPLIT == 1:
            kd = tap // weight_height
            kh = tap % weight_height
            kw_off = 0
        else:
            kd = tap // (weight_height * KSPLIT)
            r = tap % (weight_height * KSPLIT)
            kh = r // KSPLIT
            kw_off = r % KSPLIT
        sp = (
            sp_base
            + ((kd * dilation_depth) * Hp + kh * dilation_height) * Wp
            + kw_off * dilation_width
        )
        w_row = w_base + tap * w_tap_stride + co[None, :] * w_co_stride
        for kk in range(NK):
            k = kk * BK + tl.arange(0, BK)
            x_ptrs = x_base + sp[:, None] * CI_PAD + k[None, :]
            w_ptrs = w_row + k[:, None] * w_k_stride
            if EVEN_M and EVEN_K:
                xv = tl.load(x_ptrs)
                wv = tl.load(w_ptrs)
            elif EVEN_M:
                km = k < k_row
                xv = tl.load(
                    x_ptrs, mask=tl.broadcast_to(km[None, :], (BM, BK)), other=0.0
                )
                wv = tl.load(
                    w_ptrs, mask=tl.broadcast_to(km[:, None], (BK, BN)), other=0.0
                )
            elif EVEN_K:
                xv = tl.load(
                    x_ptrs, mask=tl.broadcast_to(m_ok[:, None], (BM, BK)), other=0.0
                )
                wv = tl.load(w_ptrs)
            else:
                km = k < k_row
                xv = tl.load(x_ptrs, mask=m_ok[:, None] & km[None, :], other=0.0)
                wv = tl.load(
                    w_ptrs, mask=tl.broadcast_to(km[:, None], (BK, BN)), other=0.0
                )
            acc = tl.dot(xv, wv, acc=acc, allow_tf32=False)

    if HAS_BIAS:
        bv = tl.load(bias_ + pid_g * OPG + co, mask=co_ok, other=0.0).to(tl.float32)
        acc += bv[None, :]
    acc = acc.to(out.dtype.element_ty)

    out_off = od * out_d_stride + oh * out_h_stride + ow * out_w_stride
    optrs = (
        out
        + n * out_n_stride
        + (pid_g * OPG + co)[None, :].to(tl.int64) * out_c_stride
        + out_off[:, None]
    )
    if EVEN_M and EVEN_CO:
        tl.store(optrs, acc)
    elif EVEN_CO:
        tl.store(optrs, acc, mask=tl.broadcast_to(m_ok[:, None], (BM, BN)))
    elif EVEN_M:
        tl.store(optrs, acc, mask=tl.broadcast_to(co_ok[None, :], (BM, BN)))
    else:
        tl.store(optrs, acc, mask=m_ok[:, None] & co_ok[None, :])


# ---------------------------------------------------------------------------
# Row-reuse / flat-tile implicit GEMMs with affine x addressing
#
# The flat implicit GEMM above indexes the input tile by scattering the output
# position through div/mod of the flattened (od, oh, ow) index, so the x tile
# address is *not* affine in the tile row index.  On BI-V150 the compiler then
# cannot lower the x tile load to the hardware SME async copy
# (``async_copy_global_to_local``) and falls back to a synchronous load plus a
# register->shared round-trip, capping the kernel at ~17 TFLOPS.
#
# The two kernels below keep the *program* coordinates scalar and only vary the
# output column ``ow`` along the tile rows.  The x tile address is then affine
# in the row index with a constant stride, which lets the compiler emit the
# hardware async copy.  Tests on BI-V150 show ~2.5x on the large 3x3x3 shape.
# ---------------------------------------------------------------------------


@triton.jit
def conv3d_ndhwc_rowreuse_kernel(
    xp,
    wp,
    out,
    bias_,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    Dp: tl.constexpr,
    Hp: tl.constexpr,
    Wp: tl.constexpr,
    CI_PAD: tl.constexpr,
    x_img_stride,
    w_tap_stride,
    w_k_stride,
    w_co_stride,
    out_n_stride,
    out_c_stride,
    out_d_stride,
    out_h_stride,
    out_w_stride,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    sd: tl.constexpr,
    sh: tl.constexpr,
    sw: tl.constexpr,
    dd: tl.constexpr,
    dh: tl.constexpr,
    OPG: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    k_row: tl.constexpr,
    co_pad: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Row-tiled (BH output rows x BW output cols) K-merged implicit GEMM.

    Requires ``dilation_w == 1`` so the ``KW * CI_PAD`` contracted window is
    contiguous in the padded NDHWC input.  Each program owns a scalar
    ``(n, od, oh0)`` so the x tile address is affine in the column index and
    lowers to the hardware SME async copy.  Each padded input row is loaded
    once and reused across every ``(output row, kh)`` pair that references it.
    """
    pid0 = tl.program_id(0)
    pid_g = tl.program_id(2)
    W_BLOCKS: tl.constexpr = (OW + BW - 1) // BW
    CO_BLOCKS: tl.constexpr = (OPG + BN - 1) // BN
    pid_wc = pid0 % (W_BLOCKS * CO_BLOCKS)
    t1 = pid0 // (W_BLOCKS * CO_BLOCKS)
    pid_co = pid_wc // W_BLOCKS
    pid_w = pid_wc % W_BLOCKS
    OH_BLK: tl.constexpr = (OH + BH - 1) // BH
    ohb = t1 % OH_BLK
    t2 = t1 // OH_BLK
    od = t2 % OD
    n = (t2 // OD).to(tl.int64)
    oh0 = ohb * BH

    ow = pid_w * BW + tl.arange(0, BW)
    ow_c = tl.minimum(ow, OW - 1)
    co = pid_co * BN + tl.arange(0, BN)
    co_ok = co < OPG

    x_img = xp + n * x_img_stride + pid_g.to(tl.int64) * (Dp * Hp * Wp * CI_PAD)
    NK: tl.constexpr = (k_row + BK - 1) // BK
    H_ITERS: tl.constexpr = (BH - 1) * sh + (KH - 1) * dh + 1
    ROW_STRIDE: tl.constexpr = sw * CI_PAD
    EVEN_K: tl.constexpr = k_row % BK == 0
    EVEN_CO: tl.constexpr = OPG % BN == 0
    EVEN_W: tl.constexpr = OW % BW == 0
    EVEN_H: tl.constexpr = OH % BH == 0

    acc0 = tl.zeros((BW, BN), dtype=tl.float32)
    acc1 = tl.zeros((BW, BN), dtype=tl.float32)
    acc2 = tl.zeros((BW, BN), dtype=tl.float32)
    acc3 = tl.zeros((BW, BN), dtype=tl.float32)

    for kd in range(KD):
        for ir in tl.static_range(H_ITERS):
            in_row = oh0 * sh + ir
            in_row_c = tl.minimum(in_row, Hp - 1)
            base_ptr = x_img + ((od * sd + kd * dd) * Hp + in_row_c) * Wp * CI_PAD
            for kk in range(NK):
                k = kk * BK + tl.arange(0, BK)
                if EVEN_K:
                    xv = tl.load(base_ptr + ow_c[:, None] * ROW_STRIDE + k[None, :])
                else:
                    km = k < k_row
                    xv = tl.load(
                        base_ptr + ow_c[:, None] * ROW_STRIDE + k[None, :],
                        mask=tl.broadcast_to(km[None, :], (BW, BK)),
                        other=0.0,
                    )
                for b in tl.static_range(BH):
                    for kh in tl.static_range(KH):
                        if b * sh + kh * dh == ir:
                            tap = kd * KH + kh
                            w_row = (
                                wp
                                + (pid_g * KD * KH + tap) * w_tap_stride
                                + co[None, :] * w_co_stride
                            )
                            if EVEN_K and EVEN_CO:
                                wv = tl.load(w_row + k[:, None] * w_k_stride)
                            elif EVEN_CO:
                                wv = tl.load(
                                    w_row + k[:, None] * w_k_stride,
                                    mask=tl.broadcast_to(
                                        (k < k_row)[:, None], (BK, BN)
                                    ),
                                    other=0.0,
                                )
                            elif EVEN_K:
                                wv = tl.load(
                                    w_row + k[:, None] * w_k_stride,
                                    mask=tl.broadcast_to(co_ok[None, :], (BK, BN)),
                                    other=0.0,
                                )
                            else:
                                wv = tl.load(
                                    w_row + k[:, None] * w_k_stride,
                                    mask=(k[:, None] < k_row) & co_ok[None, :],
                                    other=0.0,
                                )
                            if b == 0:
                                acc0 = tl.dot(xv, wv, acc=acc0, allow_tf32=False)
                            elif b == 1:
                                acc1 = tl.dot(xv, wv, acc=acc1, allow_tf32=False)
                            elif b == 2:
                                acc2 = tl.dot(xv, wv, acc=acc2, allow_tf32=False)
                            else:
                                acc3 = tl.dot(xv, wv, acc=acc3, allow_tf32=False)

    for b in tl.static_range(BH):
        oh = oh0 + b
        if b == 0:
            a = acc0
        elif b == 1:
            a = acc1
        elif b == 2:
            a = acc2
        else:
            a = acc3
        if HAS_BIAS:
            bv = tl.load(bias_ + pid_g * OPG + co, mask=co_ok, other=0.0).to(tl.float32)
            a = a + bv[None, :]
        a = a.to(out.dtype.element_ty)
        out_off = od * out_d_stride + oh * out_h_stride + ow * out_w_stride
        optrs = (
            out
            + n * out_n_stride
            + (pid_g * OPG + co)[None, :].to(tl.int64) * out_c_stride
            + out_off[:, None]
        )
        if EVEN_W and EVEN_CO and EVEN_H:
            tl.store(optrs, a)
        elif EVEN_CO and EVEN_H:
            tl.store(optrs, a, mask=(ow < OW)[:, None])
        elif EVEN_CO:
            tl.store(optrs, a, mask=((ow < OW) & (oh < OH))[:, None])
        else:
            tl.store(
                optrs,
                a,
                mask=((ow < OW) & (oh < OH))[:, None] & co_ok[None, :],
            )


@triton.jit
def conv3d_ndhwc_flat_kernel(
    xp,
    wp,
    out,
    bias_,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    Wp: tl.constexpr,
    Dp: tl.constexpr,
    Hp: tl.constexpr,
    CI_PAD: tl.constexpr,
    x_img_stride,
    w_tap_stride,
    w_k_stride,
    w_co_stride,
    out_n_stride,
    out_c_stride,
    out_d_stride,
    out_h_stride,
    out_w_stride,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    sd: tl.constexpr,
    sh: tl.constexpr,
    sw: tl.constexpr,
    dd: tl.constexpr,
    dh: tl.constexpr,
    OPG: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    k_row: tl.constexpr,
    co_pad: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Flat tile over the ``(oh, iw)`` padded output plane (``stride_w == 1``).

    ``e = oh * Wp + iw``; the x address for tap ``(kd, kh, kw=0)`` is affine in
    ``e`` with stride ``CI_PAD`` so adjacent rows load a contiguous vector.
    Preferred when ``OW`` is small (row tiles waste most of ``BW``).
    """
    pid0 = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_g = tl.program_id(2)

    E_TOTAL: tl.constexpr = OH * Wp
    E_BLOCKS: tl.constexpr = (E_TOTAL + BM - 1) // BM
    pid_e = pid0 % E_BLOCKS
    t1 = pid0 // E_BLOCKS
    od = t1 % OD
    n = (t1 // OD).to(tl.int64)

    e = pid_e * BM + tl.arange(0, BM)
    e_ok = e < E_TOTAL
    e_c = tl.minimum(e, E_TOTAL - 1)
    oh = e_c // Wp
    ow = e_c % Wp
    ow_ok = ow < OW

    co = pid_co * BN + tl.arange(0, BN)
    co_ok = co < OPG

    x_base = (
        xp
        + n * x_img_stride
        + pid_g.to(tl.int64) * (Dp * Hp * Wp * CI_PAD)
        + (od * sd * Hp * Wp) * CI_PAD
    )
    NK: tl.constexpr = (k_row + BK - 1) // BK
    EVEN_K: tl.constexpr = k_row % BK == 0
    EVEN_CO: tl.constexpr = OPG % BN == 0

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kd in range(KD):
        for kh in range(KH):
            x_tap = x_base + ((kd * dd * Hp + kh * dh) * Wp) * CI_PAD
            w_tap = (
                wp
                + ((pid_g * KD + kd) * KH + kh) * w_tap_stride
                + co[None, :] * w_co_stride
            )
            for kk in range(NK):
                k = kk * BK + tl.arange(0, BK)
                if EVEN_K:
                    xv = tl.load(x_tap + e_c[:, None] * CI_PAD + k[None, :])
                    wv = tl.load(w_tap + k[:, None] * w_k_stride)
                else:
                    km = k < k_row
                    xv = tl.load(
                        x_tap + e_c[:, None] * CI_PAD + k[None, :],
                        mask=tl.broadcast_to(km[None, :], (BM, BK)),
                        other=0.0,
                    )
                    wv = tl.load(
                        w_tap + k[:, None] * w_k_stride,
                        mask=tl.broadcast_to(km[:, None], (BK, BN)),
                        other=0.0,
                    )
                acc = tl.dot(xv, wv, acc=acc, allow_tf32=False)

    if HAS_BIAS:
        bv = tl.load(bias_ + pid_g * OPG + co, mask=co_ok, other=0.0).to(tl.float32)
        acc += bv[None, :]
    acc = acc.to(out.dtype.element_ty)
    out_off = od * out_d_stride + oh * out_h_stride + ow
    optrs = (
        out
        + n * out_n_stride
        + (pid_g * OPG + co)[None, :].to(tl.int64) * out_c_stride
        + out_off[:, None]
    )
    if EVEN_CO:
        tl.store(optrs, acc, mask=(e_ok & ow_ok)[:, None])
    else:
        tl.store(optrs, acc, mask=(e_ok & ow_ok)[:, None] & co_ok[None, :])


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------

_PACK_CACHE = True


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _cached_pack_weight(weight, groups, pack_fn):
    if (
        not _PACK_CACHE
        or weight.is_inference()
        or (weight.requires_grad and torch.is_grad_enabled())
    ):
        return pack_fn(weight, groups)
    key = (
        weight.data_ptr(),
        weight._version,
        tuple(weight.shape),
        tuple(weight.stride()),
        weight.dtype,
        weight.device,
        groups,
    )
    cached = getattr(weight, "_gems_conv3d_pack", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    result = pack_fn(weight, groups)
    try:
        setattr(weight, "_gems_conv3d_pack", (key, result))
    except Exception:
        pass
    return result


def _pack_weight(weight, groups, ci_pad, k_row_pad, co_pad, kmerge_w):
    out_c, weight_c, kd, kh, kw = weight.shape
    per_group_c = out_c // groups
    taps_g = kd * kh * (1 if kmerge_w else kw)
    packed = torch.empty(
        (groups * taps_g, k_row_pad, co_pad), dtype=weight.dtype, device=weight.device
    )
    bk = min(64, triton.next_power_of_2(k_row_pad))
    bco = min(64, triton.next_power_of_2(co_pad))
    grid = (
        groups * taps_g,
        triton.cdiv(k_row_pad, bk),
        triton.cdiv(co_pad, bco),
    )
    ws = weight.stride()
    with _disable_aabs():
        _pack_weight_kernel[grid](
            weight,
            packed,
            per_group_c,
            weight_c,
            ws[0],
            ws[1],
            ws[2],
            ws[3],
            ws[4],
            kd,
            kh,
            kw,
            ci_pad,
            k_row_pad,
            co_pad,
            IS_DILW=0 if kmerge_w else 1,
            BLOCK_K=bk,
            BLOCK_CO=bco,
            num_warps=4,
        )
    return packed


def _triple(v):
    if isinstance(v, (list, tuple)):
        return int(v[0]), int(v[1]), int(v[2])
    v = int(v)
    return v, v, v


def _resolve_padding(padding, input, weight, stride, dilation):
    if isinstance(padding, str):
        if padding == "same":
            assert (
                stride[0] == 1 and stride[1] == 1 and stride[2] == 1
            ), "Doesn't support any stride values other than 1 in padding = 'same' mode"
            id_, ih, iw = input.shape[-3], input.shape[-2], input.shape[-1]
            kd, kh, kw = weight.shape[-3], weight.shape[-2], weight.shape[-1]
            pd = math.ceil(
                (stride[0] * (id_ - 1) + 1 + dilation[0] * (kd - 1) - id_) / 2
            )
            ph = math.ceil((stride[1] * (ih - 1) + 1 + dilation[1] * (kh - 1) - ih) / 2)
            pw = math.ceil((stride[2] * (iw - 1) + 1 + dilation[2] * (kw - 1) - iw) / 2)
            out_sizes = (
                int((id_ + 2 * pd - dilation[0] * (kd - 1) - 1) / stride[0] + 1),
                int((ih + 2 * ph - dilation[1] * (kh - 1) - 1) / stride[1] + 1),
                int((iw + 2 * pw - dilation[2] * (kw - 1) - 1) / stride[2] + 1),
            )
            return (pd, ph, pw), out_sizes, True
        elif padding == "valid":
            return (0, 0, 0), None, False
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only 'valid'/'same' are allowed."
            )
    return _triple(padding), None, False


def _launch_affine_gemm(
    xp,
    packed,
    output,
    bias_ptr,
    in_n,
    out_depth,
    out_height,
    out_width,
    Dp,
    Hp,
    Wp,
    ci_pad,
    kd,
    kh,
    kw,
    st,
    di,
    groups,
    per_group_c,
    k_row,
    co_pad,
    has_bias,
):
    """Launch the affine-addressing implicit GEMM family when applicable.

    Returns True when a kernel was launched, False to fall back to the flat
    2D-tiled kernel.  The shape thresholds were chosen by benchmarking on
    BI-V150: row-reuse for ``out_width >= 32`` (where a full row tile is
    useful), the flat (oh, iw)-plane tile otherwise.
    """
    sd, sh, sw = st
    dd, dh, _ = di
    elem_bytes = xp.element_size()
    x_img_stride = xp.stride(0)
    w_tap_stride, w_k_stride, w_co_stride = (
        packed.stride(0),
        packed.stride(1),
        packed.stride(2),
    )
    out_strides = output.stride()

    with _disable_aabs():
        # --- Row-reuse kernel: large out_width ---
        if out_width >= 32:
            # Cap the row tile so the fp32 accumulator tile stays in registers.
            BW = min(triton.next_power_of_2(out_width), 128)
            BN = 32
            BK = 16 if elem_bytes == 4 else 32
            if out_height >= 4:
                BH, nw = 4, 2
            else:
                BH, nw = 1, 4
            ns = 1
            grid = (
                in_n
                * out_depth
                * triton.cdiv(out_height, BH)
                * triton.cdiv(out_width, BW)
                * triton.cdiv(per_group_c, BN),
                1,
                groups,
            )
            conv3d_ndhwc_rowreuse_kernel[grid](
                xp,
                packed,
                output,
                bias_ptr,
                out_depth,
                out_height,
                out_width,
                Dp,
                Hp,
                Wp,
                ci_pad,
                x_img_stride,
                w_tap_stride,
                w_k_stride,
                w_co_stride,
                out_strides[0],
                out_strides[1],
                out_strides[2],
                out_strides[3],
                out_strides[4],
                kd,
                kh,
                kw,
                sd,
                sh,
                sw,
                dd,
                dh,
                per_group_c,
                has_bias,
                k_row,
                co_pad,
                BH,
                BW,
                BN,
                BK,
                num_warps=nw,
                num_stages=ns,
            )
            return True

        # --- Flat kernel: small out_width, stride_w == 1 ---
        if sw == 1:
            BN = 32
            # Prefer BK dividing k_row for the fp16/bf16 path; an uneven tail
            # forces masked loads that slow the inner loop noticeably.
            BK = 16 if (elem_bytes == 4 or k_row % 32 != 0) else 32
            ns = 1
            e_total = out_height * Wp
            BM, nw = 256, 8
            e_blocks = triton.cdiv(e_total, BM)
            grid = (
                in_n * out_depth * e_blocks,
                triton.cdiv(per_group_c, BN),
                groups,
            )
            conv3d_ndhwc_flat_kernel[grid](
                xp,
                packed,
                output,
                bias_ptr,
                out_depth,
                out_height,
                out_width,
                Wp,
                Dp,
                Hp,
                ci_pad,
                x_img_stride,
                w_tap_stride,
                w_k_stride,
                w_co_stride,
                out_strides[0],
                out_strides[1],
                out_strides[2],
                out_strides[3],
                out_strides[4],
                kd,
                kh,
                kw,
                sd,
                sh,
                sw,
                dd,
                dh,
                per_group_c,
                has_bias,
                k_row,
                co_pad,
                BM,
                BN,
                BK,
                num_warps=nw,
                num_stages=ns,
            )
            return True
    return False


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_ILUVATAR CONV3D")
    assert weight.ndim == 5, f"Weights must be 5D, received shape {weight.shape}"
    assert (
        bias is None or bias.ndim == 1
    ), f"Bias must be 1D, received shape {bias.shape}"
    assert (
        input.shape[1] == groups * weight.shape[1]
    ), f"Incompatible input ({input.shape}) and weights ({weight.shape}) shape with {groups} groups"
    assert (
        bias is None or weight.shape[0] == bias.shape[0]
    ), f"Incompatible weights ({weight.shape}) and bias ({bias.shape}) shape"

    st = _triple(stride)
    di = _triple(dilation)
    pa, same_out, is_same = _resolve_padding(padding, input, weight, st, di)

    in_n, in_c, input_depth, input_height, input_width = input.shape
    out_c, weight_c, kd, kh, kw = weight.shape

    out_depth = (input_depth + 2 * pa[0] - di[0] * (kd - 1) - 1) // st[0] + 1
    out_height = (input_height + 2 * pa[1] - di[1] * (kh - 1) - 1) // st[1] + 1
    out_width = (input_width + 2 * pa[2] - di[2] * (kw - 1) - 1) // st[2] + 1
    if is_same:
        out_depth, out_height, out_width = same_out

    output = torch.empty(
        (in_n, out_c, out_depth, out_height, out_width),
        device=input.device,
        dtype=input.dtype,
    )
    if output.numel() == 0:
        return output

    groups = int(groups)
    Dp = input_depth + 2 * pa[0]
    Hp = input_height + 2 * pa[1]
    Wp = input_width + 2 * pa[2]
    ci_pad_base = max(16, triton.next_power_of_2(weight_c))

    # Pick the implicit-GEMM kernel family.  The affine row-reuse / flat
    # kernels need dilation_w == 1 (so ``KW * CI_PAD`` is contiguous in the
    # padded NDHWC input) and an input row byte-stride that is a multiple of 64
    # bytes, which is required by the hardware SME async copy on BI-V150.
    elem_bytes = input.element_size()
    kmerge_w = di[2] == 1
    use_affine = (
        kmerge_w
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight_c >= 16
        and kw * weight_c >= 32
    )
    # The affine kernels are built around a 64-byte input-row stride (the
    # hardware SME vector width on BI-V150).  When the base channel padding
    # already provides that, they are clearly faster; when the rows are
    # narrower the generic 2D-tiled kernel is still better, so keep it there.
    ci_pad = ci_pad_base
    use_affine = use_affine and (ci_pad_base * elem_bytes >= 64)

    # 1) NCDHW -> zero-padded NDHWC (fully writes the destination).
    xp = torch.empty(
        (in_n, groups, Dp, Hp, Wp, ci_pad), device=input.device, dtype=input.dtype
    )
    if Dp * Hp * Wp >= 1024:
        block_sp, block_warps = 256, 8
    else:
        block_sp, block_warps = 64, 4
    block_c = min(64, ci_pad)
    in_s = input.stride()
    with _disable_aabs():
        _to_ndhwc_pad_kernel[(triton.cdiv(Dp * Hp * Wp, block_sp), in_n * groups)](
            input,
            xp,
            in_s[0],
            in_s[1],
            in_s[2],
            in_s[3],
            in_s[4],
            weight_c,
            input_depth,
            input_height,
            input_width,
            groups,
            ci_pad,
            Dp,
            Hp,
            Wp,
            pa[0],
            pa[1],
            pa[2],
            BLOCK_SP=block_sp,
            BLOCK_C=block_c,
            num_warps=block_warps,
        )

    # 2) Pack the weight (cached across calls on the same tensor).
    k_row = (kw * ci_pad) if kmerge_w else ci_pad
    k_row_pad = _round_up(k_row, 32)
    co_align = max(16, 64 // input.element_size())
    per_group_c = out_c // groups
    co_pad = _round_up(per_group_c, co_align)
    packed = _cached_pack_weight(
        weight,
        groups,
        lambda w, g: _pack_weight(w, g, ci_pad, k_row_pad, co_pad, kmerge_w),
    )

    # 3) Implicit GEMM.
    bias_ptr = bias if bias is not None else input

    if use_affine and _launch_affine_gemm(
        xp,
        packed,
        output,
        bias_ptr,
        in_n,
        out_depth,
        out_height,
        out_width,
        Dp,
        Hp,
        Wp,
        ci_pad,
        kd,
        kh,
        kw,
        st,
        di,
        groups,
        per_group_c,
        k_row,
        co_pad,
        bias is not None,
    ):
        if is_same:
            id_, ih, iw = (
                input.shape[-3],
                input.shape[-2],
                input.shape[-1],
            )
            output = output[
                ...,
                (out_depth - id_) :,
                (out_height - ih) :,
                (out_width - iw) :,
            ]
        return output

    def grid(meta):
        return (
            in_n * triton.cdiv(out_depth * out_height * out_width, meta["BM"]),
            triton.cdiv(per_group_c, meta["BN"]),
            groups,
        )

    with _disable_aabs():
        conv3d_ndhwc_forward_kernel[grid](
            xp,
            packed,
            output,
            bias_ptr,
            in_n,
            input_depth,
            input_height,
            input_width,
            out_c,
            out_depth,
            out_height,
            out_width,
            Dp,
            Hp,
            Wp,
            ci_pad,
            xp.stride(0),
            packed.stride(0),
            packed.stride(1),
            packed.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            output.stride(3),
            output.stride(4),
            weight_c,
            kd,
            kh,
            kw,
            st[0],
            st[1],
            st[2],
            pa[0],
            pa[1],
            pa[2],
            di[0],
            di[1],
            di[2],
            groups=groups,
            HAS_BIAS=bias is not None,
            DTYPE_BYTES=input.element_size(),
            k_row=k_row,
            k_row_pad=k_row_pad,
            co_pad=co_pad,
            KMERGE_W=1 if kmerge_w else 0,
        )

    if is_same:
        id_, ih, iw = input.shape[-3], input.shape[-2], input.shape[-1]
        output = output[
            ..., (out_depth - id_) :, (out_height - ih) :, (out_width - iw) :
        ]
    return output
