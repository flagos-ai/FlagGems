# Copyright 2026, The FlagOS Contributors.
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
"""Kunlunxin (XPU) override of ``convolution_overrideable_backward``.

The generic implementation (``src/flag_gems/ops/convolution_overrideable_backward.py``)
cannot run on this backend:

* it pins ``tl.dot`` to ``input_precision="tf32x3"``, and this backend's
  Triton only accepts ``"ieee"`` / ``"tf32"`` (same limitation documented in
  ``corrcoef.py``);
* more fundamentally, its 2D ``[BLOCK_K, BLOCK_M]`` gather tile plus
  ``tl.dot`` hits two backend defects: ``tl.load(..., mask=..., other=...)``
  does **not** honour the mask/``other`` here (masked-off lanes read
  neighbouring memory -- on the tail ``k`` chunk that is out of bounds and
  crashes, and in-bounds garbage poisons the accumulator), and the
  ``tl.dot``/layout path on these tiny tiles miscompiles silently (verified:
  even a 1x1-kernel case is wrong by O(1) magnitudes).

This override keeps the exact same math (a gather over the forward output
grid) but drops ``tl.dot``: one lane owns one ``(n, ci, spatial)`` output
element and a *dynamic* loop walks the flat ``(co, kernel-tap)`` contraction,
accumulating in fp32.  Every load is an unmasked in-bounds read from clamped
indices, gated with ``tl.where`` (never ``other=``).  These workloads are tiny
(the worst case is well under one MFLOP) and launch-bound, so the scalar-rate
FMA loop costs nothing measurable, while removing the layout/mask defects.

The tile width is pinned to 128 lanes: a 256-wide tile trips the
cluster-encoding path's ``'arith.addi' op requires the same type`` verifier
inside ``TritonXPUUnrollControl``, while 128 compiles and is numerically exact.

Same ABI as the generic op: returns ``grad_input`` only.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 128
_NUM_WARPS = 4


def _spatial(value, ndim, fill):
    """Normalise a spatial spec to exactly three entries (missing -> fill)."""
    if isinstance(value, (list, tuple)):
        vals = [int(v) for v in value]
        if len(vals) == 1 and ndim > 1:
            vals = vals * ndim
    else:
        vals = [int(value)] * ndim
    vals = vals[:ndim]
    if len(vals) < 3:
        vals = vals + [fill] * (3 - len(vals))
    return vals


@triton.jit
def _conv_bwd_input_kernel(
    g_ptr,
    w_ptr,
    o_ptr,
    total,
    K_TOTAL,
    T1: tl.constexpr,
    T2: tl.constexpr,
    T3: tl.constexpr,
    P: tl.constexpr,
    NP: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    CIN_G: tl.constexpr,
    COUT_G: tl.constexpr,
    KS: tl.constexpr,
    K23: tl.constexpr,
    K3: tl.constexpr,
    st1: tl.constexpr,
    st2: tl.constexpr,
    st3: tl.constexpr,
    pd1: tl.constexpr,
    pd2: tl.constexpr,
    pd3: tl.constexpr,
    dl1: tl.constexpr,
    dl2: tl.constexpr,
    dl3: tl.constexpr,
    gn: tl.constexpr,
    gc: tl.constexpr,
    gt1: tl.constexpr,
    gt2: tl.constexpr,
    gt3: tl.constexpr,
    on: tl.constexpr,
    oc: tl.constexpr,
    os1: tl.constexpr,
    os2: tl.constexpr,
    os3: tl.constexpr,
    wci: tl.constexpr,
    wco: tl.constexpr,
    wk1: tl.constexpr,
    wk2: tl.constexpr,
    wk3: tl.constexpr,
    wg: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    gid = tl.program_id(1)

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    inb = offs < total
    offs_safe = tl.minimum(offs, total - 1)
    # Flat (ci_l, n, spatial) decomposition of the per-group output.
    ci_l = offs_safe // NP
    rem = offs_safe - ci_l * NP
    n = rem // P
    sp = rem - n * P
    i1 = sp // (S2 * S3)
    rem2 = sp - i1 * (S2 * S3)
    i2 = rem2 // S3
    i3 = rem2 - i2 * S3

    o_off = (gid * CIN_G + ci_l) * oc + n * on + i1 * os1 + i2 * os2 + i3 * os3

    acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for kk in range(K_TOTAL):
        # This backend types the ``range`` induction variable as i64; the
        # address arithmetic below is i32, and mixing the two in one
        # ``arith.addi`` fails during TritonXPU lowering.  Pin it to i32.
        kk = kk.to(tl.int32)
        co = kk // KS
        kpos = kk - co * KS
        k1 = kpos // K23
        krem = kpos - k1 * K23
        k2 = krem // K3
        k3 = krem - k2 * K3

        if TRANSPOSED:
            oh1 = i1 * st1 - pd1 + k1 * dl1
            v1 = (oh1 >= 0) & (oh1 < T1)
            oh2 = i2 * st2 - pd2 + k2 * dl2
            v2 = (oh2 >= 0) & (oh2 < T2)
            oh3 = i3 * st3 - pd3 + k3 * dl3
            v3 = (oh3 >= 0) & (oh3 < T3)
        else:
            num1 = i1 + (pd1 - k1 * dl1)
            oh1 = num1 // st1
            v1 = (num1 >= 0) & (num1 % st1 == 0) & (oh1 < T1)
            num2 = i2 + (pd2 - k2 * dl2)
            oh2 = num2 // st2
            v2 = (num2 >= 0) & (num2 % st2 == 0) & (oh2 < T2)
            num3 = i3 + (pd3 - k3 * dl3)
            oh3 = num3 // st3
            v3 = (num3 >= 0) & (num3 % st3 == 0) & (oh3 < T3)

        oh1 = tl.minimum(tl.maximum(oh1, 0), T1 - 1)
        oh2 = tl.minimum(tl.maximum(oh2, 0), T2 - 1)
        oh3 = tl.minimum(tl.maximum(oh3, 0), T3 - 1)

        g_off = (gid * COUT_G + co) * gc + n * gn + oh1 * gt1 + oh2 * gt2 + oh3 * gt3
        g_val = tl.load(g_ptr + g_off).to(tl.float32)
        w_off = gid * wg + ci_l * wci + co * wco + wk1 * k1 + wk2 * k2 + wk3 * k3
        w_val = tl.load(w_ptr + w_off).to(tl.float32)

        acc += tl.where(inb & v1 & v2 & v3, g_val * w_val, 0.0)

    tl.store(o_ptr + o_off, acc, mask=inb)


def convolution_overrideable_backward(
    grad_output,
    input,
    weight,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    """Gradient of ``convolution_overrideable`` w.r.t. ``input``."""
    logger.debug("GEMS_KUNLUNXIN CONVOLUTION_OVERRIDEABLE_BACKWARD")
    g = grad_output
    x = input
    w = weight
    n_groups = int(groups)
    ndim = w.dim() - 2
    transposed = bool(transposed)

    n_batch = int(x.shape[0])
    cin_g = int(x.shape[1]) // n_groups
    cout_g = int(g.shape[1]) // n_groups

    S = _spatial(x.shape[2:], ndim, 1)
    T = _spatial(g.shape[2:], ndim, 1)
    K = _spatial(w.shape[2:], ndim, 1)
    st = _spatial(stride, ndim, 1)
    pd = _spatial(padding, ndim, 0)
    dl = _spatial(dilation, ndim, 1)

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

    gs = g.stride()
    os_ = out.stride()
    ws = w.stride()
    if transposed:
        wci, wco, wg = int(ws[0]), int(ws[1]), cin_g * int(ws[0])
    else:
        wci, wco, wg = int(ws[1]), int(ws[0]), cout_g * int(ws[0])
    wk = [int(v) for v in ws[2:]] + [0] * (3 - ndim)
    gt = [int(v) for v in gs[2:]] + [0] * (3 - ndim)
    ost = [int(v) for v in os_[2:]] + [0] * (3 - ndim)

    P = S[0] * S[1] * S[2]
    np_ = n_batch * P
    ks = K[0] * K[1] * K[2]
    k_total = cout_g * ks
    total = np_ * cin_g

    grid = (triton.cdiv(total, _BLOCK), n_groups)
    _conv_bwd_input_kernel[grid](
        g,
        w,
        out,
        total,
        k_total,
        T1=T[0],
        T2=T[1],
        T3=T[2],
        P=P,
        NP=np_,
        S2=S[1],
        S3=S[2],
        CIN_G=cin_g,
        COUT_G=cout_g,
        KS=ks,
        K23=K[1] * K[2],
        K3=K[2],
        st1=st[0],
        st2=st[1],
        st3=st[2],
        pd1=pd[0],
        pd2=pd[1],
        pd3=pd[2],
        dl1=dl[0],
        dl2=dl[1],
        dl3=dl[2],
        gn=int(gs[0]),
        gc=int(gs[1]),
        gt1=gt[0],
        gt2=gt[1],
        gt3=gt[2],
        on=int(os_[0]),
        oc=int(os_[1]),
        os1=ost[0],
        os2=ost[1],
        os3=ost[2],
        wci=wci,
        wco=wco,
        wk1=wk[0],
        wk2=wk[1],
        wk3=wk[2],
        wg=wg,
        TRANSPOSED=transposed,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
