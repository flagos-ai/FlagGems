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

"""Kunlunxin override of ``slow_conv_transpose3d`` (forward).

Why this override exists
------------------------
The generic implementation (``flag_gems/ops/slow_conv_transpose3d.py``) is a
single fused gather kernel that unrolls the ``kD*kH*kW`` taps with
``tl.static_range``.  On this backend the fully unrolled masked gather kernel
is rejected by the compiler with an out-of-resources error before it runs.

The whole official matrix fails (fp16 / bf16 / fp32) at compile time, so a
structural rewrite is needed to make the operator run.

Shape of the replacement (mirrors ``slow_conv_dilated3d`` on this backend)
-------------------------------------------------------------------------
``slow_conv_transpose3d`` is the same im2col / col2im contraction as the
dilated forward conv, only with the transposed-conv gather index

    id = (od + pad_d - kd * dil_d) / stride_d,  valid iff the residual is zero
         and the quotient is in ``[0, D_in)``

and the transposed-conv weight layout ``(C_in, C_out, kD, kH, kW)``.  The
kernel is split into phases that are each cheap on this backend:

1. ``_sct3d_im2col_kernel`` materialises the patch matrix ``A`` of shape
   ``(M, K_PAD)`` (``M = N * D_out * H_out * W_out``) with a **flat 1-D
   gather**: every element computes its own offset, each coordinate is clamped
   to its logical extent so the address stays inside the (possibly strided)
   input storage, and out-of-range taps are zeroed (a single unmasked copy
   rather than one per tap).
2. ``_sct3d_repack_w_kernel`` rearranges ``(C_in, C_out, kD, kH, kW)`` to a
   row-major ``(K_PAD, C_out_pad)`` matrix with zeroed tap rows.
3. ``_sct3d_gemm_kernel`` is a plain ``tl.dot`` GEMM over ``A @ B``.  Both dot
   operands are loaded with row-major inner stride one and **no masks**; the
   dynamic ``K`` loop keeps the number of static memory ops tiny, which is what
   lets the kernel pass the event-limit gate.
4. ``_sct3d_scatter_kernel`` writes the row-major staging tile back to the
   (possibly non-contiguous) NCDHW output.

The bias is folded into the contraction as one augmented ``K`` column: A's
column ``k_tot`` is a constant 1.0 and W_pad's row ``k_tot`` is the bias, so
the dot adds it with a single rounding and the dot kernel carries no epilogue
load.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Host-side helpers (argument normalisation / validation) are shared with the
# generic implementation; importing the module keeps these helpers from being
# mistaken for specialised operators by the vendor op registrar.
_impl = importlib.import_module("flag_gems.ops.slow_conv_transpose3d")

# Flat tile used by the two materialisation kernels (elements per program).
_PREP_BLOCK = 1024

# Largest per-program dot tiles.
_MAX_TILE = 64


# ---------------------------------------------------------------------------
# 1. patch matrix: A[m, k] = x[n, ci, id, ih, iw]   (transposed-conv gather)
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_im2col_kernel(
    x_ptr,
    a_ptr,
    N,
    C_IN,
    M_TOTAL,
    DHW_OUT,
    HW_OUT,
    W_OUT,
    D,
    H,
    W,
    K_TOT,
    XSN,
    XSC,
    XSD,
    XSH,
    XSW,
    K_PAD,
    K_D: tl.constexpr,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    S_D: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_D: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_D: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    BIAS_COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off // K_PAD
    k = off - m * K_PAD
    nb = m // DHW_OUT
    r = m - nb * DHW_OUT
    od = r // HW_OUT
    r = r - od * HW_OUT
    oh = r // W_OUT
    ow = r - oh * W_OUT
    vol = K_D * K_H * K_W
    ci = k // vol
    kr = k - ci * vol
    kd = kr // (K_H * K_W)
    kr = kr - kd * (K_H * K_W)
    kh = kr // K_W
    kw = kr - kh * K_W
    # Transposed-conv gather: id = (od + pad - kd*dil) / stride, only when the
    # residual is zero and the quotient lands inside the input volume.
    idr = od + P_D - kd * D_D
    ihr = oh + P_H - kh * D_H
    iwr = ow + P_W - kw * D_W
    vd = (idr >= 0) & (idr < D * S_D) & (idr % S_D == 0)
    vh = (ihr >= 0) & (ihr < H * S_H) & (ihr % S_H == 0)
    vw = (iwr >= 0) & (iwr < W * S_W) & (iwr % S_W == 0)
    id = idr // S_D
    ih = ihr // S_H
    iw = iwr // S_W
    ok = (m < M_TOTAL) & (k < K_TOT) & vd & vh & vw
    # Clamp every coordinate to its logical extent (not to ``numel() - 1``,
    # which is only an upper bound for contiguous operands) so the address is
    # a valid logical element for strided views as well.  The load stays
    # unmasked: this backend mis-lowers a masked load in front of the unmasked
    # store; out-of-range lanes are zeroed through ``ok`` instead.
    nbc = tl.minimum(nb, N - 1)
    cic = tl.minimum(ci, C_IN - 1)
    idc = tl.minimum(tl.maximum(id, 0), D - 1)
    ihc = tl.minimum(tl.maximum(ih, 0), H - 1)
    iwc = tl.minimum(tl.maximum(iw, 0), W - 1)
    addr = nbc * XSN + cic * XSC + idc * XSD + ihc * XSH + iwc * XSW
    v = tl.load(x_ptr + addr)
    v = tl.where(ok, v, 0.0)
    if BIAS_COL:
        # Column ``K_TOT`` of the patch matrix is a constant 1.0 on valid rows
        # so the GEMM's contraction picks up the bias from the weight matrix's
        # augmented row.  This keeps the bias out of the dot kernel's epilogue.
        v = tl.where((k == K_TOT) & (m < M_TOTAL), 1.0, v)
    tl.store(a_ptr + off, v.to(a_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# 2. weight repack: W_pad[k, co] = weight[ci(k), co, kd(k), kh(k), kw(k)]
#    (transposed-conv layout is (C_in, C_out, kD, kH, kW))
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_repack_w_kernel(
    w_ptr,
    wp_ptr,
    C_IN,
    K_TOT,
    C_OUT,
    C_OUT_PAD,
    W_SCI,
    W_SCO,
    W_SKD,
    W_SKH,
    W_SKW,
    K_PAD,
    K_D: tl.constexpr,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = off // C_OUT_PAD
    co = off - k * C_OUT_PAD
    # The tail columns copy the last real channel, so the GEMM's clamped tail
    # store writes that channel's own value back onto itself (idempotent).
    cos = tl.minimum(co, C_OUT - 1)
    vol = K_D * K_H * K_W
    ci = k // vol
    kr = k - ci * vol
    kd = kr // (K_H * K_W)
    kr = kr - kd * (K_H * K_W)
    kh = kr // K_W
    kw = kr - kh * K_W
    ok = k < K_TOT
    # Clamp the input-channel coordinate to its logical extent (not to
    # ``numel() - 1``) so strided weight views keep valid addresses; rows past
    # ``K_TOT`` are zeroed through ``ok``.  See the im2col kernel for why the
    # load itself is unmasked.
    cic = tl.minimum(ci, C_IN - 1)
    addr = cos * W_SCO + cic * W_SCI + kd * W_SKD + kh * W_SKH + kw * W_SKW
    v = tl.load(w_ptr + addr)
    v = tl.where(ok, v, 0.0)
    tl.store(wp_ptr + off, v.to(wp_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# 2b. bias row: W_pad[K_TOT, co] = bias[cos].  Kept as its own tiny kernel (the
# weight repack kernel above has no unused pointer parameter, which this
# backend mis-packs when a pointer arg is dead-code-eliminated).
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_bias_row_kernel(
    wp_ptr,
    b_ptr,
    B_SN,
    K_TOT,
    C_OUT,
    C_OUT_PAD,
    BLOCK: tl.constexpr,
):
    co = tl.arange(0, BLOCK)
    cos = tl.minimum(co, C_OUT - 1)
    bv = tl.load(b_ptr + cos * B_SN)
    tl.store(wp_ptr + K_TOT * C_OUT_PAD + co, bv, mask=co < C_OUT_PAD)


# ---------------------------------------------------------------------------
# 3. GEMM: out[n, co, od, oh, ow] = bias[co] + sum_k A[m, k] * B[k, co]
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_gemm_kernel(
    a_ptr,
    wp_ptr,
    o_ptr,
    K_PAD,
    C_OUT_PAD,
    C_OUT,
    DHW_OUT,
    HW_OUT,
    W_OUT,
    H_OUT,
    DO,
    OSN,
    OSC,
    OSD,
    OSH,
    OSW,
    IEEE: tl.constexpr,
    TO_TMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_w = tl.program_id(0)
    row = tl.program_id(1)
    pid_co = tl.program_id(2)

    doho = DO * H_OUT
    nb = row // doho
    rem = row - nb * doho
    od = rem // H_OUT
    oh = rem - od * H_OUT
    ow = pid_w * BLOCK_M + tl.arange(0, BLOCK_M)
    # Absolute patch row.  The last tile of a row spills into the following
    # row's patches (or the zero slack rows past the end); those lanes are
    # masked off by the store below, so the index itself is never clamped:
    # every address feeding ``tl.dot`` must stay affine in the tile indices.
    m = row * W_OUT + ow

    co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)

    acc = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float32)
    for k0 in range(0, K_PAD, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + m[:, None] * K_PAD + kk[None, :])
        b = tl.load(wp_ptr + kk[:, None] * C_OUT_PAD + co[None, :])
        if IEEE:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)

    mask = (ow < W_OUT)[:, None] & (co < C_OUT)[None, :]
    if TO_TMP:
        o_ptrs = o_ptr + m[:, None] * C_OUT + co[None, :]
    else:
        o_ptrs = (
            o_ptr
            + nb * OSN
            + co[None, :] * OSC
            + od * OSD
            + oh * OSH
            + ow[:, None] * OSW
        )
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 3b. fp64: same A/B matrices, no tl.dot (no tensor-core dot for 64-bit floats)
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_gemm_f64_kernel(
    a_ptr,
    wp_ptr,
    o_ptr,
    K_PAD,
    C_OUT_PAD,
    C_OUT,
    DHW_OUT,
    HW_OUT,
    W_OUT,
    H_OUT,
    DO,
    OSN,
    OSC,
    OSD,
    OSH,
    OSW,
    TO_TMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_w = tl.program_id(0)
    row = tl.program_id(1)
    pid_co = tl.program_id(2)

    doho = DO * H_OUT
    nb = row // doho
    rem = row - nb * doho
    od = rem // H_OUT
    oh = rem - od * H_OUT
    ow = pid_w * BLOCK_M + tl.arange(0, BLOCK_M)
    m = row * W_OUT + ow

    co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)

    acc = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float64)
    for k0 in range(0, K_PAD, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + m[:, None] * K_PAD + kk[None, :])
        b = tl.load(wp_ptr + kk[:, None] * C_OUT_PAD + co[None, :])
        acc += tl.sum(a.to(tl.float64)[:, :, None] * b.to(tl.float64)[None, :, :], 1)

    mask = (ow < W_OUT)[:, None] & (co < C_OUT)[None, :]
    if TO_TMP:
        o_ptrs = o_ptr + m[:, None] * C_OUT + co[None, :]
    else:
        o_ptrs = (
            o_ptr
            + nb * OSN
            + co[None, :] * OSC
            + od * OSD
            + oh * OSH
            + ow[:, None] * OSW
        )
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 4. destination scatter: 1-D flat read of the staging tile -> 1-D flat store
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_scatter_kernel(
    t_ptr,
    o_ptr,
    TOTAL,
    T_NUMEL,
    DHW_OUT,
    HW_OUT,
    W_OUT,
    H_OUT,
    D_OUT,
    C_OUT,
    OSN,
    OSC,
    OSD,
    OSH,
    OSW,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = off < TOTAL
    ow = off % W_OUT
    t = off // W_OUT
    oh = t % H_OUT
    t = t // H_OUT
    od = t % D_OUT
    t = t // D_OUT
    co = t % C_OUT
    nb = t // C_OUT
    m = nb * DHW_OUT + od * HW_OUT + oh * W_OUT + ow
    src = tl.minimum(m * C_OUT + co, T_NUMEL - 1)
    v = tl.load(t_ptr + src)
    dst = nb * OSN + co * OSC + od * OSD + oh * OSH + ow * OSW
    tl.store(o_ptr + dst, v, mask=ok)


# ---------------------------------------------------------------------------
# 5. constant / bias fill: the empty-contraction branch returns the broadcast
#    bias (or zero) over the output layout, filled by a device kernel rather
#    than a host-side ``zero_()`` / ``copy_()``.
# ---------------------------------------------------------------------------
@triton.jit
def _sct3d_fill_kernel(
    o_ptr,
    b_ptr,
    TOTAL,
    W_OUT,
    H_OUT,
    D_OUT,
    C_OUT,
    OSN,
    OSC,
    OSD,
    OSH,
    OSW,
    B_SN,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = off < TOTAL
    ow = off % W_OUT
    t = off // W_OUT
    oh = t % H_OUT
    t = t // H_OUT
    od = t % D_OUT
    t = t // D_OUT
    co = t % C_OUT
    nb = t // C_OUT
    if HAS_BIAS:
        v = tl.load(b_ptr + co * B_SN, mask=ok, other=0.0)
    else:
        v = tl.zeros((BLOCK,), dtype=o_ptr.dtype.element_ty)
    dst = nb * OSN + co * OSC + od * OSD + oh * OSH + ow * OSW
    tl.store(o_ptr + dst, v, mask=ok)


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------
def _pow2(value, lo, hi):
    v = lo
    while v < value and v < hi:
        v *= 2
    return min(max(lo, v), hi)


def _tiles(w_out, c_out, k_tot):
    """Pick (BLOCK_M, BLOCK_CO, BLOCK_K) for the GEMM."""
    block_m = min(_MAX_TILE, max(32, triton.next_power_of_2(w_out)))
    block_co = _pow2(c_out, 16, _MAX_TILE)
    block_k = 32 if k_tot > 16 else 16
    return block_m, block_co, block_k


def _fill_output(out, bias, N, C_OUT, D_OUT, H_OUT, W_OUT):
    """Fill ``out`` with the broadcast bias (or zero) through a device kernel."""
    total = N * C_OUT * D_OUT * H_OUT * W_OUT
    if total == 0:
        return
    o_sn, o_sc, o_sd, o_sh, o_sw = out.stride()
    has_bias = bias is not None
    b_sn = bias.stride(0) if has_bias else 0
    _sct3d_fill_kernel[(triton.cdiv(total, _PREP_BLOCK),)](
        out,
        bias if has_bias else out,
        total,
        W_OUT,
        H_OUT,
        D_OUT,
        C_OUT,
        o_sn,
        o_sc,
        o_sd,
        o_sh,
        o_sw,
        b_sn,
        HAS_BIAS=has_bias,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )


def _launch(
    inp,
    weight,
    bias,
    out,
    N,
    CIN,
    D,
    H,
    W,
    COUT,
    kernel_size,
    stride,
    padding,
    dilation,
    DO,
    HO,
    WO,
):
    KD, KH, KW = kernel_size
    SD, SH, SW = stride
    PD, PH, PW = padding
    DD, DH, DW = dilation
    dtype = inp.dtype
    if dtype == torch.float64:
        fp64 = True
    elif dtype in (torch.float32, torch.float16, torch.bfloat16):
        fp64 = False
    else:
        raise RuntimeError(f"slow_conv_transpose3d: unsupported dtype {dtype}")

    dhw_out = DO * HO * WO
    hw_out = HO * WO
    m_total = N * dhw_out
    k_tot = CIN * KD * KH * KW

    x_sn, x_sc, x_sd, x_sh, x_sw = inp.stride()
    w_sci, w_sco, w_skd, w_skh, w_skw = weight.stride()
    o_sn, o_sc, o_sd, o_sh, o_sw = out.stride()
    has_bias = bias is not None
    b_sn = bias.stride(0) if has_bias else 0

    block_m, block_co, block_k = _tiles(WO, COUT, k_tot)
    if fp64:
        block_m, block_co, block_k = 16, min(block_co, 16), 16
    # With a bias the contraction gets one extra column: A's column ``k_tot`` is
    # a constant 1.0 and W's row ``k_tot`` is the bias, so the dot accumulation
    # adds the bias exactly (single rounding) and the dot kernel has no
    # epilogue load.
    k_eff = k_tot + (1 if has_bias else 0)
    k_pad = ((k_eff + block_k - 1) // block_k) * block_k
    c_out_pad = ((COUT + block_co - 1) // block_co) * block_co

    # Patch matrix, with one tile of slack rows past the end so the
    # row-spilling tail of the GEMM's last tile stays in bounds, and rounded up
    # to whole prep tiles so the materialisation kernels can store without a
    # mask.  The slack rows are zeroed by the im2col kernel.
    a_rows = m_total + max(block_m, 16)
    a_elems = triton.cdiv(a_rows * k_pad, _PREP_BLOCK) * _PREP_BLOCK
    a_buf = torch.empty(a_elems, dtype=inp.dtype, device=inp.device)
    wp_elems = triton.cdiv(k_pad * c_out_pad, _PREP_BLOCK) * _PREP_BLOCK
    w_buf = torch.empty(wp_elems, dtype=inp.dtype, device=inp.device)

    _sct3d_im2col_kernel[(a_elems // _PREP_BLOCK,)](
        inp,
        a_buf,
        N,
        CIN,
        m_total,
        dhw_out,
        hw_out,
        WO,
        D,
        H,
        W,
        k_tot,
        x_sn,
        x_sc,
        x_sd,
        x_sh,
        x_sw,
        k_pad,
        K_D=KD,
        K_H=KH,
        K_W=KW,
        S_D=SD,
        S_H=SH,
        S_W=SW,
        P_D=PD,
        P_H=PH,
        P_W=PW,
        D_D=DD,
        D_H=DH,
        D_W=DW,
        BIAS_COL=has_bias,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )
    _sct3d_repack_w_kernel[(wp_elems // _PREP_BLOCK,)](
        weight,
        w_buf,
        CIN,
        k_tot,
        COUT,
        c_out_pad,
        w_sci,
        w_sco,
        w_skd,
        w_skh,
        w_skw,
        k_pad,
        K_D=KD,
        K_H=KH,
        K_W=KW,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )
    if has_bias:
        bias_block = max(16, triton.next_power_of_2(c_out_pad))
        _sct3d_bias_row_kernel[(1,)](
            w_buf,
            bias,
            b_sn,
            k_tot,
            COUT,
            c_out_pad,
            BLOCK=bias_block,
            num_warps=4,
        )

    grid = (triton.cdiv(WO, block_m), N * DO * HO, triton.cdiv(c_out_pad, block_co))
    direct = o_sw == 1
    gemm = _sct3d_gemm_f64_kernel if fp64 else _sct3d_gemm_kernel
    kwargs = dict(
        K_PAD=k_pad,
        C_OUT_PAD=c_out_pad,
        C_OUT=COUT,
        DHW_OUT=dhw_out,
        HW_OUT=hw_out,
        W_OUT=WO,
        H_OUT=HO,
        DO=DO,
        OSN=o_sn,
        OSC=o_sc,
        OSD=o_sd,
        OSH=o_sh,
        OSW=o_sw,
        TO_TMP=not direct,
        BLOCK_M=block_m,
        BLOCK_CO=block_co,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    if not fp64:
        kwargs["IEEE"] = dtype == torch.float32
    if direct:
        gemm[grid](a_buf, w_buf, out, **kwargs)
        return out

    tmp_numel = m_total * COUT
    tmp = torch.empty(tmp_numel, dtype=inp.dtype, device=inp.device)
    gemm[grid](a_buf, w_buf, tmp, **kwargs)
    total = N * COUT * DO * HO * WO
    _sct3d_scatter_kernel[(triton.cdiv(total, _PREP_BLOCK),)](
        tmp,
        out,
        total,
        tmp_numel,
        dhw_out,
        hw_out,
        WO,
        HO,
        DO,
        COUT,
        o_sn,
        o_sc,
        o_sd,
        o_sh,
        o_sw,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )
    return out


def slow_conv_transpose3d(
    self,
    weight,
    kernel_size=None,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    dilation=1,
    out=None,
):
    """Kunlunxin implementation of ``aten::slow_conv_transpose3d``."""
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_TRANSPOSE3D")
    inp = self
    if not torch.is_tensor(inp) or not torch.is_tensor(weight):
        raise TypeError("slow_conv_transpose3d expects tensor inputs")

    st = _impl._as_triple(stride, "stride", 1)
    pa = _impl._as_triple(padding, "padding", 0)
    op = _impl._as_triple(output_padding, "output_padding", 0)
    dl = _impl._as_triple(dilation, "dilation", 1)

    if inp.dim() not in (4, 5):
        raise RuntimeError(
            "slow_conv_transpose3d: expected 4D or 5D input, got %dD" % inp.dim()
        )
    if weight.dim() != 5:
        raise RuntimeError(
            "slow_conv_transpose3d: expected 5D weight, got %dD" % weight.dim()
        )
    if not inp.is_floating_point() or not weight.is_floating_point():
        raise RuntimeError(
            "slow_conv_transpose3d not implemented for non-floating point dtypes"
        )
    if any(s <= 0 for s in st):
        raise RuntimeError("slow_conv_transpose3d: stride must be greater than zero")
    if any(d <= 0 for d in dl):
        raise RuntimeError("slow_conv_transpose3d: dilation must be greater than zero")
    if any(p < 0 for p in pa):
        raise RuntimeError("slow_conv_transpose3d: padding must be non-negative")
    for i in range(3):
        if op[i] >= max(st[i], dl[i]):
            raise RuntimeError(
                "slow_conv_transpose3d: output padding must be smaller than either "
                "stride or dilation"
            )

    unbatched = inp.dim() == 4
    x = inp.unsqueeze(0) if unbatched else inp

    N, C_in, D_in, H_in, W_in = x.shape
    if weight.shape[0] != C_in:
        raise RuntimeError(
            "slow_conv_transpose3d: weight.shape[0] (%d) must match input channels (%d)"
            % (weight.shape[0], C_in)
        )
    kD, kH, kW = weight.shape[2], weight.shape[3], weight.shape[4]
    if kernel_size is not None:
        ks = _impl._as_triple(kernel_size, "kernel_size", 1)
        if tuple(ks) != (kD, kH, kW):
            raise RuntimeError(
                "slow_conv_transpose3d: kernel_size %s does not match weight spatial "
                "dims %s" % (tuple(ks), (kD, kH, kW))
            )
    C_out = weight.shape[1]
    if bias is not None:
        if not torch.is_tensor(bias):
            raise TypeError("slow_conv_transpose3d: bias must be a Tensor or None")
        if bias.numel() != C_out:
            raise RuntimeError(
                "slow_conv_transpose3d: bias size (%d) must match C_out (%d)"
                % (bias.numel(), C_out)
            )

    D_out = (D_in - 1) * st[0] - 2 * pa[0] + dl[0] * (kD - 1) + op[0] + 1
    H_out = (H_in - 1) * st[1] - 2 * pa[1] + dl[1] * (kH - 1) + op[1] + 1
    W_out = (W_in - 1) * st[2] - 2 * pa[2] + dl[2] * (kW - 1) + op[2] + 1

    shape = (N, C_out, D_out, H_out, W_out)
    expected = shape[1:] if unbatched else shape
    if out is not None:
        if not torch.is_tensor(out):
            raise TypeError("slow_conv_transpose3d: out must be a Tensor")
        if tuple(out.shape) != expected:
            raise RuntimeError(
                "slow_conv_transpose3d: out shape %s does not match expected %s"
                % (tuple(out.shape), expected)
            )
        # The kernels index the output through its strides (the scatter kernel
        # handles ``OSW != 1``), so a supplied out buffer is written in place
        # regardless of its layout.
        target = out.unsqueeze(0) if unbatched else out
    else:
        target = torch.empty(shape, device=x.device, dtype=x.dtype)

    P_TOTAL = D_out * H_out * W_out
    if P_TOTAL <= 0:
        # A non-positive output extent is illegal in native; leave an empty
        # tensor (no kernel launch) rather than reading a negative bound.
        if out is not None:
            return out
        target = torch.empty(
            (N, C_out) + tuple(max(v, 0) for v in (D_out, H_out, W_out)),
            device=x.device,
            dtype=x.dtype,
        )
        return target[0] if unbatched else target

    if N == 0 or C_out == 0:
        pass
    elif C_in == 0 or x.numel() == 0:
        # Empty contraction, or an empty spatial extent made non-empty by the
        # padding: the output is exactly the bias/zero fill.
        _fill_output(target, bias, N, C_out, D_out, H_out, W_out)
    else:
        _launch(
            x,
            weight,
            bias,
            target,
            N,
            C_in,
            D_in,
            H_in,
            W_in,
            C_out,
            (kD, kH, kW),
            (st[0], st[1], st[2]),
            (pa[0], pa[1], pa[2]),
            (dl[0], dl[1], dl[2]),
            D_out,
            H_out,
            W_out,
        )

    if out is not None:
        return out
    return target[0] if unbatched else target
