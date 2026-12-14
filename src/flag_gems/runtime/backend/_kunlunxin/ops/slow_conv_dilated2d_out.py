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

"""Kunlunxin override of ``slow_conv_dilated2d`` / ``slow_conv_dilated2d.out``.

Why this override exists
------------------------
The generic implementation is an implicit-GEMM whose ``A`` operand is a
*2-D gather*: the ``tl.load`` address of the ``(m, k)`` tile varies in both
axes (``m`` selects the output pixel through ``oh/ow``, ``k`` selects
``ci/kh/kw``) and several of those strides are products of the two tile
index vectors.  On this backend that address form is mis-lowered -- the
outer-axis contribution is dropped for some lanes, or the launch faults with
``status=700`` (illegal memory access).  Measured on the probe matrix in
``harness/solution/slow_conv_dilated2d_out/probes/p1_gather_dot.py``:
a 2-D gather whose inner (contraction) axis has a stride other than one is
inexact for both fp16 and fp32, while **1-D gathers/scatters are exact** and
a maskless affine 2-D load (row-major, inner stride one) feeding ``tl.dot``
is exact for fp16/bf16/fp32.

Shape of the replacement
------------------------
1. ``_scd2d_im2col_kernel`` materialises the patch matrix ``A`` of shape
   ``(M, K_PAD)`` (``M = N * H_out * W_out``, ``K_PAD`` the padded
   ``C_in * kH * kW``) with a **flat 1-D gather**: every element computes its
   own offset and stores into a contiguous 1-D location.  Out-of-range taps
   are clamped to keep the load in bounds and then zeroed, so no masked load
   is needed.
2. ``_scd2d_repack_w_kernel`` rearranges the weight into a row-major
   ``(K_PAD, C_out_pad)`` matrix with zeroed tap rows, so the GEMM's ``B``
   operand is affine too.  The ``c_out`` tail columns replicate the last real
   column so the tail store below is idempotent.
3. ``_scd2d_gemm_kernel`` is a plain ``tl.dot`` GEMM over ``A @ B``.  One
   program owns a single output row ``(n, oh)`` and a tile of ``ow``; both dot
   operands are loaded with row-major strides ``(K_PAD, 1)`` / ``(C_out_pad,
   1)`` and **no masks**, and the result is stored straight into the
   destination using its own strides (``OSC``/``OSW``), which stay affine in
   ``(c_out, ow)`` for contiguous, channels-last and transposed layouts
   alike.  Tail lanes clamp their ``ow``/``c_out`` index, which repeats the
   last valid element's address *and* value, so the duplicate stores are
   idempotent.

The bias is folded into the contraction as one augmented `K` column: A's
column ``k_tot`` is a constant 1.0 (``_scd2d_im2col_kernel``) and W_pad's row
``k_tot`` is the bias (``_scd2d_bias_row_kernel``), so the dot adds it with a
single rounding and the dot kernel carries no epilogue load.  Keeping the bias
out of the dot kernel matters on this backend: a bias epilogue in a bf16 dot
kernel mis-lowers (``status=700``, measured: bf16+bias faults, while bf16
without bias and fp16/fp32 with bias all pass), and an unused pointer
parameter (as the bias would be when disabled) corrupts the backend's scalar
argument packing.

fp64 has no tensor-core ``tl.dot`` in Triton, so it takes the same ``A``/``B``
matrices through a 3-D broadcast multiply-and-sum (correctness path only).
"""

import importlib
import logging
import sys

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Host-side helpers (argument normalisation / validation) are shared with the
# generic implementation; importing the module keeps these helpers from being
# mistaken for specialised operators by the vendor op registrar.
_impl = importlib.import_module("flag_gems.ops.slow_conv_dilated2d")

# Flat tile used by the two materialisation kernels (elements per program).
_PREP_BLOCK = 1024

# Largest per-program dot tiles: 64 x 64 fp32 accumulators keep the register
# pressure sane for the 4-warp programs used below.
_MAX_TILE = 64


# ---------------------------------------------------------------------------
# 1. patch matrix: A[m, k] = x[ci(k), ih(m, k), iw(m, k)] (1-D flat gather)
# ---------------------------------------------------------------------------
@triton.jit
def _scd2d_im2col_kernel(
    x_ptr,
    a_ptr,
    XNUMEL,
    M_TOTAL,
    HW_OUT,
    W_OUT,
    H,
    W,
    K_TOT,
    XSN,
    XSC,
    XSH,
    XSW,
    K_PAD,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    BIAS_COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off // K_PAD
    k = off - m * K_PAD
    nb = m // HW_OUT
    r = m - nb * HW_OUT
    oh = r // W_OUT
    ow = r - oh * W_OUT
    ci = k // (K_H * K_W)
    kr = k - ci * (K_H * K_W)
    kh = kr // K_W
    kw = kr - kh * K_W
    ih = oh * S_H - P_H + kh * D_H
    iw = ow * S_W - P_W + kw * D_W
    ok = (m < M_TOTAL) & (k < K_TOT) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    # Clamp instead of masking: the address is always in bounds, the value is
    # discarded for every lane whose tap was out of range.
    ihc = tl.minimum(tl.maximum(ih, 0), H - 1)
    iwc = tl.minimum(tl.maximum(iw, 0), W - 1)
    addr = nb * XSN + ci * XSC + ihc * XSH + iwc * XSW
    addr = tl.minimum(tl.maximum(addr, 0), XNUMEL - 1)
    v = tl.load(x_ptr + addr)
    v = tl.where(ok, v, 0.0)
    if BIAS_COL:
        # Column ``K_TOT`` of the patch matrix is a constant 1.0 on valid rows
        # so the GEMM's contraction picks up the bias from the weight matrix's
        # augmented row.  This keeps the bias out of the dot kernel's epilogue.
        v = tl.where((k == K_TOT) & (m < M_TOTAL), 1.0, v)
    tl.store(a_ptr + off, v.to(a_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# 2. weight repack: W_pad[k, co] = weight[cos, ci(k), kh(k), kw(k)]
# ---------------------------------------------------------------------------
@triton.jit
def _scd2d_repack_w_kernel(
    w_ptr,
    wp_ptr,
    WNUMEL,
    K_TOT,
    C_OUT,
    C_OUT_PAD,
    W_SN,
    W_SC,
    W_SKH,
    W_SKW,
    K_PAD,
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
    ci = k // (K_H * K_W)
    kr = k - ci * (K_H * K_W)
    kh = kr // K_W
    kw = kr - kh * K_W
    ok = k < K_TOT
    addr = cos * W_SN + ci * W_SC + kh * W_SKH + kw * W_SKW
    addr = tl.minimum(tl.maximum(addr, 0), WNUMEL - 1)
    v = tl.load(w_ptr + addr)
    v = tl.where(ok, v, 0.0)
    tl.store(wp_ptr + off, v.to(wp_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# 2b. bias row: W_pad[K_TOT, co] = bias[co] (augmented contraction column)
# ---------------------------------------------------------------------------
@triton.jit
def _scd2d_bias_row_kernel(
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
# 3. GEMM: out[n, co, oh, ow] = bias[co] + sum_k A[m(n, oh, ow), k] * B[k, co]
# ---------------------------------------------------------------------------
@triton.jit
def _scd2d_gemm_kernel(
    a_ptr,
    wp_ptr,
    o_ptr,
    K_PAD,
    C_OUT_PAD,
    C_OUT,
    HW_OUT,
    W_OUT,
    H_OUT,
    OSN,
    OSC,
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

    nb = row // H_OUT
    oh = row - nb * H_OUT
    ow = pid_w * BLOCK_M + tl.arange(0, BLOCK_M)
    # Absolute patch row.  The last tile of a row spills into the following
    # row's patches (or the zero slack rows past the end); those lanes are
    # masked off by the store below, so the index itself is never clamped:
    # every address that feeds ``tl.dot`` has to stay an affine function of
    # the tile indices (a clamped index is mis-lowered by this backend).
    m = nb * HW_OUT + oh * W_OUT + ow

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
        # Row-major staging tile; a 1-D scatter kernel moves it into the
        # caller's destination afterwards.  Used whenever the destination's
        # inner stride is not one, because a masked store with a non-unit
        # inner stride is mis-lowered here.
        o_ptrs = o_ptr + m[:, None] * C_OUT + co[None, :]
    else:
        o_ptrs = o_ptr + nb * OSN + co[None, :] * OSC + oh * OSH + ow[:, None] * OSW
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 3b. fp64: same A/B matrices, no tl.dot (no tensor-core dot for 64-bit floats)
# ---------------------------------------------------------------------------
@triton.jit
def _scd2d_gemm_f64_kernel(
    a_ptr,
    wp_ptr,
    o_ptr,
    K_PAD,
    C_OUT_PAD,
    C_OUT,
    HW_OUT,
    W_OUT,
    H_OUT,
    OSN,
    OSC,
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

    nb = row // H_OUT
    oh = row - nb * H_OUT
    ow = pid_w * BLOCK_M + tl.arange(0, BLOCK_M)
    m = nb * HW_OUT + oh * W_OUT + ow

    co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)

    acc = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float64)
    for k0 in range(0, K_PAD, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + m[:, None] * K_PAD + kk[None, :])
        b = tl.load(wp_ptr + kk[:, None] * C_OUT_PAD + co[None, :])
        acc += tl.sum(a.to(tl.float64)[:, :, None] * b.to(tl.float64)[None, :, :], 1)

    mask = (ow < W_OUT)[:, None] & (co < C_OUT)[None, :]
    if TO_TMP:
        # Row-major staging tile; a 1-D scatter kernel moves it into the
        # caller's destination afterwards.  Used whenever the destination's
        # inner stride is not one, because a masked store with a non-unit
        # inner stride is mis-lowered here.
        o_ptrs = o_ptr + m[:, None] * C_OUT + co[None, :]
    else:
        o_ptrs = o_ptr + nb * OSN + co[None, :] * OSC + oh * OSH + ow[:, None] * OSW
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 4. destination scatter: 1-D flat read of the staging tile -> 1-D flat store
# ---------------------------------------------------------------------------
@triton.jit
def _scd2d_scatter_kernel(
    t_ptr,
    o_ptr,
    TOTAL,
    T_NUMEL,
    HW_OUT,
    W_OUT,
    H_OUT,
    C_OUT,
    OSN,
    OSC,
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
    co = t % C_OUT
    nb = t // C_OUT
    m = nb * HW_OUT + oh * W_OUT + ow
    # Clamp the flat index so the tail lanes of the last block stay in bounds;
    # their store is masked off.
    src = tl.minimum(m * C_OUT + co, T_NUMEL - 1)
    v = tl.load(t_ptr + src)
    dst = nb * OSN + co * OSC + oh * OSH + ow * OSW
    tl.store(o_ptr + dst, v, mask=ok)


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------
def _tiles(w_out, c_out, k_tot):
    """Pick (BLOCK_M, BLOCK_CO, BLOCK_K) for the GEMM."""
    # 32 is the smallest row tile measured to work for the dot engine here.
    block_m = min(_MAX_TILE, max(32, triton.next_power_of_2(w_out)))
    block_co = _impl._pow2(c_out, 16, _MAX_TILE)
    block_k = 32 if k_tot > 16 else 16
    return block_m, block_co, block_k


def _launch(x, weight, bias, out, dims):
    k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w, h_out, w_out, _unbatched = dims
    n, c_in, h, w = x.shape
    c_out = weight.shape[0]
    hw_out = h_out * w_out
    m_total = n * hw_out
    k_tot = c_in * k_h * k_w

    x_sn, x_sc, x_sh, x_sw = x.stride()
    w_sn, w_sc, w_skh, w_skw = weight.stride()
    o_sn, o_sc, o_sh, o_sw = out.stride()
    has_bias = bias is not None
    b_sn = bias.stride(0) if has_bias else 0

    is_f64 = x.dtype == torch.float64
    block_m, block_co, block_k = _tiles(w_out, c_out, k_tot)
    if is_f64:
        block_m, block_co, block_k = 16, min(block_co, 16), 16
    # With a bias the contraction gets one extra column: A's column ``k_tot`` is
    # a constant 1.0 and W's row ``k_tot`` is the bias, so the dot accumulation
    # adds the bias exactly (single rounding) and the dot kernel has no
    # epilogue load.  Bias inside a bf16 dot kernel mis-lowers here.
    k_eff = k_tot + (1 if has_bias else 0)
    k_pad = ((k_eff + block_k - 1) // block_k) * block_k
    c_out_pad = ((c_out + block_co - 1) // block_co) * block_co

    # Patch matrix, allocated flat with one tile of slack rows past the end so
    # the row-spilling tail of the GEMM's last tile stays in bounds, and
    # rounded up to whole prep tiles so the materialisation kernels can store
    # without a mask.  The slack rows are zeroed by the im2col kernel.
    a_rows = m_total + max(block_m, 16)
    a_elems = triton.cdiv(a_rows * k_pad, _PREP_BLOCK) * _PREP_BLOCK
    a_buf = torch.empty(a_elems, dtype=x.dtype, device=x.device)
    wp_elems = triton.cdiv(k_pad * c_out_pad, _PREP_BLOCK) * _PREP_BLOCK
    w_buf = torch.empty(wp_elems, dtype=x.dtype, device=x.device)

    _scd2d_im2col_kernel[(a_elems // _PREP_BLOCK,)](
        x,
        a_buf,
        x.numel(),
        m_total,
        hw_out,
        w_out,
        h,
        w,
        k_tot,
        x_sn,
        x_sc,
        x_sh,
        x_sw,
        k_pad,
        K_H=k_h,
        K_W=k_w,
        S_H=s_h,
        S_W=s_w,
        P_H=p_h,
        P_W=p_w,
        D_H=d_h,
        D_W=d_w,
        BIAS_COL=has_bias,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )
    _scd2d_repack_w_kernel[(wp_elems // _PREP_BLOCK,)](
        weight,
        w_buf,
        weight.numel(),
        k_tot,
        c_out,
        c_out_pad,
        w_sn,
        w_sc,
        w_skh,
        w_skw,
        k_pad,
        K_H=k_h,
        K_W=k_w,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )
    if has_bias:
        bias_block = max(16, triton.next_power_of_2(c_out_pad))
        _scd2d_bias_row_kernel[(1,)](
            w_buf,
            bias,
            b_sn,
            k_tot,
            c_out,
            c_out_pad,
            BLOCK=bias_block,
            num_warps=4,
        )

    grid = (triton.cdiv(w_out, block_m), n * h_out, triton.cdiv(c_out_pad, block_co))
    # A destination whose inner stride is not one (e.g. a transposed buffer)
    # goes through the row-major staging tile and the 1-D scatter kernel; a
    # masked store with a non-unit inner stride is mis-lowered here.
    direct = o_sw == 1
    gemm = _scd2d_gemm_f64_kernel if is_f64 else _scd2d_gemm_kernel
    kwargs = dict(
        K_PAD=k_pad,
        C_OUT_PAD=c_out_pad,
        C_OUT=c_out,
        HW_OUT=hw_out,
        W_OUT=w_out,
        H_OUT=h_out,
        OSN=o_sn,
        OSC=o_sc,
        OSH=o_sh,
        OSW=o_sw,
        TO_TMP=not direct,
        BLOCK_M=block_m,
        BLOCK_CO=block_co,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    if not is_f64:
        kwargs["IEEE"] = x.dtype == torch.float32
    if direct:
        gemm[grid](a_buf, w_buf, out, **kwargs)
        return out

    tmp_numel = m_total * c_out
    tmp = torch.empty(tmp_numel, dtype=x.dtype, device=x.device)
    gemm[grid](a_buf, w_buf, tmp, **kwargs)
    total = n * c_out * h_out * w_out
    _scd2d_scatter_kernel[(triton.cdiv(total, _PREP_BLOCK),)](
        tmp,
        out,
        total,
        tmp_numel,
        hw_out,
        w_out,
        h_out,
        c_out,
        o_sn,
        o_sc,
        o_sh,
        o_sw,
        BLOCK=_PREP_BLOCK,
        num_warps=4,
    )
    return out


def _run(self, weight, kernel_size, bias, stride, padding, dilation, out):
    """Same contract as the generic ``_run`` (see its docstring)."""
    x = self
    if stride is None:
        stride = [1, 1]
    if padding is None:
        padding = [0, 0]
    if dilation is None:
        dilation = [1, 1]
    dims = _impl._validate(x, weight, kernel_size, bias, stride, padding, dilation, out)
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
    """Kunlunxin implementation of ``aten::slow_conv_dilated2d``."""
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
    """Kunlunxin implementation of ``aten::slow_conv_dilated2d.out``."""
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_DILATED2D_OUT")
    return _run(self, weight, kernel_size, bias, stride, padding, dilation, out)


# ``flag_gems.ops.<name>`` is resolved by attribute, and the generic module
# exports the generic implementations there, so mirror the registrar's global
# replacement on the ``flag_gems.ops`` namespace as well.  ``sys.modules`` is
# used instead of an import to stay clear of the import cycle during start-up.
_gems_ops = sys.modules.get("flag_gems.ops")
if _gems_ops is not None:
    setattr(_gems_ops, "slow_conv_dilated2d", slow_conv_dilated2d)
    setattr(_gems_ops, "slow_conv_dilated2d_out", slow_conv_dilated2d_out)
