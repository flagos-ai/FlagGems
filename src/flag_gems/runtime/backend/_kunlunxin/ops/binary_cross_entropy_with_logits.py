import logging

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Kunlunxin backend-local binary_cross_entropy_with_logits.
#
# Perf evidence (harness/solution/performance/binary_cross_entropy_with_logits_xpu3_20260817.md):
#  1. pointwise_dynamic 1D codegen uses a 512-lane tile: measured ~22 GB/s.
#     A single-tile-per-CTA copy at BLOCK=16384 reaches ~1.6 TB/s (torch
#     native copy: 1.85 TB/s).  Per-CTA dynamic `range` loops collapse to
#     ~4 GB/s (gm2lm cannot pipeline loads across dynamic loop iterations);
#     `tl.static_range` unrolling keeps the DMA path fast (~11 ms for the
#     full elementwise+reduce of 2^28 fp16, vs ~840 ms with the dynamic
#     loop).  So: static-unrolled kernels, BLOCK=16384, U=4-16.
#  2. The elementwise formula evaluates log(1+exp(-|x|)) once per element
#     (one exp + one log) instead of computing both branches; the other
#     branch is recovered exactly by identity log(1+e^x) = x + log(1+e^-x).
#     (2-exp + 2-log variant measured identical: the memory path, not the
#     transcendental count, is the wall on this backend.)
#  3. reduction=mean/sum no longer routes through the single-CTA mean kernel
#     (BLOCK up to 65536, one CTA -> tens-of-ms for 1e7+ elements).  A
#     two-stage fp32 split reduction (static-unrolled parallel partials +
#     tiny fold) is used and the pointwise tensor is never materialized.
# ---------------------------------------------------------------------------

# tl.sum safety cap on this backend is 8192 (no buffer) / 32768 (with
# buffer_size_limit=2048).  BLOCK=16384 + buffer_size_limit fulfils it.
_RED_BLOCK = 16384
_RED_U = 4
_FLAT_BLOCK = 2048
_FLAT_U = 8


def _flat_cfg(N):
    grid = max(1, triton.cdiv(N, _FLAT_BLOCK * _FLAT_U))
    return _FLAT_BLOCK, _FLAT_U, grid


def _need_mask(N, blk, u):
    return (N % (blk * u)) != 0


# ---------------------------- elementwise helpers ---------------------------


@triton.jit
def _bce_loss(xv, yv):
    # stable single-exp: log(1+e^-|x|) + max(x,0) - x*y
    return tl.log(1.0 + tl.exp(-tl.abs(xv))) + tl.maximum(xv, 0.0) - xv * yv


@triton.jit
def _bce_pos_weight_loss(xv, yv, pv):
    log_e = tl.log(1.0 + tl.exp(-tl.abs(xv)))
    neg_log = tl.where(xv >= 0, log_e, -xv + log_e)  # log(1+e^-x)
    pos_log = tl.where(xv >= 0, xv + log_e, log_e)  # log(1+e^x)
    x_pos = yv * pv * neg_log + (1.0 - yv) * (xv + neg_log)
    x_neg = yv * (-pv * xv + pv * pos_log) + (1.0 - yv) * pos_log
    return tl.where(xv >= 0.0, x_pos, x_neg)


# -------------------- fused reduction kernels (static-unroll) ---------------


@triton.jit
def _bce_reduce_kernel(
    x, y, mid, N, BLOCK: tl.constexpr, U: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
        acc += _bce_loss(xv, yv)
    tl.store(mid + pid, tl.sum(acc))


@triton.jit
def _bce_weight_reduce_kernel(
    x, y, w, mid, N, BLOCK: tl.constexpr, U: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(w + idx, mask=m, other=0.0).to(tl.float32)
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            wv = tl.load(w + idx).to(tl.float32)
        acc += _bce_loss(xv, yv) * wv
    tl.store(mid + pid, tl.sum(acc))


@triton.jit
def _bce_pos_weight_reduce_kernel(
    x, y, pw, mid, N, BLOCK: tl.constexpr, U: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            pv = tl.load(pw + idx, mask=m, other=0.0).to(tl.float32)
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            pv = tl.load(pw + idx).to(tl.float32)
        acc += _bce_pos_weight_loss(xv, yv, pv)
    tl.store(mid + pid, tl.sum(acc))


@triton.jit
def _bce_weight_pos_weight_reduce_kernel(
    x,
    y,
    w,
    pw,
    mid,
    N,
    BLOCK: tl.constexpr,
    U: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(w + idx, mask=m, other=0.0).to(tl.float32)
            pv = tl.load(pw + idx, mask=m, other=0.0).to(tl.float32)
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            wv = tl.load(w + idx).to(tl.float32)
            pv = tl.load(pw + idx).to(tl.float32)
        acc += _bce_pos_weight_loss(xv, yv, pv) * wv
    tl.store(mid + pid, tl.sum(acc))


# -------------------- flat pointwise kernels (reduction=0) -------------------
@triton.jit
def _bce_flat_kernel(
    x, y, out, N, BLOCK: tl.constexpr, U: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(out + idx, _bce_loss(xv, yv).to(out.dtype.element_ty), mask=m)
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            tl.store(out + idx, _bce_loss(xv, yv).to(out.dtype.element_ty))


@triton.jit
def _bce_weight_flat_kernel(
    x, y, w, out, N, BLOCK: tl.constexpr, U: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(w + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(
                out + idx, (_bce_loss(xv, yv) * wv).to(out.dtype.element_ty), mask=m
            )
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            wv = tl.load(w + idx).to(tl.float32)
            tl.store(out + idx, (_bce_loss(xv, yv) * wv).to(out.dtype.element_ty))


@triton.jit
def _bce_pos_weight_flat_kernel(
    x, y, pw, out, N, BLOCK: tl.constexpr, U: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            pv = tl.load(pw + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(
                out + idx,
                _bce_pos_weight_loss(xv, yv, pv).to(out.dtype.element_ty),
                mask=m,
            )
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            pv = tl.load(pw + idx).to(tl.float32)
            tl.store(
                out + idx, _bce_pos_weight_loss(xv, yv, pv).to(out.dtype.element_ty)
            )


@triton.jit
def _bce_weight_pos_weight_flat_kernel(
    x,
    y,
    w,
    pw,
    out,
    N,
    BLOCK: tl.constexpr,
    U: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK * U
    for i in tl.static_range(U):
        idx = base + i * BLOCK + tl.arange(0, BLOCK)
        if NEED_MASK:
            m = idx < N
            xv = tl.load(x + idx, mask=m, other=0.0).to(tl.float32)
            yv = tl.load(y + idx, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(w + idx, mask=m, other=0.0).to(tl.float32)
            pv = tl.load(pw + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(
                out + idx,
                (_bce_pos_weight_loss(xv, yv, pv) * wv).to(out.dtype.element_ty),
                mask=m,
            )
        else:
            xv = tl.load(x + idx).to(tl.float32)
            yv = tl.load(y + idx).to(tl.float32)
            wv = tl.load(w + idx).to(tl.float32)
            pv = tl.load(pw + idx).to(tl.float32)
            tl.store(
                out + idx,
                (_bce_pos_weight_loss(xv, yv, pv) * wv).to(out.dtype.element_ty),
            )


# ------------------ pointwise_dynamic fallback (non-contiguous) -------------


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _bce_kernel(x, y):
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    return tl.where(
        x_f32 >= 0,
        x_f32 - x_f32 * y_f32 + tl.log(1.0 + tl.exp(-x_f32)),
        tl.log(1.0 + tl.exp(x_f32)) - x_f32 * y_f32,
    )


@pointwise_dynamic(is_tensor=[True, True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _bce_weight_kernel(x, y, weight):
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    w_f32 = weight.to(tl.float32)
    loss = tl.where(
        x_f32 >= 0,
        x_f32 - x_f32 * y_f32 + tl.log(1.0 + tl.exp(-x_f32)),
        tl.log(1.0 + tl.exp(x_f32)) - x_f32 * y_f32,
    )
    return loss * w_f32


@pointwise_dynamic(is_tensor=[True, True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _bce_pos_weight_kernel(x, y, pos_weight):
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    pw_f32 = pos_weight.to(tl.float32)
    log_1p_exp_neg_x = tl.log(1.0 + tl.exp(-x_f32))
    log_1p_exp_x = tl.log(1.0 + tl.exp(x_f32))
    x_pos = y_f32 * pw_f32 * log_1p_exp_neg_x + (1.0 - y_f32) * (
        x_f32 + log_1p_exp_neg_x
    )
    x_neg = (
        y_f32 * (-pw_f32 * x_f32 + pw_f32 * log_1p_exp_x) + (1.0 - y_f32) * log_1p_exp_x
    )
    return tl.where(x_f32 >= 0, x_pos, x_neg)


@pointwise_dynamic(
    is_tensor=[True, True, True, True], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def _bce_weight_pos_weight_kernel(x, y, weight, pos_weight):
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    w_f32 = weight.to(tl.float32)
    pw_f32 = pos_weight.to(tl.float32)
    log_1p_exp_neg_x = tl.log(1.0 + tl.exp(-x_f32))
    log_1p_exp_x = tl.log(1.0 + tl.exp(x_f32))
    x_pos = y_f32 * pw_f32 * log_1p_exp_neg_x + (1.0 - y_f32) * (
        x_f32 + log_1p_exp_neg_x
    )
    x_neg = (
        y_f32 * (-pw_f32 * x_f32 + pw_f32 * log_1p_exp_x) + (1.0 - y_f32) * log_1p_exp_x
    )
    loss = tl.where(x_f32 >= 0, x_pos, x_neg)
    return loss * w_f32


# --------------------------------- wrapper ----------------------------------

# Small tensors go through the generic path: masked bulk tiles (other=0) are
# silently not honored on this backend for tiny N (verified in isolation), so
# the small region keeps the long-proven pointwise_dynamic + mean/sum path.
_SMALL_N = 16384
_BULK_BLOCK = 16384


def _bce_forward_kunlunxin(self, target, weight=None, pos_weight=None, reduction=1):
    logger.debug("GEMS_KUNLUNXIN BINARY_CROSS_ENTROPY_WITH_LOGITS")
    has_w = weight is not None
    has_pw = pos_weight is not None
    wargs = []
    if has_w:
        wargs.append(weight)
    if has_pw:
        wargs.append(pos_weight)

    use_flat = (
        self.is_contiguous()
        and target.is_contiguous()
        and all(wgt.is_contiguous() for wgt in wargs)
    )
    N = self.numel()

    if not use_flat or N == 0 or N <= _SMALL_N:
        # fallback: pointwise_dynamic handles arbitrary layouts/strides;
        # small tensors keep the proven generic path.
        if has_w and has_pw:
            out = _bce_weight_pos_weight_kernel(self, target, weight, pos_weight)
        elif has_w:
            out = _bce_weight_kernel(self, target, weight)
        elif has_pw:
            out = _bce_pos_weight_kernel(self, target, pos_weight)
        else:
            out = _bce_kernel(self, target)

        if reduction == 2:
            if N == 0:
                return torch.zeros((), dtype=self.dtype, device=self.device)
            flat = out.to(torch.float32).reshape(-1)
            chunk_size = 65536
            full_chunks = flat.numel() // chunk_size
            if full_chunks:
                total = (
                    flat[: full_chunks * chunk_size]
                    .reshape(full_chunks, chunk_size)
                    .sum(dim=1)
                    .sum()
                )
            else:
                total = torch.zeros((), dtype=torch.float32, device=flat.device)
            if full_chunks * chunk_size < flat.numel():
                total = total + flat[full_chunks * chunk_size :].sum()
            return total.to(self.dtype)
        if reduction == 1:
            if N == 0:
                return torch.full(
                    (), float("nan"), dtype=self.dtype, device=self.device
                )
            return out.mean()
        return out

    # ---- fast path: contiguous inputs ----
    if reduction == 0:
        blk, u, grid = _flat_cfg(N)
        need_mask = _need_mask(N, blk, u)
        out = torch.empty_like(self)
        with torch_device_fn.device(self.device):
            if has_w and has_pw:
                _bce_weight_pos_weight_flat_kernel[(grid,)](
                    self,
                    target,
                    weight,
                    pos_weight,
                    out,
                    N,
                    BLOCK=blk,
                    U=u,
                    NEED_MASK=need_mask,
                )
            elif has_w:
                _bce_weight_flat_kernel[(grid,)](
                    self,
                    target,
                    weight,
                    out,
                    N,
                    BLOCK=blk,
                    U=u,
                    NEED_MASK=need_mask,
                )
            elif has_pw:
                _bce_pos_weight_flat_kernel[(grid,)](
                    self,
                    target,
                    pos_weight,
                    out,
                    N,
                    BLOCK=blk,
                    U=u,
                    NEED_MASK=need_mask,
                )
            else:
                _bce_flat_kernel[(grid,)](
                    self,
                    target,
                    out,
                    N,
                    BLOCK=blk,
                    U=u,
                    NEED_MASK=need_mask,
                )
        return out

    # mean (1) / sum (2): fused fp32 split reduction.
    # Masked loads (other=0) silently miscompile on this backend for several
    # tail geometries (device-wide status 700), so the reduce runs UNMASKED
    # over a zero-padded copy: pad elements (x=0, y=0, w=1, pw=0) contribute
    # exactly log(2) each, subtracted from the total afterwards.
    pad = (-N) % _BULK_BLOCK
    if pad:
        inp = torch.zeros(N + pad, dtype=self.dtype, device=self.device)
        targ = torch.zeros(N + pad, dtype=target.dtype, device=self.device)
        # gem copy_ override is slow on this backend; _copy_from is not
        # overridden and reaches the native copy engine.
        torch.ops.aten._copy_from(self.reshape(-1), inp[:N], False)
        torch.ops.aten._copy_from(target.reshape(-1), targ[:N], False)
        if has_w:
            rn = torch.ones(N + pad, dtype=weight.dtype, device=self.device)
            torch.ops.aten._copy_from(weight.reshape(-1), rn[:N], False)
        else:
            rn = None
        if has_pw:
            pwz = torch.zeros(N + pad, dtype=pos_weight.dtype, device=self.device)
            torch.ops.aten._copy_from(pos_weight.reshape(-1), pwz[:N], False)
        else:
            pwz = None
        total_n = N + pad
    else:
        inp, targ = self, target
        rn, pwz = weight, pos_weight
        total_n = N
    grid = (total_n // _BULK_BLOCK,)
    mid = torch.empty((grid[0],), dtype=torch.float32, device=self.device)
    with torch_device_fn.device(self.device):
        if has_w and has_pw:
            _bce_weight_pos_weight_reduce_kernel[grid](
                inp,
                targ,
                rn,
                pwz,
                mid,
                total_n,
                BLOCK=_BULK_BLOCK,
                U=1,
                NEED_MASK=False,
                buffer_size_limit=2048,
            )
        elif has_w:
            _bce_weight_reduce_kernel[grid](
                inp,
                targ,
                rn,
                mid,
                total_n,
                BLOCK=_BULK_BLOCK,
                U=1,
                NEED_MASK=False,
                buffer_size_limit=2048,
            )
        elif has_pw:
            _bce_pos_weight_reduce_kernel[grid](
                inp,
                targ,
                pwz,
                mid,
                total_n,
                BLOCK=_BULK_BLOCK,
                U=1,
                NEED_MASK=False,
                buffer_size_limit=2048,
            )
        else:
            _bce_reduce_kernel[grid](
                inp,
                targ,
                mid,
                total_n,
                BLOCK=_BULK_BLOCK,
                U=1,
                NEED_MASK=False,
                buffer_size_limit=2048,
            )

    total = mid.sum() - pad * 0.6931471805599453
    if reduction == 2:
        return total.to(self.dtype)
    return (total / N).to(self.dtype)


@triton.jit
def _bce_backward_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


@triton.jit
def _bce_round_dtype(x, IS_BF16: tl.constexpr, IS_FP16: tl.constexpr):
    # ATen's composite backward (FunctionsManual.cpp) rounds every elementwise
    # intermediate to the io dtype. The shared Gems kernel reproduces that with
    # `x.to(dtype).to(tl.float32)` casts, but the XPU Triton compiler folds the
    # bf16 round-trip away, so bf16 silently computes in pure f32 there (one to
    # two bf16 ULP away from ATen). bf16 therefore uses explicit
    # round-to-nearest-even bit arithmetic; the f16 round-trip is preserved and
    # keeps its cast form.
    if IS_BF16:
        u = x.to(tl.int32, bitcast=True)
        u = u + (0x7FFF + ((u >> 16) & 1))
        u = u & -65536
        x = u.to(tl.float32, bitcast=True)
    elif IS_FP16:
        x = x.to(tl.float16).to(tl.float32)
    return x


@triton.jit
def _bce_backward_kernel(
    X,
    T,
    W,
    P,
    G,
    DX,
    DT,
    N,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    TS: tl.constexpr,
    WS: tl.constexpr,
    PS: tl.constexpr,
    GS: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_P: tl.constexpr,
    REDUCTION: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_T: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x0 = tl.load(X + _bce_backward_offset(i, SHAPE, XS), i < N, other=0)
    t0 = tl.load(T + _bce_backward_offset(i, SHAPE, TS), i < N, other=0)
    x, target = x0.to(tl.float32), t0.to(tl.float32)
    if REDUCTION == 0:
        grad = tl.load(G + _bce_backward_offset(i, SHAPE, GS), i < N, other=0).to(
            tl.float32
        )
    else:
        grad = tl.load(G).to(tl.float32)
    if HAS_W:
        weight = tl.load(W + _bce_backward_offset(i, SHAPE, WS), i < N, other=0).to(
            tl.float32
        )
    if HAS_P:
        positive = tl.load(P + _bce_backward_offset(i, SHAPE, PS), i < N, other=0).to(
            tl.float32
        )
    if NEED_X:
        sigmoid = _bce_round_dtype(
            tl_extra_shim.div_rn(1.0, 1.0 + tl_extra_shim.exp(-x)), IS_BF16, IS_FP16
        )
        if HAS_P:
            t = _bce_round_dtype(positive * target, IS_BF16, IS_FP16)
            a = _bce_round_dtype(t + 1.0, IS_BF16, IS_FP16)
            a = _bce_round_dtype(a - target, IS_BF16, IS_FP16)
            a = _bce_round_dtype(a * sigmoid, IS_BF16, IS_FP16)
            dx = _bce_round_dtype(a - t, IS_BF16, IS_FP16)
        else:
            dx = _bce_round_dtype(sigmoid - target, IS_BF16, IS_FP16)
        dx = _bce_round_dtype(dx * grad, IS_BF16, IS_FP16)
        if HAS_W:
            dx = _bce_round_dtype(dx * weight, IS_BF16, IS_FP16)
        if REDUCTION == 1:
            dx = dx / N
        tl.store(DX + i, dx, i < N)
    if NEED_T:
        if HAS_P:
            log_term = tl_extra_shim.log1p(tl_extra_shim.exp(-tl.abs(x)))
            log_s = _bce_round_dtype(-tl.maximum(-x, 0.0) - log_term, IS_BF16, IS_FP16)
            log_not_s = _bce_round_dtype(
                -tl.maximum(x, 0.0) - log_term, IS_BF16, IS_FP16
            )
            weighted = _bce_round_dtype(positive * log_s, IS_BF16, IS_FP16)
            dt = _bce_round_dtype(log_not_s - weighted, IS_BF16, IS_FP16)
            dt = _bce_round_dtype(dt * grad, IS_BF16, IS_FP16)
        else:
            dt = _bce_round_dtype(-x * grad, IS_BF16, IS_FP16)
        if HAS_W:
            dt = _bce_round_dtype(dt * weight, IS_BF16, IS_FP16)
        if REDUCTION == 1:
            dt = dt / N
        tl.store(DT + i, dt, i < N)


@triton.jit
def _bce_backward_flat_kernel(
    X,
    T,
    W,
    P,
    G,
    DX,
    DT,
    N,
    INV_N,
    HAS_W: tl.constexpr,
    HAS_P: tl.constexpr,
    REDUCTION: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_T: tl.constexpr,
    FOLD_N: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP16: tl.constexpr,
    BLOCK: tl.constexpr,
    U: tl.constexpr,
):
    # Contiguous tile-aligned path: flat offsets, no masks. Masked bulk loads
    # are unreliable on this backend for some tail geometries, so the caller
    # only selects this kernel when N is a multiple of BLOCK * U.
    #
    # When FOLD_N is set (reduction=mean, N a power of two, no weight) the mean
    # divisor is folded into the upstream gradient. Scaling by 2^-k is exact, so
    # round(x * g / 2^k) == round(x * g) / 2^k and the per-element division and
    # its rounding boundary are both preserved.
    base = tl.program_id(0) * BLOCK * U
    for u in tl.static_range(U):
        i = base + u * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + i).to(tl.float32)
        target = tl.load(T + i).to(tl.float32)
        if REDUCTION == 0:
            grad = tl.load(G + i).to(tl.float32)
        else:
            grad = tl.load(G).to(tl.float32)
        if FOLD_N:
            grad = grad * INV_N
        if HAS_W:
            weight = tl.load(W + i).to(tl.float32)
        if HAS_P:
            positive = tl.load(P + i).to(tl.float32)
        if NEED_X:
            sigmoid = _bce_round_dtype(1.0 / (1.0 + tl.exp(-x)), IS_BF16, IS_FP16)
            if HAS_P:
                t = _bce_round_dtype(positive * target, IS_BF16, IS_FP16)
                a = _bce_round_dtype(t + 1.0, IS_BF16, IS_FP16)
                a = _bce_round_dtype(a - target, IS_BF16, IS_FP16)
                a = _bce_round_dtype(a * sigmoid, IS_BF16, IS_FP16)
                dx = _bce_round_dtype(a - t, IS_BF16, IS_FP16)
            else:
                dx = _bce_round_dtype(sigmoid - target, IS_BF16, IS_FP16)
            if FOLD_N:
                dx = dx * grad
            else:
                dx = _bce_round_dtype(dx * grad, IS_BF16, IS_FP16)
                if HAS_W:
                    dx = _bce_round_dtype(dx * weight, IS_BF16, IS_FP16)
                if REDUCTION == 1:
                    dx = dx / N
            tl.store(DX + i, dx)
        if NEED_T:
            if HAS_P:
                log_term = tl_extra_shim.log1p(tl_extra_shim.exp(-tl.abs(x)))
                log_s = _bce_round_dtype(
                    -tl.maximum(-x, 0.0) - log_term, IS_BF16, IS_FP16
                )
                log_not_s = _bce_round_dtype(
                    -tl.maximum(x, 0.0) - log_term, IS_BF16, IS_FP16
                )
                weighted = _bce_round_dtype(positive * log_s, IS_BF16, IS_FP16)
                dt = _bce_round_dtype(log_not_s - weighted, IS_BF16, IS_FP16)
                if FOLD_N:
                    dt = dt * grad
                else:
                    dt = _bce_round_dtype(dt * grad, IS_BF16, IS_FP16)
            else:
                dt = (
                    -x * grad
                    if FOLD_N
                    else _bce_round_dtype(-x * grad, IS_BF16, IS_FP16)
                )
            if not FOLD_N:
                if HAS_W:
                    dt = _bce_round_dtype(dt * weight, IS_BF16, IS_FP16)
                if REDUCTION == 1:
                    dt = dt / N
            tl.store(DT + i, dt)


def _bce_backward_flat_cfg(n, is_fp32):
    # Tile shape measured on P800; the fp32 tile spills at 16384 lanes.
    candidates = (
        ((8192, 2), (4096, 1)) if is_fp32 else ((16384, 1), (8192, 1), (4096, 1))
    )
    for blk, u in candidates:
        if n % (blk * u) == 0:
            return blk, u
    for blk in (4096, 2048, 1024, 512):
        if n % blk == 0:
            return blk, 1
    return None


class BCEWithLogitsFunction(torch.autograd.Function):
    """Autograd wrapper around the backend-local forward.

    A bare kernel wrapper would silently drop the graph on this backend
    (``flag_gems.binary_cross_entropy_with_logits`` under ``torch.is_grad_enabled``
    returned a tensor without ``grad_fn``), so mirror the generic op's
    ``torch.autograd.Function``.
    """

    @staticmethod
    def forward(ctx, x, target, weight, pos_weight, reduction):
        ctx.save_for_backward(x, target, weight, pos_weight)
        ctx.reduction = reduction
        return _bce_forward_kunlunxin(x, target, weight, pos_weight, reduction)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, target, weight, pos_weight = ctx.saved_tensors
        dx = (
            torch.empty(x.shape, dtype=x.dtype, device=x.device)
            if ctx.needs_input_grad[0]
            else None
        )
        dt = (
            torch.empty(target.shape, dtype=target.dtype, device=target.device)
            if ctx.needs_input_grad[1]
            else None
        )

        def strides(t):
            if t is None:
                return ()
            shape = (1,) * (x.ndim - t.ndim) + tuple(t.shape)
            raw = (0,) * (x.ndim - t.ndim) + tuple(t.stride())
            return tuple(0 if n == 1 else st for n, st in zip(shape, raw))

        if x.numel():
            n = x.numel()
            cfg = (
                _bce_backward_flat_cfg(n, x.dtype == torch.float32)
                if x.is_contiguous()
                and target.is_contiguous()
                and (weight is None or (weight.is_contiguous() and weight.numel() == n))
                and (
                    pos_weight is None
                    or (pos_weight.is_contiguous() and pos_weight.numel() == n)
                )
                and (ctx.reduction != 0 or (grad.is_contiguous() and grad.numel() == n))
                else None
            )
            with torch_device_fn.device(x.device):
                if cfg is not None:
                    blk, unroll = cfg
                    fold_n = ctx.reduction == 1 and weight is None and n & (n - 1) == 0
                    _bce_backward_flat_kernel[(triton.cdiv(n, blk * unroll),)](
                        x,
                        target,
                        weight,
                        pos_weight,
                        grad,
                        dx,
                        dt,
                        n,
                        1.0 / n if fold_n else 1.0,
                        weight is not None,
                        pos_weight is not None,
                        ctx.reduction,
                        dx is not None,
                        dt is not None,
                        fold_n,
                        x.dtype == torch.bfloat16,
                        x.dtype == torch.float16,
                        blk,
                        unroll,
                        enable_fp_fusion=False,
                    )
                else:
                    _bce_backward_kernel[(triton.cdiv(n, 512),)](
                        x,
                        target,
                        weight,
                        pos_weight,
                        grad,
                        dx,
                        dt,
                        n,
                        tuple(x.shape),
                        tuple(x.stride()),
                        tuple(target.stride()),
                        strides(weight),
                        strides(pos_weight),
                        tuple(grad.stride()),
                        weight is not None,
                        pos_weight is not None,
                        ctx.reduction,
                        dx is not None,
                        dt is not None,
                        x.dtype == torch.bfloat16,
                        x.dtype == torch.float16,
                        512,
                        enable_fp_fusion=False,
                    )
        return dx, dt, None, None, None


def binary_cross_entropy_with_logits(
    self, target, weight=None, pos_weight=None, reduction=1
):
    logger.debug("GEMS_KUNLUNXIN BINARY_CROSS_ENTROPY_WITH_LOGITS")
    if self.shape != target.shape:
        raise ValueError("Target size must be the same as input size")
    if torch.is_grad_enabled():
        for parameter in (weight, pos_weight):
            if parameter is not None and parameter.requires_grad:
                raise RuntimeError(
                    "binary_cross_entropy_with_logits is not differentiable with respect to weight or pos_weight"
                )
        if self.requires_grad or target.requires_grad:
            return BCEWithLogitsFunction.apply(
                self, target, weight, pos_weight, reduction
            )
    return _bce_forward_kunlunxin(self, target, weight, pos_weight, reduction)
