"""Triton implementation of nll_loss2d (negative log likelihood, 4D input).

run(self, target, weight=None, reduction=1, ignore_index=-100)

Semantics (PyTorch):
    x   : (N, C, H, W) log-probabilities
    t   : (N, H, W) integer class targets
    w   : optional (C,) class weights
    L(n,h,p) = (t != ignore) ? -w[t] * x[n, t, h, p] : 0
    reduction 0/'none' -> out[n,h,p] = L, shape (N,H,W)
    reduction 1/'mean' -> sum(L) / sum_{valid}(w[t] or 1)   (0/0 -> NaN)
    reduction 2/'sum'  -> sum(L)

All arithmetic is done in fp32, with a single cast at the store.
An autograd.Function wrapper provides the analytic gradient (a scatter of
-grad * w[t] onto the gathered channel), matching aten::nll_loss2d_backward.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# reduction == none
# ----------------------------------------------------------------------------
@triton.jit
def _nll_none_kernel(
    x_ptr,
    t_ptr,
    w_ptr,
    out_ptr,
    HW,
    C,
    ignore_index,
    HAS_WEIGHT: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW

    if I64:
        tpos = n.to(tl.int64) * HW + offs.to(tl.int64)
    else:
        tpos = n * HW + offs

    t = tl.load(t_ptr + tpos, mask=m, other=ignore_index).to(tl.int32)
    valid = m & (t != ignore_index)
    tc = tl.minimum(tl.where(valid, t, 0), C - 1)

    if I64:
        xoff = (n.to(tl.int64) * C + tc.to(tl.int64)) * HW + offs.to(tl.int64)
    else:
        xoff = (n * C + tc) * HW + offs

    xv = tl.load(x_ptr + xoff, mask=valid, other=0.0).to(tl.float32)
    if HAS_WEIGHT:
        wv = tl.load(w_ptr + tc, mask=valid, other=0.0).to(tl.float32)
        val = -xv * wv
    else:
        val = -xv
    val = tl.where(valid, val, 0.0)
    tl.store(out_ptr + tpos, val, mask=m)


# ----------------------------------------------------------------------------
# reduction == sum / mean : stage 1 (per-tile partials)
# part_ptr holds the loss partials [0, P) followed by the weight partials
# [P, 2P) so the wrapper needs a single scratch allocation.
# ----------------------------------------------------------------------------
@triton.jit
def _nll_partial_kernel(
    x_ptr,
    t_ptr,
    w_ptr,
    part_ptr,
    HW,
    C,
    ignore_index,
    GB,
    NP,
    HAS_WEIGHT: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW

    if I64:
        tpos = n.to(tl.int64) * HW + offs.to(tl.int64)
    else:
        tpos = n * HW + offs

    t = tl.load(t_ptr + tpos, mask=m, other=ignore_index).to(tl.int32)
    valid = m & (t != ignore_index)
    tc = tl.minimum(tl.where(valid, t, 0), C - 1)

    if I64:
        xoff = (n.to(tl.int64) * C + tc.to(tl.int64)) * HW + offs.to(tl.int64)
    else:
        xoff = (n * C + tc) * HW + offs

    xv = tl.load(x_ptr + xoff, mask=valid, other=0.0).to(tl.float32)
    if HAS_WEIGHT:
        wv = tl.load(w_ptr + tc, mask=valid, other=0.0).to(tl.float32)
    else:
        wv = tl.full([BLOCK], 1.0, tl.float32)

    s = tl.sum(tl.where(valid, -xv * wv, 0.0), axis=0)
    ws = tl.sum(tl.where(valid, wv, 0.0), axis=0)

    p = n * GB + pid
    tl.store(part_ptr + p, s)
    tl.store(part_ptr + NP + p, ws)


# ----------------------------------------------------------------------------
# reduction == sum / mean : stage 2 (single program finalize)
# ----------------------------------------------------------------------------
@triton.jit
def _nll_final_kernel(
    part_ptr,
    out_ptr,
    tw_ptr,
    P,
    MEAN: tl.constexpr,
    NEED_TW: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    offs = tl.arange(0, RBLOCK)
    acc_s = tl.zeros([RBLOCK], tl.float32)
    acc_w = tl.zeros([RBLOCK], tl.float32)
    for start in range(0, P, RBLOCK):
        idx = start + offs
        mm = idx < P
        acc_s += tl.load(part_ptr + idx, mask=mm, other=0.0)
        acc_w += tl.load(part_ptr + P + idx, mask=mm, other=0.0)
    s = tl.sum(acc_s, axis=0)
    if MEAN:
        ws = tl.sum(acc_w, axis=0)
        if NEED_TW:
            tl.store(tw_ptr, ws)
        tl.store(out_ptr, s / ws)
    else:
        tl.store(out_ptr, s)


# ----------------------------------------------------------------------------
# reduction == sum / mean : whole-problem single program, ONE launch.
# Only used when the position count is so small that a second launch costs more
# than the serialized work (all shapes in the 64..4096 position range).
# ----------------------------------------------------------------------------
@triton.jit
def _nll_reduce1_kernel(
    x_ptr,
    t_ptr,
    w_ptr,
    out_ptr,
    tw_ptr,
    HW,
    C,
    NB,
    ignore_index,
    HAS_WEIGHT: tl.constexpr,
    MEAN: tl.constexpr,
    NEED_TW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ar = tl.arange(0, BLOCK)
    acc_s = tl.zeros([BLOCK], tl.float32)
    acc_w = tl.zeros([BLOCK], tl.float32)
    for n in range(0, NB):
        for start in range(0, HW, BLOCK):
            offs = start + ar
            m = offs < HW
            tpos = n * HW + offs
            t = tl.load(t_ptr + tpos, mask=m, other=ignore_index).to(tl.int32)
            valid = m & (t != ignore_index)
            tc = tl.minimum(tl.where(valid, t, 0), C - 1)
            xoff = (n * C + tc) * HW + offs
            xv = tl.load(x_ptr + xoff, mask=valid, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                wv = tl.load(w_ptr + tc, mask=valid, other=0.0).to(tl.float32)
            else:
                wv = tl.full([BLOCK], 1.0, tl.float32)
            acc_s += tl.where(valid, -xv * wv, 0.0)
            acc_w += tl.where(valid, wv, 0.0)
    s = tl.sum(acc_s, axis=0)
    if MEAN:
        ws = tl.sum(acc_w, axis=0)
        if NEED_TW:
            tl.store(tw_ptr, ws)
        tl.store(out_ptr, s / ws)
    else:
        tl.store(out_ptr, s)


# ----------------------------------------------------------------------------
# backward helpers
# ----------------------------------------------------------------------------
@triton.jit
def _zero_kernel(p_ptr, n, I64: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(p_ptr + offs, tl.zeros([BLOCK], tl.float32), mask=offs < n)


@triton.jit
def _nll_bwd_kernel(
    g_ptr,
    t_ptr,
    w_ptr,
    tw_ptr,
    dx_ptr,
    HW,
    C,
    ignore_index,
    HAS_WEIGHT: tl.constexpr,
    NONE_RED: tl.constexpr,
    MEAN: tl.constexpr,
    I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW

    if I64:
        tpos = n.to(tl.int64) * HW + offs.to(tl.int64)
    else:
        tpos = n * HW + offs

    t = tl.load(t_ptr + tpos, mask=m, other=ignore_index).to(tl.int32)
    valid = m & (t != ignore_index)
    tc = tl.minimum(tl.where(valid, t, 0), C - 1)

    if NONE_RED:
        g = tl.load(g_ptr + tpos, mask=valid, other=0.0).to(tl.float32)
    else:
        g = tl.load(g_ptr).to(tl.float32)
        if MEAN:
            g = g / tl.load(tw_ptr).to(tl.float32)

    if HAS_WEIGHT:
        wv = tl.load(w_ptr + tc, mask=valid, other=0.0).to(tl.float32)
        val = -(g * wv)
    else:
        val = -g

    if I64:
        doff = (n.to(tl.int64) * C + tc.to(tl.int64)) * HW + offs.to(tl.int64)
    else:
        doff = (n * C + tc) * HW + offs
    tl.store(dx_ptr + doff, val, mask=valid)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
_RED_MAP = {"none": 0, "mean": 1, "sum": 2}

_NAMES = ("self", "target", "weight", "reduction", "ignore_index")


def _norm_reduction(r):
    if isinstance(r, str):
        key = r.lower()
        if key in _RED_MAP:
            return _RED_MAP[key]
        return int(key)
    try:
        return int(r)
    except Exception:
        return int(r.value)


def _pick_block(hw):
    if hw >= 1024:
        return 1024
    b = 32
    while b < hw:
        b *= 2
    return b


# Above this many (batch * spatial) positions a second launch is cheaper than
# serializing the whole reduction inside one program.
_SMALL_POS = 4096


def _bind(args, kwargs):
    vals = {}
    for i, v in enumerate(args):
        if i < len(_NAMES):
            vals[_NAMES[i]] = v
        else:
            break
    for k, v in kwargs.items():
        if k in ("input", "x"):
            k = "self"
        vals[k] = v
    return vals


def _fwd(x, target, weight, red, ignore_index):
    """Returns (out, total_weight_or_None)."""
    N = int(x.shape[0])
    C = int(x.shape[1])
    total = int(x.numel())
    hw = total // (N * C) if (N * C) > 0 else 0

    dtype = x.dtype
    device = x.device
    has_weight = weight is not None
    i64 = total >= 2147483647
    warg = weight if has_weight else x

    if red == 0:
        out = torch.empty(target.shape, dtype=dtype, device=device)
        if hw > 0 and N > 0:
            BLOCK = _pick_block(hw)
            grid = (triton.cdiv(hw, BLOCK), N)
            _nll_none_kernel[grid](
                x,
                target,
                warg,
                out,
                hw,
                C,
                ignore_index,
                HAS_WEIGHT=has_weight,
                I64=i64,
                BLOCK=BLOCK,
                num_warps=4,
            )
        return out, None

    mean = red == 1
    out = torch.empty((), dtype=dtype, device=device)
    need_tw = mean and bool(x.requires_grad or (has_weight and weight.requires_grad))
    if need_tw:
        tw = torch.empty((), dtype=torch.float32, device=device)
    else:
        tw = out
    mpos = N * hw
    if mpos == 0:
        _nll_final_kernel[(1,)](
            out,
            out,
            tw,
            0,
            MEAN=mean,
            NEED_TW=need_tw,
            RBLOCK=1024,
            num_warps=4,
        )
    elif mpos <= _SMALL_POS:
        # one program, one launch: cheaper than two launches at this size
        BLOCK = _pick_block(hw)
        _nll_reduce1_kernel[(1,)](
            x,
            target,
            warg,
            out,
            tw,
            hw,
            C,
            N,
            ignore_index,
            HAS_WEIGHT=has_weight,
            MEAN=mean,
            NEED_TW=need_tw,
            BLOCK=BLOCK,
            num_warps=BLOCK // 32 if BLOCK < 128 else 4,
        )
    else:
        BLOCK = _pick_block(hw)
        gb = -(-hw // BLOCK)
        npart = gb * N
        part = torch.empty(npart + npart, dtype=torch.float32, device=device)
        _nll_partial_kernel[(gb, N)](
            x,
            target,
            warg,
            part,
            hw,
            C,
            ignore_index,
            gb,
            npart,
            HAS_WEIGHT=has_weight,
            I64=i64,
            BLOCK=BLOCK,
            num_warps=4,
        )
        _nll_final_kernel[(1,)](
            part,
            out,
            tw,
            npart,
            MEAN=mean,
            NEED_TW=need_tw,
            RBLOCK=1024,
            num_warps=4,
        )
    return out, tw


class _NLL2dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target, weight, red, ignore_index):
        out, tw = _fwd(x, target, weight, red, ignore_index)
        ctx.save_for_backward(target)
        ctx.weight = weight
        ctx.tw = tw
        ctx.red = red
        ctx.ignore_index = ignore_index
        ctx.x_shape = tuple(x.shape)
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        ctx.i64 = int(x.numel()) >= 2147483647
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (target,) = ctx.saved_tensors
        weight = ctx.weight
        red = ctx.red
        shape = ctx.x_shape
        N = int(shape[0])
        C = int(shape[1])
        total = 1
        for s in shape:
            total *= int(s)
        hw = total // (N * C) if (N * C) > 0 else 0
        i64 = ctx.i64
        device = ctx.x_device
        dtype = ctx.x_dtype

        dx = torch.empty(shape, dtype=dtype, device=device)
        if total > 0:
            zblock = 2048
            _zero_kernel[(triton.cdiv(total, zblock),)](
                dx, total, I64=i64, BLOCK=zblock, num_warps=4
            )
        if hw > 0 and N > 0:
            has_weight = weight is not None
            warg = weight if has_weight else dx
            tw = ctx.tw
            if tw is None:
                tw = dx
            if grad_out.dim() == 0:
                g_out = grad_out.contiguous()
            else:
                g_out = grad_out
            BLOCK = _pick_block(hw)
            _nll_bwd_kernel[(triton.cdiv(hw, BLOCK), N)](
                g_out,
                target,
                warg,
                tw,
                dx,
                hw,
                C,
                ctx.ignore_index,
                HAS_WEIGHT=has_weight,
                NONE_RED=(red == 0),
                MEAN=(red == 1),
                I64=i64,
                BLOCK=BLOCK,
                num_warps=4,
            )
        return dx, None, None, None, None


def nll_loss2d(
    self=None, target=None, weight=None, reduction=1, ignore_index=-100, **kw
):
    logger.debug("GEMS_MTHREADS NLL_LOSS2D")
    if self is None:
        self = kw.get("input", kw.get("x"))
    red = reduction
    if red.__class__ is not int:
        red = _norm_reduction(red)
    if ignore_index is None:
        ignore_index = -2147483647

    if self.requires_grad or (weight is not None and weight.requires_grad):
        return _NLL2dFn.apply(self, target, weight, red, ignore_index)
    out, _tw = _fwd(self, target, weight, red, ignore_index)
    return out
