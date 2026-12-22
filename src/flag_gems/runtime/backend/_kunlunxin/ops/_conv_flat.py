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

"""Flattened implicit-GEMM convolution for Kunlunxin XPUs.

The scalar-gather conv kernels in this backend run at a few GFLOP/s on this
stack, while the tuned tensor-unit ``tl.dot`` path reaches 30-140 TFLOPS.  This
module expresses stride-1 convolution as a sequence of tensor-unit GEMMs over a
zero-padded input laid out on the same spatial grid as the output.

For a tap with offset ``(kd * DD - PD, kh * DH - PH, kw * DW - PW)`` the input
address is ``m + shift`` for the flattened output position ``m``, so every
``tl.dot`` operand load is affine (the XPU backend vectorizes affine loads and
miscompiles per-lane masked/gather forms in dot operands).  A per-shape plan
chooses the padded spatial layout (width / output-height padding) so that the
GEMM N tile is a large multiple of 64 and the total padded compute stays
bounded; 1-D convolutions use an unpadded masked-load variant (the mask is a
plain interval comparison on an affine vector).  Depthwise convolution is
expressed as groups=1 with a block-diagonal dense weight.  Only shape plans are
cached; weight transforms and padded inputs are rebuilt per call so device
writes or inference-mode tensors can never reuse stale values.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .pad import constant_pad_nd

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

try:
    from ..utils.tle_copy import tle_copy as _tle_copy
except Exception:  # pragma: no cover - tle extension optional
    _tle_copy = None


@triton.jit
def fp_gemm(
    x_ptr,
    w_ptr,
    y_ptr,
    b_ptr,
    xsn,
    xsc,
    w_stride,
    ysn,
    ysc,
    ntaps,
    kblk,
    depth_step,
    sp_base,
    KW: tl.constexpr,
    KH: tl.constexpr,
    KDY: tl.constexpr,
    DW: tl.constexpr,
    DH: tl.constexpr,
    DDel: tl.constexpr,
    Win: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IEEE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_sp = tl.program_id(0)
    pid_m = tl.program_id(1)
    nc = tl.program_id(2)
    oc = pid_m * BM + tl.arange(0, BM)
    sp = sp_base + pid_sp * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_ar = tl.arange(0, BK)
    for t in range(ntaps):
        kw = t % KW
        t2 = t // KW
        kh = t2 % KH
        kd = t2 // KH
        shift = kd * DDel * depth_step + kh * DH * Win + kw * DW
        w_t = t * kblk * BK
        for kb in range(kblk):
            ci = kb * BK + k_ar
            wt = tl.load(w_ptr + (oc * w_stride)[:, None] + (w_t + ci)[None, :])
            xt = tl.load(x_ptr + nc * xsn + (ci * xsc)[:, None] + (sp + shift)[None, :])
            if IEEE:
                acc += tl.dot(wt, xt, input_precision="ieee")
            else:
                acc += tl.dot(wt, xt)
    if HAS_BIAS:
        bv = tl.load(b_ptr + oc).to(tl.float32)
        acc += bv[:, None]
    yoff = nc * ysn + (oc * ysc)[:, None] + sp[None, :]
    tl.store(y_ptr + yoff, acc.to(y_ptr.dtype.element_ty))


@triton.jit
def fp_gemm_1dm(
    x_ptr,
    w_ptr,
    y_ptr,
    b_ptr,
    xsn,
    xsc,
    w_stride,
    ysn,
    ysc,
    ntaps,
    kblk,
    KW: tl.constexpr,
    DW: tl.constexpr,
    PW: tl.constexpr,
    W_in: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IEEE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_sp = tl.program_id(0)
    pid_m = tl.program_id(1)
    nc = tl.program_id(2)
    oc = pid_m * BM + tl.arange(0, BM)
    sp = pid_sp * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_ar = tl.arange(0, BK)
    for t in range(ntaps):
        shift = t * DW - PW
        mm = (sp >= -shift) & (sp < W_in - shift)
        w_t = t * kblk * BK
        for kb in range(kblk):
            ci = kb * BK + k_ar
            wt = tl.load(w_ptr + (oc * w_stride)[:, None] + (w_t + ci)[None, :])
            xt = tl.load(
                x_ptr + nc * xsn + (ci * xsc)[:, None] + (sp + shift)[None, :],
                mask=mm[None, :],
                other=0.0,
            )
            if IEEE:
                acc += tl.dot(wt, xt, input_precision="ieee")
            else:
                acc += tl.dot(wt, xt)
    if HAS_BIAS:
        bv = tl.load(b_ptr + oc).to(tl.float32)
        acc += bv[:, None]
    yoff = nc * ysn + (oc * ysc)[:, None] + sp[None, :]
    tl.store(y_ptr + yoff, acc.to(y_ptr.dtype.element_ty))


@triton.jit
def strip_k(
    src,
    dst,
    N,
    ssn,
    ssc,
    ssd,
    ssh,
    OW: tl.constexpr,
    OH: tl.constexpr,
    OD: tl.constexpr,
    COUT: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BW + tl.arange(0, BW)
    m = off < N
    ow = off % OW
    t = off // OW
    oh = t % OH
    t = t // OH
    od = t % OD
    t = t // OD
    oc = t % COUT
    nc = t // COUT
    so = nc * ssn + oc * ssc + od * ssd + oh * ssh + ow
    v = tl.load(src + so, mask=m)
    tl.store(dst + off, v, mask=m)


@triton.jit
def dense_depthwise_weight_kernel(
    w_ptr,
    out_ptr,
    total,
    cin,
    ksize,
    BLOCK: tl.constexpr,
):
    # Build the block-diagonal dense weight (cin, cin, *kernel) from a
    # depthwise weight (cin, 1, *kernel) in one pass.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < total
    safe = tl.where(m, idx, 0)
    k = safe % ksize
    q = safe // ksize
    ic = q % cin
    oc = q // cin
    val = tl.load(w_ptr + oc * ksize + k, mask=m, other=0.0)
    val = tl.where(oc == ic, val, 0.0)
    tl.store(out_ptr + idx, val, mask=m)


_PLANS = {}


def _p2_div(n, cap):
    p = 1
    while p * 2 <= cap and n % (p * 2) == 0:
        p *= 2
    return p


def _ceil_div(a, b):
    return (a + b - 1) // b


def _np2(v):
    return 1 << max(0, (v - 1).bit_length())


def _split_tiles(S_int, max_bn):
    if S_int <= 0 or S_int % 64:
        return None
    tiles = []
    off = 0
    remaining = S_int
    bn = min(max_bn, 256)
    while remaining > 0:
        if remaining >= bn:
            nb = remaining // bn
            # leave a power-of-two tail >= 64 if the block count would not
            # exactly divide the spatial extent
            rem_tail = remaining - nb * bn
            if rem_tail != 0 and (rem_tail < 64 or rem_tail & (rem_tail - 1)):
                nb -= 1
                rem_tail = remaining - nb * bn
                if nb <= 0:
                    return None
            tiles.append((bn, nb, off))
            off += nb * bn
            remaining -= nb * bn
        else:
            if remaining < 64 or remaining & (remaining - 1):
                return None
            tiles.append((remaining, 1, off))
            off += remaining
            remaining = 0
    return tiles


def _build_wflat(w, nd, kernel, cpg_pad):
    cout, cpg = w.shape[0], w.shape[1]
    if nd == 2:
        arr = (
            w.permute(0, 2, 3, 1).contiguous().reshape(cout, kernel[0] * kernel[1], cpg)
        )
    else:
        arr = (
            w.permute(0, 2, 3, 4, 1)
            .contiguous()
            .reshape(cout, kernel[0] * kernel[1] * kernel[2], cpg)
        )
    ntaps = arr.shape[1]
    if cpg_pad == cpg:
        out = arr
    else:
        out = torch.zeros((cout, ntaps, cpg_pad), device=w.device, dtype=w.dtype)
        out[:, :, :cpg] = arr
    return out.reshape(cout, ntaps * cpg_pad).contiguous()


def _dense_depthwise(w, kernel, cout, cin):
    ksize = 1
    for k in kernel:
        ksize *= k
    wd = torch.empty((cout, cin, *kernel), device=w.device, dtype=w.dtype)
    total = cout * cin * ksize
    block = 1024
    dense_depthwise_weight_kernel[(triton.cdiv(total, block),)](
        w, wd, total, cin, ksize, BLOCK=block
    )
    return wd


def _make_plan(n, cin, cout, cpg, kernel, padding, dilation, out_sp, nd, x_dtype, cfg):
    if nd == 2:
        out_h, out_w = out_sp
        out_d = 1
        H, W = cfg["in_sp"]
        PH, PW = padding
        DH, DW = dilation
        KH, KW = kernel
        ntaps = KH * KW
        Win_min = W + 2 * PW
        Hpad_min = H + 2 * PH
    else:
        out_d, out_h, out_w = out_sp
        D, H, W = cfg["in_sp"]
        PD, PH, PW = padding
        DDel, DH, DW = dilation
        KDY, KH, KW = kernel
        ntaps = KDY * KH * KW
        Win_min = W + 2 * PW
        Hpad_min = H + 2 * PH
    cpg_pad = cfg.get("cpg_pad")
    BK = cfg.get("BK")
    if BK is None:
        if cpg < 16:
            BK = 8 if cpg <= 8 else 16
        else:
            BK = min(128, max(16, _np2(cpg)))
    if cpg_pad is None:
        cpg_pad = _ceil_div(cpg, BK) * BK
    if cpg_pad % BK:
        return None
    kblk = cpg_pad // BK
    BM = _p2_div(cout, 128)
    if cout % BM:
        return None
    real_sp = out_sp[0] * out_sp[1] if nd == 2 else out_sp[0] * out_sp[1] * out_sp[2]
    if nd == 2 and out_h == 1:
        Win = Win_min
        S_int = out_w
        BN = cfg.get("BN")
        if BN is None:
            for cand in (256, 128, 64):
                if S_int % cand == 0:
                    BN = cand
                    if (S_int // cand) * (cout // BM) * n >= 16:
                        break
        if BN is None or BN < 64 or S_int % BN:
            return None
        max_addr = (KH - 1) * DH * Win + (out_w - 1) + (KW - 1) * DW + 1
        Halloc = max(Hpad_min, _ceil_div(max_addr, Win))
        return dict(
            mode="direct2d",
            Win=Win,
            Hpad=Halloc,
            Dalloc=1,
            S_int=S_int,
            BN=BN,
            BM=BM,
            BK=BK,
            cpg_pad=cpg_pad,
            kblk=kblk,
            ntaps=ntaps,
            depth_step=0,
            KW=KW,
            KH=KH,
            KDY=1,
            DW=DW,
            DH=DH,
            DDel=1,
            out_d=1,
            out_h=out_h,
            out_w=out_w,
            Win_min=Win_min,
        )
    padding_zero = all(p == 0 for p in padding) and cpg_pad == cpg
    if cfg.get("BN"):
        BN_list = [cfg["BN"]]
    elif nd == 2:
        BN_list = [256, 128, 64]
    else:
        BN_list = [512, 256, 128, 64]
    Win_fixed = cfg.get("Win")
    Hpad_fixed = cfg.get("Hpad")
    chosen = None
    tiles_override = None
    if padding_zero and Win_fixed is None and Hpad_fixed is None and nd == 2:
        Wc = Win_min
        S_int = out_h * Wc
        for BN in BN_list:
            if BN is None or BN < 64:
                continue
            if S_int % BN == 0:
                tl = [(BN, S_int // BN, 0)]
            else:
                tl = _split_tiles(S_int, BN)
            if tl is None or any(b < 64 or nb <= 0 for b, nb, _ in tl):
                continue
            ctas = sum(nb for nb, _, _ in tl) * (cout // BM) * n
            if ctas < 8:
                continue
            chosen = (tl[0][0], 0.0, Wc, Hpad_min, S_int, ctas)
            tiles_override = tl
            break
    if chosen is None:
        for BN in BN_list:
            if BN is None or BN < 64:
                continue
            win_cands = [Win_fixed] if Win_fixed else list(range(Win_min, Win_min + 17))
            hp_cands = (
                [Hpad_fixed]
                if Hpad_fixed
                else (list(range(Hpad_min, Hpad_min + 17)) if nd == 3 else [Hpad_min])
            )
            best = None
            for Wc in win_cands:
                if Wc is None or Wc < Win_min:
                    continue
                for Hc in hp_cands:
                    if Hc is None or (nd == 3 and Hc < Hpad_min):
                        continue
                    S_int = (out_h * Wc) if nd == 2 else (out_d * Hc * Wc)
                    if S_int % BN:
                        continue
                    ctas = (S_int // BN) * (cout // BM) * n
                    if ctas < 8:
                        continue
                    waste = S_int / real_sp
                    if waste > 3.0:
                        continue
                    score = waste + (0.0 if ctas >= 32 else (32 - ctas) * 0.004)
                    if best is None or score < best[0]:
                        best = (score, Wc, Hc, S_int, ctas)
            if best is not None:
                chosen = (BN, best[0], best[1], best[2], best[3], best[4])
                break
    if chosen is None:
        return None
    BN, _score, Win, Hpad, S_int, _ctas = chosen
    if nd == 2:
        shift_max = (KH - 1) * DH * Win + (KW - 1) * DW
        max_addr = S_int - 1 + shift_max + 1
        Halloc = max(Hpad, _ceil_div(max_addr, Win))
        Dalloc = 1
        depth_step = 0
    else:
        depth_step = Hpad * Win
        shift_max = (KDY - 1) * DDel * depth_step + (KH - 1) * DH * Win + (KW - 1) * DW
        max_addr = S_int - 1 + shift_max + 1
        Dpad = cfg["in_sp"][0] + 2 * padding[0]
        Dalloc = max(Dpad, _ceil_div(max_addr, depth_step))
        Halloc = Hpad
    if tiles_override is None:
        tiles_override = [(BN, S_int // BN, 0)]
    return dict(
        mode="grid",
        Win=Win,
        Hpad=Halloc,
        Dalloc=Dalloc,
        S_int=S_int,
        BN=BN,
        BM=BM,
        BK=BK,
        cpg_pad=cpg_pad,
        kblk=kblk,
        ntaps=ntaps,
        depth_step=depth_step,
        tiles=tiles_override,
        KW=KW,
        KH=KH,
        KDY=KDY if nd == 3 else 1,
        DW=DW,
        DH=DH,
        DDel=DDel if nd == 3 else 1,
        out_d=out_d,
        out_h=out_h,
        out_w=out_w,
        Win_min=Win_min,
    )


def _fast_conv_1d(x, w, bias, padding, dilation, cfg):
    if x.ndim != 4 or w.ndim != 4:
        return None
    n, cin = x.shape[0], x.shape[1]
    cout, cpg = w.shape[0], w.shape[1]
    if cin != cpg:
        return None
    # x/w are 4-D (N, C, 1, L) views from unsqueeze
    if x.shape[2] != 1 or w.shape[2] != 1:
        return None
    if x.stride(3) != 1 or w.stride(3) != 1:
        return None
    L = x.shape[3]
    PW = padding[1]
    DW = dilation[1]
    KW = w.shape[3]
    out_w = L + 2 * PW - DW * (KW - 1)
    if out_w <= 0:
        return None
    key = (
        "1dm",
        tuple(x.shape),
        x.dtype,
        tuple(w.shape),
        tuple(padding),
        tuple(dilation),
        bias is not None,
        tuple(sorted(cfg.items())) if cfg else (),
    )
    plan = _PLANS.get(key)
    if plan is None:
        BK = cfg.get("BK")
        if BK is None:
            for cand in (128, 64, 32, 16):
                if cpg % cand == 0:
                    BK = cand
                    break
        if BK is None:
            return None
        BM = _p2_div(cout, 128)
        BN = cfg.get("BN")
        if BN is None:
            for cand in (256, 128, 64):
                if out_w % cand == 0:
                    BN = cand
                    if (out_w // cand) * n * (cout // BM) >= 16:
                        break
        if BN is None or BN < 64 or out_w % BN or cout % BM:
            return None
        plan = dict(
            BM=BM,
            BN=BN,
            BK=BK,
            kblk=cpg // BK,
            ntaps=KW,
            PW=PW,
            DW=DW,
            KW=KW,
            W_in=L,
            out_w=out_w,
            nw=cfg.get("nw", 4),
            ns=cfg.get("ns", 2),
        )
        if len(_PLANS) >= 512:
            _PLANS.pop(next(iter(_PLANS)))
        _PLANS[key] = plan
    wflat = _build_wflat(w, 2, (1, KW), cpg)
    y = torch.empty((n, cout, 1, plan["out_w"]), device=x.device, dtype=x.dtype)
    bptr = bias if bias is not None else y
    has_bias = bias is not None
    grid = (plan["out_w"] // plan["BN"], cout // plan["BM"], n)
    fp_gemm_1dm[grid](
        x,
        wflat,
        y,
        bptr,
        x.stride(0),
        x.stride(1),
        wflat.stride(0),
        y.stride(0),
        y.stride(1),
        plan["ntaps"],
        plan["kblk"],
        KW=plan["KW"],
        DW=plan["DW"],
        PW=plan["PW"],
        W_in=plan["W_in"],
        BM=plan["BM"],
        BN=plan["BN"],
        BK=plan["BK"],
        IEEE=(x.dtype == torch.float32),
        HAS_BIAS=has_bias,
        num_warps=plan["nw"],
        num_stages=plan["ns"],
    )
    return y


def _get_padded_input(x, pad_tuple):
    """Zero-pad ``x`` on the device (rebuilt per call for correctness)."""
    return constant_pad_nd(x, pad_tuple, 0.0)


def fast_conv_flat(input, weight, bias, stride, padding, dilation, groups, cfg=None):
    """Return a contiguous convolution result, or None to use the fallback."""
    nd = input.ndim - 2
    if nd not in (1, 2, 3):
        return None
    if not (input.is_cuda and weight.is_cuda):
        return None
    with torch_device_fn.device(input.device):
        return _fast_conv_flat(
            input, weight, bias, stride, padding, dilation, groups, cfg
        )


def _fast_conv_flat(input, weight, bias, stride, padding, dilation, groups, cfg=None):
    nd = input.ndim - 2
    if input.dtype not in _SUPPORTED_DTYPES or input.dtype != weight.dtype:
        return None
    if bias is not None and input.dtype != bias.dtype:
        return None
    if any(s != 1 for s in stride):
        return None
    if any(p < 0 for p in padding) or any(d <= 0 for d in dilation):
        return None
    if any(k <= 0 for k in weight.shape[2:]):
        return None
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != weight.shape[0] or not bias.is_contiguous()
    ):
        return None
    if not (input.is_contiguous() and weight.is_contiguous()):
        return None
    n, cin = input.shape[0], input.shape[1]
    cout, cpg = weight.shape[0], weight.shape[1]
    if groups <= 0 or cout % groups or cpg * groups != cin:
        return None
    opg = cout // groups
    if groups > 1:
        if groups == cin and cpg == 1 and opg == 1 and cin <= 64:
            wd = _dense_depthwise(weight, tuple(weight.shape[2:]), cout, cin)
            return _fast_conv_flat(
                input, wd, bias, stride, padding, dilation, 1, cfg
            )
        return None
    if nd == 1:
        # Try the unpadded masked 1-D path for dtypes where masked loads are
        # exact on this backend (fp16/fp32; bf16 masked dot loads corrupt lanes).
        if stride[0] == 1 and input.dtype in (torch.float16, torch.float32):
            x4 = input.unsqueeze(2)
            w4 = weight.unsqueeze(2)
            if (
                x4.shape[2] == 1
                and w4.shape[2] == 1
                and x4.stride(3) == 1
                and w4.stride(3) == 1
            ):
                out = _fast_conv_1d(
                    x4, w4, bias, (0, padding[0]), (1, dilation[0]), cfg or {}
                )
                if out is not None:
                    return out.squeeze(2)
        if cfg is not None and ("BK" in cfg or "BN" in cfg):
            return None
        # bf16 / unsupported 1d configs use the padded grid path below
        input = input.unsqueeze(2)
        weight = weight.unsqueeze(2)
        padding = (0,) + tuple(padding)
        dilation = (1,) + tuple(dilation)
        nd = 2
        squeeze = True
    else:
        squeeze = False
        nd = nd
    kernel = tuple(weight.shape[2:])
    out_sp = tuple(
        i + 2 * p - d * (k - 1)
        for i, k, p, d in zip(input.shape[2:], kernel, padding, dilation)
    )
    if min(out_sp) <= 0:
        return None
    c = dict(cfg or {})
    c["in_sp"] = tuple(input.shape[2:])
    bias_flag = bias is not None
    key = (
        tuple(input.shape),
        input.dtype,
        tuple(weight.shape),
        kernel,
        tuple(padding),
        tuple(dilation),
        cout,
        bias_flag,
        tuple(sorted((k, v) for k, v in c.items() if k != "in_sp")),
    )
    plan = _PLANS.get(key)
    if plan is None:
        plan = _make_plan(
            n, cin, cout, cpg, kernel, padding, dilation, out_sp, nd, input.dtype, c
        )
        if plan is None:
            return None
        if len(_PLANS) >= 512:
            _PLANS.pop(next(iter(_PLANS)))
        _PLANS[key] = plan
    win = plan["Win"]
    cp = plan["cpg_pad"]
    if nd == 2:
        H, W = input.shape[2], input.shape[3]
        PH, PW = padding
        pad_tuple = (PW, win - PW - W, PH, plan["Hpad"] - PH - H, 0, cp - cin)
    else:
        D, Hh, Ww = input.shape[2], input.shape[3], input.shape[4]
        PD, PH, PW = padding
        pad_tuple = (
            PW,
            win - PW - Ww,
            PH,
            plan["Hpad"] - PH - Hh,
            PD,
            plan["Dalloc"] - PD - D,
            0,
            cp - cin,
        )
    if all(v == 0 for v in pad_tuple):
        xp = input
    else:
        xp = _get_padded_input(input, pad_tuple)
    if plan["mode"] == "direct2d":
        y_store = torch.empty(
            (n, cout, 1, plan["out_w"]), device=input.device, dtype=input.dtype
        )
        y_int = None
        strip_mode = None
    else:
        if nd == 2:
            y_store = torch.empty(
                (n, cout, plan["out_h"], win), device=input.device, dtype=input.dtype
            )
        else:
            y_store = torch.empty(
                (n, cout, plan["out_d"], plan["Hpad"], win),
                device=input.device,
                dtype=input.dtype,
            )
        y_int = y_store
        if nd == 2:
            strip_mode = "torch" if win != plan["out_w"] else None
        else:
            strip_mode = "strip3d"
    wflat = _build_wflat(weight, nd, kernel, cp)
    bptr = bias if bias is not None else y_store
    has_bias = bias is not None
    for tbn, tnb, tbase in plan.get(
        "tiles", [(plan["BN"], plan["S_int"] // plan["BN"], 0)]
    ):
        grid = (tnb, cout // plan["BM"], n)
        fp_gemm[grid](
            xp,
            wflat,
            y_store,
            bptr,
            xp.stride(0),
            xp.stride(1),
            wflat.stride(0),
            y_store.stride(0),
            y_store.stride(1),
            plan["ntaps"],
            plan["kblk"],
            plan["depth_step"],
            tbase,
            KW=plan["KW"],
            KH=plan["KH"],
            KDY=plan["KDY"],
            DW=plan["DW"],
            DH=plan["DH"],
            DDel=plan["DDel"],
            Win=win,
            BM=plan["BM"],
            BN=tbn,
            BK=plan["BK"],
            IEEE=(input.dtype == torch.float32),
            HAS_BIAS=has_bias,
            num_warps=c.get("nw", 4),
            num_stages=c.get("ns", 2),
        )
    if plan["mode"] == "direct2d":
        return y_store.squeeze(2) if squeeze else y_store
    if strip_mode is None and nd == 2:
        y = y_store
        return y.squeeze(2) if squeeze else y
    if nd == 2:
        y = torch.empty(
            (n, cout, plan["out_h"], plan["out_w"]),
            device=input.device,
            dtype=input.dtype,
        )
        OW = plan["out_w"]
        y.copy_(y_int[:, :, :, :OW])
        return y.squeeze(2) if squeeze else y
    y = torch.empty(
        (n, cout, plan["out_d"], plan["out_h"], plan["out_w"]),
        device=input.device,
        dtype=input.dtype,
    )
    OW = plan["out_w"]
    OH = plan["out_h"]
    OD = plan["out_d"]
    use_custom = (
        y.numel() <= 2000000
        and not (OW & (OW - 1))
        and not (OH & (OH - 1))
        and not (OD & (OD - 1))
    )
    if use_custom:
        N = y.numel()
        strip_k[(triton.cdiv(N, 4096),)](
            y_int,
            y,
            N,
            y_int.stride(0),
            y_int.stride(1),
            y_int.stride(2),
            y_int.stride(3),
            OW=OW,
            OH=OH,
            OD=OD,
            COUT=cout,
            BW=4096,
            num_warps=4,
        )
    else:
        done = False
        if _tle_copy is not None:
            try:
                if _tle_copy(y_int[:, :, :, :OH, :OW], y):
                    done = True
            except Exception:
                done = False
        if not done:
            y.copy_(y_int[:, :, :, :OH, :OW])
    return y
