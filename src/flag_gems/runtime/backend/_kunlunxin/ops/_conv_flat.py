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
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_PAD_BLOCK = 1024
_PACK_BLOCK = 1024
_CROP_BLOCK = 4096


@libentry(cache_binding=True)
@triton.jit
def _pad_input_kernel(
    src_ptr,
    dst_ptr,
    total,
    N,
    C,
    D,
    H,
    W,
    DP,
    HP,
    WP,
    PD,
    PH,
    PW,
    s_n,
    s_c,
    s_d,
    s_h,
    BLOCK: tl.constexpr,
):
    """Zero-pad a contiguous NCDHW/NCHW input into a contiguous padded buffer.

    The destination is allocated with a tail padded to ``BLOCK`` so the store is
    unmasked; every index is clamped before the load and the validity mask is
    applied with ``tl.where`` (masked loads are unreliable on this backend).
    """
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < total
    w = idx % WP
    q = idx // WP
    h = q % HP
    q = q // HP
    d = q % DP
    q = q // DP
    c = q % C
    n = q // C
    sw = w - PW
    sh = h - PH
    sd = d - PD
    valid = m & (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H) & (sd >= 0) & (sd < D)
    swc = tl.minimum(tl.maximum(sw, 0), W - 1)
    shc = tl.minimum(tl.maximum(sh, 0), H - 1)
    sdc = tl.minimum(tl.maximum(sd, 0), D - 1)
    nc = tl.minimum(tl.maximum(n, 0), N - 1)
    cc = tl.minimum(tl.maximum(c, 0), C - 1)
    off = nc * s_n + cc * s_c + sdc * s_d + shc * s_h + swc
    v = tl.load(src_ptr + off)
    v = tl.where(valid, v, 0.0)
    tl.store(dst_ptr + idx, v)


@libentry(cache_binding=True)
@triton.jit
def _pack_weight_kernel(
    w_ptr,
    out_ptr,
    total,
    COUT,
    CPG,
    CPG_PAD,
    NTAPS,
    S0,
    S1,
    S2,
    S3,
    S4,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack OIHW weight into (cout, ntaps * cpg_pad) with zero-padded channels."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < total
    ci = idx % CPG_PAD
    q = idx // CPG_PAD
    tap = q % NTAPS
    oc = q // NTAPS
    kd = tap // (KH * KW)
    rem = tap % (KH * KW)
    kh = rem // KW
    kw = rem % KW
    ci_ok = ci < CPG
    cic = tl.minimum(ci, CPG - 1)
    occ = tl.minimum(oc, COUT - 1)
    off = occ * S0 + cic * S1 + kd * S2 + kh * S3 + kw * S4
    v = tl.load(w_ptr + off)
    v = tl.where(m & ci_ok, v, 0.0)
    tl.store(out_ptr + idx, v)


@libentry(cache_binding=True)
@triton.jit
def _crop3d_kernel(
    src_ptr,
    dst_ptr,
    total,
    N,
    S0,
    S1,
    S2,
    S3,
    COUT: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < total
    ow = idx % OW
    q = idx // OW
    oh = q % OH
    q = q // OH
    od = q % OD
    q = q // OD
    oc = q % COUT
    nc = q // COUT
    owc = tl.minimum(ow, OW - 1)
    ohc = tl.minimum(oh, OH - 1)
    odc = tl.minimum(od, OD - 1)
    occ = tl.minimum(tl.maximum(oc, 0), COUT - 1)
    ncc = tl.minimum(tl.maximum(nc, 0), N - 1)
    off = ncc * S0 + occ * S1 + odc * S2 + ohc * S3 + owc
    v = tl.load(src_ptr + off)
    v = tl.where(m, v, 0.0)
    tl.store(dst_ptr + idx, v)


def _flat_padded_buffer(total, block, shape, device, dtype):
    padded = ((total + block - 1) // block) * block
    buf = torch.empty(padded, device=device, dtype=dtype)
    return buf, buf[:total].view(shape)


@libentry(cache_binding=True)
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


@libentry(cache_binding=True)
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


@libentry(cache_binding=True)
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
    safe = tl.minimum(idx, total - 1)
    k = safe % ksize
    q = safe // ksize
    ic = q % cin
    oc = q // cin
    val = tl.load(w_ptr + oc * ksize + k)
    val = tl.where(m & (oc == ic), val, 0.0)
    tl.store(out_ptr + idx, val)


_PLANS = {}

# Shape plans are pure functions of the call metadata and are always safe to
# cache.  Derived device buffers (the padded input and the packed weight) are
# cached on the source tensor with strict invalidation:
#   * never under inference mode (its tensors do not bump version counters);
#   * never while another TensorImpl shares the source storage (a view or an
#     independently created alias can be written in place without bumping this
#     tensor's version counter; `_storage_Use_Count` is 2 for a lone tensor);
#   * keyed on data pointer, version, shape, stride, dtype, device and storage
#     identity, and holding a strong reference so the pointer cannot be reused.
_CACHE_MAX = 8
_WEIGHT_CACHE = {}
_PAD_CACHE = {}
_STORAGE_USE_COUNT = getattr(torch._C, "_storage_Use_Count", None)


def _cacheable_tensor(t):
    if _STORAGE_USE_COUNT is None:
        return False
    try:
        # Inference-mode tensors do not track version counters, so their
        # version cannot invalidate a cached derived buffer.
        if t.is_inference() or torch._C.is_inference_mode_enabled():
            return False
        storage = t.untyped_storage()
        return _STORAGE_USE_COUNT(storage._cdata) == 2
    except Exception:
        return False


def _drop_stale(cache, data_ptr):
    for k in [k for k in cache if k[1][0] == data_ptr]:
        cache.pop(k, None)


def _tensor_key(t):
    return (
        t.data_ptr(),
        t._version,
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device.index,
        t.untyped_storage()._cdata,
    )


def _cached(cache, t, extra, build):
    if not _cacheable_tensor(t):
        _drop_stale(cache, t.data_ptr())
        return build()
    key = (extra, _tensor_key(t))
    ent = cache.get(key)
    if ent is not None and ent[0] is t and ent[1] == t._version:
        return ent[2]
    val = build()
    if len(cache) >= _CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = (t, t._version, val)
    return val


def _get_wflat(weight, w_view, nd, kernel, cp, is_dw, cout, cin):
    ntaps = 1
    for k in kernel:
        ntaps *= k
    cpg = weight.shape[1]
    if not is_dw and ntaps == 1 and cp == cpg and weight.is_contiguous():
        return w_view().view(cout, cpg)

    def build():
        wv = w_view()
        if is_dw:
            wd = _dense_depthwise(wv, kernel, cout, cin)
            return _build_wflat(wd, nd, kernel, cp)
        return _build_wflat(wv, nd, kernel, cp)

    return _cached(
        _WEIGHT_CACHE, weight, ("wflat", nd, kernel, cp, is_dw, cout, cin), build
    )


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
    ntaps = 1
    for k in kernel:
        ntaps *= k
    if nd == 2:
        KD, KH, KW = 1, kernel[0], kernel[1]
        s0, s1 = w.stride(0), w.stride(1)
        s2 = 0
        s3, s4 = w.stride(2), w.stride(3)
    else:
        KD, KH, KW = kernel
        s0, s1, s2, s3, s4 = w.stride()
    total = cout * ntaps * cpg_pad
    buf, out = _flat_padded_buffer(
        total, _PACK_BLOCK, (cout, ntaps * cpg_pad), w.device, w.dtype
    )
    _pack_weight_kernel[(buf.numel() // _PACK_BLOCK,)](
        w,
        buf,
        total,
        cout,
        cpg,
        cpg_pad,
        ntaps,
        s0,
        s1,
        s2,
        s3,
        s4,
        KD=KD,
        KH=KH,
        KW=KW,
        BLOCK=_PACK_BLOCK,
    )
    return out


def _dense_depthwise(w, kernel, cout, cin):
    ksize = 1
    for k in kernel:
        ksize *= k
    total = cout * cin * ksize
    buf, wd = _flat_padded_buffer(
        total, _PACK_BLOCK, (cout, cin, *kernel), w.device, w.dtype
    )
    dense_depthwise_weight_kernel[(buf.numel() // _PACK_BLOCK,)](
        w, buf, total, cin, ksize, BLOCK=_PACK_BLOCK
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


def _fast_conv_1d(x3, w3, bias, padding, dilation, cfg):
    if x3.ndim != 3 or w3.ndim != 3:
        return None
    n, cin = x3.shape[0], x3.shape[1]
    cout, cpg = w3.shape[0], w3.shape[1]
    if cin != cpg:
        return None
    if x3.stride(2) != 1 or w3.stride(2) != 1:
        return None
    L = x3.shape[2]
    PW = padding
    DW = dilation
    KW = w3.shape[2]
    out_w = L + 2 * PW - DW * (KW - 1)
    if out_w <= 0:
        return None
    key = (
        "1dm",
        tuple(x3.shape),
        x3.dtype,
        tuple(w3.shape),
        PW,
        DW,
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
    wflat = _get_wflat(w3, lambda: w3.unsqueeze(2), 2, (1, KW), cpg, False, cout, cpg)
    x = x3.unsqueeze(2)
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
    """Zero-pad ``x`` on the device with a Triton copy kernel."""
    if x.ndim == 4:
        w_l, w_r, h_l, h_r, c_l, c_r = pad_tuple
        n, c, h, w = x.shape
        wp = w + w_l + w_r
        hp = h + h_l + h_r
        cp = c + c_l + c_r
        total = n * cp * hp * wp
        buf, out = _flat_padded_buffer(
            total, _PAD_BLOCK, (n, cp, hp, wp), x.device, x.dtype
        )
        _pad_input_kernel[(buf.numel() // _PAD_BLOCK,)](
            x,
            buf,
            total,
            n,
            c,
            1,
            h,
            w,
            1,
            hp,
            wp,
            0,
            h_l,
            w_l,
            x.stride(0),
            x.stride(1),
            0,
            x.stride(2),
            BLOCK=_PAD_BLOCK,
        )
        return out
    w_l, w_r, h_l, h_r, d_l, d_r, c_l, c_r = pad_tuple
    n, c, d, h, w = x.shape
    wp = w + w_l + w_r
    hp = h + h_l + h_r
    dp = d + d_l + d_r
    cp = c + c_l + c_r
    total = n * cp * dp * hp * wp
    buf, out = _flat_padded_buffer(
        total, _PAD_BLOCK, (n, cp, dp, hp, wp), x.device, x.dtype
    )
    _pad_input_kernel[(buf.numel() // _PAD_BLOCK,)](
        x,
        buf,
        total,
        n,
        c,
        d,
        h,
        w,
        dp,
        hp,
        wp,
        d_l,
        h_l,
        w_l,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        BLOCK=_PAD_BLOCK,
    )
    return out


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
    is_dw = False
    if groups > 1:
        if groups == cin and cpg == 1 and opg == 1 and cin <= 64:
            is_dw = True
            cpg = cin
        else:
            return None
    if nd == 1:
        # Try the unpadded masked 1-D path for dtypes where masked loads are
        # exact on this backend (fp16/fp32; bf16 masked dot loads corrupt lanes).
        if (
            not is_dw
            and stride[0] == 1
            and input.dtype in (torch.float16, torch.float32)
        ):
            out = _fast_conv_1d(input, weight, bias, padding[0], dilation[0], cfg or {})
            if out is not None:
                return out.squeeze(2)
        if cfg is not None and ("BK" in cfg or "BN" in cfg):
            return None
        # bf16 / unsupported 1d configs use the padded grid path below
        in_shape = (input.shape[0], input.shape[1], 1, input.shape[2])
        w_shape = (weight.shape[0], weight.shape[1], 1, weight.shape[2])
        kernel = (1, weight.shape[2])
        padding = (0,) + tuple(padding)
        dilation = (1,) + tuple(dilation)
        nd = 2
        squeeze = True
    else:
        in_shape = tuple(input.shape)
        w_shape = tuple(weight.shape)
        kernel = tuple(weight.shape[2:])
        squeeze = False
    out_sp = tuple(
        i + 2 * p - d * (k - 1)
        for i, k, p, d in zip(in_shape[2:], kernel, padding, dilation)
    )
    if min(out_sp) <= 0:
        return None
    c = dict(cfg or {})
    c["in_sp"] = tuple(in_shape[2:])
    bias_flag = bias is not None
    key = (
        in_shape,
        input.dtype,
        w_shape,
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
        H, W = in_shape[2], in_shape[3]
        PH, PW = padding
        pad_tuple = (PW, win - PW - W, PH, plan["Hpad"] - PH - H, 0, cp - cin)
    else:
        D, Hh, Ww = in_shape[2], in_shape[3], in_shape[4]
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
        xp = input if input.ndim == nd + 2 else input.unsqueeze(2)
    else:

        def build_pad():
            xv = input if input.ndim == nd + 2 else input.unsqueeze(2)
            return _get_padded_input(xv, pad_tuple)

        xp = _cached(_PAD_CACHE, input, ("pad", pad_tuple, nd), build_pad)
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

    def w_view():
        return weight if weight.ndim == nd + 2 else weight.unsqueeze(2)

    wflat = _get_wflat(weight, w_view, nd, kernel, cp, is_dw, cout, cin)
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
        # The padded output row stride (win) is wider than the result width;
        # a device-side strided->contiguous copy is the fast layout change here
        # (the generic contiguous/copy_ path reaches the TLE row transfer).
        y = y_int[:, :, :, : plan["out_w"]].contiguous()
        return y.squeeze(2) if squeeze else y
    OW = plan["out_w"]
    OH = plan["out_h"]
    OD = plan["out_d"]
    total = n * cout * OD * OH * OW
    buf, y = _flat_padded_buffer(
        total, _CROP_BLOCK, (n, cout, OD, OH, OW), input.device, input.dtype
    )
    _crop3d_kernel[(buf.numel() // _CROP_BLOCK,)](
        y_int,
        buf,
        total,
        n,
        y_int.stride(0),
        y_int.stride(1),
        y_int.stride(2),
        y_int.stride(3),
        COUT=cout,
        OD=OD,
        OH=OH,
        OW=OW,
        BLOCK=_CROP_BLOCK,
    )
    return y
