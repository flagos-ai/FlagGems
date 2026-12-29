import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.limits import get_dtype_min

from ..utils.tle_copy import tle_copy, tle_dma_available

logger = logging.getLogger(__name__)


def max_pool2d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    ceil_mode: bool = False,
) -> int:
    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1

    return output_size


@libentry()
@triton.jit
def max_pool2d_forward_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    in_stride_n,
    in_stride_c,
    in_stride_h,
    in_stride_w,
    in_c,
    in_h,
    in_w,
    out_h,
    out_w,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)
    h_block_idx = pid_hw // num_w_blocks
    w_block_idx = pid_hw % num_w_blocks
    n_idx = pid_nc // in_c
    c_idx = pid_nc % in_c

    h_out_offsets = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)

    dtype = input_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    max_val_acc = tl.full((BLOCK_H, BLOCK_W), min_val, dtype=dtype)
    max_idx_acc = tl.full((BLOCK_H, BLOCK_W), -1, dtype=tl.int32)

    input_base_ptr = input_ptr + n_idx * in_stride_n + c_idx * in_stride_c

    for kh in tl.static_range(0, kernel_h):
        for kw in tl.static_range(0, kernel_w):
            h_in = h_out_offsets[:, None] * stride_h - padding_h + kh * dilation_h
            w_in = w_out_offsets[None, :] * stride_w - padding_w + kw * dilation_w
            in_mask = (h_in >= 0) & (h_in < in_h) & (w_in >= 0) & (w_in < in_w)
            h_safe = tl.where(in_mask, h_in, 0)
            w_safe = tl.where(in_mask, w_in, 0)
            input_offset = h_safe * in_stride_h + w_safe * in_stride_w
            current_val = tl.load(
                input_base_ptr + input_offset, mask=in_mask, other=min_val
            )
            current_val = tl.where(in_mask, current_val, min_val)
            current_idx = h_safe * in_w + w_safe

            is_new_max = current_val > max_val_acc
            max_val_acc = tl.where(is_new_max, current_val, max_val_acc)
            max_idx_acc = tl.where(is_new_max & in_mask, current_idx, max_idx_acc)

    out_base_ptr = output_ptr + pid_nc * out_h * out_w
    indices_base_ptr = indices_ptr + pid_nc * out_h * out_w
    out_h_offsets = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    out_w_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)
    output_block_ptr = (
        out_base_ptr + out_h_offsets[:, None] * out_w + out_w_offsets[None, :]
    )
    indices_block_ptr = (
        indices_base_ptr + out_h_offsets[:, None] * out_w + out_w_offsets[None, :]
    )

    out_mask = (out_h_offsets[:, None] < out_h) & (out_w_offsets[None, :] < out_w)
    tl.store(output_block_ptr, max_val_acc, mask=out_mask)
    tl.store(indices_block_ptr, max_idx_acc, mask=out_mask)


@libentry()
@triton.jit
def max_pool2d_forward_flat_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    total: tl.constexpr,
    in_h: tl.constexpr,
    in_w: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    output_mask = offsets < total
    out_hw: tl.constexpr = out_h * out_w
    nc_idx = offsets // out_hw
    rem = offsets % out_hw
    oh = rem // out_w
    ow = rem % out_w
    nc_safe = tl.where(output_mask, nc_idx, 0)

    max_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    max_idx = tl.full((BLOCK,), -1, tl.int64)
    for kh in tl.static_range(kernel_h):
        for kw in tl.static_range(kernel_w):
            ih = oh * stride_h - padding_h + kh * dilation_h
            iw = ow * stride_w - padding_w + kw * dilation_w
            valid = output_mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
            ih_safe = tl.where(valid, ih, 0)
            iw_safe = tl.where(valid, iw, 0)
            input_offset = nc_safe * (in_h * in_w) + ih_safe * in_w + iw_safe
            value = tl.load(input_ptr + input_offset)
            value = tl.where(valid, value.to(tl.float32), float("-inf"))
            is_new_max = valid & (value > max_val)
            max_val = tl.where(is_new_max, value, max_val)
            max_idx = tl.where(is_new_max, ih_safe * in_w + iw_safe, max_idx)

    tl.store(output_ptr + offsets, max_val, mask=output_mask)
    tl.store(indices_ptr + offsets, max_idx, mask=output_mask)


@triton.jit
def _extract32_wide(raw, sub):
    return (((raw >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _extract16_wide(raw, sub, IS_BF16: tl.constexpr):
    # ``raw`` holds two packed 16-bit elements.  bf16 is just the high half of
    # the fp32 bit pattern, so it is rebuilt entirely in the integer domain
    # (no bf16 arithmetic/loads, which are the known miscompile hazards on
    # this backend); fp16 needs a 16-bit bitcast.
    bits = ((raw >> (16 * sub)) & 0xFFFF).to(tl.uint32)
    if IS_BF16:
        return (bits << 16).to(tl.float32, bitcast=True)
    else:
        return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@libentry()
@triton.jit
def max_pool2d_forward_wide_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    total,
    total64,
    in_h,
    in_w,
    out_h,
    out_w,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    ELEM16: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    MIS: tl.constexpr = padding_w % 2
    NLOAD: tl.constexpr = (kernel_w + MIS + 1) // 2

    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    output_mask = offsets < total
    out_hw = out_h * out_w
    nc_idx = offsets // out_hw
    rem = offsets % out_hw
    oh = rem // out_w
    ow = rem % out_w
    nc_safe = tl.where(output_mask, nc_idx, 0)
    if ELEM16:
        ptr = input_ptr.to(tl.pointer_type(tl.int32))
    else:
        ptr = input_ptr.to(tl.pointer_type(tl.int64))

    max_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    max_idx = tl.full((BLOCK,), -1, tl.int64)
    ow_base = ow * stride_w - padding_w

    for kh in tl.static_range(kernel_h):
        ih = oh * stride_h - padding_h + kh
        h_ok = (ih >= 0) & (ih < in_h)
        ih_safe = tl.where(h_ok, ih, 0)
        e0 = (nc_safe * in_h + ih_safe) * in_w + ow_base
        b0 = e0 >> 1
        for k in tl.static_range(NLOAD):
            bk = tl.minimum(tl.maximum(b0 + k, 0), total64 - 1)
            raw = tl.load(ptr + bk)
            for s in tl.static_range(kernel_w):
                if (s + MIS) // 2 != k:
                    pass
                else:
                    if ELEM16:
                        v = _extract16_wide(raw, (s + MIS) % 2, IS_BF16)
                    else:
                        v = _extract32_wide(raw, (s + MIS) % 2)
                    e = ow_base + s
                    valid = output_mask & h_ok & (e >= 0) & (e < in_w)
                    is_new = valid & (v > max_val)
                    max_val = tl.where(is_new, v, max_val)
                    max_idx = tl.where(is_new, ih_safe * in_w + e, max_idx)

    tl.store(output_ptr + offsets, max_val, mask=output_mask)
    tl.store(indices_ptr + offsets, max_idx, mask=output_mask)


@triton.jit
def _pool2d_key_pair16(w):
    """Order-preserving keys for both 16-bit elements of a pair-word.

    Each lane applies ``bits ^ (0x8000 + neg * 0x7FFF)`` independently, but
    the sign test and mask are formed for both halves at once with 32-bit
    bit ops (no cross-lane carry: the per-half mask maxes at 0xFFFF).  Positive
    patterns map above 0x8000 in bit order, negative patterns below it in
    inverted bit order, matching float ordering without any fp conversion.
    """
    s = w & 0x80008000
    t = s >> 15
    return w ^ (0x80008000 + t * 0x7FFF)


@triton.jit
def _pool2d_raw16(key):
    """Inverse of the 16-bit key mapping."""
    return tl.where(key >= 0x8000, key & 0x7FFF, key ^ 0xFFFF)


@triton.jit
def _pool2d_pick3(fl, fm, fr, has_left):
    """First-max over left/mid/right taps with strict `>` (earliest tap wins).

    Seeding with the left tap when valid removes the left update chain and
    keeps the pad column out of the comparison; ``rel`` is the -1/0/+1 column
    offset relative to the window center.  ``fr`` must already be masked to
    -inf when the right tap is outside the padded window.
    """
    v = tl.where(has_left, fl, fm)
    rel = tl.where(has_left, -1, 0)
    take_m = fm > v
    v = tl.where(take_m, fm, v)
    rel = tl.where(take_m, 0, rel)
    take_r = fr > v
    v = tl.where(take_r, fr, v)
    rel = tl.where(take_r, 1, rel)
    return v, rel


@libentry()
@triton.jit
def max_pool2d_k3s2_h16_kernel(
    xe_ptr,
    xo_ptr,
    he_pack_ptr,
    ho_pack_ptr,
    total,
    OUT_W: tl.constexpr,
    ODD_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Horizontal 3-tap pass for 16-bit dtypes using packed integer keys.

    Each tap is mapped to a monotonic 16-bit key.  The 3 horizontal
    candidates are packed as ``(key << 2) | code`` where earlier taps carry a
    larger code (left=2, mid=1, right=0), so a plain unsigned ``tl.maximum``
    tree yields the winner and its relative column offset at once.  The
    intermediate word is ``(key << 16) | code``; the vertical pass reserves
    bits 15:14 for its top/mid/bottom priority and decodes the raw value bits
    only once at the final store.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    column = offsets % OUT_W
    has_left = column > 0
    xe = xe_ptr.to(tl.pointer_type(tl.uint32))
    xo = xo_ptr.to(tl.pointer_type(tl.uint32))

    prev_e = tl.load(xe + offsets - 1, mask=mask)
    cur_e = tl.load(xe + offsets, mask=mask)
    prev_o = tl.load(xo + offsets - 1, mask=mask)
    cur_o = tl.load(xo + offsets, mask=mask)

    # even input row (2*oh)
    kpe = _pool2d_key_pair16(prev_e)
    kce = _pool2d_key_pair16(cur_e)
    kl_e = kpe >> 16
    km_e = kce & 0xFFFF
    kr_e = kce >> 16
    ce_l = tl.where(has_left, (kl_e << 2) | 2, 0)
    ce_m = (km_e << 2) | 1
    if ODD_W:
        ce_r = tl.where(column < OUT_W - 1, kr_e << 2, 0)
    else:
        ce_r = kr_e << 2
    be = tl.maximum(tl.maximum(ce_l, ce_m), ce_r)
    pe = ((be >> 2) << 16) | (be & 3)

    # odd input row (2*oh + 1)
    kpo = _pool2d_key_pair16(prev_o)
    kco = _pool2d_key_pair16(cur_o)
    kl_o = kpo >> 16
    km_o = kco & 0xFFFF
    kr_o = kco >> 16
    co_l = tl.where(has_left, (kl_o << 2) | 2, 0)
    co_m = (km_o << 2) | 1
    if ODD_W:
        co_r = tl.where(column < OUT_W - 1, kr_o << 2, 0)
    else:
        co_r = kr_o << 2
    bo = tl.maximum(tl.maximum(co_l, co_m), co_r)
    po = ((bo >> 2) << 16) | (bo & 3)

    hep = he_pack_ptr.to(tl.pointer_type(tl.uint32))
    hop = ho_pack_ptr.to(tl.pointer_type(tl.uint32))
    tl.store(hep + offsets, pe, mask=mask)
    tl.store(hop + offsets, po, mask=mask)


@libentry()
@triton.jit
def max_pool2d_k3s2_v16_kernel(
    he_pack_ptr,
    ho_pack_ptr,
    output_ptr,
    indices_ptr,
    total,
    IN_W: tl.constexpr,
    OUT_W: tl.constexpr,
    OUT_HW: tl.constexpr,
    OUT_H: tl.constexpr,
    ODD_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Vertical 3-tap pass for 16-bit packed intermediates.

    Loads three packed words, injects row priority into bits 15:14
    (top=2, mid=1, bottom=0), and reduces with two unsigned maxima.  The top
    padding row before ``ho_pack_ptr`` keeps ``offsets - OUT_W`` in bounds;
    invalid taps are zeroed before the priority OR.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    oh = (offsets % OUT_HW) // OUT_W
    column = offsets % OUT_W
    has_top = oh > 0
    he = he_pack_ptr.to(tl.pointer_type(tl.uint32))
    ho = ho_pack_ptr.to(tl.pointer_type(tl.uint32))
    top = tl.load(ho + offsets - OUT_W, mask=mask)
    mid = tl.load(he + offsets, mask=mask)
    bot = tl.load(ho + offsets, mask=mask)

    tp = tl.where(has_top, top | (2 << 14), 0)
    mp = mid | (1 << 14)
    if ODD_H:
        bp = tl.where(oh < OUT_H - 1, bot, 0)
    else:
        bp = bot
    best = tl.maximum(tl.maximum(tp, mp), bp)

    key = best >> 16
    pr = (best >> 14) & 3
    code = best & 3
    raw = _pool2d_raw16(key)

    out16 = output_ptr.to(tl.pointer_type(tl.uint16))
    tl.store(out16 + offsets, raw.to(tl.uint16), mask=mask)

    code_i = code.to(tl.int32)
    pr_i = pr.to(tl.int32)
    iw = column * 2 + 1 - code_i
    ih = oh * 2 + 1 - pr_i
    tl.store(indices_ptr + offsets, ih * IN_W + iw, mask=mask)


@libentry()
@triton.jit
def max_pool2d_k3s2_h_kernel(
    xe_ptr,
    xo_ptr,
    he_pack_ptr,
    ho_pack_ptr,
    total,
    OUT_W: tl.constexpr,
    ODD_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Horizontal 3-tap pair-view pass for fp32 (float compare/select).

    Each horizontal winner is packed into one uint64 word as
    ``(value_bits << 32) | input_column`` so the vertical pass reads half as
    many intermediate words.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    column = offsets % OUT_W
    has_left = column > 0
    xe = xe_ptr.to(tl.pointer_type(tl.uint64))
    xo = xo_ptr.to(tl.pointer_type(tl.uint64))
    he_pack = he_pack_ptr.to(tl.pointer_type(tl.uint64))
    ho_pack = ho_pack_ptr.to(tl.pointer_type(tl.uint64))

    prev_e = tl.load(xe + offsets - 1, mask=mask)
    cur_e = tl.load(xe + offsets, mask=mask)
    prev_o = tl.load(xo + offsets - 1, mask=mask)
    cur_o = tl.load(xo + offsets, mask=mask)

    le_f = (prev_e >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    me_f = (cur_e & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    re_f = (cur_e >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    lo_f = (prev_o >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    mo_f = (cur_o & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    ro_f = (cur_o >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    if ODD_W:
        has_right = column < OUT_W - 1
        re_f = tl.where(has_right, re_f, float("-inf"))
        ro_f = tl.where(has_right, ro_f, float("-inf"))

    best_e, rel_e = _pool2d_pick3(le_f, me_f, re_f, has_left)
    col_e = column * 2 + rel_e
    best_o, rel_o = _pool2d_pick3(lo_f, mo_f, ro_f, has_left)
    col_o = column * 2 + rel_o

    pe = (best_e.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | col_e.to(
        tl.uint32
    ).to(tl.uint64)
    po = (best_o.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | col_o.to(
        tl.uint32
    ).to(tl.uint64)
    tl.store(he_pack + offsets, pe, mask=mask)
    tl.store(ho_pack + offsets, po, mask=mask)


@libentry()
@triton.jit
def max_pool2d_k3s2_v_kernel(
    he_pack_ptr,
    ho_pack_ptr,
    output_ptr,
    indices_ptr,
    total,
    IN_W: tl.constexpr,
    OUT_W: tl.constexpr,
    OUT_HW: tl.constexpr,
    OUT_H: tl.constexpr,
    ODD_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Vertical 3-tap pass for fp32 over He/Ho packed horizontal winners.

    ``ho_pack_ptr`` carries one extra leading output row so the top-tap load
    ``offsets - OUT_W`` is in bounds for every lane; the padding row is
    ignored via ``oh > 0`` in the selection.  For odd input heights the
    bottom tap of the last output row is masked to -inf.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    oh = (offsets % OUT_HW) // OUT_W
    has_top = oh > 0
    he_pack = he_pack_ptr.to(tl.pointer_type(tl.uint64))
    ho_pack = ho_pack_ptr.to(tl.pointer_type(tl.uint64))
    w_top = tl.load(ho_pack + offsets - OUT_W, mask=mask)
    w_mid = tl.load(he_pack + offsets, mask=mask)
    w_bot = tl.load(ho_pack + offsets, mask=mask)
    f_top = (w_top >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    f_mid = (w_mid >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    f_bot = (w_bot >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    if ODD_H:
        f_bot = tl.where(oh < OUT_H - 1, f_bot, float("-inf"))

    # Scan order top -> mid -> bottom; strict `>` keeps the earliest row on
    # ties.  Seeding with top when possible removes one update chain.
    v = tl.where(has_top, f_top, f_mid)
    rel = tl.where(has_top, 0, 1)
    w = tl.where(has_top, w_top, w_mid)
    take_mid = f_mid > v
    v = tl.where(take_mid, f_mid, v)
    rel = tl.where(take_mid, 1, rel)
    w = tl.where(take_mid, w_mid, w)
    take_bot = f_bot > v
    v = tl.where(take_bot, f_bot, v)
    rel = tl.where(take_bot, 2, rel)
    w = tl.where(take_bot, w_bot, w)
    oh2 = oh * 2
    iw = (w & 0xFFFFFFFF).to(tl.int32)
    best_idx = (oh2 + rel - 1) * IN_W + iw

    tl.store(output_ptr + offsets, v, mask=mask)
    tl.store(indices_ptr + offsets, best_idx, mask=mask)


@libentry()
@triton.jit
def max_pool2d_oddh_h16_kernel(
    x_ptr,
    pack_ptr,
    total,
    OUT_W: tl.constexpr,
    ODD_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Horizontal pass over all input rows for odd input heights (16-bit).

    ``x_ptr`` is a row-padded pair-word stream (``out_w`` words per input
    row), so the lane offset is already the flattened word address and the
    same packed-key selection as the even-height path applies.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    column = offsets % OUT_W
    has_left = column > 0
    x = x_ptr.to(tl.pointer_type(tl.uint32))
    pack = pack_ptr.to(tl.pointer_type(tl.uint32))
    prev = tl.load(x + offsets - 1, mask=mask)
    cur = tl.load(x + offsets, mask=mask)

    kp = _pool2d_key_pair16(prev)
    kc = _pool2d_key_pair16(cur)
    kl = kp >> 16
    km = kc & 0xFFFF
    kr = kc >> 16
    cl = tl.where(has_left, (kl << 2) | 2, 0)
    cm = (km << 2) | 1
    if ODD_W:
        cr = tl.where(column < OUT_W - 1, kr << 2, 0)
    else:
        cr = kr << 2
    best = tl.maximum(tl.maximum(cl, cm), cr)
    tl.store(pack + offsets, ((best >> 2) << 16) | (best & 3), mask=mask)


@libentry()
@triton.jit
def max_pool2d_oddh_v16_kernel(
    pack_ptr,
    output_ptr,
    indices_ptr,
    total,
    IN_W: tl.constexpr,
    IN_H: tl.constexpr,
    OUT_W: tl.constexpr,
    OUT_HW: tl.constexpr,
    OUT_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Vertical pass for odd input heights over the flat row intermediates."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    oh = (offsets % OUT_HW) // OUT_W
    column = offsets % OUT_W
    nc = offsets // OUT_HW
    mid_addr = (nc * IN_H + oh * 2) * OUT_W + column
    has_top = oh > 0
    has_bot = oh < OUT_H - 1
    safe_top = tl.where(has_top, mid_addr - OUT_W, mid_addr)
    safe_bot = tl.where(has_bot, mid_addr + OUT_W, mid_addr)
    p = pack_ptr.to(tl.pointer_type(tl.uint32))
    top = tl.load(p + safe_top, mask=mask)
    mid = tl.load(p + mid_addr, mask=mask)
    bot = tl.load(p + safe_bot, mask=mask)
    tp = tl.where(has_top, top | (2 << 14), 0)
    mp = mid | (1 << 14)
    bp = tl.where(has_bot, bot, 0)
    best = tl.maximum(tl.maximum(tp, mp), bp)

    key = best >> 16
    pr = (best >> 14) & 3
    code = best & 3
    raw = _pool2d_raw16(key)
    out16 = output_ptr.to(tl.pointer_type(tl.uint16))
    tl.store(out16 + offsets, raw.to(tl.uint16), mask=mask)
    code_i = code.to(tl.int32)
    pr_i = pr.to(tl.int32)
    iw = column * 2 + 1 - code_i
    ih = oh * 2 + 1 - pr_i
    tl.store(indices_ptr + offsets, ih * IN_W + iw, mask=mask)


@libentry()
@triton.jit
def max_pool2d_oddh_h_kernel(
    x_ptr,
    pack_ptr,
    total,
    OUT_W: tl.constexpr,
    ODD_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Horizontal pass over all input rows for odd input heights (fp32).

    Packs the winner as ``(value_bits << 32) | input_column`` (uint64).
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    column = offsets % OUT_W
    has_left = column > 0
    x = x_ptr.to(tl.pointer_type(tl.uint64))
    pack = pack_ptr.to(tl.pointer_type(tl.uint64))
    prev = tl.load(x + offsets - 1, mask=mask)
    cur = tl.load(x + offsets, mask=mask)
    le = (prev >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    me = (cur & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    re = (cur >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    if ODD_W:
        re = tl.where(column < OUT_W - 1, re, float("-inf"))
    best, rel = _pool2d_pick3(le, me, re, has_left)
    col = column * 2 + rel
    pw = (best.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | col.to(tl.uint32).to(
        tl.uint64
    )
    tl.store(pack + offsets, pw, mask=mask)


@libentry()
@triton.jit
def max_pool2d_oddh_v_kernel(
    h_pack_ptr,
    output_ptr,
    indices_ptr,
    total,
    IN_W: tl.constexpr,
    IN_H: tl.constexpr,
    OUT_W: tl.constexpr,
    OUT_HW: tl.constexpr,
    OUT_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Vertical pass for odd input heights over flat packed horizontal winners."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    oh = (offsets % OUT_HW) // OUT_W
    column = offsets % OUT_W
    nc = offsets // OUT_HW
    mid_addr = (nc * IN_H + oh * 2) * OUT_W + column
    has_top = oh > 0
    has_bot = oh < OUT_H - 1
    safe_top = tl.where(has_top, mid_addr - OUT_W, mid_addr)
    safe_bot = tl.where(has_bot, mid_addr + OUT_W, mid_addr)
    p = h_pack_ptr.to(tl.pointer_type(tl.uint64))
    w_top = tl.load(p + safe_top, mask=mask)
    w_mid = tl.load(p + mid_addr, mask=mask)
    w_bot = tl.load(p + safe_bot, mask=mask)
    top_v = (w_top >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    mid_v = (w_mid >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    bot_v = (w_bot >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    top_v = tl.where(has_top, top_v, float("-inf"))
    bot_v = tl.where(has_bot, bot_v, float("-inf"))

    v = tl.where(has_top, top_v, mid_v)
    rel = tl.where(has_top, 0, 1)
    w = tl.where(has_top, w_top, w_mid)
    take_mid = mid_v > v
    v = tl.where(take_mid, mid_v, v)
    rel = tl.where(take_mid, 1, rel)
    w = tl.where(take_mid, w_mid, w)
    take_bot = bot_v > v
    v = tl.where(take_bot, bot_v, v)
    rel = tl.where(take_bot, 2, rel)
    w = tl.where(take_bot, w_bot, w)
    iw = (w & 0xFFFFFFFF).to(tl.int32)
    best_idx = (oh * 2 + rel - 1) * IN_W + iw
    tl.store(output_ptr + offsets, v, mask=mask)
    tl.store(indices_ptr + offsets, best_idx, mask=mask)


@libentry()
@triton.jit
def max_pool2d_backward_flat_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    total: tl.constexpr,
    in_h: tl.constexpr,
    in_w: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    input_mask = offsets < total
    in_hw: tl.constexpr = in_h * in_w
    out_hw: tl.constexpr = out_h * out_w
    nc_idx = offsets // in_hw
    rem = offsets % in_hw
    ih = rem // in_w
    iw = rem % in_w
    nc_safe = tl.where(input_mask, nc_idx, 0)
    input_flat_idx = ih * in_w + iw

    grad_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for kh in tl.static_range(kernel_h):
        for kw in tl.static_range(kernel_w):
            h_num = ih + padding_h - kh * dilation_h
            w_num = iw + padding_w - kw * dilation_w
            h_nonnegative = h_num >= 0
            w_nonnegative = w_num >= 0
            h_num_safe = tl.where(h_nonnegative, h_num, 0)
            w_num_safe = tl.where(w_nonnegative, w_num, 0)
            oh = h_num_safe // stride_h
            ow = w_num_safe // stride_w
            h_rem = h_num_safe - oh * stride_h
            w_rem = w_num_safe - ow * stride_w
            valid = (
                input_mask
                & h_nonnegative
                & w_nonnegative
                & (h_rem == 0)
                & (w_rem == 0)
                & (oh < out_h)
                & (ow < out_w)
            )
            oh_safe = tl.where(valid, oh, 0)
            ow_safe = tl.where(valid, ow, 0)
            out_offset = nc_safe * out_hw + oh_safe * out_w + ow_safe
            index_value = tl.load(indices_ptr + out_offset)
            match = valid & (index_value == input_flat_idx)
            grad_value = tl.load(grad_output_ptr + out_offset)
            grad_acc += tl.where(match, grad_value, 0.0)

    tl.store(grad_input_ptr + offsets, grad_acc, mask=input_mask)


@libentry()
@triton.jit
def max_pool2d_backward_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    in_c,
    in_h,
    in_w,
    out_h,
    out_w,
    out_stride_nc,
    out_stride_h,
    out_stride_w,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    BLOCK_IN_H: tl.constexpr,
    BLOCK_IN_W: tl.constexpr,
):
    nc_idx = tl.program_id(0)
    pid_hw = tl.program_id(1)

    num_w_blocks = tl.cdiv(in_w, BLOCK_IN_W)
    h_block_idx = pid_hw // num_w_blocks
    w_block_idx = pid_hw % num_w_blocks

    h_in_offsets = h_block_idx * BLOCK_IN_H + tl.arange(0, BLOCK_IN_H)
    w_in_offsets = w_block_idx * BLOCK_IN_W + tl.arange(0, BLOCK_IN_W)

    current_input_flat_idx = h_in_offsets[:, None] * in_w + w_in_offsets[None, :]
    grad_acc = tl.zeros((BLOCK_IN_H, BLOCK_IN_W), dtype=tl.float32)

    indices_base_ptr = indices_ptr + nc_idx * out_stride_nc
    grad_output_base_ptr = grad_output_ptr + nc_idx * out_stride_nc

    for kh in tl.static_range(0, kernel_h):
        for kw in tl.static_range(0, kernel_w):
            numerator_h = h_in_offsets[:, None] + padding_h - kh * dilation_h
            numerator_w = w_in_offsets[None, :] + padding_w - kw * dilation_w

            valid_map_mask = (numerator_h % stride_h == 0) & (
                numerator_w % stride_w == 0
            )
            h_out = numerator_h // stride_h
            w_out = numerator_w // stride_w
            out_bounds_mask = (
                (h_out >= 0) & (h_out < out_h) & (w_out >= 0) & (w_out < out_w)
            )
            load_mask = valid_map_mask & out_bounds_mask

            safe_h_out = tl.where(load_mask, h_out, 0)
            safe_w_out = tl.where(load_mask, w_out, 0)
            out_offsets = safe_h_out * out_stride_h + safe_w_out

            indices_block = tl.load(
                indices_base_ptr + out_offsets, mask=load_mask, other=-1
            )
            match_mask = indices_block == current_input_flat_idx

            grad_block = tl.load(
                grad_output_base_ptr + out_offsets, mask=match_mask, other=0.0
            )
            grad_acc += grad_block

    grad_input_base_ptr = grad_input_ptr + nc_idx * in_h * in_w
    grad_input_offsets = h_in_offsets[:, None] * in_w + w_in_offsets[None, :]
    store_mask = (h_in_offsets[:, None] < in_h) & (w_in_offsets[None, :] < in_w)
    tl.store(grad_input_base_ptr + grad_input_offsets, grad_acc, mask=store_mask)


@libentry()
@triton.jit
def max_pool2d_backward_slot_phase1_kernel(
    indices_ptr,
    grad_output_ptr,
    slots_ptr,
    n_out_total,
    in_h,
    in_w,
    in_hw,
    n_in_total,
    slots_size,
    out_h,
    out_w,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    KHN: tl.constexpr,
    KWN: tl.constexpr,
    N_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Slot-decomposition scatter: each output writes its grad into exactly one
    conflict-free slot (determined by the kernel offset derived from its index),
    so no atomics are needed. Multiple outputs hitting the same input land in
    different slots and are summed in phase-2.

    Verified on Kunlunxin XPU: `acc += tl.load(mask=..., other=...)` miscompiles,
    so phase-2 must accumulate via `tl.where(mask, v, 0.0)`.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_out_total
    out_hw = out_h * out_w
    nc = offs // out_hw
    rem = offs - nc * out_hw
    oh = rem // out_w
    ow = rem - oh * out_w
    idx = tl.load(indices_ptr + offs, mask=m, other=0)
    g = tl.load(grad_output_ptr + offs, mask=m, other=0.0)
    ih = idx // in_w
    iw = idx - ih * in_w
    kh = ih + padding_h - oh * stride_h
    kw = iw + padding_w - ow * stride_w
    kh_valid = (kh >= 0) & ((kh % dilation_h) == 0) & ((kh // dilation_h) < kernel_h)
    kw_valid = (kw >= 0) & ((kw % dilation_w) == 0) & ((kw // dilation_w) < kernel_w)
    valid = m & kh_valid & kw_valid
    kh_slot = kh // stride_h
    kw_slot = kw // stride_w
    slot = kh_slot * KWN + kw_slot
    target = slot * n_in_total + (nc * in_hw + idx)
    # Invalid lanes write 0.0 to a scratch region instead of using a masked
    # store: masked data-dependent scatter stores are miscompiled/slow on the
    # XPU backend when most lanes are invalid (e.g. zero-initialised indices).
    target_safe = tl.where(valid, target, slots_size + offs)
    g_safe = tl.where(valid, g, 0.0)
    tl.store(slots_ptr + target_safe, g_safe)


@libentry()
@triton.jit
def max_pool2d_backward_slot_phase2_kernel(
    slots_ptr,
    grad_input_ptr,
    n_in_total,
    N_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce the slot-major buffers into grad_input (contiguous read/store)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_in_total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(0, N_SLOT):
        v = tl.load(slots_ptr + s * n_in_total + offs, mask=m)
        acc += tl.where(m, v, 0.0)
    tl.store(grad_input_ptr + offs, acc, mask=m)


def _max_pool2d_backward_slot(
    grad_output,
    indices,
    in_n,
    in_c,
    in_h,
    in_w,
    out_h,
    out_w,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    padding_h,
    padding_w,
    dilation_h,
    dilation_w,
):
    """Two-phase slot backward (no atomics). Returns fp32 grad_input.

    - phase-1: output-centric conflict-free scatter into N_SLOT slot buffers.
    - phase-2: input-centric reduction, contiguous load/store.
    """
    in_hw = in_h * in_w
    n_nc = in_n * in_c
    n_in_total = n_nc * in_hw
    n_out_total = n_nc * out_h * out_w

    # slot index = kh // stride_h where kh = kh_idx * dilation_h, kh_idx in [0, k)
    KHN = ((kernel_h - 1) * dilation_h) // stride_h + 1
    KWN = ((kernel_w - 1) * dilation_w) // stride_w + 1
    N_SLOT = KHN * KWN

    block1 = 2048 if n_out_total <= 1024 * 1024 else 4096
    block2 = 4096
    grid1 = (triton.cdiv(n_out_total, block1),)
    grid2 = (triton.cdiv(n_in_total, block2),)
    slots_size = N_SLOT * n_in_total
    grid1_scratch = grid1[0] * block1

    slots = torch.zeros(
        slots_size + grid1_scratch,
        device=grad_output.device,
        dtype=torch.float32,
    )
    grad_input = torch.empty(
        (in_n, in_c, in_h, in_w), device=grad_output.device, dtype=torch.float32
    )

    with torch_device_fn.device(grad_output.device):
        max_pool2d_backward_slot_phase1_kernel[grid1](
            indices,
            grad_output,
            slots,
            n_out_total,
            in_h,
            in_w,
            in_hw,
            n_in_total,
            slots_size,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            KHN,
            KWN,
            N_SLOT,
            block1,
            num_warps=4,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )
        max_pool2d_backward_slot_phase2_kernel[grid2](
            slots,
            grad_input,
            n_in_total,
            N_SLOT,
            block2,
            num_warps=4,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )

    return grad_input


def _parse_pool_params(kernel_size, stride, padding, dilation):
    def _parse_param(param, name, default=None):
        if param is None:
            return default
        if isinstance(param, int):
            return param, param
        if isinstance(param, (list, tuple)) and len(param) == 2:
            return param
        raise ValueError(f"Invalid {name}: {param}")

    kernel_h, kernel_w = _parse_param(kernel_size, "kernel_size")
    stride_h, stride_w = _parse_param(stride, "stride", default=(kernel_h, kernel_w))
    padding_h, padding_w = _parse_param(padding, "padding", default=(0, 0))
    dilation_h, dilation_w = _parse_param(dilation, "dilation", default=(1, 1))

    if stride_h <= 0 or stride_w <= 0:
        raise ValueError(
            f"stride must be positive, but got stride=({stride_h}, {stride_w})"
        )
    if padding_h < 0 or padding_w < 0:
        raise ValueError(
            f"padding must be non-negative, but got padding=({padding_h}, {padding_w})"
        )
    if dilation_h <= 0 or dilation_w <= 0:
        raise ValueError(
            f"dilation must be positive, but got dilation=({dilation_h}, {dilation_w})"
        )

    return (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    )


def _max_pool2d_k3s2_fast_forward(
    input, output, indices, in_n, in_c, in_h, in_w, out_h, out_w
):
    """Separable 3x3/stride2/pad1 forward: tle de-interleave + 2 affine passes.

    Each input row is padded to ``wp = 2 * out_w`` elements (one pad element
    when ``in_w`` is odd) so that every output column maps to one aligned
    pair-word and the horizontal kernel stays affine.  When ``in_h`` is odd
    all input rows are copied in one padded 2D transfer and the horizontal
    pass runs over every row; the last output row masks its missing bottom
    tap.

    Returns False (without touching output/indices) when tle cannot perform
    the row de-interleave, so the caller keeps the generic wide kernel.
    """
    total = in_n * in_c * out_h * out_w
    nc = in_n * in_c
    odd_w = in_w % 2 == 1
    odd_h = in_h % 2 == 1
    wp = 2 * out_w
    block = 4096 if total <= 2097152 else 8192
    grid = (triton.cdiv(total, block),)
    flags = dict(
        num_warps=1,
        buffer_size_limit=2048,
        budget_tiling=False,
        unroll_num=1,
        isCloseVectorization=False,
    )
    with torch_device_fn.device(input.device):
        if odd_h:
            # A single padded row copy: slicing even/odd rows per channel
            # would put `nc` in the DMA grid (65536 programs on the 7x7
            # benchmark) and cost milliseconds.
            rows = nc * in_h
            guard_f = 8  # keeps the contiguous tile path 16-byte aligned
            storage = torch.empty(
                guard_f + rows * wp, device=input.device, dtype=input.dtype
            )
            if odd_w:
                # Copy all but the last row through an overlapping view with
                # `wp` columns: the extra column reads the next row's first
                # element (in bounds) and lands in the pad slot that the
                # horizontal kernel masks off (ODD_W).  A cols=wp (aligned)
                # row transfer is ~16x faster than the unpadded cols=in_w
                # one on the 7x7 benchmark.  The last two rows use the plain
                # padded copy so nothing is read past the input.
                fast_rows = rows - 1
                if fast_rows > 0:
                    src_fast = input.as_strided(
                        (fast_rows, wp), (in_w, 1), input.storage_offset()
                    )
                    dst_fast = storage[guard_f : guard_f + fast_rows * wp].view(
                        fast_rows, wp
                    )
                    if not tle_copy(src_fast, dst_fast):
                        return False
                k = min(rows, 2)
                src_tail = input.view(rows, in_w)[rows - k :]
                dst_tail = storage.as_strided(
                    (k, in_w), (wp, 1), guard_f + (rows - k) * wp
                )
                if not tle_copy(src_tail, dst_tail):
                    return False
            else:
                dst = storage.as_strided((rows, in_w), (wp, 1), guard_f)
                if not tle_copy(input.view(rows, in_w), dst):
                    return False
            h_total = rows * out_w
            h_grid = (triton.cdiv(h_total, block),)
            if input.dtype == torch.float32:
                h_pack = torch.empty(h_total, device=input.device, dtype=torch.int64)
                max_pool2d_oddh_h_kernel[h_grid](
                    storage[guard_f:],
                    h_pack,
                    h_total,
                    out_w,
                    odd_w,
                    block,
                    **flags,
                )
                max_pool2d_oddh_v_kernel[grid](
                    h_pack,
                    output,
                    indices,
                    total,
                    in_w,
                    in_h,
                    out_w,
                    out_h * out_w,
                    out_h,
                    block,
                    **flags,
                )
            else:
                h_pack = torch.empty(h_total, device=input.device, dtype=torch.int32)
                max_pool2d_oddh_h16_kernel[h_grid](
                    storage[guard_f:],
                    h_pack,
                    h_total,
                    out_w,
                    odd_w,
                    block,
                    **flags,
                )
                max_pool2d_oddh_v16_kernel[grid](
                    h_pack,
                    output,
                    indices,
                    total,
                    in_w,
                    in_h,
                    out_w,
                    out_h * out_w,
                    out_h,
                    block,
                    **flags,
                )
            return True
        m = nc * out_h
    # One pair-word of leading guard before each parity stream so the affine
    # `word - 1` load in the horizontal kernel is always in bounds; the
    # invalid lane at column 0 is rejected by rank selection.
    guard = 2
    per = m * wp + guard
    storage = torch.empty(2 * per, device=input.device, dtype=input.dtype)
    with torch_device_fn.device(input.device):
        dst = storage.as_strided((m, 2, in_w), (wp, per, 1), guard)
        if not tle_copy(input.view(m, 2, in_w), dst):
            return False
    xe = storage[guard : guard + m * wp]
    xo = storage[guard + per : guard + per + m * wp]
    with torch_device_fn.device(input.device):
        if input.dtype == torch.float32:
            # Leading output row on the odd-row intermediates makes the
            # vertical top-tap load `offset - out_w` in bounds (ignored via
            # `oh > 0`).  Values and columns are packed into one int64 word.
            he_pack = torch.empty(total, device=input.device, dtype=torch.int64)
            ho_pack = torch.empty(
                total + out_w, device=input.device, dtype=torch.int64
            )[out_w:]
            max_pool2d_k3s2_h_kernel[grid](
                xe,
                xo,
                he_pack,
                ho_pack,
                total,
                out_w,
                odd_w,
                block,
                **flags,
            )
            max_pool2d_k3s2_v_kernel[grid](
                he_pack,
                ho_pack,
                output,
                indices,
                total,
                in_w,
                out_w,
                out_h * out_w,
                out_h,
                odd_h,
                block,
                **flags,
            )
        else:
            he_pack = torch.empty(total, device=input.device, dtype=torch.int32)
            ho_pack = torch.empty(
                total + out_w, device=input.device, dtype=torch.int32
            )[out_w:]
            max_pool2d_k3s2_h16_kernel[grid](
                xe,
                xo,
                he_pack,
                ho_pack,
                total,
                out_w,
                odd_w,
                block,
                **flags,
            )
            max_pool2d_k3s2_v16_kernel[grid](
                he_pack,
                ho_pack,
                output,
                indices,
                total,
                in_w,
                out_w,
                out_h * out_w,
                out_h,
                odd_h,
                block,
                **flags,
            )
    return True


def max_pool2d_with_indices(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    logger.debug("GEMS_KUNLUNXIN MAX_POOL2D_WITH_INDICES")
    input = input.contiguous()

    params = _parse_pool_params(kernel_size, stride, padding, dilation)
    (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    ) = params

    in_n, in_c, in_h, in_w = input.shape
    out_h = max_pool2d_output_size(
        in_h, kernel_h, stride_h, padding_h, dilation_h, ceil_mode
    )
    out_w = max_pool2d_output_size(
        in_w, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
    )

    output = torch.empty(
        (in_n, in_c, out_h, out_w), device=input.device, dtype=input.dtype
    )
    indices = torch.empty(
        (in_n, in_c, out_h, out_w), device=input.device, dtype=torch.int32
    )

    if output.numel() == 0:
        return output, indices

    total = output.numel()
    block = 1024
    grid = (triton.cdiv(total, block),)

    if (
        input.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and kernel_h == 3
        and kernel_w == 3
        and stride_h == 2
        and stride_w == 2
        and padding_h == 1
        and padding_w == 1
        and dilation_h == 1
        and dilation_w == 1
        and not ceil_mode
        and in_h >= 2
        and in_w >= 2
        and out_h == (in_h + 1) // 2
        and out_w == (in_w + 1) // 2
        and out_h >= 2
        and out_w >= 2
        and input.numel() <= 0x7FFFFFFF
        and input.data_ptr() % (2 * input.element_size()) == 0
        and tle_dma_available()
    ):
        if _max_pool2d_k3s2_fast_forward(
            input, output, indices, in_n, in_c, in_h, in_w, out_h, out_w
        ):
            return output, indices

    if (
        input.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and dilation_h == 1
        and dilation_w == 1
        and stride_w % 2 == 0
        and in_w % 2 == 0
    ):
        with torch_device_fn.device(input.device):
            max_pool2d_forward_wide_kernel[grid](
                input,
                output,
                indices,
                total,
                input.numel() // 2,
                in_h,
                in_w,
                out_h,
                out_w,
                kernel_h,
                kernel_w,
                stride_h,
                stride_w,
                padding_h,
                padding_w,
                input.dtype != torch.float32,
                input.dtype == torch.bfloat16,
                block,
                num_warps=1,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
        return output, indices

    with torch_device_fn.device(input.device):
        max_pool2d_forward_flat_kernel[grid](
            input,
            output,
            indices,
            total,
            in_h,
            in_w,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            block,
            num_warps=1,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )

    return output, indices


@libentry()
@triton.jit
def max_pool2d_backward_residue_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    n_count,
    in_hw,
    out_hw,
    R_H: tl.constexpr,
    R_W: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    P_H: tl.constexpr,
    P_W: tl.constexpr,
    D_H: tl.constexpr,
    D_W: tl.constexpr,
    K_H: tl.constexpr,
    K_W: tl.constexpr,
    IN_W: tl.constexpr,
    OUT_H: tl.constexpr,
    OUT_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Residue-compressed gather backward (Kunlunxin/XPU).

    Grid: (cdiv(n_count, BLOCK), m_count, n_c); one program per (m, nc) row
    of the n_count output positions in this residue class.  Every input
    position belongs to exactly one residue class (R_H, R_W) =
    (ih % S_H, iw % S_W).  For a fixed (R_H, R_W) the kernel offset (kh, kw)
    can only be valid when ``(R_H + P_H - kh * D_H) % S_H == 0`` (and
    symmetrically for w); the condition is constexpr per launch, so the
    impossible taps are pruned at trace time (avg 2.25 of 9 taps for s = 2).
    For the surviving taps the load addresses are affine in the lane index
    (``n + c_w``), which is exactly the block-DMA-friendly pattern of the
    proven forward flat kernel; the generic per-input gather cannot express
    this (data-dependent clamps defeat the vectorizer and unmasked
    non-affine loads raise a device exception on this backend).

    Correctness: the argmax of output (oh, ow) is at input flat index
    ``h * in_w + w`` (identical to the ATen/XDNN convention and to the Gems
    forward), so the input-gradient contribution of ``(oh, ow)`` equals
    ``grad_output[oh, ow]`` when ``indices[oh, ow] == flat`` and 0 otherwise;
    summing over the (at most) K_H x K_W output positions of the residue class
    yields exactly the ATen backward semantics (an input that is the argmax of
    several windows accumulates all of them).  Boundary lanes (n + c_w out of
    [0, OUT_W)) contribute 0 through the value-level ``tl.where``; the loads
    are unconditional on clamped, provably in-bounds offsets (the pattern of
    the proven forward flat kernel -- no i1-masked load slow path).
    """
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = tl.program_id(1)
    nc = tl.program_id(2)
    n_mask = n < n_count
    ih = R_H + m * S_H
    iw = R_W + n * S_W
    input_flat_idx = ih * IN_W + iw

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for kh in tl.static_range(K_H):
        if (R_H + P_H - kh * D_H) % S_H == 0:
            c_h = (R_H + P_H - kh * D_H) // S_H
            oh = m + c_h
            oh_c = tl.minimum(tl.maximum(oh, 0), OUT_H - 1)
            h_ok = (oh >= 0) & (oh < OUT_H)
            for kw in tl.static_range(K_W):
                if (R_W + P_W - kw * D_W) % S_W == 0:
                    c_w = (R_W + P_W - kw * D_W) // S_W
                    valid = n_mask & h_ok & (n + c_w >= 0) & (n + c_w < OUT_W)
                    n_safe = tl.where(valid, n, -c_w)
                    out_offset = nc * out_hw + oh_c * OUT_W + n_safe + c_w
                    index_value = tl.load(indices_ptr + out_offset)
                    match = valid & (index_value == input_flat_idx)
                    grad_value = tl.load(grad_output_ptr + out_offset)
                    acc += tl.where(match, grad_value, 0.0)

    tl.store(
        grad_input_ptr + nc * in_hw + ih * IN_W + iw,
        acc,
        mask=n_mask,
    )


def max_pool2d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    indices: torch.Tensor,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
):
    logger.debug("GEMS_KUNLUNXIN MAX_POOL2D_BACKWARD")
    original_dtype = grad_output.dtype
    grad_output = grad_output.to(torch.float32).contiguous()
    indices = indices.to(torch.int32).contiguous()

    params = _parse_pool_params(kernel_size, stride, padding, dilation)
    (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    ) = params

    in_n, in_c, in_h, in_w = input.shape
    out_h, out_w = grad_output.shape[2], grad_output.shape[3]

    if in_n * in_c * in_h * in_w == 0:
        return torch.zeros_like(input, dtype=original_dtype)

    # Two-phase slot path (no atomics, deterministic) for the common small
    # slot-count case on large-enough tensors; falls back to the stride-split
    # / flat gather kernels below otherwise. Note: the XPU backend miscompiles
    # data-dependent scattered masked stores on tiny tensors (flaky, ~<8K
    # outputs), so the flat kernel is kept for small sizes and for large slot
    # counts.
    KHN = ((kernel_h - 1) * dilation_h) // stride_h + 1
    KWN = ((kernel_w - 1) * dilation_w) // stride_w + 1
    N_SLOT = KHN * KWN
    n_out_total = in_n * in_c * out_h * out_w
    if N_SLOT <= 9 and n_out_total >= 8192:
        return _max_pool2d_backward_slot(
            grad_output,
            indices,
            in_n,
            in_c,
            in_h,
            in_w,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
        ).to(original_dtype)

    grad_input = torch.zeros_like(input, dtype=torch.float32)

    n_c = in_n * in_c
    in_hw = in_h * in_w
    out_hw = out_h * out_w

    with torch_device_fn.device(grad_input.device):
        if stride_h == 1 and stride_w == 1:
            total = grad_input.numel()
            block = 1024
            grid = (triton.cdiv(total, block),)
            max_pool2d_backward_flat_kernel[grid](
                grad_output,
                indices,
                grad_input,
                total,
                in_h,
                in_w,
                out_h,
                out_w,
                kernel_h,
                kernel_w,
                stride_h,
                stride_w,
                padding_h,
                padding_w,
                dilation_h,
                dilation_w,
                block,
                num_warps=1,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
        else:
            residue_classes = []
            for r_h in range(stride_h):
                if r_h >= in_h:
                    continue
                m_count = (in_h - r_h + stride_h - 1) // stride_h
                for r_w in range(stride_w):
                    if r_w >= in_w:
                        continue
                    n_count = (in_w - r_w + stride_w - 1) // stride_w
                    if n_count == 0 or m_count == 0:
                        continue
                    if (m_count >= 8 and n_count >= 2 * m_count) or m_count >= 64:
                        residue_classes.append((r_h, r_w, m_count, n_count))
            if residue_classes:
                for r_h, r_w, m_count, n_count in residue_classes:
                    block = min(max(1 << (n_count - 1).bit_length(), 4), 256)
                    max_pool2d_backward_residue_kernel[
                        (triton.cdiv(n_count, block), m_count, n_c)
                    ](
                        grad_output,
                        indices,
                        grad_input,
                        n_count,
                        in_hw,
                        out_hw,
                        R_H=r_h,
                        R_W=r_w,
                        S_H=stride_h,
                        S_W=stride_w,
                        P_H=padding_h,
                        P_W=padding_w,
                        D_H=dilation_h,
                        D_W=dilation_w,
                        K_H=kernel_h,
                        K_W=kernel_w,
                        IN_W=in_w,
                        OUT_H=out_h,
                        OUT_W=out_w,
                        BLOCK=block,
                        num_warps=1,
                        buffer_size_limit=2048,
                        isCloseVectorization=True,
                    )
            else:
                total = grad_input.numel()
                block = 1024
                grid = (triton.cdiv(total, block),)
                max_pool2d_backward_flat_kernel[grid](
                    grad_output,
                    indices,
                    grad_input,
                    total,
                    in_h,
                    in_w,
                    out_h,
                    out_w,
                    kernel_h,
                    kernel_w,
                    stride_h,
                    stride_w,
                    padding_h,
                    padding_w,
                    dilation_h,
                    dilation_w,
                    block,
                    num_warps=1,
                    buffer_size_limit=2048,
                    isCloseVectorization=True,
                )

    return grad_input.to(original_dtype)


def max_pool2d_with_indices_backward(
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode: bool,
    indices: torch.Tensor,
):
    """Kunlunxin implementation of aten::max_pool2d_with_indices_backward."""
    logger.debug("GEMS_KUNLUNXIN MAX_POOL2D_WITH_INDICES_BACKWARD")
    return max_pool2d_backward(
        grad_output, self, indices, kernel_size, stride, padding, dilation, ceil_mode
    )
