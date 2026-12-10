"""EVAS-native CrossEntropyLoss (forward + backward).

Fixes EVAS fc-opt incompatibilities in generic cross_entropy_loss:
- Preserves wide ignore_index values during on-device sentinel remapping.
- Uses bitwise & / ~ instead of Python and / not on Triton tensors, and
  explicitly casts bool masks to tl.float32 before arithmetic/stores.
- Guards OOB target indexing when tgt == ignore_index (e.g. -100).
- Provides a fast 1D contiguous row path when D == 1 (common LLM shape [N, C])
  with pid_n on the outermost grid axis for automatic local dual-die execution.
"""

import logging
import math

import torch
import triton
import triton.language as tl
from torch.nn import _reduction as _Reduction

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.double_die import copy_to_die, is_double_die_enabled
from ..utils.entry import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["size"])
def _remap_wide_ignore_index(
    source,
    result,
    size,
    IGNORE_LOW: tl.constexpr,
    IGNORE_HIGH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    low = tl.load(source + 2 * offsets, mask, other=0)
    high = tl.load(source + 2 * offsets + 1, mask, other=0)
    ignored = (low.to(tl.uint32) == IGNORE_LOW) & (high.to(tl.uint32) == IGNORE_HIGH)
    tl.store(result + offsets, tl.where(ignored, -1, low), mask)


def _prepare_int32_target(tgt, ignore_index):
    if -(1 << 31) <= ignore_index < (1 << 31):
        return tgt.to(torch.int32), int(ignore_index)
    if tgt.dtype != torch.int64:
        return tgt.to(torch.int32), -1

    size = tgt.numel()
    words = StridedBuffer(tgt, shape=(2 * size,), strides=(1,), dtype=torch.int32)
    result = torch.empty_like(tgt, dtype=torch.int32)
    with torch_device_fn.device(tgt.device):
        _remap_wide_ignore_index[(triton.cdiv(size, 1024),)](
            words,
            result,
            size,
            IGNORE_LOW=ignore_index & 0xFFFFFFFF,
            IGNORE_HIGH=(ignore_index >> 32) & 0xFFFFFFFF,
            BLOCK=1024,
            num_warps=1,
            num_stages=1,
        )
    return result, -1


# ---------------------------------------------------------------------------
# Fast 1D (D == 1) Forward Kernels — 100% unit-stride contiguous row loads
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "C"])
def _celoss_indices_1d_kernel(
    inp_ptr,
    tgt_ptr,
    w_ptr,
    out_ptr,
    w_tgt_ptr,
    ignore_index,
    C,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = ext.program_id(0)
    tgt = tl.load(tgt_ptr + pid_n).to(tl.int32)
    is_valid = tgt != ignore_index

    if is_valid:
        if HAS_WEIGHT:
            w_tgt = tl.load(w_ptr + tgt).to(tl.float32)
        else:
            w_tgt = 1.0
        tl.store(w_tgt_ptr + pid_n, w_tgt)
        row_ptr = inp_ptr + pid_n * C
        m_i = -float("inf")
        l_i = 0.0
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            blk_max = tl.max(vals, axis=0)
            new_max = tl.maximum(m_i, blk_max)
            p = tl.where(mask_c, tl.exp(vals - new_max), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_max

        inp_tgt = tl.load(row_ptr + tgt).to(tl.float32)
        loss = (tl.log(l_i) + m_i - inp_tgt) * w_tgt
        tl.store(out_ptr + pid_n, loss)
    else:
        tl.store(w_tgt_ptr + pid_n, 0.0)
        tl.store(out_ptr + pid_n, 0.0)


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "label_smoothing", "C"])
def _celoss_indices_smooth_1d_kernel(
    inp_ptr,
    tgt_ptr,
    w_ptr,
    out_ptr,
    w_tgt_ptr,
    ignore_index,
    label_smoothing,
    C,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = ext.program_id(0)
    tgt = tl.load(tgt_ptr + pid_n).to(tl.int32)
    is_valid = tgt != ignore_index

    if is_valid:
        if HAS_WEIGHT:
            w_tgt = tl.load(w_ptr + tgt).to(tl.float32)
        else:
            w_tgt = 1.0
        tl.store(w_tgt_ptr + pid_n, w_tgt)
        row_ptr = inp_ptr + pid_n * C
        m_i = -float("inf")
        l_i = 0.0
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            blk_max = tl.max(vals, axis=0)
            new_max = tl.maximum(m_i, blk_max)
            p = tl.where(mask_c, tl.exp(vals - new_max), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_max

        lse = tl.log(l_i) + m_i
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        smooth_base = label_smoothing / C
        smooth_tgt = 1.0 - label_smoothing + smooth_base
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                w = tl.load(w_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
            else:
                w = mask_c.to(tl.float32)
            smooth = tl.where(offset_c == tgt, smooth_tgt, smooth_base)
            acc += (lse - vals) * smooth * w

        tl.store(out_ptr + pid_n, tl.sum(acc, axis=0))
    else:
        tl.store(w_tgt_ptr + pid_n, 0.0)
        tl.store(out_ptr + pid_n, 0.0)


@libentry()
@triton.jit(do_not_specialize=["label_smoothing", "C"])
def _celoss_probability_1d_kernel(
    inp_ptr,
    tgt_ptr,
    w_ptr,
    out_ptr,
    label_smoothing,
    C,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = ext.program_id(0)
    row_ptr = inp_ptr + pid_n * C
    tgt_row_ptr = tgt_ptr + pid_n * C

    m_i = -float("inf")
    l_i = 0.0
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        mask_c = offset_c < C
        vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
            tl.float32
        )
        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(mask_c, tl.exp(vals - new_max), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    lse = tl.log(l_i) + m_i
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    smooth_base = label_smoothing / C
    one_minus_ls = 1.0 - label_smoothing
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        mask_c = offset_c < C
        vals = tl.load(row_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        tgt = tl.load(tgt_row_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        tgt = tgt * one_minus_ls + smooth_base
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        else:
            w = mask_c.to(tl.float32)
        acc += (lse - vals) * tgt * w

    tl.store(out_ptr + pid_n, tl.sum(acc, axis=0))


# ---------------------------------------------------------------------------
# Fast 1D (D == 1) Backward Kernels
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "C"])
def _celoss_indices_1d_bwd_kernel(
    out_grad_ptr,
    inp_ptr,
    tgt_ptr,
    w_ptr,
    inp_grad_ptr,
    ignore_index,
    weight_sum_ptr,
    C,
    HAS_WEIGHT: tl.constexpr,
    MEAN_BY_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = ext.program_id(0)
    tgt = tl.load(tgt_ptr + pid_n).to(tl.int32)
    is_valid = tgt != ignore_index
    row_ptr = inp_ptr + pid_n * C
    grad_row_ptr = inp_grad_ptr + pid_n * C

    if is_valid:
        mean_num = 1.0
        if MEAN_BY_WEIGHT:
            mean_num = 1.0 / tl.load(weight_sum_ptr)
        out_grad = tl.load(out_grad_ptr + pid_n).to(tl.float32)
        if HAS_WEIGHT:
            w_tgt = tl.load(w_ptr + tgt).to(tl.float32)
        else:
            w_tgt = 1.0
        scale = w_tgt * out_grad * mean_num

        m_i = -float("inf")
        l_i = 0.0
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            blk_max = tl.max(vals, axis=0)
            new_max = tl.maximum(m_i, blk_max)
            p = tl.where(mask_c, tl.exp(vals - new_max), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_max

        inv_l = 1.0 / l_i
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            minus_one = (offset_c == tgt).to(tl.float32)
            grad = (tl.exp(vals - m_i) * inv_l - minus_one) * scale
            tl.store(grad_row_ptr + offset_c, grad, mask=mask_c)
    else:
        zeros = tl.zeros((BLOCK_C,), dtype=inp_grad_ptr.dtype.element_ty)
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            tl.store(grad_row_ptr + offset_c, zeros, mask=offset_c < C)


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "label_smoothing", "C"])
def _celoss_indices_smooth_1d_bwd_kernel(
    out_grad_ptr,
    inp_ptr,
    tgt_ptr,
    w_ptr,
    inp_grad_ptr,
    ignore_index,
    label_smoothing,
    weight_sum_ptr,
    C,
    HAS_WEIGHT: tl.constexpr,
    MEAN_BY_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = ext.program_id(0)
    tgt = tl.load(tgt_ptr + pid_n).to(tl.int32)
    is_valid = tgt != ignore_index
    row_ptr = inp_ptr + pid_n * C
    grad_row_ptr = inp_grad_ptr + pid_n * C

    if is_valid:
        mean_num = 1.0
        if MEAN_BY_WEIGHT:
            denom = tl.load(weight_sum_ptr)
            mean_num = tl.where(denom == 0, float("nan"), 1.0 / denom)
        out_grad = tl.load(out_grad_ptr + pid_n).to(tl.float32)
        scale = out_grad * mean_num
        smooth_base = label_smoothing / C
        smooth_tgt = 1.0 - label_smoothing + smooth_base

        m_i = -float("inf")
        l_i = 0.0
        w_sum = 0.0
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            if HAS_WEIGHT:
                w = tl.load(w_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
            else:
                w = mask_c.to(tl.float32)
            smooth = tl.where(offset_c == tgt, smooth_tgt, smooth_base)
            w_sum += tl.sum(smooth * w, axis=0)

            blk_max = tl.max(vals, axis=0)
            new_max = tl.maximum(m_i, blk_max)
            p = tl.where(mask_c, tl.exp(vals - new_max), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_max

        w_over_l = w_sum / l_i
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            mask_c = offset_c < C
            vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
                tl.float32
            )
            if HAS_WEIGHT:
                w = tl.load(w_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
            else:
                w = mask_c.to(tl.float32)
            smooth = tl.where(offset_c == tgt, smooth_tgt, smooth_base)
            grad = (w_over_l * tl.exp(vals - m_i) - smooth * w) * scale
            tl.store(grad_row_ptr + offset_c, grad, mask=mask_c)
    else:
        zeros = tl.zeros((BLOCK_C,), dtype=inp_grad_ptr.dtype.element_ty)
        for off in range(0, C, BLOCK_C):
            offset_c = off + tl.arange(0, BLOCK_C)
            tl.store(grad_row_ptr + offset_c, zeros, mask=offset_c < C)


@libentry()
@triton.jit(do_not_specialize=["label_smoothing", "mean_num", "C"])
def _celoss_probability_1d_bwd_kernel(
    out_grad_ptr,
    inp_ptr,
    tgt_ptr,
    w_ptr,
    inp_grad_ptr,
    label_smoothing,
    mean_num,
    C,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = ext.program_id(0)
    row_ptr = inp_ptr + pid_n * C
    tgt_row_ptr = tgt_ptr + pid_n * C
    grad_row_ptr = inp_grad_ptr + pid_n * C

    out_grad = tl.load(out_grad_ptr + pid_n).to(tl.float32)
    scale = out_grad * mean_num
    smooth_base = label_smoothing / C
    one_minus_ls = 1.0 - label_smoothing

    m_i = -float("inf")
    l_i = 0.0
    w_tgt_sum = 0.0
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        mask_c = offset_c < C
        vals = tl.load(row_ptr + offset_c, mask=mask_c, other=-float("inf")).to(
            tl.float32
        )
        tgt = tl.load(tgt_row_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        tgt = tgt * one_minus_ls + smooth_base
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        else:
            w = mask_c.to(tl.float32)
        w_tgt_sum += tl.sum(tgt * w, axis=0)

        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(mask_c, tl.exp(vals - new_max), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    w_over_l = w_tgt_sum / l_i
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        mask_c = offset_c < C
        vals = tl.load(row_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        tgt = tl.load(tgt_row_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        tgt = tgt * one_minus_ls + smooth_base
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=mask_c, other=0.0).to(tl.float32)
        else:
            w = mask_c.to(tl.float32)
        grad = (w_over_l * tl.exp(vals - m_i) - tgt * w) * scale
        tl.store(grad_row_ptr + offset_c, grad, mask=mask_c)


# ---------------------------------------------------------------------------
# General 2D (D > 1) Forward & Backward Kernels
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "C", "D"])
def _celoss_indices_2d_kernel(
    inp_ptr,
    tgt_ptr,
    w_ptr,
    out_ptr,
    w_tgt_ptr,
    ignore_index,
    C,
    D,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = ext.program_id(0)
    pid_n = ext.program_id(1)
    offset_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    tgt_mask = offset_d < D

    tgt = tl.load(tgt_ptr + pid_n * D + offset_d, mask=tgt_mask, other=0).to(tl.int32)
    valid_mask = (tgt != ignore_index) & tgt_mask
    safe_tgt = tl.where(valid_mask, tgt, 0)

    m_i = tl.full([BLOCK_D], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_n = pid_n * C * D
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        inp_mask = (offset_c[:, None] < C) & tgt_mask[None, :]
        vals = tl.load(
            inp_ptr + base_n + offset_c[:, None] * D + offset_d[None, :],
            mask=inp_mask,
            other=-float("inf"),
        ).to(tl.float32)
        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(inp_mask, tl.exp(vals - new_max[None, :]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    inp_tgt = tl.load(
        inp_ptr + base_n + safe_tgt * D + offset_d,
        mask=valid_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_WEIGHT:
        w_tgt = tl.load(w_ptr + safe_tgt, mask=valid_mask, other=0.0).to(tl.float32)
    else:
        w_tgt = valid_mask.to(tl.float32)

    out = tl.where(valid_mask, (tl.log(l_i) + m_i - inp_tgt) * w_tgt, 0.0)
    tl.store(w_tgt_ptr + pid_n * D + offset_d, w_tgt, mask=tgt_mask)
    tl.store(out_ptr + pid_n * D + offset_d, out, mask=tgt_mask)


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "label_smoothing", "C", "D"])
def _celoss_indices_smooth_2d_kernel(
    inp_ptr,
    tgt_ptr,
    w_ptr,
    out_ptr,
    w_tgt_ptr,
    ignore_index,
    label_smoothing,
    C,
    D,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = ext.program_id(0)
    pid_n = ext.program_id(1)
    offset_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    tgt_mask = offset_d < D

    tgt = tl.load(tgt_ptr + pid_n * D + offset_d, mask=tgt_mask, other=0).to(tl.int32)
    valid_mask = (tgt != ignore_index) & tgt_mask
    safe_tgt = tl.where(valid_mask, tgt, 0)

    if HAS_WEIGHT:
        w_tgt = tl.load(w_ptr + safe_tgt, mask=valid_mask, other=0.0).to(tl.float32)
    else:
        w_tgt = valid_mask.to(tl.float32)
    tl.store(w_tgt_ptr + pid_n * D + offset_d, w_tgt, mask=tgt_mask)

    m_i = tl.full([BLOCK_D], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_n = pid_n * C * D
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        inp_mask = (offset_c[:, None] < C) & tgt_mask[None, :]
        vals = tl.load(
            inp_ptr + base_n + offset_c[:, None] * D + offset_d[None, :],
            mask=inp_mask,
            other=-float("inf"),
        ).to(tl.float32)
        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(inp_mask, tl.exp(vals - new_max[None, :]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    lse = (tl.log(l_i) + m_i)[None, :]
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    smooth_base = label_smoothing / C
    smooth_tgt = 1.0 - label_smoothing + smooth_base
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        w_mask = offset_c < C
        inp_mask = w_mask[:, None] & tgt_mask[None, :]
        vals = tl.load(
            inp_ptr + base_n + offset_c[:, None] * D + offset_d[None, :],
            mask=inp_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=w_mask, other=0.0).to(tl.float32)
        else:
            w = w_mask.to(tl.float32)
        smooth = tl.where(
            offset_c[:, None] == safe_tgt[None, :], smooth_tgt, smooth_base
        )
        acc += tl.sum((lse - vals) * smooth * w[:, None], axis=0)

    out = tl.where(valid_mask, acc, 0.0)
    tl.store(out_ptr + pid_n * D + offset_d, out, mask=tgt_mask)


@libentry()
@triton.jit(do_not_specialize=["label_smoothing", "C", "D"])
def _celoss_probability_2d_kernel(
    inp_ptr,
    tgt_ptr,
    w_ptr,
    out_ptr,
    label_smoothing,
    C,
    D,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = ext.program_id(0)
    pid_n = ext.program_id(1)
    offset_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offset_d < D

    m_i = tl.full([BLOCK_D], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_n = pid_n * C * D
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        inp_mask = (offset_c[:, None] < C) & d_mask[None, :]
        vals = tl.load(
            inp_ptr + base_n + offset_c[:, None] * D + offset_d[None, :],
            mask=inp_mask,
            other=-float("inf"),
        ).to(tl.float32)
        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(inp_mask, tl.exp(vals - new_max[None, :]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    lse = (tl.log(l_i) + m_i)[None, :]
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    smooth_base = label_smoothing / C
    one_minus_ls = 1.0 - label_smoothing
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        w_mask = offset_c < C
        inp_mask = w_mask[:, None] & d_mask[None, :]
        offs = base_n + offset_c[:, None] * D + offset_d[None, :]
        vals = tl.load(inp_ptr + offs, mask=inp_mask, other=0.0).to(tl.float32)
        tgt = tl.load(tgt_ptr + offs, mask=inp_mask, other=0.0).to(tl.float32)
        tgt = tgt * one_minus_ls + smooth_base
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=w_mask, other=0.0).to(tl.float32)
        else:
            w = w_mask.to(tl.float32)
        acc += tl.sum((lse - vals) * tgt * w[:, None], axis=0)

    tl.store(out_ptr + pid_n * D + offset_d, acc, mask=d_mask)


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "C", "D"])
def _celoss_indices_2d_bwd_kernel(
    out_grad_ptr,
    inp_ptr,
    tgt_ptr,
    w_ptr,
    inp_grad_ptr,
    ignore_index,
    weight_sum_ptr,
    C,
    D,
    HAS_WEIGHT: tl.constexpr,
    MEAN_BY_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = ext.program_id(0)
    pid_n = ext.program_id(1)
    offset_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    tgt_mask = offset_d < D

    tgt = tl.load(tgt_ptr + pid_n * D + offset_d, mask=tgt_mask, other=0).to(tl.int32)
    valid_mask = (tgt != ignore_index) & tgt_mask
    safe_tgt = tl.where(valid_mask, tgt, 0)

    mean_num = 1.0
    if MEAN_BY_WEIGHT:
        mean_num = 1.0 / tl.load(weight_sum_ptr)
    out_grad = tl.load(
        out_grad_ptr + pid_n * D + offset_d, mask=tgt_mask, other=0.0
    ).to(tl.float32)
    if HAS_WEIGHT:
        w_tgt = tl.load(w_ptr + safe_tgt, mask=valid_mask, other=0.0).to(tl.float32)
    else:
        w_tgt = valid_mask.to(tl.float32)
    scale = (w_tgt * out_grad * mean_num)[None, :]

    m_i = tl.full([BLOCK_D], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_D], dtype=tl.float32)
    base_n = pid_n * C * D
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        inp_mask = (offset_c[:, None] < C) & tgt_mask[None, :]
        vals = tl.load(
            inp_ptr + base_n + offset_c[:, None] * D + offset_d[None, :],
            mask=inp_mask,
            other=-float("inf"),
        ).to(tl.float32)
        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(inp_mask, tl.exp(vals - new_max[None, :]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    inv_l = (1.0 / l_i)[None, :]
    m_row = m_i[None, :]
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        inp_mask = (offset_c[:, None] < C) & tgt_mask[None, :]
        offs = base_n + offset_c[:, None] * D + offset_d[None, :]
        vals = tl.load(inp_ptr + offs, mask=inp_mask, other=-float("inf")).to(
            tl.float32
        )
        minus_one = (offset_c[:, None] == safe_tgt[None, :]).to(tl.float32)
        grad = (tl.exp(vals - m_row) * inv_l - minus_one) * scale
        grad = tl.where(valid_mask[None, :], grad, 0.0)
        tl.store(inp_grad_ptr + offs, grad, mask=inp_mask)


@libentry()
@triton.jit(do_not_specialize=["ignore_index", "label_smoothing", "C", "D"])
def _celoss_indices_smooth_2d_bwd_kernel(
    out_grad_ptr,
    inp_ptr,
    tgt_ptr,
    w_ptr,
    inp_grad_ptr,
    ignore_index,
    label_smoothing,
    weight_sum_ptr,
    C,
    D,
    HAS_WEIGHT: tl.constexpr,
    MEAN_BY_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = ext.program_id(0)
    pid_n = ext.program_id(1)
    offset_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    tgt_mask = offset_d < D

    tgt = tl.load(tgt_ptr + pid_n * D + offset_d, mask=tgt_mask, other=0).to(tl.int32)
    valid_mask = (tgt != ignore_index) & tgt_mask
    safe_tgt = tl.where(valid_mask, tgt, 0)
    mean_num = 1.0
    if MEAN_BY_WEIGHT:
        denom = tl.load(weight_sum_ptr)
        mean_num = tl.where(denom == 0, float("nan"), 1.0 / denom)
    out_grad = tl.load(
        out_grad_ptr + pid_n * D + offset_d, mask=tgt_mask, other=0.0
    ).to(tl.float32)
    scale = (out_grad * mean_num)[None, :]

    m_i = tl.full([BLOCK_D], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_D], dtype=tl.float32)
    w_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
    smooth_base = label_smoothing / C
    smooth_tgt = 1.0 - label_smoothing + smooth_base
    base_n = pid_n * C * D
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        w_mask = offset_c < C
        inp_mask = w_mask[:, None] & tgt_mask[None, :]
        vals = tl.load(
            inp_ptr + base_n + offset_c[:, None] * D + offset_d[None, :],
            mask=inp_mask,
            other=-float("inf"),
        ).to(tl.float32)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=w_mask, other=0.0).to(tl.float32)
        else:
            w = w_mask.to(tl.float32)
        smooth = tl.where(
            offset_c[:, None] == safe_tgt[None, :], smooth_tgt, smooth_base
        )
        w_sum += tl.sum(smooth * w[:, None], axis=0)

        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(inp_mask, tl.exp(vals - new_max[None, :]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    w_over_l = (w_sum / l_i)[None, :]
    m_row = m_i[None, :]
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        w_mask = offset_c < C
        inp_mask = w_mask[:, None] & tgt_mask[None, :]
        offs = base_n + offset_c[:, None] * D + offset_d[None, :]
        vals = tl.load(inp_ptr + offs, mask=inp_mask, other=-float("inf")).to(
            tl.float32
        )
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=w_mask, other=0.0).to(tl.float32)
        else:
            w = w_mask.to(tl.float32)
        smooth = tl.where(
            offset_c[:, None] == safe_tgt[None, :], smooth_tgt, smooth_base
        )
        grad = (w_over_l * tl.exp(vals - m_row) - smooth * w[:, None]) * scale
        grad = tl.where(valid_mask[None, :], grad, 0.0)
        tl.store(inp_grad_ptr + offs, grad, mask=inp_mask)


@libentry()
@triton.jit(do_not_specialize=["label_smoothing", "mean_num", "C", "D"])
def _celoss_probability_2d_bwd_kernel(
    out_grad_ptr,
    inp_ptr,
    tgt_ptr,
    w_ptr,
    inp_grad_ptr,
    label_smoothing,
    mean_num,
    C,
    D,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = ext.program_id(0)
    pid_n = ext.program_id(1)
    offset_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offset_d < D

    out_grad = tl.load(out_grad_ptr + pid_n * D + offset_d, mask=d_mask, other=0.0).to(
        tl.float32
    )
    scale = (out_grad * mean_num)[None, :]

    m_i = tl.full([BLOCK_D], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_D], dtype=tl.float32)
    w_tgt_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
    smooth_base = label_smoothing / C
    one_minus_ls = 1.0 - label_smoothing
    base_n = pid_n * C * D
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        w_mask = offset_c < C
        inp_mask = w_mask[:, None] & d_mask[None, :]
        offs = base_n + offset_c[:, None] * D + offset_d[None, :]
        vals = tl.load(inp_ptr + offs, mask=inp_mask, other=-float("inf")).to(
            tl.float32
        )
        tgt = tl.load(tgt_ptr + offs, mask=inp_mask, other=0.0).to(tl.float32)
        tgt = tgt * one_minus_ls + smooth_base
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=w_mask, other=0.0).to(tl.float32)
        else:
            w = w_mask.to(tl.float32)
        w_tgt_sum += tl.sum(tgt * w[:, None], axis=0)

        blk_max = tl.max(vals, axis=0)
        new_max = tl.maximum(m_i, blk_max)
        p = tl.where(inp_mask, tl.exp(vals - new_max[None, :]), 0.0)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_max))
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = new_max

    w_over_l = (w_tgt_sum / l_i)[None, :]
    m_row = m_i[None, :]
    for off in range(0, C, BLOCK_C):
        offset_c = off + tl.arange(0, BLOCK_C)
        w_mask = offset_c < C
        inp_mask = w_mask[:, None] & d_mask[None, :]
        offs = base_n + offset_c[:, None] * D + offset_d[None, :]
        vals = tl.load(inp_ptr + offs, mask=inp_mask, other=0.0).to(tl.float32)
        tgt = tl.load(tgt_ptr + offs, mask=inp_mask, other=0.0).to(tl.float32)
        tgt = tgt * one_minus_ls + smooth_base
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offset_c, mask=w_mask, other=0.0).to(tl.float32)
        else:
            w = w_mask.to(tl.float32)
        grad = (w_over_l * tl.exp(vals - m_row) - tgt * w[:, None]) * scale
        tl.store(inp_grad_ptr + offs, grad, mask=inp_mask)


@libentry()
@triton.jit(do_not_specialize=["N", "scale_val"])
def _sum_and_scale_kernel(
    inp_ptr,
    wgt_ptr,
    out_ptr,
    mean_num_ptr,
    N,
    scale_val,
    SCALE_BY_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SMOOTHED: tl.constexpr = False,
):
    mid_sum = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if SCALE_BY_W:
        mid_wgt = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if SMOOTHED:
            has_nonzero_weight = tl.full((BLOCK_N,), False, tl.int1)
        for off in range(0, N, BLOCK_N):
            offset = off + tl.arange(0, BLOCK_N)
            mask = offset < N
            mid_sum += tl.load(inp_ptr + offset, mask=mask, other=0.0)
            weights = tl.load(wgt_ptr + offset, mask=mask, other=0.0)
            mid_wgt += weights
            if SMOOTHED:
                has_nonzero_weight |= weights != 0.0
        out_val = tl.sum(mid_sum, axis=0)
        denom = tl.sum(mid_wgt, axis=0)
        tl.store(mean_num_ptr, denom)
        if SMOOTHED:
            # Native computes the hard-target term separately, yielding 0/0
            # when all target weights are zero, even if the smooth loss is nonzero.
            all_weights_zero = tl.sum(has_nonzero_weight.to(tl.int32), axis=0) == 0
            out_val = tl.where(all_weights_zero, 0.0, out_val)
    else:
        for off in range(0, N, BLOCK_N):
            offset = off + tl.arange(0, BLOCK_N)
            mask = offset < N
            mid_sum += tl.load(inp_ptr + offset, mask=mask, other=0.0)
        out_val = tl.sum(mid_sum, axis=0)
        denom = scale_val
    tl.store(out_ptr, out_val / denom)


def _empty_scalar(dtype, device):
    if is_double_die_enabled():
        return torch.ops.lpu.empty_with_format(
            [], dtype=dtype, device=device, split_dim=None, die_affinity=0
        )
    return torch.empty([], dtype=dtype, device=device)


class CrossEntropyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, target, weight, reduction, ignore_index, label_smoothing):
        logger.debug("GEMS_EVAS CROSS_ENTROPY_LOSS_FORWARD")

        shape = list(inp.shape)
        dim = inp.ndim
        N = 1 if dim == 1 else shape[0]
        C = shape[0] if dim == 1 else shape[1]
        D = math.prod(shape[2:])
        axis = 0 if dim == 1 else 1
        del shape[axis]
        ctx.empty_batch = N * D == 0
        if ctx.empty_batch:
            ctx.save_for_backward(inp)
            if reduction == 0:
                return torch.empty(shape, dtype=inp.dtype, device=inp.device)
            value = float("nan") if reduction == 1 else 0.0
            return torch.full((), value, dtype=inp.dtype, device=inp.device)
        if C == 0:
            raise ValueError("cross_entropy_loss requires a nonempty class dimension")

        inp = inp.contiguous()
        tgt = target.contiguous()
        weight = weight.contiguous() if weight is not None else None
        if weight is not None and is_double_die_enabled() and weight.split_dim() != -1:
            weight = copy_to_die(weight, 0)
        is_prob = tgt.ndim == dim
        has_weight = weight is not None
        dummy_w = weight if has_weight else inp

        out = torch.empty(shape, dtype=torch.float32, device=inp.device)
        w_tgt = None

        if not is_prob:
            tgt_i32, ignore_idx_i32 = _prepare_int32_target(tgt, ignore_index)
            w_tgt = torch.empty(shape, dtype=torch.float32, device=inp.device)
        else:
            tgt_i32 = tgt
            ignore_idx_i32 = int(ignore_index)

        with torch_device_fn.device(inp.device):
            if D == 1:
                block_c = min(2048, max(16, triton.next_power_of_2(C)))
                grid = (N,)
                if is_prob:
                    _celoss_probability_1d_kernel[grid](
                        inp,
                        tgt,
                        dummy_w,
                        out,
                        float(label_smoothing),
                        C,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        num_warps=1,
                        num_stages=1,
                    )
                elif label_smoothing == 0:
                    _celoss_indices_1d_kernel[grid](
                        inp,
                        tgt_i32,
                        dummy_w,
                        out,
                        w_tgt,
                        ignore_idx_i32,
                        C,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        num_warps=1,
                        num_stages=1,
                    )
                else:
                    _celoss_indices_smooth_1d_kernel[grid](
                        inp,
                        tgt_i32,
                        dummy_w,
                        out,
                        w_tgt,
                        ignore_idx_i32,
                        float(label_smoothing),
                        C,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        num_warps=1,
                        num_stages=1,
                    )
            else:
                block_d = min(32, max(2, triton.next_power_of_2(D)))
                block_c = min(256, max(16, triton.next_power_of_2(C)))
                grid = (triton.cdiv(D, block_d), N)
                if is_prob:
                    _celoss_probability_2d_kernel[grid](
                        inp,
                        tgt,
                        dummy_w,
                        out,
                        float(label_smoothing),
                        C,
                        D,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        BLOCK_D=block_d,
                        num_warps=1,
                        num_stages=1,
                    )
                elif label_smoothing == 0:
                    _celoss_indices_2d_kernel[grid](
                        inp,
                        tgt_i32,
                        dummy_w,
                        out,
                        w_tgt,
                        ignore_idx_i32,
                        C,
                        D,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        BLOCK_D=block_d,
                        num_warps=1,
                        num_stages=1,
                    )
                else:
                    _celoss_indices_smooth_2d_kernel[grid](
                        inp,
                        tgt_i32,
                        dummy_w,
                        out,
                        w_tgt,
                        ignore_idx_i32,
                        float(label_smoothing),
                        C,
                        D,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        BLOCK_D=block_d,
                        num_warps=1,
                        num_stages=1,
                    )

            wgt_sum = None
            if reduction == 1:  # MEAN
                out_reduce = _empty_scalar(inp.dtype, inp.device)
                block_n = min(1024, max(16, triton.next_power_of_2(N * D)))
                if is_prob:
                    _sum_and_scale_kernel[(1,)](
                        out,
                        out,
                        out_reduce,
                        out_reduce,
                        N * D,
                        float(N * D),
                        SCALE_BY_W=False,
                        BLOCK_N=block_n,
                        num_warps=1,
                        num_stages=1,
                    )
                else:
                    wgt_sum = _empty_scalar(torch.float32, inp.device)
                    _sum_and_scale_kernel[(1,)](
                        out,
                        w_tgt,
                        out_reduce,
                        wgt_sum,
                        N * D,
                        1.0,
                        SCALE_BY_W=True,
                        BLOCK_N=block_n,
                        SMOOTHED=label_smoothing > 0,
                        num_warps=1,
                        num_stages=1,
                    )
                out = out_reduce
            elif reduction == 2:  # SUM
                out_reduce = _empty_scalar(inp.dtype, inp.device)
                block_n = min(1024, max(16, triton.next_power_of_2(N * D)))
                _sum_and_scale_kernel[(1,)](
                    out,
                    out,
                    out_reduce,
                    out_reduce,
                    N * D,
                    1.0,
                    SCALE_BY_W=False,
                    BLOCK_N=block_n,
                    num_warps=1,
                    num_stages=1,
                )
                out = out_reduce

        if inp.requires_grad:
            ctx.save_for_backward(inp, tgt_i32, weight, wgt_sum)
            ctx.N = N
            ctx.C = C
            ctx.D = D
            ctx.is_prob = is_prob
            ctx.ignore_index = ignore_idx_i32
            ctx.label_smoothing = float(label_smoothing)
            ctx.shape = shape
            ctx.prob_mean_scale = 1.0 / (N * D) if is_prob and reduction == 1 else 1.0

        return out.to(inp.dtype)

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_EVAS CROSS_ENTROPY_LOSS_BACKWARD")

        if ctx.empty_batch:
            (inp,) = ctx.saved_tensors
            return torch.empty_like(inp), None, None, None, None, None

        inp, tgt_saved, weight, weight_sum = ctx.saved_tensors
        N = ctx.N
        C = ctx.C
        D = ctx.D
        is_prob = ctx.is_prob
        ignore_index = ctx.ignore_index
        label_smoothing = ctx.label_smoothing
        shape = ctx.shape

        out_grad = out_grad.broadcast_to(shape).contiguous()
        inp_grad = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
        has_weight = weight is not None
        dummy_w = weight if has_weight else inp
        mean_by_weight = weight_sum is not None
        weight_sum_arg = weight_sum if mean_by_weight else dummy_w

        with torch_device_fn.device(inp.device):
            if D == 1:
                block_c = min(2048, max(16, triton.next_power_of_2(C)))
                grid = (N,)
                if is_prob:
                    _celoss_probability_1d_bwd_kernel[grid](
                        out_grad,
                        inp,
                        tgt_saved,
                        dummy_w,
                        inp_grad,
                        label_smoothing,
                        ctx.prob_mean_scale,
                        C,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        num_warps=1,
                        num_stages=1,
                    )
                elif label_smoothing == 0:
                    _celoss_indices_1d_bwd_kernel[grid](
                        out_grad,
                        inp,
                        tgt_saved,
                        dummy_w,
                        inp_grad,
                        ignore_index,
                        weight_sum_arg,
                        C,
                        HAS_WEIGHT=has_weight,
                        MEAN_BY_WEIGHT=mean_by_weight,
                        BLOCK_C=block_c,
                        num_warps=1,
                        num_stages=1,
                    )
                else:
                    _celoss_indices_smooth_1d_bwd_kernel[grid](
                        out_grad,
                        inp,
                        tgt_saved,
                        dummy_w,
                        inp_grad,
                        ignore_index,
                        label_smoothing,
                        weight_sum_arg,
                        C,
                        HAS_WEIGHT=has_weight,
                        MEAN_BY_WEIGHT=mean_by_weight,
                        BLOCK_C=block_c,
                        num_warps=1,
                        num_stages=1,
                    )
            else:
                block_d = min(32, max(2, triton.next_power_of_2(D)))
                block_c = min(256, max(16, triton.next_power_of_2(C)))
                grid = (triton.cdiv(D, block_d), N)
                if is_prob:
                    _celoss_probability_2d_bwd_kernel[grid](
                        out_grad,
                        inp,
                        tgt_saved,
                        dummy_w,
                        inp_grad,
                        label_smoothing,
                        ctx.prob_mean_scale,
                        C,
                        D,
                        HAS_WEIGHT=has_weight,
                        BLOCK_C=block_c,
                        BLOCK_D=block_d,
                        num_warps=1,
                        num_stages=1,
                    )
                elif label_smoothing == 0:
                    _celoss_indices_2d_bwd_kernel[grid](
                        out_grad,
                        inp,
                        tgt_saved,
                        dummy_w,
                        inp_grad,
                        ignore_index,
                        weight_sum_arg,
                        C,
                        D,
                        HAS_WEIGHT=has_weight,
                        MEAN_BY_WEIGHT=mean_by_weight,
                        BLOCK_C=block_c,
                        BLOCK_D=block_d,
                        num_warps=1,
                        num_stages=1,
                    )
                else:
                    _celoss_indices_smooth_2d_bwd_kernel[grid](
                        out_grad,
                        inp,
                        tgt_saved,
                        dummy_w,
                        inp_grad,
                        ignore_index,
                        label_smoothing,
                        weight_sum_arg,
                        C,
                        D,
                        HAS_WEIGHT=has_weight,
                        MEAN_BY_WEIGHT=mean_by_weight,
                        BLOCK_C=block_c,
                        BLOCK_D=block_d,
                        num_warps=1,
                        num_stages=1,
                    )
        return inp_grad, None, None, None, None, None


def cross_entropy_loss(
    inp, target, weight=None, reduction="mean", ignore_index=-100, label_smoothing=0.0
):
    logger.debug("GEMS_EVAS CROSS_ENTROPY_LOSS")
    return CrossEntropyLoss.apply(
        inp,
        target,
        weight,
        _Reduction.get_enum(reduction),
        ignore_index,
        label_smoothing,
    )
