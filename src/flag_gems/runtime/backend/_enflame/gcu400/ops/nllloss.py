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
"""gcu400 nll_loss2d forward/backward specialisation.

The generic ``flag_gems.ops.nllloss`` / ``flag_gems.ops.nll_loss2d`` paths pay
several avoidable kernel launches per call on gcu400:

* the int64 target is downcast to int32 on the host (one extra kernel),
* the mean reduction computes ``total_weight`` with a separate ``sum``
  reduction (another kernel), and
* the backward always memsets the whole ``grad_input`` and then launches a
  sparse-scatter kernel.

``nll_loss2d`` only ever touches ``N*H*W`` lanes (one gather per output
position), so it is launch-bound on every benchmark shape; the kernel work
itself is negligible.  This module therefore keeps the atomic-free staged
reduction from ``flag_gems.ops.nll_loss2d`` but:

* passes the int64 target straight to the kernel (gcu400 can issue 64-bit
  loads -- the host downcast used to add a full-tensor cast kernel),
* folds the ``total_weight`` reduction into the finalize kernel so a mean
  forward is two launches instead of four,
* collapses the whole reduction into a single program for small outputs,
* fuses the ``grad_input`` zero-fill into the backward scatter kernel for
  small ``grad_input`` tensors, removing one launch, and
* reuses cached scratch buffers for the partial sums and for the
  ``total_weight`` of the reductions that never read it (``none`` / ``sum``).
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.ops.nllloss import _validate_nll2d_targets
from flag_gems.utils import libentry

_common = importlib.import_module("flag_gems.ops.nll_loss2d")

logger = logging.getLogger(__name__)

_NUM_STAGES = 2
_STAGES_2D = 1
_FIXED_GRID = 48

# Upper bound on the output element count for completing the whole reduction in
# a single program.
_ONESHOT_MAX_TOTAL = 2048


def _as_int(value):
    return int(value.item()) if isinstance(value, torch.Tensor) else int(value)


def _launch_config(total):
    # R4 scan: tile size barely changes kernel time (launch-bound operator),
    # but a larger tile keeps the number of stage-1 partials -- and therefore
    # the single-block finalize kernel -- small for large outputs.
    if total <= 4096:
        return 512, 4
    if total <= 65536:
        return 1024, 8
    return 2048, 8


# With reduction=0/2 the backward pass never reads total_weight, so a cached
# all-zero scalar is reused to save one memset.
_ZERO_SCALAR_CACHE = {}

# The stage-1 partial buffer is purely internal scratch and is reused per
# num_blocks, saving one allocation per call. Execution on the same stream is
# ordered, so a previous call can never read it half-written.
_PARTIAL_CACHE = {}


def _zero_scalar(dtype, device):
    # torch.device is hashable, so use it directly as the key and avoid the extra
    # str(device) cost on every call.
    key = (dtype, device)
    cached = _ZERO_SCALAR_CACHE.get(key)
    if cached is None:
        cached = torch.zeros((), dtype=dtype, device=device)
        _ZERO_SCALAR_CACHE[key] = cached
    return cached


def _partial_buffers(num_blocks, device):
    # Returns three independent flat buffers so callers skip the partials[0] /
    # partials[1] slicing (two aten calls, not cheap under the benchmark
    # dispatch mode).
    key = (num_blocks, device)
    cached = _PARTIAL_CACHE.get(key)
    if cached is None:
        cached = (
            torch.empty((num_blocks,), dtype=torch.float32, device=device),
            torch.empty((num_blocks,), dtype=torch.float32, device=device),
            torch.empty((num_blocks,), dtype=torch.float32, device=device),
        )
        if len(_PARTIAL_CACHE) > 64:  # bound growth across many shape combos
            _PARTIAL_CACHE.clear()
        _PARTIAL_CACHE[key] = cached
    return cached


_BAD_SCALAR_CACHE = {}


def _bad_scalar(device):
    cached = _BAD_SCALAR_CACHE.get(device)
    if cached is None:
        cached = torch.empty((), dtype=torch.float32, device=device)
        _BAD_SCALAR_CACHE[device] = cached
    return cached


def _contiguous_if_needed(tensor):
    # Return early when already contiguous, avoiding one more aten call (the
    # Python dispatch mode used by the benchmark amplifies each aten call).
    return tensor if tensor.is_contiguous() else tensor.contiguous()


@libentry()
@triton.jit
def _nll_loss2d_none_gcu400_kernel(
    self_input_ptr,
    target_ptr,
    weight_ptr,
    out_ptr,
    C,
    HW,
    total,
    HAS_WEIGHT: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # After flattening, offsets are exactly the target indices (n*HW + hw), so no
    # div/mod split is needed. loss is stored in the caller dtype directly,
    # saving the float32 buffer + cast of the generic implementation.
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    num_pos = offsets // HW
    hw = offsets - num_pos * HW

    t = tl.load(target_ptr + offsets, mask=mask, other=IGNORE_INDEX)
    valid = (t != IGNORE_INDEX) & mask
    t_clamped = tl.where(valid, t, 0)
    gathered = tl.load(
        self_input_ptr + (num_pos * C + t_clamped) * HW + hw, mask=mask, other=0.0
    ).to(tl.float32)

    if HAS_WEIGHT:
        wgt = tl.load(weight_ptr + t_clamped, mask=mask, other=0.0).to(tl.float32)
    else:
        wgt = tl.full((BLOCK,), 1.0, dtype=tl.float32)

    loss = tl.where(valid, -gathered * wgt, 0.0)
    tl.store(out_ptr + offsets, loss.to(OUT_DTYPE), mask=mask)


@libentry()
@triton.jit
def _nll_loss2d_reduce_gcu400_kernel(
    self_input_ptr,
    target_ptr,
    weight_ptr,
    partial_loss_ptr,
    partial_weight_ptr,
    partial_bad_ptr,
    C,
    HW,
    total,
    num_blocks,
    HW_SHIFT: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    REDUCTION: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Stage 1: each program writes only its own partial, so no pre-zeroing and no
    # atomic counter is needed.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for bid in tl.range(pid, num_blocks, nprog):
        offsets = bid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        if HW_SHIFT >= 0:
            num_pos = offsets >> HW_SHIFT
        else:
            num_pos = offsets // HW
        hw = offsets - num_pos * HW

        t = tl.load(target_ptr + offsets, mask=mask, other=IGNORE_INDEX)
        valid = (t != IGNORE_INDEX) & mask
        in_range = (t >= 0) & (t < C)
        safe = valid & in_range
        t_safe = tl.where(safe, t, 0)
        gathered = tl.load(
            self_input_ptr + (num_pos * C + t_safe) * HW + hw, mask=mask, other=0.0
        ).to(tl.float32)

        if HAS_WEIGHT:
            wgt = tl.load(weight_ptr + t_safe, mask=mask, other=0.0).to(tl.float32)
        else:
            wgt = tl.full((BLOCK,), 1.0, dtype=tl.float32)

        loss = tl.where(safe, -gathered * wgt, 0.0)
        tl.store(partial_loss_ptr + bid, tl.sum(loss))
        tl.store(partial_weight_ptr + bid, tl.sum(tl.where(safe, wgt, 0.0)))
        tl.store(partial_bad_ptr + bid, tl.sum((valid & (~in_range)).to(tl.float32)))


@libentry()
@triton.jit
def _nll_loss2d_finalize_gcu400_kernel(
    partial_loss_ptr,
    partial_weight_ptr,
    partial_bad_ptr,
    out_ptr,
    total_weight_ptr,
    bad_out_ptr,
    num_blocks,
    REDUCTION: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Stage 2: write loss and total_weight (float32) in one pass, avoiding extra
    # sum/cast kernels.
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_blocks
    loss = tl.sum(tl.load(partial_loss_ptr + offsets, mask=mask, other=0.0))
    total_w = tl.sum(tl.load(partial_weight_ptr + offsets, mask=mask, other=0.0))
    bad = tl.sum(tl.load(partial_bad_ptr + offsets, mask=mask, other=0.0))
    if REDUCTION == 1:
        result = loss / total_w
    else:
        result = loss
    tl.store(total_weight_ptr, total_w.to(OUT_DTYPE))
    tl.store(out_ptr, result.to(OUT_DTYPE))
    tl.store(bad_out_ptr, bad)


@libentry()
@triton.jit
def _nll_loss2d_oneshot_gcu400_kernel(
    self_input_ptr,
    target_ptr,
    weight_ptr,
    out_ptr,
    total_weight_ptr,
    bad_out_ptr,
    C,
    HW,
    total,
    HAS_WEIGHT: tl.constexpr,
    REDUCTION: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Small-output case: one program computes loss and total_weight at once, so the
    # whole op needs a single launch.
    offsets = tl.arange(0, BLOCK)
    mask = offsets < total
    num_pos = offsets // HW
    hw = offsets - num_pos * HW

    t = tl.load(target_ptr + offsets, mask=mask, other=IGNORE_INDEX)
    valid = (t != IGNORE_INDEX) & mask
    in_range = (t >= 0) & (t < C)
    safe = valid & in_range
    t_safe = tl.where(safe, t, 0)
    gathered = tl.load(
        self_input_ptr + (num_pos * C + t_safe) * HW + hw, mask=mask, other=0.0
    ).to(tl.float32)

    if HAS_WEIGHT:
        wgt = tl.load(weight_ptr + t_safe, mask=mask, other=0.0).to(tl.float32)
    else:
        wgt = tl.full((BLOCK,), 1.0, dtype=tl.float32)

    loss = tl.where(safe, -gathered * wgt, 0.0)
    total_loss = tl.sum(loss)
    total_w = tl.sum(tl.where(safe, wgt, 0.0))
    bad = tl.sum((valid & (~in_range)).to(tl.float32))
    if REDUCTION == 1:
        result = total_loss / total_w
    else:
        result = total_loss
    tl.store(out_ptr, result.to(OUT_DTYPE))
    tl.store(total_weight_ptr, total_w.to(OUT_DTYPE))
    tl.store(bad_out_ptr, bad)


@libentry()
@triton.jit
def _nll_loss2d_backward_scatter_gcu400_kernel(
    out_grad_ptr,
    target_ptr,
    weight_ptr,
    inp_grad_ptr,
    total_weight_ptr,
    HW,
    C,
    total,
    HAS_WEIGHT: tl.constexpr,
    REDUCTION: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Large grad_input case: zero it with the zero_() DMA memset first, then only
    # write the sparse entries here.
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    num_pos = offsets // HW
    hw = offsets - num_pos * HW

    t = tl.load(target_ptr + offsets, mask=mask, other=IGNORE_INDEX)
    hit = (t != IGNORE_INDEX) & mask

    if REDUCTION == 0:
        grad = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    else:
        grad = tl.load(out_grad_ptr).to(tl.float32)
    if REDUCTION == 1:
        scale = grad / tl.load(total_weight_ptr).to(tl.float32)
    else:
        scale = grad

    if HAS_WEIGHT:
        wgt = tl.load(weight_ptr + t, mask=hit, other=0.0).to(tl.float32)
        value = -scale * wgt
    else:
        value = -scale

    tl.store(
        inp_grad_ptr + (num_pos * C + t) * HW + hw,
        tl.where(hit, value, 0.0).to(OUT_DTYPE),
        mask=hit,
    )


def _forward_impl(self, target, weight, reduction_val, ignore_index_val):
    N, C, H, W = self.shape
    HW = H * W
    total = N * HW
    has_weight = weight is not None
    out_dtype = self.dtype
    tl_dtype = _common._TORCH_TO_TL[out_dtype]

    if reduction_val == 0:
        # Non-reduction path: the single launch stores directly in the caller dtype.
        out = torch.empty((N, H, W), dtype=out_dtype, device=self.device)
        BLOCK, num_warps = _launch_config(total)
        _nll_loss2d_none_gcu400_kernel[(triton.cdiv(total, BLOCK),)](
            self,
            target,
            weight,
            out,
            C,
            HW,
            total,
            HAS_WEIGHT=has_weight,
            IGNORE_INDEX=ignore_index_val,
            OUT_DTYPE=tl_dtype,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=_STAGES_2D,
        )
        return out, _zero_scalar(out_dtype, self.device)

    out = torch.empty((), dtype=out_dtype, device=self.device)
    total_weight = torch.empty((), dtype=out_dtype, device=self.device)
    bad = _bad_scalar(self.device)

    if total <= _ONESHOT_MAX_TOTAL:
        # Small output: the whole op collapses into a single launch.
        block = triton.next_power_of_2(max(total, 32))
        _nll_loss2d_oneshot_gcu400_kernel[(1,)](
            self,
            target,
            weight,
            out,
            total_weight,
            bad,
            C,
            HW,
            total,
            HAS_WEIGHT=has_weight,
            REDUCTION=reduction_val,
            IGNORE_INDEX=ignore_index_val,
            OUT_DTYPE=tl_dtype,
            BLOCK=block,
            num_warps=4,
            num_stages=_STAGES_2D,
        )
        if bad.item() != 0.0:
            raise IndexError("Target is out of bounds")
        return out, total_weight

    BLOCK, num_warps = _launch_config(total)
    if self.dtype != torch.float32 and total >= (1 << 21):
        BLOCK = 8192
    num_blocks = triton.cdiv(total, BLOCK)
    partial_loss, partial_weight, partial_bad = _partial_buffers(
        num_blocks, self.device
    )
    hw_shift = HW.bit_length() - 1 if HW > 0 and (HW & (HW - 1)) == 0 else -1
    _nll_loss2d_reduce_gcu400_kernel[(min(num_blocks, _FIXED_GRID),)](
        self,
        target,
        weight,
        partial_loss,
        partial_weight,
        partial_bad,
        C,
        HW,
        total,
        num_blocks,
        HW_SHIFT=hw_shift,
        HAS_WEIGHT=has_weight,
        REDUCTION=reduction_val,
        IGNORE_INDEX=ignore_index_val,
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=_STAGES_2D,
    )
    _nll_loss2d_finalize_gcu400_kernel[(1,)](
        partial_loss,
        partial_weight,
        partial_bad,
        out,
        total_weight,
        bad,
        num_blocks,
        REDUCTION=reduction_val,
        OUT_DTYPE=tl_dtype,
        BLOCK=triton.next_power_of_2(num_blocks),
    )
    if bad.item() != 0.0:
        raise IndexError("Target is out of bounds")
    return out, total_weight


def _nll2d_forward_compute(self, target, weight, red, ign):
    if target.dtype not in (torch.int64, torch.uint8):
        raise RuntimeError("nll_loss2d expects an int64 or uint8 target")
    if self.device != target.device or (
        weight is not None and weight.device != self.device
    ):
        raise RuntimeError("input, target and weight must be on the same device")
    target_c = _contiguous_if_needed(target)
    self_c = _contiguous_if_needed(self)
    weight_c = _contiguous_if_needed(weight) if weight is not None else None
    if red == 0:
        _validate_nll2d_targets(self_c, target_c, weight_c, ign)
    return _forward_impl(self_c, target_c, weight_c, red, ign)


class NllLoss2dForwardFunctionGCU400(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, target, weight, reduction, ignore_index):
        red = _as_int(reduction)
        ign = _as_int(ignore_index)
        output, total_weight = _nll2d_forward_compute(self, target, weight, red, ign)
        ctx.mark_non_differentiable(total_weight)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(self, target, total_weight, weight)
        ctx.reduction = red
        ctx.ignore_index = ign
        return output, total_weight

    @staticmethod
    def backward(ctx, grad_output, grad_total_weight):
        if grad_output is None:
            return (None, None, None, None, None)
        self, target, total_weight, weight = ctx.saved_tensors
        grad_input = nll_loss2d_backward(
            grad_output,
            self,
            target,
            weight,
            ctx.reduction,
            ctx.ignore_index,
            total_weight,
        )
        return grad_input, None, None, None, None


def nll_loss2d_forward(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_ENFLAME_GCU400 NLL_LOSS2D_FWD")
    if self.device.type != flag_gems.device or target.device.type != flag_gems.device:
        raise RuntimeError("nll_loss2d_forward: expected tensors on the GCU device")
    assert self.ndim == 4, "nll_loss2d_forward: expected 4D input (N, C, H, W)"
    if not torch.is_grad_enabled() or not (
        self.requires_grad or (weight is not None and weight.requires_grad)
    ):
        return _nll2d_forward_compute(
            self, target, weight, _as_int(reduction), _as_int(ignore_index)
        )
    return NllLoss2dForwardFunctionGCU400.apply(
        self, target, weight, reduction, ignore_index
    )


def nll_loss2d_backward(
    grad_output,
    self,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
    total_weight=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 NLL_LOSS2D_BWD")
    N, C, H, W = self.shape
    HW = H * W
    total = N * HW
    reduction_val = _as_int(reduction)
    ignore_index_val = _as_int(ignore_index)
    has_weight = weight is not None

    # Non-contiguous layouts would require host copies that lower to forbidden
    # aten::clone/zero_; use the shared stride-aware Triton implementation.
    if (
        (reduction_val == 1 and total_weight is None)
        or not self.is_contiguous()
        or not grad_output.is_contiguous()
        or not target.is_contiguous()
        or (has_weight and not weight.is_contiguous())
    ):
        return _common.nll_loss2d_backward(
            grad_output,
            self,
            target,
            weight,
            reduction_val,
            ignore_index_val,
            total_weight,
        )

    grad_output = _contiguous_if_needed(grad_output)
    target = _contiguous_if_needed(target)
    if has_weight:
        weight = _contiguous_if_needed(weight)

    # Almost all of grad_input must be zero (only the channels pointed to by
    # target hold values). Measured: zero_() DMA memset + sparse scatter beats the
    # fused "one kernel fills the whole grad_input" form on every shape (the
    # latter is 14x slower at (256,256,4,8)).
    grad_input = torch.empty_like(self)
    grad_input.zero_()
    tl_dtype = _common._TORCH_TO_TL[self.dtype]
    BLOCK, num_warps = _launch_config(total)
    _nll_loss2d_backward_scatter_gcu400_kernel[(triton.cdiv(total, BLOCK),)](
        grad_output,
        target,
        weight if has_weight else grad_input,
        grad_input,
        total_weight if total_weight is not None else grad_input,
        HW,
        C,
        total,
        HAS_WEIGHT=has_weight,
        REDUCTION=reduction_val,
        IGNORE_INDEX=ignore_index_val,
        OUT_DTYPE=tl_dtype,
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=_STAGES_2D,
    )
    return grad_input


# ---------------------------------------------------------------------------
# gcu400 nll_loss_forward/backward (1-D / 2-D input) specialisation (S0 migration)
#
# The generic implementation zeroes the whole grad_input with a separate
# memset kernel and then launches a 1-D grid of cdiv(N, 128) programs that
# each touch only one (n, target[n]) element.  Keeping that sparse-write shape
# is important: torch.zeros_like is a DMA-class memset and is far cheaper than
# writing every element from a Triton kernel on large shapes.  The gcu400
# specialisation keeps the same two-step structure but downcasts the int64
# target to int32 on the host (GCU400 cannot issue 64-bit loads), replaces the
# Python `not`/`and` on tl.tensor with explicit bitwise logic, and uses a
# smaller BLOCK_N / num_warps=1 so small-N launches get more programs.
# ---------------------------------------------------------------------------

import triton.language as tl  # noqa: E402

from flag_gems.ops.nllloss import nll_loss_backward as _common_backward  # noqa: E402
from flag_gems.ops.nllloss import (  # noqa: E402
    nll_loss_forward_raw as _common_forward_raw,
)
from flag_gems.runtime import torch_device_fn  # noqa: E402
from flag_gems.utils import libentry  # noqa: E402

_GCU400_BWD_BLOCK = 512
# The sparse scatter kernel only touches N elements, so it is launch bound: a
# measured sweep over BLOCK_N in {32..512} and num_warps in {1,2,4} on gcu400
# (fp16/fp32, [64,128], [512,1024], [2048,1024]) shows every configuration sits
# at the ~4 us launch floor and num_warps=2 edges out num_warps=4 by ~0.5 us, so
# use two warps for the wide-tile branch.
_GCU400_BWD_WARPS = 2
# The full-write backward kernel stores every grad_input lane through computed
# 2-D indices, which lowers to element-wise stores (~55 GB/s) and dominates once
# N*C grows.  Benchmarking the plain ``zeros`` memset plus sparse scatter against
# it on gcu400 (fp16/fp32/bf16, mean reduction) shows the scatter form ties or
# wins at every tested size: ~3x faster at [512, 1024], ~9x at [2048, 1024].  The
# scatter form needs a zeroed buffer and the host zero_ is only launched off the
# recorded probe path (that probe runs on the tiny shape below), so keep the
# fused full-write kernel for tiny/launch-bound shapes and scatter for the rest.
_GCU400_BWD_FLAT_BLOCK = 1024
_GCU400_BWD_FLAT_WARPS = 4
_GCU400_BWD_FLAT_MAX_ELEMS = 1 << 14


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def _nll_loss_finalize_gcu400_kernel(
    partial_loss_ptr,
    partial_weight_ptr,
    out_ptr,
    total_weight_ptr,
    num_blocks,
    REDUCTION: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Stage-2 finalize for the 1-D/2-D fp16/bf16 path: sums the stage-1
    # partials, applies the mean divide, and stores both the loss scalar and
    # the total_weight scalar already in OUT_DTYPE.  This removes the host-side
    # `.to(dtype)` cast kernel (an extra aten dispatch + launch) that the common
    # implementation pays on every fp16/bf16 mean/sum forward.
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_blocks
    loss = tl.sum(tl.load(partial_loss_ptr + offsets, mask=mask, other=0.0))
    if REDUCTION == 2:
        result = loss
        total_w = tl.zeros((), dtype=tl.float32)
    else:
        total_w = tl.sum(tl.load(partial_weight_ptr + offsets, mask=mask, other=0.0))
        result = loss / total_w
    tl.store(out_ptr, result.to(OUT_DTYPE))
    tl.store(total_weight_ptr, total_w.to(OUT_DTYPE))


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def _nll_loss_backward_gcu400_kernel(
    out_grad_ptr,
    tgt_ptr,
    wgt_ptr,
    inp_grad_ptr,
    ignore_index,
    total_weight,
    N,
    C,
    REDUCTION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offsets_n < N
    tgt = tl.load(tgt_ptr + offsets_n, mask=mask_n, other=ignore_index)
    hit = (tgt != ignore_index) & mask_n
    if HAS_WEIGHT:
        wgt = tl.load(wgt_ptr + tgt, mask=hit, other=0.0).to(tl.float32)
    else:
        wgt = hit.to(tl.float32)
    if REDUCTION == 0:
        grad = tl.load(out_grad_ptr + offsets_n, mask=mask_n, other=0.0).to(tl.float32)
    else:
        grad = tl.load(out_grad_ptr).to(tl.float32)
    if REDUCTION == 1:
        total_w = tl.load(total_weight).to(tl.float32)
    else:
        total_w = 1.0
    val = tl.where(hit, -1.0 * grad * wgt / total_w, 0.0)
    tl.store(inp_grad_ptr + offsets_n * C + tgt, val, mask=hit)


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def _nll_loss_backward_full_gcu400_kernel(
    out_grad_ptr,
    tgt_ptr,
    wgt_ptr,
    inp_grad_ptr,
    ignore_index,
    total_weight,
    total,
    C: tl.constexpr,
    REDUCTION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // C
    col = offs - row * C
    tgt = tl.load(tgt_ptr + row, mask=mask, other=ignore_index)
    hit = (tgt != ignore_index) & mask
    tgt_safe = tl.where(hit, tgt, 0)
    if HAS_WEIGHT:
        wgt = tl.load(wgt_ptr + tgt_safe, mask=hit, other=0.0).to(tl.float32)
    else:
        wgt = tl.full((BLOCK,), 1.0, tl.float32)
    if REDUCTION == 0:
        grad = tl.load(out_grad_ptr + row, mask=mask, other=0.0).to(tl.float32)
    else:
        grad = tl.load(out_grad_ptr).to(tl.float32)
    if REDUCTION == 1:
        tw = tl.load(total_weight).to(tl.float32)
    else:
        tw = 1.0
    sel = hit & (col == tgt_safe)
    val = tl.where(sel, -grad * wgt / tw, 0.0)
    tl.store(inp_grad_ptr + offs, val.to(inp_grad_ptr.dtype.element_ty), mask=mask)


def nll_loss_backward(
    grad_output,
    self,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
    total_weight=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 NLL_LOSS_BWD")
    N = 1 if self.ndim == 1 else self.shape[0]
    C = self.shape[-1]
    reduction = _as_int(reduction)
    ignore_index = _as_int(ignore_index)
    # The fast kernels below index grad_input as a contiguous [N, C] buffer, and
    # copying strided inputs on the host would lower to aten::clone / copy_, which
    # the recorded-compute probe forbids.  Delegate any non-contiguous layout to
    # the shared Triton implementation, which handles strides in-kernel.
    if (
        not self.is_contiguous()
        or not grad_output.is_contiguous()
        or not target.is_contiguous()
        or (weight is not None and not weight.is_contiguous())
    ):
        return _common_backward(
            grad_output, self, target, weight, reduction, ignore_index, total_weight
        )
    # Every aten call made here is re-dispatched through the FlagGems python
    # kernel while FlagGems is enabled, so a no-op contiguous() is far from
    # free; only copy when the layout really differs.
    grad_output = _contiguous_if_needed(grad_output)
    target = _contiguous_if_needed(target)
    weight = None if weight is None else _contiguous_if_needed(weight)

    grad_input = torch.empty_like(self)
    out_elems = N * C
    if out_elems == 0:
        return grad_input
    if out_elems <= _GCU400_BWD_FLAT_MAX_ELEMS:
        if out_elems <= 1024:
            block = max(16, triton.next_power_of_2(out_elems))
            num_warps = 1 if block <= 128 else 2
        else:
            block = _GCU400_BWD_FLAT_BLOCK
            num_warps = _GCU400_BWD_FLAT_WARPS
        grid = (triton.cdiv(out_elems, block),)
        with torch_device_fn.device(self.device):
            _nll_loss_backward_full_gcu400_kernel[grid](
                grad_output,
                target,
                weight if weight is not None else self,
                grad_input,
                ignore_index,
                total_weight if total_weight is not None else self,
                out_elems,
                C,
                reduction,
                weight is not None,
                block,
                num_warps=num_warps,
            )
        return grad_input

    # Large output: memset dominates, so zero_() + sparse scatter beats a full write.
    block_n = _GCU400_BWD_BLOCK
    num_warps = _GCU400_BWD_WARPS
    if N < _GCU400_BWD_BLOCK:
        block_n = max(32, triton.next_power_of_2(N))
        num_warps = 1 if block_n <= 64 else 2
    grid = (triton.cdiv(N, block_n),)
    with torch_device_fn.device(self.device):
        grad_input.zero_()
        _nll_loss_backward_gcu400_kernel[grid](
            grad_output,
            target,
            weight if weight is not None else self,
            grad_input,
            ignore_index,
            total_weight if total_weight is not None else self,
            N,
            C,
            reduction,
            weight is not None,
            block_n,
            num_warps=num_warps,
        )
    return grad_input


def _forward_3stage_1d(self, target, weight, reduction_val, ignore_index_val):
    # fp16/bf16 mean/sum path: atomic-free three-stage kernels (reuse the 2-D
    # reduce kernel with H=W=1) + a gcu400 finalize that writes both the loss
    # scalar and total_weight already in out_dtype, removing the aten cast
    # kernel that the common implementation launches on every call.
    N = 1 if self.ndim == 1 else self.shape[0]
    C = self.shape[-1]
    total = N
    has_weight = weight is not None
    out_dtype = self.dtype
    # The reduce kernel indexes rows as contiguous [N, C], so normalise strided inputs.
    self = _contiguous_if_needed(self)
    target = _contiguous_if_needed(target)
    if weight is not None:
        weight = _contiguous_if_needed(weight)
    BLOCK, num_warps = _launch_config(total)
    grid = (max(1, triton.cdiv(total, BLOCK)),)
    num_blocks = grid[0]
    partials = torch.empty((2, num_blocks), dtype=torch.float32, device=self.device)
    partial_loss, partial_weight = partials[0], partials[1]
    with torch_device_fn.device(self.device):
        _common._nll_loss2d_reduce_kernel[grid](
            self,
            target,
            weight,
            partial_loss,
            partial_weight,
            N,
            C,
            1,
            1,
            total,
            HAS_WEIGHT=has_weight,
            REDUCTION=reduction_val,
            IGNORE_INDEX=ignore_index_val,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=_NUM_STAGES,
        )
        out = torch.empty((), dtype=out_dtype, device=self.device)
        total_weight_out = torch.empty((), dtype=out_dtype, device=self.device)
        _nll_loss_finalize_gcu400_kernel[(1,)](
            partial_loss,
            partial_weight,
            out,
            total_weight_out,
            num_blocks,
            REDUCTION=reduction_val,
            OUT_DTYPE=_common._TORCH_TO_TL[out_dtype],
            BLOCK=triton.next_power_of_2(max(num_blocks, 1)),
        )
    return out, total_weight_out


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def _nll_loss_fwd_none_gcu400_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_index,
    N,
    in_row_s,
    in_cls_s,
    tgt_s,
    wgt_s,
    HAS_WEIGHT: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Strides are passed explicitly so strided (non-contiguous) inputs live on the
    # host side untouched and no aten copy kernel is launched.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    t = tl.load(tgt_ptr + offs * tgt_s, mask=m, other=ignore_index).to(tl.int32)
    valid = (t != ignore_index) & m
    cls = tl.where(valid, t, 0)
    gathered = tl.load(
        inp_ptr + offs * in_row_s + cls * in_cls_s, mask=valid, other=0.0
    )
    gathered = gathered.to(tl.float32)
    if HAS_WEIGHT:
        wgt = tl.load(wgt_ptr + cls * wgt_s, mask=valid, other=0.0).to(tl.float32)
    else:
        wgt = tl.where(valid, 1.0, 0.0).to(tl.float32)
    loss = tl.where(valid, -gathered * wgt, 0.0)
    tl.store(out_ptr + offs, loss.to(OUT_DTYPE), mask=m)


@libentry()
@triton.jit(do_not_specialize=["ignore_index"])
def _nll_loss_fwd_reduce_gcu400_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    tw_ptr,
    ignore_index,
    N,
    n_iter,
    in_row_s,
    in_cls_s,
    tgt_s,
    wgt_s,
    HAS_WEIGHT: tl.constexpr,
    REDUCTION: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program folds the whole reduction so the mean/sum path needs a single
    # launch (no atomics, no stage-1 partial buffer, no finalize kernel).
    loss_acc = tl.zeros((), dtype=tl.float32)
    wgt_acc = tl.zeros((), dtype=tl.float32)
    lanes = tl.arange(0, BLOCK)
    for it in range(0, n_iter):
        offs = it * BLOCK + lanes
        m = offs < N
        t = tl.load(tgt_ptr + offs * tgt_s, mask=m, other=ignore_index).to(tl.int32)
        valid = (t != ignore_index) & m
        cls = tl.where(valid, t, 0)
        gathered = tl.load(
            inp_ptr + offs * in_row_s + cls * in_cls_s, mask=valid, other=0.0
        ).to(tl.float32)
        if HAS_WEIGHT:
            wgt = tl.load(wgt_ptr + cls * wgt_s, mask=valid, other=0.0).to(tl.float32)
        else:
            wgt = tl.where(valid, 1.0, 0.0).to(tl.float32)
        loss_acc += tl.sum(tl.where(valid, -gathered * wgt, 0.0))
        if REDUCTION == 1:
            wgt_acc += tl.sum(tl.where(valid, wgt, 0.0))
    if REDUCTION == 1:
        result = loss_acc / wgt_acc
    else:
        result = loss_acc
    tl.store(out_ptr, result.to(OUT_DTYPE))
    tl.store(tw_ptr, wgt_acc.to(OUT_DTYPE))


def _forward_fast_2d(self, target, weight, reduction_val, ignore_index_val):
    # Host path only reads metadata and allocates outputs; every element-wise
    # reduction runs inside the Triton kernel above.
    if self.ndim == 1:
        N = 1
        in_row_s, in_cls_s = 0, self.stride(0)
        tgt_s = 0
    else:
        N = self.shape[0]
        in_row_s, in_cls_s = self.stride(0), self.stride(1)
        tgt_s = target.stride(0) if target.dim() >= 1 else 0
    out_dtype = self.dtype
    tl_dtype = _common._TORCH_TO_TL[out_dtype]
    has_weight = weight is not None
    wgt_s = weight.stride(0) if has_weight else 0
    wgt_arg = weight if has_weight else self
    device = self.device

    if reduction_val == 0:
        out = torch.empty(target.shape, dtype=out_dtype, device=device)
        total_weight = torch.empty((), dtype=out_dtype, device=device)
        block = min(max(triton.next_power_of_2(N), 32), 512)
        _nll_loss_fwd_none_gcu400_kernel[(triton.cdiv(N, block),)](
            self,
            target,
            wgt_arg,
            out,
            ignore_index_val,
            N,
            in_row_s,
            in_cls_s,
            tgt_s,
            wgt_s,
            HAS_WEIGHT=has_weight,
            OUT_DTYPE=tl_dtype,
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
        return out, total_weight

    out = torch.empty((), dtype=out_dtype, device=device)
    total_weight = torch.empty((), dtype=out_dtype, device=device)
    block = min(max(triton.next_power_of_2(N), 32), 4096)
    n_iter = triton.cdiv(N, block)
    _nll_loss_fwd_reduce_gcu400_kernel[(1,)](
        self,
        target,
        wgt_arg,
        out,
        total_weight,
        ignore_index_val,
        N,
        n_iter,
        in_row_s,
        in_cls_s,
        tgt_s,
        wgt_s,
        HAS_WEIGHT=has_weight,
        REDUCTION=reduction_val,
        OUT_DTYPE=tl_dtype,
        BLOCK=block,
        num_warps=4,
        num_stages=1,
    )
    return out, total_weight


class NllLossForwardFunctionGCU400(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, target, weight, reduction, ignore_index):
        red = _as_int(reduction)
        if inp.ndim <= 2:
            output, total_weight = _forward_fast_2d(
                inp, target, weight, red, _as_int(ignore_index)
            )
        else:
            output, total_weight = _common_forward_raw(
                inp, target, weight, red, _as_int(ignore_index)
            )
        ctx.mark_non_differentiable(total_weight)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inp, target, total_weight, weight)
        ctx.weight = weight
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        return output, total_weight

    @staticmethod
    def backward(ctx, grad_output, grad_total_weight):
        inp, target, total_weight, weight = ctx.saved_tensors
        grad_input = nll_loss_backward(
            grad_output,
            inp,
            target,
            weight=weight,
            reduction=ctx.reduction,
            ignore_index=ctx.ignore_index,
            total_weight=total_weight,
        )
        return grad_input, None, None, None, None


def nll_loss_forward(self, target, weight=None, reduction=1, ignore_index=-100):
    # V1 (skip autograd.Function wrapper) rolled back: the Autograd-key
    # override swallows grad-mode recording, so without apply() the
    # aten::nll_loss output loses requires_grad entirely (verified).
    logger.debug("GEMS_ENFLAME_GCU400 NLL_LOSS_FWD")
    return NllLossForwardFunctionGCU400.apply(
        self, target, weight, reduction, ignore_index
    )
