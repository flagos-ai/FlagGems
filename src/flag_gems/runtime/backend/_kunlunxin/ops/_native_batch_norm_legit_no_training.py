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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._batch_norm_no_update import _batch_norm_no_update_kernel_flat, _flat_block

logger = logging.getLogger(__name__)

_EMPTY_SAVE = {}


def _empty_save(dtype, device):
    """Cached empty (0,)-shaped tensor; inference mode computes no batch stats.

    The dtype follows the platform's own ``aten`` kernel: P800 returns the
    input dtype here, so the autograd wrapper keeps that contract.
    """
    key = (dtype, device)
    t = _EMPTY_SAVE.get(key)
    if t is None:
        t = torch.empty((0,), dtype=dtype, device=device)
        _EMPTY_SAVE[key] = t
    return t


# XPU tuning notes (see ``_batch_norm_no_update``): tiles below 64 lanes
# miscompile scalar+small-tile broadcast math for TILE <= 32, and a 4096-lane
# flat block is the largest size clear of the codegen cliff.
_BWD_BLOCK_MIN = 64
_BWD_BLOCK_MAX = 4096


def _bwd_block(elements):
    return min(_BWD_BLOCK_MAX, max(_BWD_BLOCK_MIN, triton.next_power_of_2(elements)))


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _bn_infer_bwd_input_kernel(
    grad_pointer,  # [N*C*S] contiguous
    weight_pointer,  # [C] or unused
    running_var_pointer,  # [C]
    input_grad_pointer,
    total,
    eps,
    FEAT: tl.constexpr,
    SPATIAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """grad_input = grad_output * weight * rsqrt(running_var + eps).

    Same one-contiguous-run-per-program shape as the forward flat kernel: each
    lane re-derives its channel from the element index with a compile-time
    ``SPATIAL`` (magic-number division) and gathers the statistics from an
    address that repeats every ``SPATIAL`` lanes.  No loop and no cross-lane
    reduction, which is what keeps this path at plain-copy speed on XPU.
    """
    pid = tl.program_id(axis=0)
    gidx = pid * BLOCK + tl.arange(0, BLOCK)
    sid = (gidx // SPATIAL) % FEAT
    inv_std = 1.0 / tl.sqrt(tl.load(running_var_pointer + sid).to(tl.float32) + eps)
    if HAS_WEIGHT:
        scale = tl.load(weight_pointer + sid).to(tl.float32) * inv_std
    else:
        scale = inv_std
    if NEED_MASK:
        mask = gidx < total
        dy = tl.load(grad_pointer + gidx, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            input_grad_pointer + gidx,
            (dy * scale).to(input_grad_pointer.dtype.element_ty),
            mask=mask,
        )
    else:
        dy = tl.load(grad_pointer + gidx).to(tl.float32)
        tl.store(
            input_grad_pointer + gidx,
            (dy * scale).to(input_grad_pointer.dtype.element_ty),
        )


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _bn_infer_bwd_reduce_kernel(
    grad_pointer,  # [N*C*S] contiguous
    input_pointer,  # [N*C*S] contiguous
    running_mean_pointer,  # [C]
    running_var_pointer,  # [C]
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    eps,
    FEAT: tl.constexpr,
    SPATIAL: tl.constexpr,
    NEED_GWEIGHT: tl.constexpr,
    NEED_GBIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Inference-mode grad_weight / grad_bias for one channel per program.

    With running statistics the ATen ``train=False`` gradients are

        grad_weight = sum_{N,S} grad_output * (input - running_mean) * invstd
        grad_bias   = sum_{N,S} grad_output

    The channel's ``batch * spatial`` elements are walked as a flat run and each
    flat offset is mapped back to its (n, s) position with a compile-time
    ``SPATIAL``.  The loop tail uses clamp+``tl.where`` (a mask whose predicate
    depends on the loop counter miscompiles the XPU masked-addptr form), and the
    accumulators stay vectorised until one final cross-lane sum per channel.
    """
    c = tl.program_id(axis=0)
    inv_std = 1.0 / tl.sqrt(tl.load(running_var_pointer + c).to(tl.float32) + eps)
    if NEED_GWEIGHT:
        mean = tl.load(running_mean_pointer + c).to(tl.float32)
    count = batch_dim * SPATIAL
    offs = tl.arange(0, BLOCK)
    acc_w = tl.zeros([BLOCK], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, count, BLOCK):
        flat = start + offs
        valid = flat < count
        safe = tl.minimum(flat, count - 1)
        n = safe // SPATIAL
        a = (n * FEAT + c) * SPATIAL + (safe - n * SPATIAL)
        dy = tl.load(grad_pointer + a).to(tl.float32)
        if NEED_GWEIGHT:
            x = tl.load(input_pointer + a).to(tl.float32)
            acc_w += tl.where(valid, dy * (x - mean), 0.0)
        if NEED_GBIAS:
            acc_b += tl.where(valid, dy, 0.0)
    if NEED_GWEIGHT:
        tl.store(
            weight_grad_pointer + c,
            (tl.sum(acc_w) * inv_std).to(weight_grad_pointer.dtype.element_ty),
        )
    if NEED_GBIAS:
        tl.store(
            bias_grad_pointer + c,
            tl.sum(acc_b).to(bias_grad_pointer.dtype.element_ty),
        )


def _batch_norm_infer_backward(
    input,
    grad_output,
    weight,
    running_mean,
    running_var,
    output_mask,
    eps,
):
    """Return (grad_input, grad_weight, grad_bias) for the inference formula."""
    x = input if input.is_contiguous() else input.contiguous()
    dy = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    need_gi, need_gw, need_gb = output_mask
    batch_dim = x.shape[0]
    feat_dim = x.shape[1]
    spatial = x.numel() // (batch_dim * feat_dim) if batch_dim * feat_dim else 0
    device = x.device
    total = x.numel()

    grad_input = torch.empty_like(x) if need_gi else None
    param_dtype = weight.dtype if weight is not None else x.dtype
    grad_weight = (
        torch.empty((feat_dim,), dtype=param_dtype, device=device) if need_gw else None
    )
    grad_bias = (
        torch.empty((feat_dim,), dtype=param_dtype, device=device) if need_gb else None
    )

    if total > 0:
        with torch_device_fn.device(device):
            if need_gi:
                block = _bwd_block(total)
                _bn_infer_bwd_input_kernel[(triton.cdiv(total, block),)](
                    dy,
                    weight if weight is not None else x,
                    running_var,
                    grad_input,
                    total,
                    float(eps),
                    FEAT=feat_dim,
                    SPATIAL=spatial,
                    HAS_WEIGHT=weight is not None,
                    BLOCK=block,
                    NEED_MASK=(total % block) != 0,
                    num_warps=4,
                )
            if need_gw or need_gb:
                rblock = _bwd_block(batch_dim * spatial)
                _bn_infer_bwd_reduce_kernel[(feat_dim,)](
                    dy,
                    x,
                    running_mean,
                    running_var,
                    grad_weight if need_gw else x,
                    grad_bias if need_gb else x,
                    batch_dim,
                    float(eps),
                    FEAT=feat_dim,
                    SPATIAL=spatial,
                    NEED_GWEIGHT=need_gw,
                    NEED_GBIAS=need_gb,
                    BLOCK=rblock,
                    num_warps=4,
                )
    else:
        if need_gw:
            grad_weight.zero_()
        if need_gb:
            grad_bias.zero_()

    return (
        grad_input.view_as(x) if grad_input is not None else None,
        grad_weight,
        grad_bias,
    )


class _NativeBatchNormLegitNoTraining(torch.autograd.Function):
    """Differentiable wrapper for the inference-only batch normalization.

    ``aten::_native_batch_norm_legit_no_training`` is CompositeImplicitAutograd
    in ATen: the engine derives its backward from ``native_batch_norm_backward``
    with ``train=False`` and empty saved statistics, so the running estimates are
    the normalisation statistics.  Overriding only the device key with a plain
    Triton forward drops that backward and returns a tensor without a
    ``grad_fn``; this Function supplies it and the Autograd fallthrough in
    ``flag_gems/__init__.py`` lets the wrapper own the differentiable path.
    """

    @staticmethod
    def forward(ctx, input, weight, bias, running_mean, running_var, momentum, eps):
        with torch.no_grad():
            output, save_mean, save_var = _native_batch_norm_legit_no_training(
                input, weight, bias, running_mean, running_var, momentum, eps
            )
        # Only the differentiable operand has to survive to the backward: the
        # running statistics are constants and are kept as plain attributes, which
        # avoids four SavedVariable version-counter registrations per call (that
        # bookkeeping dominates the latency of the small shapes).
        ctx.save_for_backward(input)
        ctx.weight = weight
        ctx.running_mean = running_mean
        ctx.running_var = running_var
        ctx.has_weight = weight is not None
        ctx.eps = eps
        ctx.mark_non_differentiable(save_mean, save_var)
        return output, save_mean, save_var

    @staticmethod
    def backward(ctx, grad_output, grad_save_mean, grad_save_var):
        (input,) = ctx.saved_tensors
        needs = ctx.needs_input_grad
        output_mask = [
            bool(needs[0]),
            bool(ctx.has_weight and needs[1]),
            bool(ctx.has_weight and needs[2]),
        ]
        if grad_output is None or not any(output_mask):
            return (None,) * 7
        grad_input, grad_weight, grad_bias = _batch_norm_infer_backward(
            input,
            grad_output,
            ctx.weight,
            ctx.running_mean,
            ctx.running_var,
            output_mask,
            ctx.eps,
        )
        return (
            grad_input,
            grad_weight,
            grad_bias,
            None,
            None,
            None,
            None,
        )


def _native_batch_norm_legit_no_training(
    input,
    weight=None,
    bias=None,
    running_mean=None,
    running_var=None,
    momentum=0.1,
    eps=1e-05,
):
    """Kunlunxin/XPU inference-only batch normalization using running stats.

    Mirrors ``torch.ops.aten._native_batch_norm_legit_no_training``. Each program
    covers one contiguous run of ``BLOCK`` elements and re-derives the per-lane
    channel from the flat index, so the data movement is one contiguous pass and
    the channel statistics come from an address that repeats every ``SPATIAL``
    lanes (see ``_batch_norm_no_update`` for the tuning notes). Returns
    (output, save_mean, save_var)
    where save_mean/save_var are EMPTY, since no batch statistics are computed
    in this mode.

    ``input``, ``weight`` and ``bias`` are differentiable, so the call is wrapped
    in an autograd Function whenever one of them requires a gradient (the same
    contract as the generic implementation).
    """
    logger.debug("GEMS_KUNLUNXIN _NATIVE_BATCH_NORM_LEGIT_NO_TRAINING")

    if torch.is_grad_enabled() and (
        input.requires_grad
        or (weight is not None and weight.requires_grad)
        or (bias is not None and bias.requires_grad)
    ):
        return _NativeBatchNormLegitNoTraining.apply(
            input, weight, bias, running_mean, running_var, momentum, eps
        )

    if running_mean is None or running_var is None:
        raise RuntimeError(
            "running_mean and running_var are required for "
            "_native_batch_norm_legit_no_training"
        )

    channels = input.shape[1]
    if running_mean.numel() != channels or running_var.numel() != channels:
        raise RuntimeError("running statistics must contain one value per channel")

    x = input if input.is_contiguous() else input.contiguous()
    output = torch.empty_like(x)
    n_elements = x.numel()

    if n_elements > 0:
        inner = n_elements // (x.shape[0] * channels)
        block = _flat_block(n_elements)
        has_weight = weight is not None
        has_bias = bias is not None
        with torch_device_fn.device(x.device):
            _batch_norm_no_update_kernel_flat[(triton.cdiv(n_elements, block),)](
                x,
                weight if has_weight else x,
                bias if has_bias else x,
                running_mean,
                running_var,
                output,
                channels,
                n_elements,
                eps,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                BLOCK=block,
                SPATIAL=inner,
                NEED_MASK=(n_elements % block) != 0,
                num_warps=4,
            )

    save_mean = _empty_save(input.dtype, input.device)
    save_var = _empty_save(input.dtype, input.device)
    return output, save_mean, save_var
