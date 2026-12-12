import logging

import torch

from flag_gems.ops.cudnn_batch_norm import _cudnn_batch_norm_impl, _validate

from .copy import copy_
from .cudnn_batch_norm_backward import cudnn_batch_norm_backward
from .isfinite import isfinite
from .native_batch_norm import native_batch_norm
from .where import where_self

logger = logging.getLogger(__name__)


def _match_input_stride(output, input):
    """Return ``output`` laid out with exactly the input strides.

    cuDNN preserves the caller's strides; ``native_batch_norm`` allocates the
    output in a canonical layout, so strides on *singleton* dimensions may
    differ (e.g. an ``as_strided`` view whose size-1 axis keeps a non-unit
    stride).  Those strides do not affect element addresses, so a no-copy
    ``as_strided`` view restores the contract while preserving autograd.
    """
    if output.stride() == input.stride():
        return output
    if input.ndim == 4 and input.is_contiguous(memory_format=torch.channels_last):
        output = output.contiguous(memory_format=torch.channels_last)
    elif input.ndim == 5 and input.is_contiguous(memory_format=torch.channels_last_3d):
        output = output.contiguous(memory_format=torch.channels_last_3d)
    if output.stride() == input.stride():
        return output
    if all(
        output.stride(i) == input.stride(i) or input.shape[i] == 1
        for i in range(input.ndim)
    ):
        return output.as_strided(input.shape, input.stride())
    return output


def _channel_anchor(input):
    """First spatial element of every channel (n = 0), with non-finite -> 0.

    Subtracting this anchor before the statistics reduction keeps the batch
    mean/variance well conditioned for large-offset inputs; the shift cancels
    in the normalized output.
    """
    index = (0, slice(None)) + (0,) * (input.ndim - 2)
    anchor = input[index]
    return where_self(isfinite(anchor), anchor, torch.zeros_like(anchor))


def _cudnn_batch_norm_forward(
    input,
    weight,
    bias,
    running_mean,
    running_var,
    training,
    exponential_average_factor,
    epsilon,
):
    channels = input.shape[1]
    weight_flat = weight.reshape(-1)
    bias_flat = bias.reshape(-1)
    running_mean_flat = None if running_mean is None else running_mean.reshape(-1)
    running_var_flat = None if running_var is None else running_var.reshape(-1)

    anchor = None
    centered = input
    if training and input.dtype == torch.float32:
        anchor = _channel_anchor(input)
        anchor_view = anchor.reshape((1, channels) + (1,) * (input.ndim - 2))
        centered = input - anchor_view

    # Inference reads the running statistics; training updates them below
    # (the vendor kernel's update is biased and must not mutate tensors an
    # autograd node may still reference).
    eager_running_mean = None if training else running_mean_flat
    eager_running_var = None if training else running_var_flat
    out, save_mean, save_invstd = native_batch_norm(
        centered.to(weight_flat.dtype),
        weight_flat,
        bias_flat,
        eager_running_mean,
        eager_running_var,
        training,
        exponential_average_factor,
        epsilon,
    )
    out = _match_input_stride(out.to(input.dtype), input)

    if training:
        save_mean = save_mean.reshape(-1)
        save_invstd = save_invstd.reshape(-1)
        if anchor is not None:
            save_mean = save_mean + anchor
        # The vendor variance reduction drops NaN/Inf, but its mean reduction
        # propagates them.  A non-finite channel mean therefore signals that
        # the true statistics are non-finite: force that channel's inverse
        # std and output to NaN (device-side, no host synchronisation).
        bad_channel = ~isfinite(save_mean)
        save_invstd = save_invstd.masked_fill(bad_channel, float("nan"))
        out = out.masked_fill(
            bad_channel.reshape((1, channels) + (1,) * (input.ndim - 2)),
            float("nan"),
        )
        # masked_fill may canonicalise the layout; restore the caller's
        # strides (no-op for the contiguous case).
        out = _match_input_stride(out, input)
        count = input.numel() // channels
        if running_mean_flat is not None:
            running_mean_flat.copy_(
                (1 - exponential_average_factor) * running_mean_flat
                + exponential_average_factor * save_mean
            )
        if running_var_flat is not None:
            batch_var = (1.0 / (save_invstd * save_invstd) - epsilon).to(
                running_var_flat.dtype
            )
            if count > 1:
                unbiased = batch_var * count / (count - 1)
            else:
                # Unbiased variance of a single sample is 0 / 0.
                unbiased = torch.full_like(batch_var, float("nan"))
            running_var_flat.copy_(
                (1 - exponential_average_factor) * running_var_flat
                + exponential_average_factor * unbiased
            )
    else:
        save_mean = torch.empty(0, device=input.device, dtype=weight.dtype)
        save_invstd = torch.empty_like(save_mean)

    reserve = torch.empty(0, device=input.device, dtype=torch.uint8)
    return out, save_mean, save_invstd, reserve


def _forward_into(input, weight, bias, mean, var, training, factor, eps, out, saved_mean, saved_inv):
    y, m, inv, _ = _cudnn_batch_norm_forward(
        input, weight, bias, mean, var, training, factor, eps
    )
    copy_(out, y)
    if training:
        copy_(saved_mean, m)
        copy_(saved_inv, inv)


def cudnn_batch_norm(
    input,
    weight,
    bias,
    running_mean,
    running_var,
    training,
    exponential_average_factor,
    epsilon,
):
    """Gems entry point for ``aten::cudnn_batch_norm``.

    The vendor torch (2.9.0+cu129 + torch_xmlir SYMBOL_REWRITE XPU shim) ships
    no cuDNN-family ATen kernel, so the statistics come from the Kunlunxin
    native_batch_norm Triton implementation.  The wrapper adapts its results to
    the cuDNN contract:

    * ``cudnn_batch_norm``'s third saved output is cuDNN's *inverse standard
      deviation* (the ATen argument is named ``save_var`` but every consumer,
      including ``cudnn_batch_norm_backward``, treats it as
      ``1/sqrt(var+eps)``), which is ``native_batch_norm``'s ``save_invstd``.
    * Inference returns empty saved statistics and an empty ``uint8`` reserve.
    * This vendor's kernel updates ``running_var`` with the *biased* batch
      variance; cuDNN (and PyTorch) use the unbiased one, so the update is
      performed here.
    * For float32 training the input is mean-shifted per channel so the
      reduction stays accurate for constant/large-offset inputs; the shifted
      statistics are shifted back before they are returned.
    * Non-finite batches are repaired from the channel mean the vendor kernel
      does propagate: those channels get NaN inverse std and output instead of
      the vendor's finite variance, matching IEEE semantics.
    """
    logger.debug("GEMS_KUNLUNXIN CUDNN_BATCH_NORM")
    training = bool(training)
    epsilon = float(epsilon)
    exponential_average_factor = float(exponential_average_factor)
    _validate(input, weight, bias, running_mean, running_var, training, epsilon)

    if training and input.shape[0] == 1 and input.numel() > input.shape[1]:
        # For a single sample, reduce over the spatial axis with the generic
        # Triton path; the KLX native_batch_norm tile can corrupt these rows.
        return _cudnn_batch_norm_impl(
            input, weight, bias, running_mean, running_var, training,
            exponential_average_factor, epsilon, backward_fn=cudnn_batch_norm_backward,
        )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (input, weight, bias)):
        return _cudnn_batch_norm_impl(
            input, weight, bias, running_mean, running_var, training,
            exponential_average_factor, epsilon, _forward_into, cudnn_batch_norm_backward,
        )
    return _cudnn_batch_norm_forward(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        exponential_average_factor,
        epsilon,
    )


def _aten_cudnn_batch_norm(
    input,
    weight,
    bias,
    running_mean=None,
    running_var=None,
    training=True,
    exponential_average_factor=0.1,
    epsilon=1e-5,
):
    """aten::cudnn_batch_norm registration for the vendor torch_xmlir build.

    Uses the same forward as the Gems entry point but keeps the historical
    lenient argument checks: the aten path is also used by callers that supply
    cuDNN's own argument convention (e.g. ``epsilon=0``).  The guard makes the
    registration idempotent and steps aside if a later vendor torch provides
    the op.
    """
    logger.debug("GEMS_KUNLUNXIN CUDNN_BATCH_NORM (aten shim)")
    if input is None or weight is None or bias is None:
        raise ValueError("cudnn_batch_norm requires input, weight and bias tensors")
    return _cudnn_batch_norm_forward(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        bool(training),
        float(exponential_average_factor),
        float(epsilon),
    )


if not torch._C._dispatch_has_kernel_for_dispatch_key(
    "aten::cudnn_batch_norm", torch._C.DispatchKey.CUDA
):
    torch.library.impl("aten::cudnn_batch_norm", "CUDA", _aten_cudnn_batch_norm)
