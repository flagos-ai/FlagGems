import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cudnn_batch_norm import _cudnn_batch_norm_impl, _validate
from flag_gems.runtime import torch_device_fn

from .clone import clone
from .copy import copy_
from .cudnn_batch_norm_backward import cudnn_batch_norm_backward
from .isfinite import isfinite
from .native_batch_norm import native_batch_norm
from .to import to_copy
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
        output = clone(output, memory_format=torch.channels_last)
    elif input.ndim == 5 and input.is_contiguous(memory_format=torch.channels_last_3d):
        output = clone(output, memory_format=torch.channels_last_3d)
    if output.stride() == input.stride():
        return output
    if all(
        output.stride(i) == input.stride(i) or input.shape[i] == 1
        for i in range(input.ndim)
    ):
        return output.as_strided(input.shape, input.stride())
    return output


def _cast_dtype(tensor, dtype):
    """Cast via the Kunlunxin kernel; a same-dtype request is a no-op."""
    if tensor.dtype == dtype:
        return tensor
    return to_copy(tensor, dtype=dtype)


def _channel_anchor(input):
    """First spatial element of every channel (n = 0), with non-finite -> 0.

    Subtracting this anchor before the statistics reduction keeps the batch
    mean/variance well conditioned for large-offset inputs; the shift cancels
    in the normalized output.
    """
    index = (0, slice(None)) + (0,) * (input.ndim - 2)
    anchor = input[index]
    return where_self(isfinite(anchor), anchor, torch.zeros_like(anchor))


@triton.jit
def _single_row_train(
    X,
    W,
    B,
    Y,
    Mean,
    Inv,
    RM,
    RV,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS,
    FACTOR,
    SW,
    SB,
    SM,
    SV,
    UPDATE_MEAN: tl.constexpr,
    UPDATE_VAR: tl.constexpr,
):
    channel = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < N
    idx = channel * N + col
    x = tl.load(X + idx, valid, other=0).to(tl.float32)
    first = tl.load(X + channel * N).to(tl.float32)
    anchor = tl.where(tl.abs(first) < float("inf"), first, 0.0)
    shifted_mean = tl.sum(tl.where(valid, x - anchor, 0.0), axis=0) / N
    centered = (x - anchor) - shifted_mean
    var = tl.sum(tl.where(valid, centered * centered, 0.0), axis=0) / N
    inv = tl.rsqrt(var + EPS)
    mean = anchor + shifted_mean
    weight = tl.load(W + channel * SW)
    bias = tl.load(B + channel * SB)
    tl.store(Y + idx, centered * inv * weight + bias, valid)
    tl.store(Mean + channel, mean)
    tl.store(Inv + channel, inv)
    if UPDATE_MEAN:
        old = tl.load(RM + channel * SM)
        tl.store(RM + channel * SM, (1.0 - FACTOR) * old + FACTOR * mean)
    if UPDATE_VAR:
        old = tl.load(RV + channel * SV)
        tl.store(RV + channel * SV, (1.0 - FACTOR) * old + FACTOR * var * (N / (N - 1)))


def _is_channels_last(input):
    return (
        input.ndim == 4 and input.is_contiguous(memory_format=torch.channels_last)
    ) or (input.ndim == 5 and input.is_contiguous(memory_format=torch.channels_last_3d))


@triton.jit
def _shift_contiguous_kernel(X, Anchor, Y, C, S, AS, BLOCK: tl.constexpr):
    nc = tl.program_id(0)
    anchor = tl.load(Anchor + (nc % C) * AS).to(tl.float32)
    off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = off < S
    x = tl.load(X + nc * S + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + nc * S + off, (x - anchor).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _shift_channels_last_kernel(X, Anchor, Y, Total, C, AS, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < Total
    c = off % C
    anchor = tl.load(Anchor + c * AS, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + off, (x - anchor).to(Y.dtype.element_ty), mask=mask)


def _shift_by_anchor(input, anchor):
    channels = input.shape[1]
    anchor_stride = anchor.stride(0)
    with torch_device_fn.device(input.device):
        if _is_channels_last(input):
            if input.ndim == 4:
                centered = torch.empty_like(input, memory_format=torch.channels_last)
            else:
                centered = torch.empty_like(input, memory_format=torch.channels_last_3d)
            block = 2048
            _shift_channels_last_kernel[(triton.cdiv(input.numel(), block),)](
                input,
                anchor,
                centered,
                input.numel(),
                channels,
                anchor_stride,
                BLOCK=block,
            )
        else:
            centered = torch.empty(input.shape, dtype=input.dtype, device=input.device)
            s = input.numel() // (input.shape[0] * channels)
            block = min(max(64, triton.next_power_of_2(s)), 4096)
            _shift_contiguous_kernel[
                (input.shape[0] * channels, triton.cdiv(s, block))
            ](
                input,
                anchor,
                centered,
                channels,
                s,
                anchor_stride,
                BLOCK=block,
            )
    return centered


@triton.jit
def _train_epilogue_kernel(
    Mean,
    Inv,
    Anchor,
    RM,
    RV,
    Bad,
    C,
    Factor,
    AS,
    HAS_ANCHOR: tl.constexpr,
    UPDATE_RM: tl.constexpr,
    UPDATE_RV: tl.constexpr,
    SINGLE_SAMPLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < C
    mean = tl.load(Mean + idx, mask=mask, other=0.0).to(tl.float32)
    if HAS_ANCHOR:
        mean = mean + tl.load(Anchor + idx * AS, mask=mask, other=0.0).to(tl.float32)
    finite = tl.abs(mean) < float("inf")
    inv = tl.load(Inv + idx, mask=mask, other=0.0).to(tl.float32)
    inv = tl.where(finite, inv, float("nan"))
    tl.store(Mean + idx, mean.to(Mean.dtype.element_ty), mask=mask)
    tl.store(Inv + idx, inv.to(Inv.dtype.element_ty), mask=mask)
    tl.store(Bad + idx, tl.where(finite, 0, 1).to(tl.uint8), mask=mask)
    if UPDATE_RM:
        old_mean = tl.load(RM + idx, mask=mask, other=0.0).to(tl.float32)
        new_mean = (1.0 - Factor) * old_mean + Factor * mean
        tl.store(RM + idx, new_mean.to(RM.dtype.element_ty), mask=mask)
    if UPDATE_RV:
        if SINGLE_SAMPLE:
            nan_var = tl.full([BLOCK], float("nan"), tl.float32)
            tl.store(RV + idx, nan_var.to(RV.dtype.element_ty), mask=mask)
        else:
            old_var = tl.load(RV + idx, mask=mask, other=0.0).to(tl.float32)
            new_var = tl.where(finite, old_var, float("nan"))
            tl.store(RV + idx, new_var.to(RV.dtype.element_ty), mask=mask)


@triton.jit
def _mask_bad_channels_contiguous_kernel(Y, Bad, C, S, BLOCK: tl.constexpr):
    nc = tl.program_id(0)
    bad = tl.load(Bad + nc % C)
    if bad != 0:
        off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        nan = tl.full([BLOCK], float("nan"), Y.dtype.element_ty)
        tl.store(Y + nc * S + off, nan, mask=off < S)


@triton.jit
def _mask_bad_channels_channels_last_kernel(Y, Bad, Total, C, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < Total
    c = off % C
    bad = tl.load(Bad + c, mask=mask, other=0)
    y = tl.load(Y + off, mask=mask, other=0.0)
    nan = tl.full([BLOCK], float("nan"), Y.dtype.element_ty)
    tl.store(Y + off, tl.where(bad != 0, nan, y), mask=mask)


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

    spatial = input.numel() // max(1, channels)
    if (
        training
        and input.shape[0] == 1
        and channels
        and input.is_contiguous()
        and input.dtype == torch.float32
        and 1 < spatial <= 4096
    ):
        out = torch.empty_like(input)
        mean = torch.empty(channels, device=input.device, dtype=weight.dtype)
        inv = torch.empty_like(mean)
        _single_row_train[(channels,)](
            input,
            weight_flat,
            bias_flat,
            out,
            mean,
            inv,
            mean if running_mean_flat is None else running_mean_flat,
            inv if running_var_flat is None else running_var_flat,
            spatial,
            triton.next_power_of_2(spatial),
            epsilon,
            exponential_average_factor,
            weight_flat.stride(0),
            bias_flat.stride(0),
            0 if running_mean_flat is None else running_mean_flat.stride(0),
            0 if running_var_flat is None else running_var_flat.stride(0),
            running_mean_flat is not None,
            running_var_flat is not None,
        )
        return (
            _match_input_stride(out, input),
            mean,
            inv,
            torch.empty(0, device=input.device, dtype=torch.uint8),
        )

    anchor = None
    centered = input
    count = input.numel() // channels
    if training and input.dtype == torch.float32:
        anchor = _channel_anchor(input)
        centered = _shift_by_anchor(input, anchor)

    # Inference reads the running statistics.  Training updates running_var
    # inside the kernel from the variance directly (the variance is invariant
    # under the per-channel mean shift), while running_mean is updated below
    # after the shifted mean is restored.  A single sample has no unbiased
    # variance, so its running_var is set to NaN below instead.
    eager_running_mean = None if training else running_mean_flat
    if training:
        eager_running_var = (
            running_var_flat if running_var_flat is not None and count > 1 else None
        )
    else:
        eager_running_var = running_var_flat
    out, save_mean, save_invstd = native_batch_norm(
        _cast_dtype(centered, weight_flat.dtype),
        weight_flat,
        bias_flat,
        eager_running_mean,
        eager_running_var,
        training,
        exponential_average_factor,
        epsilon,
    )
    out = _match_input_stride(_cast_dtype(out, input.dtype), input)

    if training:
        save_mean = save_mean.reshape(-1)
        save_invstd = save_invstd.reshape(-1)
        bad_channel = torch.empty(channels, device=input.device, dtype=torch.uint8)
        block_c = min(max(64, triton.next_power_of_2(channels)), 1024)
        with torch_device_fn.device(input.device):
            _train_epilogue_kernel[(triton.cdiv(channels, block_c),)](
                save_mean,
                save_invstd,
                save_mean if anchor is None else anchor,
                save_mean if running_mean_flat is None else running_mean_flat,
                save_invstd if running_var_flat is None else running_var_flat,
                bad_channel,
                channels,
                exponential_average_factor,
                0 if anchor is None else anchor.stride(0),
                HAS_ANCHOR=anchor is not None,
                UPDATE_RM=running_mean_flat is not None,
                UPDATE_RV=running_var_flat is not None,
                SINGLE_SAMPLE=count <= 1,
                BLOCK=block_c,
            )
        is_channels_last = (
            input.ndim == 4 and input.is_contiguous(memory_format=torch.channels_last)
        ) or (
            input.ndim == 5
            and input.is_contiguous(memory_format=torch.channels_last_3d)
        )
        with torch_device_fn.device(input.device):
            if is_channels_last:
                block = 2048
                _mask_bad_channels_channels_last_kernel[
                    (triton.cdiv(out.numel(), block),)
                ](out, bad_channel, out.numel(), channels, BLOCK=block)
            else:
                s = input.numel() // (input.shape[0] * channels)
                block = min(max(64, triton.next_power_of_2(s)), 4096)
                _mask_bad_channels_contiguous_kernel[
                    (input.shape[0] * channels, triton.cdiv(s, block))
                ](out, bad_channel, channels, s, BLOCK=block)
    else:
        save_mean = torch.empty(0, device=input.device, dtype=weight.dtype)
        save_invstd = torch.empty_like(save_mean)

    reserve = torch.empty(0, device=input.device, dtype=torch.uint8)
    return out, save_mean, save_invstd, reserve


def _forward_into(
    input, weight, bias, mean, var, training, factor, eps, out, saved_mean, saved_inv
):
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
    * ``running_var`` is updated by ``native_batch_norm`` directly from the
      biased batch variance with its unbiased ``var_correction``; the
      wrapper only repairs non-finite channels and the single-sample case
      (whose unbiased variance is ``0/0``).
    * For float32 training the input is mean-shifted per channel so the
      reduction stays accurate for constant/large-offset inputs; the shifted
      statistics are shifted back before they are returned.
    * Non-finite batches are repaired from the channel mean: those channels
      get NaN inverse std, output and updated running statistics, matching
      IEEE semantics.
    """
    logger.debug("GEMS_KUNLUNXIN CUDNN_BATCH_NORM")
    training = bool(training)
    epsilon = float(epsilon)
    exponential_average_factor = float(exponential_average_factor)
    _validate(input, weight, bias, running_mean, running_var, training, epsilon)

    if torch.is_grad_enabled() and any(t.requires_grad for t in (input, weight, bias)):
        return _cudnn_batch_norm_impl(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            exponential_average_factor,
            epsilon,
            _forward_into,
            cudnn_batch_norm_backward,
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
