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
"""Kunlunxin override of ``quantized_batch_norm`` / ``quantized_batch_norm_out``.

Measured root causes of the generic kernel on XPU3 (see
``harness/solution/quantized_batch_norm/scan.md``):

* ``tl_extra_shim.nearbyint`` in the per-element loop is evaluated one lane at
  a time (libdevice ``_ZN3xpu9nearbyintEf``);
* the per-element affine map is evaluated in ``tl.float64`` (emulated on this
  backend);
* ``tl.minimum/tl.maximum`` on a float vector that originates from an int8
  load+widen collapses the vectorised load/store path into per-lane scalars
  (~7x); integer min/max on the cast result stays vectorised;
* the first ``quantized_batch_norm`` kernel launches a second grid axis and
  loops over batch with runtime strides multiplied into the vector address,
  which also breaks contiguous block DMA.

The override:

* computes the per-channel fused params once (bit-identical ``compute_fused_params``
  arithmetic in fp64, cheap since it is C elements) and writes
  ``[alpha(C), beta(C), flag(C)]`` into one device buffer;
* the per-element body uses fp32 ``tl.fma(alpha, x - in_zp, beta)`` (matches
  the reference's contracted expression bit-for-bit), magic-add
  round-half-to-even, and clamps in the integer domain;
* a per-channel ``flag`` records whether ``|alpha|*255 + |beta| < 2^30``; for
  those channels an int32 cast+clamp is exact and fast.  Channels outside the
  bound (NaN / +-inf / huge scales) take a slow-but-exact int64 path where a
  ``-1`` in the magic rounding makes a saturating positive int64 cast wrap to
  INT64_MIN after the merged ``+1``, reproducing ATen's ``lrintf`` indefinite
  value (clamps to ``MIN_VAL``) instead of a saturating maximum;
* the spatial axis is flattened into one 1-D tile with implicit stride 1 for
  the contiguous layouts (channels-last keeps a strided fallback kernel), and
  a single 1-D grid is used.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.quantize_per_tensor import _adopt_quantizer, _copy_int
from flag_gems.ops.quantized_batch_norm import (
    _QINT_DTYPES,
    _allocate_out,
    _check_param_dtype,
    _check_param_size,
    _int_view,
    _qint_name,
    _resize_quantized_out,
)

logger = logging.getLogger(__name__)

_ALPHA_BETA_BLOCK = 256
_MAGIC = 12582912.0
_MAGIC_M1 = 12582913.0  # 1.5*2^23 + 1: round(raw) - 1 after the two adds
# Safe bound on |alpha|*255 + |beta| for the int32 fast path; well below 2^31
# to leave room for fp32 rounding of the magic-add and the zero-point add.
_SAFE_BOUND = 1073741824.0  # 2^30


@triton.jit(do_not_specialize=["C"])
def quantized_batch_norm_alpha_beta_kernel(
    weight_ptr,
    bias_ptr,
    mean_ptr,
    var_ptr,
    p_ptr,
    C,
    INPUT_SCALE: tl.float64,
    OUTPUT_SCALE: tl.float64,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused per-channel BN affine map + quantization scales.

    Writes ``alpha`` at ``p_ptr[0:C]``, ``beta`` at ``p_ptr[C:2C]`` and the
    int32-safety flag (1.0 safe / 0.0 unsafe) at ``p_ptr[2C:3C]``.  The
    arithmetic mirrors ``at::native::compute_fused_params`` operation for
    operation (bit-identical to the CPU reference).
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < C

    var = tl.load(var_ptr + offsets, mask=mask, other=1.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=1.0).to(tl.float32)
    mean = tl.load(mean_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    inv_sigma = (1.0 / tl.sqrt_rn(var + EPS).to(tl.float64)).to(tl.float32)
    weighted = tl.fma(inv_sigma, weight, 0.0)
    inner = tl.fma(tl.fma(mean, inv_sigma, 0.0), weight, 0.0)
    scale_ratio = INPUT_SCALE / OUTPUT_SCALE
    alpha = (weighted.to(tl.float64) * scale_ratio).to(tl.float32)
    beta = ((bias - inner).to(tl.float64) / OUTPUT_SCALE).to(tl.float32)

    tl.store(p_ptr + offsets, alpha, mask=mask)
    tl.store(p_ptr + C + offsets, beta, mask=mask)
    bound = tl.abs(alpha) * 255.0 + tl.abs(beta)
    flag = tl.where(bound < 1073741824.0, 1.0, 0.0)
    tl.store(p_ptr + 2 * C + offsets, flag, mask=mask)


@triton.jit(
    do_not_specialize=[
        "in_zero_point",
        "out_zero_point",
        "batch",
        "spatial",
        "n_sblocks",
        "channels",
        "in_n_stride",
        "in_c_stride",
        "out_n_stride",
        "out_c_stride",
    ]
)
def quantized_batch_norm_kernel(
    in_ptr,
    p_ptr,
    out_ptr,
    in_zero_point,
    out_zero_point,
    batch,
    spatial,
    n_sblocks,
    channels,
    in_n_stride,
    in_c_stride,
    out_n_stride,
    out_c_stride,
    IS_QUINT8: tl.constexpr,
    MIN_VAL: tl.constexpr,
    MAX_VAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    c_pid = pid // n_sblocks
    s_pid = pid - c_pid * n_sblocks
    alpha = tl.load(p_ptr + c_pid)
    beta = tl.load(p_ptr + channels + c_pid)
    flag = tl.load(p_ptr + 2 * channels + c_pid)
    offs = s_pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if not EVEN:
        mask = offs < spatial
    in_c = in_ptr + c_pid * in_c_stride
    out_c = out_ptr + c_pid * out_c_stride
    # int8-typed clamp bounds/scalarization is slow on this backend; both dtypes
    # are therefore clamped in an unsigned shifted domain: shift = 0 for quint8,
    # 128 for qint8 (result + 128 lies in [0, 255]), then shifted back for the
    # signed int8 cast.  The shift is folded into the rounding bias / int64 add.
    if flag != 0.0:
        # Fast path: values are provably bounded well inside int32; magic-add
        # rounding plus the shifted zero point and an unsigned int clamp match
        # the reference exactly for every element of this channel.
        if IS_QUINT8:
            round_bias = out_zero_point.to(tl.float32) - 12582912.0
        else:
            round_bias = (out_zero_point + 128).to(tl.float32) - 12582912.0
        for n in range(batch):
            ip = in_c + n * in_n_stride + offs
            op = out_c + n * out_n_stride + offs
            if EVEN:
                x1 = tl.load(ip)
            else:
                x1 = tl.load(ip, mask=mask, other=0)
            xf1 = x1.to(tl.float32) - in_zero_point
            raw1 = tl.fma(alpha, xf1, beta)
            q1 = (raw1 + 12582912.0) + round_bias
            qi1 = q1.to(tl.int32)
            qi1c = tl.minimum(tl.maximum(qi1, 0), 255)
            if IS_QUINT8:
                y1 = qi1c.to(tl.uint8)
            else:
                y1 = (qi1c - 128).to(tl.int8)
            if EVEN:
                tl.store(op, y1)
            else:
                tl.store(op, y1, mask=mask)
    else:
        # Exact fallback for channels with non-finite/huge fused params.
        if IS_QUINT8:
            zp1 = out_zero_point + 1
        else:
            zp1 = out_zero_point + 129
        for n in range(batch):
            ip2 = in_c + n * in_n_stride + offs
            op2 = out_c + n * out_n_stride + offs
            if EVEN:
                x2 = tl.load(ip2)
            else:
                x2 = tl.load(ip2, mask=mask, other=0)
            xf2 = x2.to(tl.float32) - in_zero_point
            raw2 = tl.fma(alpha, xf2, beta)
            s2 = raw2 + 12582912.0
            tm1 = s2 + (-12582913.0)
            qi2 = tm1.to(tl.int64) + zp1
            qi2c = tl.minimum(tl.maximum(qi2, 0), 255)
            if IS_QUINT8:
                y2 = qi2c.to(tl.uint8)
            else:
                y2 = (qi2c - 128).to(tl.int8)
            if EVEN:
                tl.store(op2, y2)
            else:
                tl.store(op2, y2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "in_zero_point",
        "out_zero_point",
        "batch",
        "spatial",
        "n_sblocks",
        "channels",
        "in_n_stride",
        "in_c_stride",
        "in_s_stride",
        "out_n_stride",
        "out_c_stride",
        "out_s_stride",
    ]
)
def quantized_batch_norm_kernel_strided(
    in_ptr,
    p_ptr,
    out_ptr,
    in_zero_point,
    out_zero_point,
    batch,
    spatial,
    n_sblocks,
    channels,
    in_n_stride,
    in_c_stride,
    in_s_stride,
    out_n_stride,
    out_c_stride,
    out_s_stride,
    IS_QUINT8: tl.constexpr,
    MIN_VAL: tl.constexpr,
    MAX_VAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Channels-last / general strided layout: always the exact int64 path."""
    pid = tl.program_id(0)
    c_pid = pid // n_sblocks
    s_pid = pid - c_pid * n_sblocks
    alpha = tl.load(p_ptr + c_pid)
    beta = tl.load(p_ptr + channels + c_pid)
    offs = s_pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if not EVEN:
        mask = offs < spatial
    zp1 = out_zero_point + 1
    for n in range(batch):
        ip = in_ptr + c_pid * in_c_stride + n * in_n_stride + offs * in_s_stride
        op = out_ptr + c_pid * out_c_stride + n * out_n_stride + offs * out_s_stride
        if EVEN:
            x = tl.load(ip)
        else:
            x = tl.load(ip, mask=mask, other=0)
        xf = x.to(tl.float32) - in_zero_point
        raw = tl.fma(alpha, xf, beta)
        s = raw + 12582912.0
        tm1 = s + (-12582913.0)
        qi = tm1.to(tl.int64) + zp1
        qic = tl.minimum(tl.maximum(qi, MIN_VAL), MAX_VAL)
        if IS_QUINT8:
            y = qic.to(tl.uint8)
        else:
            y = qic.to(tl.int8)
        if EVEN:
            tl.store(op, y)
        else:
            tl.store(op, y, mask=mask)


def _int_view_fast(qtensor):
    storage_dtype = _QINT_DTYPES[qtensor.dtype]
    try:
        view = qtensor.view(storage_dtype)
    except Exception:
        return _int_view(qtensor)
    if (
        view.shape == qtensor.shape
        and view.stride() == qtensor.stride()
        and view.storage_offset() == qtensor.storage_offset()
    ):
        return view
    return _int_view(qtensor)


def _device_param_fast(param, device):
    if (
        param.device == device
        and param.dtype == torch.float32
        and param.ndim == 1
        and param.is_contiguous()
    ):
        return param
    return param.to(device=device, dtype=torch.float32).reshape(-1)


def _is_spatial_contig(t):
    return t.stride(3) == 1 and t.stride(2) == t.shape[3]


def _pin_spatial_block(spatial):
    # Tuned on XPU3: tile width follows the spatial size (min 2048, capped at
    # 32768); smaller tiles lose to per-program scalar-DMA overhead, larger
    # ones overflow the register budget.
    n_pow2 = 1 << max(0, (spatial - 1).bit_length())
    return min(16384, max(2048, n_pow2))


def _empty_quantized_like(input):
    memory_format = (
        torch.channels_last
        if input.is_contiguous(memory_format=torch.channels_last)
        and not input.is_contiguous()
        else torch.contiguous_format
    )
    return torch._empty_affine_quantized(
        tuple(input.shape),
        scale=float(input.q_scale()),
        zero_point=int(input.q_zero_point()),
        dtype=input.dtype,
        device=input.device,
        memory_format=memory_format,
    )


def _quantized_batch_norm_impl(
    input,
    weight,
    bias,
    mean,
    var,
    eps,
    output_scale,
    output_zero_point,
    out=None,
):
    """Shared implementation; writes into ``out`` when supplied."""
    if weight is None:
        raise RuntimeError("Weight must be provided")
    if bias is None:
        raise RuntimeError("Bias must be provided")
    if mean is None:
        raise TypeError(
            "quantized_batch_norm(): argument 'mean' (position 4) must be "
            "Tensor, not NoneType"
        )
    if var is None:
        raise TypeError(
            "quantized_batch_norm(): argument 'var' (position 5) must be "
            "Tensor, not NoneType"
        )

    if input.ndim != 4:
        raise ValueError("quantized_batch_norm only supports 4D (NCHW) input.")

    if input.numel() == 0:
        if out is None:
            return _empty_quantized_like(input)
        out_scale = float(input.q_scale())
        out_zp = int(input.q_zero_point())
        if out.q_scale() != out_scale or out.q_zero_point() != out_zp:
            _adopt_quantizer(out, out_scale, out_zp)
        return out

    in_dtype = input.dtype
    if in_dtype not in _QINT_DTYPES:
        raise RuntimeError(
            "quantized_batch_norm expects a quantized input tensor "
            "(torch.quint8 or torch.qint8)"
        )

    batch, channels, height, width = input.shape

    _check_param_size(weight, channels, "Expect weight size to match C")
    _check_param_size(bias, channels, "Expect bias size to match C")
    _check_param_dtype(weight)
    _check_param_dtype(bias)
    _check_param_size(mean, channels, "Mean size must match channel dimension")
    _check_param_size(var, channels, "Variance size must match channel dimension")
    _check_param_dtype(mean)
    _check_param_dtype(var)

    device = input.device
    in_scale = float(input.q_scale())
    in_zero_point = int(input.q_zero_point())
    out_scale = float(output_scale)
    out_zero_point = int(output_zero_point)

    weight = _device_param_fast(weight, device)
    bias = _device_param_fast(bias, device)
    mean = _device_param_fast(mean, device)
    var = _device_param_fast(var, device)

    if out is None:
        out = _allocate_out(input, out_scale, out_zero_point)

    spatial = height * width
    in_int = _int_view_fast(input)
    out_int = _int_view_fast(out)
    if in_dtype == torch.quint8:
        min_val, max_val = 0, 255
    else:
        min_val, max_val = -128, 127

    # One combined buffer: [alpha (C), beta (C), flag (C)].
    params_buf = torch.empty(3 * channels, dtype=torch.float32, device=device)
    block = _pin_spatial_block(spatial)
    n_sblocks = (spatial + block - 1) // block
    even = spatial % block == 0
    grid = (channels * n_sblocks,)
    launch_opts = dict(num_warps=8, buffer_size_limit=8192, unroll_num=16)

    quantized_batch_norm_alpha_beta_kernel[((channels + 255) // 256,)](
        weight,
        bias,
        mean,
        var,
        params_buf,
        channels,
        EPS=float(eps),
        INPUT_SCALE=in_scale,
        OUTPUT_SCALE=out_scale,
        BLOCK_SIZE=_ALPHA_BETA_BLOCK,
    )

    if _is_spatial_contig(input) and _is_spatial_contig(out):
        quantized_batch_norm_kernel[grid](
            in_int,
            params_buf,
            out_int,
            in_zero_point,
            out_zero_point,
            batch,
            spatial,
            n_sblocks,
            channels,
            input.stride(0),
            input.stride(1),
            out.stride(0),
            out.stride(1),
            IS_QUINT8=in_dtype == torch.quint8,
            MIN_VAL=min_val,
            MAX_VAL=max_val,
            BLOCK_SIZE=block,
            EVEN=even,
            **launch_opts,
        )
    else:
        quantized_batch_norm_kernel_strided[grid](
            in_int,
            params_buf,
            out_int,
            in_zero_point,
            out_zero_point,
            batch,
            spatial,
            n_sblocks,
            channels,
            input.stride(0),
            input.stride(1),
            input.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(3),
            IS_QUINT8=in_dtype == torch.quint8,
            MIN_VAL=min_val,
            MAX_VAL=max_val,
            BLOCK_SIZE=block,
            EVEN=even,
            **launch_opts,
        )

    if out.q_scale() != out_scale or out.q_zero_point() != out_zero_point:
        _adopt_quantizer(out, out_scale, out_zero_point)
    return out


def quantized_batch_norm(
    input,
    weight=None,
    bias=None,
    mean=None,
    var=None,
    eps=1e-05,
    output_scale=1.0,
    output_zero_point=0,
):
    logger.debug("GEMS_KUNLUNXIN QUANTIZED_BATCH_NORM")
    return _quantized_batch_norm_impl(
        input, weight, bias, mean, var, eps, output_scale, output_zero_point
    )


def quantized_batch_norm_out(
    input,
    weight=None,
    bias=None,
    mean=None,
    var=None,
    eps=1e-05,
    output_scale=1.0,
    output_zero_point=0,
    *,
    out=None,
):
    logger.debug("GEMS_KUNLUNXIN QUANTIZED_BATCH_NORM_OUT")

    if out is None:
        raise TypeError(
            "quantized_batch_norm.out() is missing the required 'out' keyword "
            "argument"
        )

    if out.dtype != input.dtype:
        raise RuntimeError(
            "Expected out tensor to have dtype "
            f"{_qint_name(input.dtype)}, but got {_qint_name(out.dtype)} instead"
        )
    if out.device != input.device:
        raise RuntimeError(
            f"Expected out tensor to have device {input.device}, but got "
            f"{out.device} instead"
        )

    if tuple(out.shape) != tuple(input.shape):
        _resize_quantized_out(out, tuple(input.shape))

    if out.untyped_storage().data_ptr() == input.untyped_storage().data_ptr():
        # Aliased out: compute into a private buffer, then copy the integers
        # through plain integer views (a quantized copy_ redispatches to ATen).
        result = _quantized_batch_norm_impl(
            input, weight, bias, mean, var, eps, output_scale, output_zero_point
        )
        if out.numel() != 0:
            _copy_int(_int_view(out), _int_view(result))
        if out.q_scale() != float(output_scale) or out.q_zero_point() != int(
            output_zero_point
        ):
            _adopt_quantizer(out, output_scale, output_zero_point)
        return out

    return _quantized_batch_norm_impl(
        input,
        weight,
        bias,
        mean,
        var,
        eps,
        output_scale,
        output_zero_point,
        out=out,
    )
