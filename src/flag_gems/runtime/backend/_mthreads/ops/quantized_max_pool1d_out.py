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

"""Exact quantized max_pool1d (out= variant) with a single Triton kernel.

The pooling runs on the integer representation of a per-tensor affine quantized
tensor.  Max over integers is identical to max over the dequantized values when
scale > 0, so no dequantization / requantization ever happens: the raw bytes are
read through a metadata-only integer alias of the quantized input and written
directly into the caller supplied (quantized) ``out``.

Only metadata (shape/strides/storage offset) is touched host side; all numerical
work happens in the Triton kernel.  The host path is kept deliberately thin:
one metadata pass per tensor, Triton pointer reinterpretation (no allocation, no copy)
and a single kernel launch.
"""

import logging
from collections import OrderedDict
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch_musa._MUSAC import _musa_getCurrentRawStream

from flag_gems.ops.quantized_max_pool1d import (
    quantized_max_pool1d_out as default_quantized_max_pool1d_out,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import TypedPtr

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)


_POOL_LAUNCHES = OrderedDict()

_QUANT_TO_INT = {
    torch.quint8: torch.uint8,
    torch.qint8: torch.int8,
    torch.qint32: torch.int32,
}

# Padding fill for max: the minimum of the underlying *integer* dtype, exactly
# what aten uses (std::numeric_limits<T>::lowest()).
_NEUTRAL = {
    torch.uint8: 0,
    torch.int8: -128,
    torch.int32: -2147483648,
}


# ---------------------------------------------------------------------------
# device kernels
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _qmaxpool1d_flat(
    X,
    Y,
    TOTAL: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    OL: tl.constexpr,
    ISN: tl.constexpr,
    ISC: tl.constexpr,
    ISL: tl.constexpr,
    OSN: tl.constexpr,
    OSC: tl.constexpr,
    OSL: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    NEUTRAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ow = idx % OL
    c = idx // OL % C
    n = idx // (OL * C)
    base = n * ISN + c * ISC
    acc = tl.full((BLOCK,), NEUTRAL, tl.int32)
    for k in tl.static_range(K):
        pos = ow * S - P + k * D
        v = tl.load(
            X + base + pos * ISL, (idx < TOTAL) & (pos >= 0) & (pos < L), other=NEUTRAL
        )
        acc = tl.maximum(acc, v.to(tl.int32))
    tl.store(Y + n * OSN + c * OSC + ow * OSL, acc, idx < TOTAL)


@triton.jit
def _copy_strided_kernel(
    src_ptr,
    dst_ptr,
    length,
    ss_n,
    ss_c,
    ss_l,
    ds_n,
    ds_c,
    ds_l,
    BLOCK: tl.constexpr,
):
    lb = tl.program_id(0)
    c = tl.program_id(1)
    n = tl.program_id(2)
    off = lb * BLOCK + tl.arange(0, BLOCK)
    m = off < length
    v = tl.load(src_ptr + n * ss_n + c * ss_c + off * ss_l, mask=m)
    tl.store(dst_ptr + n * ds_n + c * ds_c + off * ds_l, v, mask=m)


# ---------------------------------------------------------------------------
# host side helpers (metadata only)
# ---------------------------------------------------------------------------
def _parse_params(kernel_size, stride, padding, dilation):
    """Normalise the int[1] arguments, mirroring aten's max_pool1d checks."""

    def _length_check(param, name, message):
        if param is None or isinstance(param, int):
            return
        if not isinstance(param, (list, tuple)):
            raise RuntimeError(f"max_pool1d() {name} must be an int or a list of ints")
        if len(param) != 1:
            raise RuntimeError(message.format(size=len(param)))

    _length_check(
        kernel_size,
        "kernel_size",
        "max_pool1d() kernel_size must be an int, list of ints or tuple of ints "
        "of size 1 but got size {size}",
    )
    if not (stride is None or (isinstance(stride, (list, tuple)) and len(stride) == 0)):
        _length_check(
            stride,
            "stride",
            "max_pool1d() stride must be None, an int, list of ints, or tuple of "
            "ints of size 1 but got size {size}",
        )
    _length_check(
        padding,
        "padding",
        "max_pool1d() padding must be an int, list of ints, or tuple of ints of "
        "size 1 but got size {size}",
    )
    _length_check(
        dilation,
        "dilation",
        "max_pool1d() dilation must be an int, list of ints or tuple of ints of "
        "size 1 but got size {size}",
    )

    def _value(param, default):
        if param is None:
            return default
        if isinstance(param, int):
            return param
        if len(param) == 0:
            return default
        return param[0]

    kernel_size = _value(kernel_size, None)
    stride = _value(stride, kernel_size)
    padding = _value(padding, 0)
    dilation = _value(dilation, 1)

    if kernel_size <= 0:
        raise RuntimeError(
            f"max_pool1d() kernel_size must be greater than zero, but got {kernel_size}"
        )
    if stride <= 0:
        raise RuntimeError(
            f"max_pool1d() stride must be greater than zero, but got {stride}"
        )
    if padding < 0:
        raise RuntimeError(
            f"max_pool1d() padding must be non-negative, but got {padding}"
        )
    if padding > kernel_size // 2:
        raise RuntimeError(
            "max_pool1d() padding should be at most half of kernel size, but got "
            f"padding={padding} and kernel_size={kernel_size}"
        )
    if dilation <= 0:
        raise RuntimeError(
            f"max_pool1d() dilation must be greater than zero, but got {dilation}"
        )

    return kernel_size, stride, padding, dilation


def _out_size(in_size, kernel_size, stride, padding, dilation, ceil_mode):
    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1
    return output_size


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _resize_out(out, out_shape):
    """Resize ``out`` in place the way aten's out= wrapper does."""
    if out.shape == out_shape:
        return
    numel = 1
    for size in out_shape:
        numel *= size
    offset = out.storage_offset()
    storage = out.untyped_storage()
    needed = (offset + numel) * out.element_size()
    if storage.nbytes() < needed:
        storage = torch.empty(
            needed, dtype=torch.uint8, device=out.device
        ).untyped_storage()
    out.set_(storage, offset, out_shape, _contiguous_strides(out_shape))


def _int_view(t, int_dtype):
    """Expose the same quantized storage to Triton as an integer pointer."""
    return TypedPtr.reinterpret_tensor(t, int_dtype)


def _may_overlap(x, out):
    """True when ``out`` could share bytes with the input."""
    return x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def _run(
    self, kernel_size=None, stride=[], padding=0, dilation=1, ceil_mode=False, out=None
):
    x = self
    x_dtype = x.dtype
    int_dtype = _QUANT_TO_INT.get(x_dtype)
    if int_dtype is None:
        raise ValueError(
            f"quantized_max_pool1d expects a quantized tensor, but got {x_dtype}"
        )
    x_shape = x.shape
    ndim = len(x_shape)
    if ndim not in (2, 3):
        raise RuntimeError(
            "max_pool1d() Expected 2D or 3D input tensor, but got " f"{list(x_shape)}"
        )
    if x.qscheme() != torch.per_tensor_affine:
        raise RuntimeError(
            "Expected quantizer->qscheme() == kPerTensorAffine to be true, but got "
            "false."
        )

    kernel_size, stride, padding, dilation = _parse_params(
        kernel_size, stride, padding, dilation
    )

    in_l = x_shape[-1]
    out_l = _out_size(in_l, kernel_size, stride, padding, dilation, ceil_mode)
    if out_l <= 0:
        raise RuntimeError(f"max_pool1d() Invalid computed output size: {out_l}")
    if ndim == 3:
        if x_shape[1] == 0 or x_shape[2] == 0:
            raise RuntimeError("input dimensions must be non-zero.")
    elif x_shape[0] == 0 or x_shape[1] == 0:
        raise RuntimeError("input dimensions must be non-zero.")

    out_shape = tuple(x_shape[:-1]) + (out_l,)
    neutral = _NEUTRAL[int_dtype]

    # Geometry of the *input* is captured before ``out`` is touched: ``out`` may
    # be the input itself, whose shape/strides (and even storage) the resize
    # below rewrites.
    x_strides = x.stride()
    x_int = _int_view(x, int_dtype)
    if ndim == 3:
        n, c = x_shape[0], x_shape[1]
        in_sn, in_sc, in_sl = x_strides
    else:
        n, c = x_shape[0], 1
        in_sn, in_sc, in_sl = x_strides[0], 0, x_strides[1]

    scale = float(x.q_scale())
    zero_point = int(x.q_zero_point())

    if out is None:
        out = torch._empty_affine_quantized(
            out_shape,
            scale=scale,
            zero_point=zero_point,
            dtype=x_dtype,
            device=x.device,
        )
    else:
        if not isinstance(out, torch.Tensor):
            raise RuntimeError(f"Expected out to be a Tensor, but got {type(out)}")
        if out.device != x.device:
            raise RuntimeError(
                f"Expected out tensor to have device {x.device}, but got "
                f"{out.device} instead"
            )
        if out.dtype != x_dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {x_dtype}, but got "
                f"{out.dtype} instead"
            )
        if out.qscheme() != torch.per_tensor_affine:
            raise RuntimeError("Quantized Copy only works with same qscheme")
        if out is x or _may_overlap(x, out):
            # ``out`` shares the input's storage: stage the integer snapshot
            # before the resize can truncate, grow or reallocate that storage.
            staged = torch.empty(x_shape, dtype=int_dtype, device=x.device)
            copy_block = 1024
            _copy_strided_kernel[(triton.cdiv(in_l, copy_block), c, n)](
                x_int,
                staged,
                in_l,
                in_sn,
                in_sc,
                in_sl,
                c * in_l,
                in_l,
                1,
                copy_block,
            )
            x_int = staged
            in_sn, in_sc, in_sl = c * in_l, in_l, 1
        _resize_out(out, out_shape)

    out_numel = 1
    for size in out_shape:
        out_numel *= size
    if out_numel == 0:
        return out

    out_strides = out.stride()
    out_int = _int_view(out, int_dtype)
    if ndim == 3:
        out_sn, out_sc, out_sl = out_strides
    else:
        out_sn, out_sc, out_sl = out_strides[0], 0, out_strides[1]

    # Integer pooling is bandwidth bound; this tile keeps small windows resident.
    block = 512
    consts = (
        out_numel,
        c,
        in_l,
        out_l,
        in_sn,
        in_sc,
        in_sl,
        out_sn,
        out_sc,
        out_sl,
        kernel_size,
        stride,
        padding,
        dilation,
        neutral,
        block,
    )
    key = (x.device, int_dtype, x_int.data_ptr() % 16, out_int.data_ptr() % 16, consts)
    launch = _POOL_LAUNCHES.get(key)
    target_index = x.device.index
    current_index = torch_device_fn.current_device()
    with (
        torch_device_fn.device(target_index)
        if current_index != target_index
        else nullcontext()
    ):
        if launch is None:
            grid = (triton.cdiv(out_numel, block), 1, 1)
            kernel, _ = _qmaxpool1d_flat[grid](x_int, out_int, *consts, num_warps=4)
            # Cache compiled code and shape constants only. Pointer arguments
            # and the current stream are obtained again on every invocation.
            launch = kernel[grid]
            if len(_POOL_LAUNCHES) >= 128:
                _POOL_LAUNCHES.popitem(last=False)
            _POOL_LAUNCHES[key] = launch
        else:
            launch(
                x_int, out_int, *consts, stream=_musa_getCurrentRawStream(target_index)
            )
    return out


def quantized_max_pool1d_out(
    input,
    kernel_size,
    stride=[],
    padding=[0],
    dilation=[1],
    ceil_mode=False,
    *,
    out=None,
):
    logger.debug("GEMS_MTHREADS QUANTIZED_MAX_POOL1D_OUT")
    if (
        input.device.type != "musa"
        or input.dtype not in _QUANT_TO_INT
        or input.qscheme() != torch.per_tensor_affine
        or input.numel() == 0
    ):
        return default_quantized_max_pool1d_out(
            input, kernel_size, stride, padding, dilation, ceil_mode, out=out
        )
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or out.device != input.device
        or out.dtype != input.dtype
        or out.qscheme() != torch.per_tensor_affine
        or out.q_scale() != input.q_scale()
        or out.q_zero_point() != input.q_zero_point()
    ):
        return default_quantized_max_pool1d_out(
            input, kernel_size, stride, padding, dilation, ceil_mode, out=out
        )
    with torch_device_fn.device(input.device):
        return _run(input, kernel_size, stride, padding, dilation, ceil_mode, out)
