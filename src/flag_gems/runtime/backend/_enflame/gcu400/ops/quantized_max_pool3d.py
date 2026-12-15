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

from flag_gems import runtime
from flag_gems.utils import libentry
from flag_gems.utils.limits import get_dtype_min

from ._quantized_tensor_gcu import (
    QuantizedGcuTensor,
    adopt_per_tensor_qparams,
    wrap_int_tensor,
)

logger = logging.getLogger(__name__)

# Quantized integer dtypes natively accepted by ``aten::quantized_max_pool3d``
# (its kernel is wrapped in ``AT_DISPATCH_QINT_TYPES``), mapped to the dtype of
# their ``int_repr()``. Pooling runs directly on the integer representation, so
# the kernel only needs the width/signedness of these.
_QINT_DTYPES = {
    torch.quint8: torch.uint8,
    torch.qint8: torch.int8,
    torch.qint32: torch.int32,
}

# ATen reports the *C++* spelling of a dtype in the ``out=`` dtype error, e.g.
# "Expected out tensor to have dtype c10::quint8, but got c10::qint8 instead".
# Reproduce the spellings so the message matches the native operator verbatim.
_ATEN_DTYPE_NAMES = {
    torch.quint8: "c10::quint8",
    torch.qint8: "c10::qint8",
    torch.qint32: "c10::qint32",
    torch.float32: "float",
    torch.float64: "double",
    torch.float16: "c10::Half",
    torch.bfloat16: "c10::BFloat16",
    torch.bool: "bool",
    torch.uint8: "unsigned char",
    torch.int8: "signed char",
    torch.int16: "short int",
    torch.int32: "int",
    torch.int64: "long int",
    torch.uint16: "short unsigned int",
    torch.uint32: "unsigned int",
    torch.uint64: "long unsigned int",
    torch.complex64: "c10::complex<float>",
    torch.complex128: "c10::complex<double>",
}


def _aten_dtype_name(dtype: torch.dtype) -> str:
    return _ATEN_DTYPE_NAMES.get(dtype, str(dtype))


def pool3d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    ceil_mode: bool = False,
) -> int:
    """Compute one spatial dimension of the 3-D max-pool output.

    Mirrors ``at::native::pooling_output_shape``, including the two checks it
    performs before computing the size and the ``ceil_mode`` correction that
    keeps the last pooling window starting inside the image.
    """
    if stride == 0:
        raise RuntimeError("stride should not be zero")
    if padding < 0:
        raise RuntimeError(f"pad must be non-negative, but got pad: {padding}")

    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        # Python's floor division matches ATen's ``div_rtn`` for negatives too.
        output_size = (numerator + stride - 1) // stride + 1
        # PyTorch-compatible adjustment for ceil_mode: ensure that the last
        # pooling window starts inside the image.
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1
    return output_size


def _check_maxpool3d_params(kernel_size, stride, padding, dilation):
    """Mirror ATen's ``check_maxpool3d_params`` argument-shape validation.

    Returns the parameters expanded to 3-tuples. ``stride`` may be an empty
    sequence, in which case ``None`` is returned for it so that the caller can
    substitute ``kernel_size`` (what ATen does right after this check).
    """

    def _expand(param, name, message):
        if isinstance(param, int):
            # A bare int reaches the ATen schema as ``int[3]``, i.e. broadcast.
            return param, param, param
        if isinstance(param, (list, tuple)):
            if len(param) != 3:
                raise RuntimeError(f"{message}{len(param)}")
            return tuple(int(p) for p in param)
        raise RuntimeError(f"Invalid {name}: {param}")

    kernel = _expand(kernel_size, "kernel_size", "Expected 3d kernel size, got ")

    if isinstance(stride, (list, tuple)) and len(stride) == 0:
        strides = None
    else:
        # Note the missing space after "got": ATen's message reads
        # "Expected no strides or 3d strides, got2".
        strides = _expand(stride, "stride", "Expected no strides or 3d strides, got")

    pads = _expand(padding, "padding", "Expected 3d padding, got ")
    # ATen's text says "1d or 3d" but the check only accepts 3 elements.
    dilations = _expand(dilation, "dilation", "Expected 1d or 3d dilation, got ")

    if any(d < 1 for d in dilations):
        raise RuntimeError("Expected dilation >= 1")

    return kernel, strides, pads, dilations


def _parse_pool3d_params(kernel_size, stride, padding, dilation):
    """Parse and validate 3-D pooling parameters the way ATen does.

    Each parameter can be an int (applied to all 3 spatial dims) or a
    3-element tuple/list (D, H, W). An empty ``stride`` sequence -- the schema
    default of ``aten::quantized_max_pool3d`` -- falls back to ``kernel_size``.
    """
    kernel, strides, pads, dilations = _check_maxpool3d_params(
        kernel_size, stride, padding, dilation
    )
    if strides is None:
        strides = kernel

    kd, kh, kw = kernel
    sd, sh, sw = strides
    pd, ph, pw = pads
    dd, dh, dw = dilations

    # ATen validates kernel/stride positivity inside ``q_maxpool_3d``, in this
    # order, before it looks at the input tensor at all.
    if kd <= 0 or kh <= 0 or kw <= 0:
        raise RuntimeError("kernel_size should be greater than zero.")
    if sd <= 0 or sh <= 0 or sw <= 0:
        raise RuntimeError("strides should be greater than zero.")

    return kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw


def _quantized_max_pool3d_output_shape(input, params, ceil_mode):
    """Validate the input against ``params`` and return the output shape.

    Reproduces the remaining checks of ATen's ``q_maxpool_3d``, in order:
    rank, non-zero dimensions, padding vs. half the kernel, and finally a
    positive output size.
    """
    kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw = params

    if input.dim() != 5:
        raise RuntimeError("Expecting the input tensor of rank 5.")

    in_n, in_c, in_d, in_h, in_w = input.shape
    if in_c <= 0 or in_d <= 0 or in_h <= 0 or in_w <= 0:
        raise RuntimeError("input dimensions must be non-zero.")
    if kd // 2 < pd or kh // 2 < ph or kw // 2 < pw:
        raise RuntimeError("padding should be smaller than half of kernel_size.")

    out_d = pool3d_output_size(in_d, kd, sd, pd, dd, ceil_mode)
    out_h = pool3d_output_size(in_h, kh, sh, ph, dh, ceil_mode)
    out_w = pool3d_output_size(in_w, kw, sw, pw, dw, ceil_mode)
    if out_d <= 0 or out_h <= 0 or out_w <= 0:
        raise RuntimeError(
            f"Given input size: ({in_c}t{in_d}x{in_h}x{in_w}). "
            f"Calculated output size: ({in_c}t{out_d}x{out_h}x{out_w}). "
            "Output size is too small."
        )

    return in_n, in_c, out_d, out_h, out_w


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("quantized_max_pool3d"),
    key=[
        "out_d",
        "out_h",
        "out_w",
        "kernel_d",
        "kernel_h",
        "kernel_w",
        "stride_d",
        "stride_h",
        "stride_w",
    ],
)
@triton.jit
def quantized_max_pool3d_forward_kernel(
    input_ptr,
    output_ptr,
    # Input tensor strides
    in_stride_n,
    in_stride_c,
    in_stride_d,
    in_stride_h,
    in_stride_w,
    # Output tensor strides
    out_stride_n,
    out_stride_c,
    out_stride_d,
    out_stride_h,
    out_stride_w,
    # Input/Output shapes
    in_c,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    # Pooling parameters
    kernel_d: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_d: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_d: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_d: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    # Meta-parameters for tiling
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Forward kernel for quantized 3-D max pooling.

    The kernel operates directly on the integer representation
    (``int_repr``) of a per-tensor quantized tensor -- ``uint8`` for
    ``quint8``, ``int8`` for ``qint8``, ``int32`` for ``qint32``. Because the
    quantization mapping ``real = (q - zero_point) * scale`` is monotonically
    increasing in ``q`` for a positive ``scale``, taking the max over the
    quantized integers is equivalent to taking the max over the real values.
    The identity of the max is what is stored, so no requantization is needed
    and the result is exact for every one of the three dtypes.

    Both the input and the output are addressed through explicit strides, so
    non-contiguous inputs need no repacking and a ``channels_last_3d`` output
    can be written in place.

    Grid: (N * C * out_d * num_h_blocks * num_w_blocks,)
    where num_h_blocks = cdiv(out_h, BLOCK_H),
          num_w_blocks = cdiv(out_w, BLOCK_W).
    Each program handles a single output depth position and a
    (BLOCK_H, BLOCK_W) tile of the height/width plane; the flat program id is
    decomposed here into (n*C, d_out, h_block, w_block).

    The grid is deliberately one-dimensional: the earlier ``(N*C, d*hb*wb)``
    layout put the tile triple on axis 1, which the GCU backend caps at 255
    programs, so any shape with more than 255 tiles per (n, c) failed to launch
    with ``OutOfResources: out of resource: grid.y``. Axis 0 has no such cap,
    and flattening the two axes costs nothing measurable (same body, same tile:
    within 2% of the two-axis layout).
    """
    pid = tl.program_id(0)

    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)

    w_block_idx = pid % num_w_blocks
    remainder = pid // num_w_blocks
    h_block_idx = remainder % num_h_blocks
    remainder = remainder // num_h_blocks
    d_out = remainder % out_d
    pid_nc = remainder // out_d

    n_idx = pid_nc // in_c
    c_idx = pid_nc % in_c

    h_out_offsets = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)

    dtype = input_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    max_val_acc = tl.full((BLOCK_H, BLOCK_W), min_val, dtype=dtype)

    input_base_ptr = input_ptr + n_idx * in_stride_n + c_idx * in_stride_c

    for kd in tl.static_range(0, kernel_d):
        d_in = d_out * stride_d - padding_d + kd * dilation_d
        d_valid = (d_in >= 0) & (d_in < in_d)
        for kh in tl.static_range(0, kernel_h):
            for kw in tl.static_range(0, kernel_w):
                h_in = h_out_offsets[:, None] * stride_h - padding_h + kh * dilation_h
                w_in = w_out_offsets[None, :] * stride_w - padding_w + kw * dilation_w
                in_mask = (
                    d_valid & (h_in >= 0) & (h_in < in_h) & (w_in >= 0) & (w_in < in_w)
                )
                input_offset = (
                    d_in * in_stride_d + h_in * in_stride_h + w_in * in_stride_w
                )
                current_val = tl.load(
                    input_base_ptr + input_offset, mask=in_mask, other=min_val
                )
                max_val_acc = tl.maximum(max_val_acc, current_val)

    out_base_ptr = (
        output_ptr + n_idx * out_stride_n + c_idx * out_stride_c + d_out * out_stride_d
    )
    output_block_ptr = (
        out_base_ptr
        + h_out_offsets[:, None] * out_stride_h
        + w_out_offsets[None, :] * out_stride_w
    )

    out_mask = (h_out_offsets[:, None] < out_h) & (w_out_offsets[None, :] < out_w)
    tl.store(output_block_ptr, max_val_acc, mask=out_mask)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("quantized_max_pool3d_channel"),
    key=[
        "in_c",
        "out_d",
        "out_h",
        "out_w",
        "kernel_d",
        "kernel_h",
        "kernel_w",
        "stride_d",
        "stride_h",
        "stride_w",
    ],
)
@triton.jit
def quantized_max_pool3d_channel_kernel(
    input_ptr,
    output_ptr,
    # Input tensor strides
    in_stride_n,
    in_stride_c,
    in_stride_d,
    in_stride_h,
    in_stride_w,
    # Output tensor strides
    out_stride_n,
    out_stride_c,
    out_stride_d,
    out_stride_h,
    out_stride_w,
    # Input/Output shapes
    in_c,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    # Pooling parameters
    kernel_d: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_d: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_d: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_d: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    # Meta-parameters for tiling
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Channel-tiled variant of the pooling kernel.

    Shapes such as ``(32, 256, 2, 7, 7)`` have a huge ``N * C`` but a tiny
    spatial extent: one program per ``(n, c, d)`` tile then produces only
    ``4 * 4`` outputs, so a naive grid launches thousands of programs that each
    waste >95% of their lanes on masked-off pooling taps. Folding a channel
    block into the tile raises the useful lane count and drops the program
    count by one to two orders of magnitude (measured: 8192 -> 128 programs,
    3081us -> 110us on that shape).

    The tile is two-dimensional on purpose. Triton's GCU backend aborts with a
    device Sip exception on the obvious three-dimensional
    ``(BLOCK_C, BLOCK_H, BLOCK_W)`` tile, even with ``BLOCK_C == 1``, so the
    channel and height axes are folded into a single row axis instead::

        row  = c_part * BLOCK_H + h_part

    and the row offset becomes ``c_idx * in_stride_c + h_in * in_stride_h``,
    while the column axis stays contiguous in ``W``.

    Grid: (N * out_d * cdiv(C, BLOCK_C) * cdiv(out_h, BLOCK_H)
           * cdiv(out_w, BLOCK_W),)
    """
    pid = tl.program_id(0)

    num_c_blocks = tl.cdiv(in_c, BLOCK_C)
    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)

    w_block_idx = pid % num_w_blocks
    remainder = pid // num_w_blocks
    h_block_idx = remainder % num_h_blocks
    remainder = remainder // num_h_blocks
    c_block_idx = remainder % num_c_blocks
    remainder = remainder // num_c_blocks
    d_out = remainder % out_d
    n_idx = remainder // out_d

    # Row axis carries both the channel block and the height block.
    row = tl.arange(0, BLOCK_C * BLOCK_H)
    c_part = row // BLOCK_H
    h_part = row % BLOCK_H

    c_idx = c_block_idx * BLOCK_C + c_part
    c_valid = c_idx < in_c
    h_out_offsets = h_block_idx * BLOCK_H + h_part
    h_out_valid = h_out_offsets < out_h

    w_out_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)
    w_out_valid = w_out_offsets < out_w

    dtype = input_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    max_val_acc = tl.full((BLOCK_C * BLOCK_H, BLOCK_W), min_val, dtype=dtype)

    input_row_ptr = input_ptr + n_idx * in_stride_n + c_idx[:, None] * in_stride_c

    for kd in tl.static_range(0, kernel_d):
        d_in = d_out * stride_d - padding_d + kd * dilation_d
        d_valid = (d_in >= 0) & (d_in < in_d)
        for kh in tl.static_range(0, kernel_h):
            h_in = h_out_offsets[:, None] * stride_h - padding_h + kh * dilation_h
            h_valid = (h_in >= 0) & (h_in < in_h)
            for kw in tl.static_range(0, kernel_w):
                w_in = w_out_offsets[None, :] * stride_w - padding_w + kw * dilation_w
                w_valid = (w_in >= 0) & (w_in < in_w)
                in_mask = c_valid[:, None] & d_valid & h_valid & w_valid
                input_offset = (
                    d_in * in_stride_d + h_in * in_stride_h + w_in * in_stride_w
                )
                current_val = tl.load(
                    input_row_ptr + input_offset, mask=in_mask, other=min_val
                )
                max_val_acc = tl.maximum(max_val_acc, current_val)

    output_row_ptr = (
        output_ptr
        + n_idx * out_stride_n
        + c_idx[:, None] * out_stride_c
        + d_out * out_stride_d
        + h_out_offsets[:, None] * out_stride_h
    )
    output_block_ptr = output_row_ptr + w_out_offsets[None, :] * out_stride_w
    out_mask = c_valid[:, None] & h_out_valid[:, None] & w_out_valid[None, :]
    tl.store(output_block_ptr, max_val_acc, mask=out_mask)


def _check_quantized_input(input):
    """Reject inputs that ATen's ``quantized_max_pool3d`` cannot accept."""
    if isinstance(input, QuantizedGcuTensor):
        # GCU quantized tensors (see ``_quantized_tensor_gcu``): the quantizer
        # lives in Python attributes, so ``is_quantized`` is False here even
        # though the tensor is a fully valid quantized value holder.
        if input.dtype not in _QINT_DTYPES:
            raise RuntimeError(
                f"quantized_max_pool3d not implemented for '{input.dtype}'; "
                "expected one of torch.quint8, torch.qint8, torch.qint32"
            )
        if input.qscheme() != torch.per_tensor_affine:
            raise RuntimeError(
                "Expected quantizer->qscheme() == kPerTensorAffine to be true, "
                "but got false."
            )
        return
    if not input.is_quantized:
        raise RuntimeError(
            "quantized_max_pool3d expects a quantized tensor "
            "(torch.quint8, torch.qint8 or torch.qint32)"
        )
    if input.qscheme() != torch.per_tensor_affine:
        # ATen fails inside the quantizer when reading q_scale().
        raise RuntimeError(
            "Expected quantizer->qscheme() == kPerTensorAffine to be true, "
            "but got false."
        )
    if input.dtype not in _QINT_DTYPES:
        raise RuntimeError(
            f"quantized_max_pool3d not implemented for '{input.dtype}'; "
            "expected one of torch.quint8, torch.qint8, torch.qint32"
        )


def _int_view(qtensor):
    """Alias a quantized tensor's storage as a writable integer tensor.

    ``int_repr()`` returns a *copy*, so it cannot be used as a kernel
    destination. Aliasing the storage with the tensor's own sizes and strides
    gives a view the kernel can store into, whatever layout it has.
    """
    return torch.empty(
        0, dtype=_QINT_DTYPES[qtensor.dtype], device=qtensor.device
    ).set_(
        qtensor.untyped_storage(),
        qtensor.storage_offset(),
        tuple(qtensor.shape),
        qtensor.stride(),
    )


# Number of ``(n, c)`` planes at which the channel-tiled kernel starts to win.
# Measured crossover on GCU400 (3-D max pool, 3x3x3 kernel, stride 2, pad 1):
# 12 planes -> flat tile is better (fewer, fatter programs), 512 planes ->
# channel tiling is 1.8x faster, 2048 planes 6.4x, 8192 planes 28x. 512 sits
# between the two regimes with a wide margin on both sides.
_CHANNEL_TILED_MIN_PLANES = 512


def _launch_quantized_max_pool3d(input, params, out_shape, out_int):
    """Run the pooling kernel over ``input``'s integer representation."""
    kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw = params
    in_n, in_c, in_d, in_h, in_w = input.shape
    _, _, out_d, out_h, out_w = out_shape

    # The kernel is fully strided on both sides, so a non-contiguous input needs
    # no repacking. Alias the storage rather than calling ``int_repr()``, which
    # would materialise a compacted copy of a strided input.
    int_repr = _int_view(input)

    common = (
        int_repr,
        out_int,
        *int_repr.stride(),
        *out_int.stride(),
        in_c,
        in_d,
        in_h,
        in_w,
        out_d,
        out_h,
        out_w,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw,
    )

    # One-dimensional grid in both branches: the tile triple must not live on
    # axis 1, whose GCU-side limit is 255 programs (see the kernel docstrings).
    if in_n * in_c >= _CHANNEL_TILED_MIN_PLANES:
        grid = lambda meta: (
            in_n
            * out_d
            * triton.cdiv(in_c, meta["BLOCK_C"])
            * triton.cdiv(out_h, meta["BLOCK_H"])
            * triton.cdiv(out_w, meta["BLOCK_W"]),
        )
        quantized_max_pool3d_channel_kernel[grid](*common)
    else:
        grid = lambda meta: (
            in_n
            * in_c
            * out_d
            * triton.cdiv(out_h, meta["BLOCK_H"])
            * triton.cdiv(out_w, meta["BLOCK_W"]),
        )
        quantized_max_pool3d_forward_kernel[grid](*common)

    return out_int


def quantized_max_pool3d(
    input: torch.Tensor,
    kernel_size,
    stride=(),
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Apply 3-D max pooling to a per-tensor quantized tensor.

    Accepts the three dtypes the native operator dispatches over --
    ``torch.quint8``, ``torch.qint8`` and ``torch.qint32``. Pooling is
    performed directly over the quantized integer representation, which (for a
    positive scale) yields the same result as pooling over the dequantized
    values while keeping the input's ``scale``/``zero_point`` on the output.

    An omitted or empty ``stride`` falls back to ``kernel_size``, matching the
    ``int[3] stride=[]`` schema default of ``aten::quantized_max_pool3d``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 QUANTIZED_MAX_POOL3D")

    params = _parse_pool3d_params(kernel_size, stride, padding, dilation)
    _check_quantized_input(input)
    out_shape = _quantized_max_pool3d_output_shape(input, params, ceil_mode)

    scale = float(input.q_scale())
    zero_point = int(input.q_zero_point())

    # ATen has a dedicated channels-last path that keeps a channels_last_3d
    # input in that layout; every other layout yields an NCDHW-contiguous
    # result.
    memory_format = (
        torch.channels_last_3d
        if input.is_contiguous(memory_format=torch.channels_last_3d)
        and not input.is_contiguous()
        else torch.contiguous_format
    )
    if isinstance(input, QuantizedGcuTensor):
        # Allocate the integer storage directly in the target layout and wrap
        # it as a GCU quantized tensor carrying the input's quantizer.
        out_int = torch.empty(
            out_shape,
            dtype=_QINT_DTYPES[input.dtype],
            device=input.device,
            memory_format=memory_format,
        )
        out = wrap_int_tensor(out_int, scale, zero_point)

        if out_int.numel() != 0:
            _launch_quantized_max_pool3d(input, params, out_shape, out_int)

        return out

    # Allocate the quantized result directly: ``_empty_affine_quantized``
    # honours ``memory_format``, whereas wrapping a strided integer tensor with
    # ``_make_per_tensor_quantized_tensor`` silently normalises its strides on
    # CUDA and would drop the channels-last layout.
    out = torch._empty_affine_quantized(
        out_shape,
        scale=scale,
        zero_point=zero_point,
        dtype=input.dtype,
        device=input.device,
        memory_format=memory_format,
    )

    if out.numel() != 0:
        _launch_quantized_max_pool3d(input, params, out_shape, _int_view(out))

    return out


def _resize_quantized_out(out, shape):
    """Resize a quantized ``out`` tensor to ``shape``, ATen-style.

    ``aten::resize_`` and ``aten::set_(storage, offset, size, stride)`` both
    lower to ``_copy_from_and_resize`` on GCU, which refuses to resize a
    quantized device tensor (``device side quantized resize_ is not
    implemented``). ``as_strided_`` is a pure metadata rewrite and stays
    registered for quantized tensors, so it reproduces what
    ``at::native::resize_output`` does for a strided tensor: the storage offset
    is preserved, the storage only ever grows, and the resized tensor is given
    contiguous strides.
    """
    strides = []
    acc = 1
    for size in reversed(shape):
        strides.append(acc)
        acc *= size
    strides = tuple(reversed(strides))

    storage = out.untyped_storage()
    offset = out.storage_offset()
    needed = (offset + acc) * out.element_size()
    if acc != 0 and storage.size() < needed:
        storage.resize_(needed)
    out.as_strided_(tuple(shape), strides, offset)
    return out


def quantized_max_pool3d_out(
    input: torch.Tensor,
    kernel_size,
    stride=(),
    padding=0,
    dilation=1,
    ceil_mode=False,
    *,
    out: torch.Tensor,
):
    """``out`` variant of :func:`quantized_max_pool3d`.

    Follows the full contract of the autogenerated ``quantized_max_pool3d.out``
    kernel: the pooling parameters are validated first, then ``out``'s dtype
    and device, then ``out`` is resized to the computed shape (preserving its
    storage offset and keeping its existing strides when no resize is needed),
    and finally the pooled values *and* the input's quantization parameters are
    written into it.
    """
    logger.debug("GEMS_ENFLAME_GCU400 QUANTIZED_MAX_POOL3D_OUT")

    params = _parse_pool3d_params(kernel_size, stride, padding, dilation)
    _check_quantized_input(input)
    out_shape = _quantized_max_pool3d_output_shape(input, params, ceil_mode)

    # ATen's generated ``resize_out`` checks dtype before device.
    if out.dtype != input.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {_aten_dtype_name(input.dtype)}, "
            f"but got {_aten_dtype_name(out.dtype)} instead"
        )
    if out.device != input.device:
        raise RuntimeError(
            f"Expected out tensor to have device {input.device}, "
            f"but got {out.device} instead"
        )

    if tuple(out.shape) != tuple(out_shape):
        _resize_quantized_out(out, out_shape)

    if isinstance(out, QuantizedGcuTensor) and isinstance(input, QuantizedGcuTensor):
        # Write the pooled integers straight through ``out``'s own storage
        # offset and strides, then adopt the input's quantizer -- the same
        # observable result ATen leaves behind (values copied through
        # ``out``'s layout, qparams adopted from the input) without going
        # through a quantized ``copy_`` (which has no GCU kernel).
        out_int = _int_view(out)
        if out_int.numel() != 0:
            _launch_quantized_max_pool3d(input, params, out_shape, out_int)
        adopt_per_tensor_qparams(out, input)
        return out

    result = quantized_max_pool3d(
        input,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )
    # ``copy_`` on a quantized tensor writes the values through ``out``'s own
    # strides and adopts the source's scale/zero_point, which is exactly what
    # ATen leaves behind on ``out``.
    out.copy_(result)
    return out
