"""EVAS complex casts and preserve-format copies with owned output allocations."""

import logging

import torch
import triton
import triton.language as tl
from torch._prims_common import (
    compute_elementwise_output_logical_to_physical_perm,
    make_channels_last_strides_for,
    make_contiguous_strides_for,
)

from flag_gems.ops.ne import ne_func_scalar as _to_bool
from flag_gems.ops.to import _to_copy_func
from flag_gems.utils import pointwise_dynamic

from ..utils.complex import component_buffers
from .wide_arithmetic import _buffer, _launch

logger = logging.getLogger(__name__)

_REAL_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _allocate_strided_owner(shape, strides, kwargs):
    # Keep a normal contiguous owner so the SDK exposes the allocation's
    # actual physical geometry to the existing automatic buffer bridge.
    order = sorted(range(len(shape)), key=lambda axis: strides[axis], reverse=True)
    owner = torch.empty(tuple(shape[axis] for axis in order), **kwargs)
    return owner.as_strided(shape, strides)


def _allocate_preserve_format(value, kwargs):
    if torch.ops.aten.is_non_overlapping_and_dense(  # allow-torch-compute: layout metadata query
        value
    ):
        strides = value.stride()
    else:
        # Infer the same dense axis order as ATen without asking the SDK's
        # empty_like implementation, which discards noncontiguous axis order.
        order, _ = compute_elementwise_output_logical_to_physical_perm(
            value, _skip_checks=True
        )
        physical = make_contiguous_strides_for(
            tuple(value.shape[axis] for axis in order)
        )
        strides = [0] * value.ndim
        for axis, stride in zip(order, physical):
            strides[axis] = stride
        strides = tuple(strides)
    return _allocate_strided_owner(value.shape, strides, kwargs)


@pointwise_dynamic(
    is_tensor=[True],
    promotion_methods=[(0, "DEFAULT"), (0, "DEFAULT")],
    num_outputs=2,
)
@triton.jit
def _real_complex(value):
    return value, tl.full(value.shape, 0, tl.float32)


_NATIVE_TO_COPY = torch.library.get_kernel("aten::_to_copy", "PrivateUse1")
_NATIVE_TO_COPY_KEYS = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)


def to_copy(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    logger.debug("GEMS_EVAS TO_COPY")
    target_dtype = x.dtype if dtype is None else dtype
    target_device = x.device if device is None else torch.device(device)
    target_format = torch.preserve_format if memory_format is None else memory_format
    compatible = (
        x.device.type == "lpu"
        and target_device == x.device
        and x.dtype in _REAL_DTYPES
        and x.layout == torch.strided
        and layout in (None, torch.strided)
        and pin_memory in (None, False)
        and not x.is_neg()
        and not x._is_zerotensor()
    )
    if compatible and target_dtype in (torch.complex32, torch.complex64):
        kwargs = dict(dtype=target_dtype, device=target_device)
        if target_format is torch.preserve_format:
            output = _allocate_preserve_format(x, kwargs)
        elif (target_format is torch.channels_last and x.ndim == 4) or (
            target_format is torch.channels_last_3d and x.ndim == 5
        ):
            output = _allocate_strided_owner(
                x.shape, make_channels_last_strides_for(x.shape), kwargs
            )
        else:
            output = torch.empty_like(x, memory_format=target_format, **kwargs)
        if output.numel():
            _launch(
                _real_complex,
                [_buffer(x, x.shape)],
                (),
                list(component_buffers(output)),
                x.shape,
            )
        return output
    if (
        compatible
        and target_dtype in _REAL_DTYPES
        and target_format is torch.preserve_format
        and not x.is_contiguous()
    ):
        output = _allocate_preserve_format(
            x, dict(dtype=target_dtype, device=target_device)
        )
        if output.numel():
            _launch(
                _to_bool if target_dtype is torch.bool else _to_copy_func,
                [_buffer(x, x.shape)],
                (0,) if target_dtype is torch.bool else (),
                [_buffer(output, output.shape)],
                x.shape,
            )
        return output
    return _NATIVE_TO_COPY.call_boxed(
        _NATIVE_TO_COPY_KEYS,
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )
