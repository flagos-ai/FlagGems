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

"""Ascend TLE implementation of fill forward and backward operators."""

import logging
import struct

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_CORE_CACHE = {}
_SINGLE_CORE_MAX_ELEMS = 16384
_SMALL_BLOCK = 4096
_LARGE_BLOCK = 8192


def _vector_core_num(device_index):
    """Query Ascend vector core count at runtime without hardcoding."""
    cached = _CORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    num = 0
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        num = int(props.get("num_vectorcore") or 0)
    except Exception:
        num = 0
    if num <= 0:
        try:
            num = int(
                torch.npu.get_device_limit(device_index).get("vector_core_num") or 0
            )
        except Exception:
            num = 0
    if num <= 0:
        num = 1
    _CORE_CACHE[device_index] = num
    return num


def _device_index(tensor):
    idx = tensor.device.index
    if idx is not None:
        return idx
    try:
        return int(torch.npu.current_device())
    except Exception:
        return 0


def _forward_block(itemsize, n):
    if n <= _SINGLE_CORE_MAX_ELEMS or itemsize >= 8:
        return _SMALL_BLOCK
    return _LARGE_BLOCK


@libentry()
@triton.jit(do_not_specialize=["n", "num_full", "val_f", "val_i"])
def _fill_forward_tle_kernel(
    out_ptr,
    value_ptr,
    n,
    num_full,
    val_f,
    val_i,
    HAS_TENSOR: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_BOOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Dynamic TLE contiguous fill kernel (also serves zero-only backward)."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    elem_ty = out_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)

    if HAS_TENSOR:
        if IS_BOOL:
            # ATen uses nonzero truthiness for bool fills, including
            # fractional floating-point scalar tensors.
            v = (tl.load(value_ptr) != 0).to(tl.int8)
            tile = (tl.zeros([BLOCK], dtype=tl.int8) + v).to(elem_ty)
        else:
            v = tl.load(value_ptr).to(elem_ty)
            tile = tl.zeros([BLOCK], dtype=elem_ty) + v
    elif IS_BOOL:
        v = (val_i != 0).to(tl.int8)
        tile = (tl.zeros([BLOCK], dtype=tl.int8) + v).to(elem_ty)
    elif IS_FLOAT:
        v = val_f.to(elem_ty)
        tile = tl.zeros([BLOCK], dtype=elem_ty) + v
    else:
        v = val_i.to(elem_ty)
        tile = tl.zeros([BLOCK], dtype=elem_ty) + v

    ub_val = tle.dsa.to_buffer(tile, space=tle.dsa.ascend.UB)

    q = num_full // nprog
    r = num_full - q * nprog
    start_t = pid * q + tl.minimum(pid, r)
    nit = q + tl.where(pid < r, 1, 0)

    if nit > 0:
        for i in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            offs = (start_t + i) * BLOCK + lanes
            tle.dsa.copy(ub_val, out_ptr + offs, [BLOCK])

    rem = n - num_full * BLOCK
    if (pid == 0) and (rem > 0):
        offs = num_full * BLOCK + lanes
        tl.store(out_ptr + offs, tile, mask=offs < n)


@libentry()
@triton.jit(do_not_specialize=["n", "num_full"])
def _fill_backward_fused_tle_kernel(
    grad_out_ptr,
    grad_inp_ptr,
    out_val_ptr,
    n,
    num_full,
    BLOCK: tl.constexpr,
    WRITE_ZERO: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    """Fused TLE backward kernel: overlaps MTE2 sum-reduction with MTE3 zero-fill."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    elem_ty = grad_out_ptr.dtype.element_ty
    lanes = tl.arange(0, BLOCK)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if WRITE_ZERO:
        z_tile = tl.zeros([BLOCK], dtype=elem_ty)
        ub_zero = tle.dsa.to_buffer(z_tile, space=tle.dsa.ascend.UB)

    q = num_full // nprog
    r = num_full - q * nprog
    start_t = pid * q + tl.minimum(pid, r)
    nit = q + tl.where(pid < r, 1, 0)

    if nit > 0:
        for i in tle.dsa.pipeline(0, nit, 1, num_stages=2):
            offs = (start_t + i) * BLOCK + lanes
            x = tl.load(grad_out_ptr + offs)
            acc += x.to(tl.float32)
            if WRITE_ZERO:
                tle.dsa.copy(ub_zero, grad_inp_ptr + offs, [BLOCK])

    rem = n - num_full * BLOCK
    if (pid == 0) and (rem > 0):
        offs = num_full * BLOCK + lanes
        mask = offs < n
        x_tail = tl.load(grad_out_ptr + offs, mask=mask, other=0)
        acc += x_tail.to(tl.float32)
        if WRITE_ZERO:
            tl.store(grad_inp_ptr + offs, z_tile, mask=mask)

    partial = tl.sum(acc, axis=0)
    if DIRECT_OUT:
        tl.store(out_val_ptr, partial.to(out_val_ptr.dtype.element_ty))
    else:
        tl.store(out_val_ptr + pid, partial)


@libentry()
@triton.jit(do_not_specialize=["n_partials"])
def _fill_backward_finalize_kernel(
    partials_ptr,
    out_ptr,
    n_partials,
    BLOCK: tl.constexpr,
):
    """Single-block final reduction over per-core partial sums."""
    offs = tl.arange(0, BLOCK)
    mask = offs < n_partials
    vals = tl.load(partials_ptr + offs, mask=mask, other=0)
    total = tl.sum(vals, axis=0)
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


def _launch_fill_contiguous(out, value):
    n = out.numel()
    if n == 0:
        return out
    if out.dtype == torch.bool:
        # FlagTree 0.7 cannot lower a TLE buffer copy directly to tt.ptr<i1>.
        # Use an 8-bit view for the byte-exact bool storage while preserving
        # ATen's nonzero truthiness for tensor and scalar values.
        if isinstance(value, torch.Tensor):
            if value.device == out.device:
                # Keep the comparison on device. Reading a fractional NPU
                # scalar with ``item`` can truncate it before bool conversion.
                value = (value != 0).to(torch.uint8)
            else:
                value = bool(value.item())
        return _launch_fill_contiguous(out.view(torch.uint8), value)
    if out.dtype == torch.float64:
        # BiShengHIR on 910B4 lacks native fp64 vector add; fill bit-exact via int64 view.
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.float64 and value.device == out.device:
                _launch_fill_contiguous(out.view(torch.int64), value.view(torch.int64))
                return out
            value = value.item()
        bits = struct.unpack("<q", struct.pack("<d", float(value)))[0]
        _launch_fill_contiguous(out.view(torch.int64), bits)
        return out
    has_tensor = False
    value_ptr = out
    val_f = 0.0
    val_i = 0
    if isinstance(value, torch.Tensor):
        if value.device != out.device:
            value = value.item()
        elif value.dtype == torch.float64 and out.dtype != torch.float64:
            # Ascend 910B4 cannot lower device-side f64 -> lower precision
            # conversion in this kernel.  Materialize the scalar on host and
            # let the typed scalar path perform the conversion.
            value = value.item()
        else:
            has_tensor = True
            value_ptr = value
    if not has_tensor:
        if out.dtype.is_floating_point:
            val_f = float(value)
        elif out.dtype == torch.bool:
            val_i = 1 if value else 0
        else:
            val_i = int(value)
            info = torch.iinfo(out.dtype)
            if val_i < info.min or val_i > info.max:
                raise RuntimeError(
                    f"value cannot be converted to {out.dtype} without overflow"
                )

    block = _forward_block(out.element_size(), n)
    num_full = n // block
    if n <= _SINGLE_CORE_MAX_ELEMS or num_full <= 1:
        progs = 1
    else:
        cores = _vector_core_num(_device_index(out))
        progs = min(num_full, cores)

    with torch_device_fn.device(out.device):
        _fill_forward_tle_kernel[(progs,)](
            out,
            value_ptr,
            n,
            num_full,
            val_f,
            val_i,
            HAS_TENSOR=has_tensor,
            IS_FLOAT=out.dtype.is_floating_point,
            IS_BOOL=(out.dtype == torch.bool),
            BLOCK=block,
        )
    return out


def _zero_like_tle(grad_output):
    out = torch.empty(
        grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    if out.numel() == 0:
        return out
    return _launch_fill_contiguous(out, 0)


def _fill_backward_fused(
    grad_output,
    need_input_grad,
    need_value_grad,
    value_device=None,
    value_dtype=None,
):
    if not need_input_grad and not need_value_grad:
        return None, None
    if need_input_grad and not need_value_grad:
        return _zero_like_tle(grad_output), None

    n = grad_output.numel()
    out_val_dtype = (
        value_dtype
        if (value_dtype is not None and value_dtype.is_floating_point)
        else grad_output.dtype
    )
    target_device = value_device if value_device is not None else grad_output.device

    if n == 0:
        grad_inp = (
            torch.empty(
                grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
            )
            if need_input_grad
            else None
        )
        grad_val = torch.zeros((), dtype=out_val_dtype, device=target_device)
        return grad_inp, grad_val

    grad_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    grad_inp = (
        torch.empty(grad_c.shape, dtype=grad_c.dtype, device=grad_c.device)
        if need_input_grad
        else grad_c
    )
    grad_val = torch.empty((), dtype=out_val_dtype, device=grad_c.device)

    block = _SMALL_BLOCK if n <= _SINGLE_CORE_MAX_ELEMS else _LARGE_BLOCK
    num_full = n // block

    with torch_device_fn.device(grad_c.device):
        if n <= _SINGLE_CORE_MAX_ELEMS or num_full <= 1:
            _fill_backward_fused_tle_kernel[(1,)](
                grad_c,
                grad_inp,
                grad_val,
                n,
                num_full,
                BLOCK=block,
                WRITE_ZERO=need_input_grad,
                DIRECT_OUT=True,
            )
        else:
            cores = _vector_core_num(_device_index(grad_c))
            progs = min(num_full, cores)
            partials = torch.empty((progs,), dtype=torch.float32, device=grad_c.device)
            _fill_backward_fused_tle_kernel[(progs,)](
                grad_c,
                grad_inp,
                partials,
                n,
                num_full,
                BLOCK=block,
                WRITE_ZERO=need_input_grad,
                DIRECT_OUT=False,
            )
            fin_block = triton.next_power_of_2(max(cores, 64))
            _fill_backward_finalize_kernel[(1,)](
                partials,
                grad_val,
                progs,
                BLOCK=fin_block,
            )

    if grad_val.device != target_device:
        grad_val = grad_val.to(target_device)
    return (grad_inp if need_input_grad else None), grad_val


def _fill_scalar_raw(input, value):
    if input.dtype.is_complex:
        from flag_gems.ops.fill import _fill_scalar as _generic_fill_scalar

        return _generic_fill_scalar(input, value)
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    return _launch_fill_contiguous(out, value)


def _fill_tensor_raw(input, value):
    if input.dtype.is_complex:
        from flag_gems.ops.fill import _fill_tensor as _generic_fill_tensor

        return _generic_fill_tensor(input, value)
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    return _launch_fill_contiguous(out, value)


def _fill_scalar_inplace_raw(self, value):
    if not self.is_contiguous() or self.dtype.is_complex:
        from flag_gems.ops.fill import _fill_scalar_ as _generic_fill_scalar_

        return _generic_fill_scalar_(self, value)
    return _launch_fill_contiguous(self, value)


def _fill_tensor_inplace_raw(self, value):
    if not self.is_contiguous() or self.dtype.is_complex:
        from flag_gems.ops.fill import _fill_tensor_ as _generic_fill_tensor_

        return _generic_fill_tensor_(self, value)
    return _launch_fill_contiguous(self, value)


class _AscendGradSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_output, value_dtype):
        ctx.shape = grad_output.shape
        ctx.dtype = grad_output.dtype
        ctx.device = grad_output.device
        _, grad_val = _fill_backward_fused(
            grad_output,
            need_input_grad=False,
            need_value_grad=True,
            value_device=grad_output.device,
            value_dtype=value_dtype,
        )
        return grad_val

    @staticmethod
    def backward(ctx, grad_output):
        empty = torch.empty(ctx.shape, dtype=ctx.dtype, device=ctx.device)
        return _AscendFillTensor.apply(empty, grad_output), None


def _tensor_backward(ctx, grad_output):
    need_inp, need_val = ctx.needs_input_grad
    if torch.is_grad_enabled() and need_val:
        grad_inp = _zero_like_tle(grad_output) if need_inp else None
        grad_val = _AscendGradSum.apply(grad_output, ctx.value_dtype)
        if grad_val.device != ctx.value_device:
            grad_val = grad_val.to(ctx.value_device)
        return grad_inp, grad_val
    return _fill_backward_fused(
        grad_output,
        need_input_grad=need_inp,
        need_value_grad=need_val,
        value_device=ctx.value_device,
        value_dtype=ctx.value_dtype,
    )


class _AscendFillScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        return _fill_scalar_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        return _zero_like_tle(grad_output), None


class _AscendFillTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.value_device = value.device
        ctx.value_dtype = value.dtype
        return _fill_tensor_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return _tensor_backward(ctx, grad_output)


class _AscendFillScalarInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.mark_dirty(input)
        return _fill_scalar_inplace_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        return _zero_like_tle(grad_output), None


class _AscendFillTensorInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.value_device = value.device
        ctx.value_dtype = value.dtype
        ctx.mark_dirty(input)
        return _fill_tensor_inplace_raw(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return _tensor_backward(ctx, grad_output)


def fill_tensor(input, value):
    """Fill a new tensor matching `input` with a 0-D tensor `value`."""
    logger.debug("GEMS_ASCEND FILL_TENSOR")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if torch.is_grad_enabled() and (input.requires_grad or value.requires_grad):
        return _AscendFillTensor.apply(input, value)
    return _fill_tensor_raw(input, value)


def fill_scalar(input, value):
    """Fill a new tensor matching `input` with a Python scalar `value`."""
    logger.debug("GEMS_ASCEND FILL_SCALAR")
    if torch.is_grad_enabled() and input.requires_grad:
        return _AscendFillScalar.apply(input, value)
    return _fill_scalar_raw(input, value)


def fill_tensor_(self, value):
    """In-place fill `self` with a 0-D tensor `value`."""
    logger.debug("GEMS_ASCEND FILL_TENSOR_")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if torch.is_grad_enabled() and (self.requires_grad or value.requires_grad):
        return _AscendFillTensorInplace.apply(self, value)
    _fill_tensor_inplace_raw(self, value)
    torch.autograd.graph.increment_version(self)
    return self


def fill_scalar_(self, value):
    """In-place fill `self` with a Python scalar `value`."""
    logger.debug("GEMS_ASCEND FILL_SCALAR_")
    if torch.is_grad_enabled() and self.requires_grad:
        return _AscendFillScalarInplace.apply(self, value)
    _fill_scalar_inplace_raw(self, value)
    torch.autograd.graph.increment_version(self)
    return self
