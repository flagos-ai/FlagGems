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
import os

import torch
import triton
import triton.language as tl

from flag_gems.ops.sum import sum as gems_sum
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

# TSM_FORCE_CUDAGRAPH: when set, fill rounds scalar values to the target
# dtype on the host before the device launch (the device-side conversion
# truncates, e.g. bf16 -0.999 would become -0.9961 instead of -1.0).
_FORCE_CUDAGRAPH = os.environ.get("TSM_FORCE_CUDAGRAPH") is not None

TOTAL_CORE_NUM = torch_device_fn.get_device_properties().multi_processor_count

logger = logging.getLogger(__name__)


def _round_scalar_to_dtype(value, dtype):
    """Round a python scalar on the host to the value ``dtype`` stores.

    The device-side scalar→narrow-float conversion truncates instead of
    rounding to nearest, so e.g. -0.999 filled into a bfloat16 tensor becomes
    -0.9961 instead of -1.0. Rounding on the host first makes the device
    conversion exact (no CPU tensor is materialized; this is scalar math).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if dtype in (torch.bfloat16, torch.float16, torch.float32):
        try:
            return torch.tensor(value).to(dtype).item()
        except (RuntimeError, TypeError, OverflowError):
            return value
    return value


@libentry()
@libtuner(
    configs=[
        triton.Config(kwargs={"BLOCK_SIZE": 1024}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 4096}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 16384}, num_stages=1, num_warps=1),
    ],
    key=["N"],
    strategy=["log"],
)
@triton.jit(do_not_specialize=["value_scalar"])
def fill_scalar_kernel(
    out_ptr,
    N,
    value_scalar,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    for block_start_offset in range(block_start, N, step):
        offset = block_start_offset + tl.arange(0, BLOCK_SIZE)
        tl.store(out_ptr + offset, value_scalar, mask=offset < N)


@libentry()
@libtuner(
    configs=[
        triton.Config(kwargs={"BLOCK_SIZE": 1024}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 4096}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 16384}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 65536}, num_stages=1, num_warps=1),
    ],
    key=["N"],
)
@triton.jit
def fill_tensor_kernel(
    out_ptr,
    N,
    value_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    for block_start_offset in range(block_start, N, step):
        offset = block_start_offset + tl.arange(0, BLOCK_SIZE)
        value_scalar = tl.load(value_ptr)  # load the value from the tensor.
        tl.store(out_ptr + offset, value_scalar, mask=offset < N)


# Complex tensors are filled through their real view (shape [..., 2]) so that
# triton only ever sees real dtypes. The buffer is laid out as the interleaved
# pattern [real, imag, real, imag, ...]; we select the channel by offset parity.
@libentry()
@libtuner(
    configs=[
        triton.Config(kwargs={"BLOCK_SIZE": 1024}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 4096}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 16384}, num_stages=1, num_warps=1),
    ],
    key=["N"],
    strategy=["log"],
)
@triton.jit(do_not_specialize=["real_scalar", "imag_scalar"])
def fill_complex_scalar_kernel(
    out_ptr,
    N,
    real_scalar,
    imag_scalar,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    for block_start_offset in range(block_start, N, step):
        offset = block_start_offset + tl.arange(0, BLOCK_SIZE)
        is_imag = (offset % 2) == 1
        value_scalar = tl.where(is_imag, imag_scalar, real_scalar)
        tl.store(out_ptr + offset, value_scalar, mask=offset < N)


@libentry()
@libtuner(
    configs=[
        triton.Config(kwargs={"BLOCK_SIZE": 1024}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 4096}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 16384}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 65536}, num_stages=1, num_warps=1),
    ],
    key=["N"],
)
@triton.jit
def fill_complex_tensor_kernel(
    out_ptr,
    N,
    value_ptr,  # real view of the 0-dim complex value, layout [real, imag]
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    real_scalar = tl.load(value_ptr)
    imag_scalar = tl.load(value_ptr + 1)
    for block_start_offset in range(block_start, N, step):
        offset = block_start_offset + tl.arange(0, BLOCK_SIZE)
        is_imag = (offset % 2) == 1
        value_scalar = tl.where(is_imag, imag_scalar, real_scalar)
        tl.store(out_ptr + offset, value_scalar, mask=offset < N)


def _fill_complex_scalar(out, value):
    # `out` is a complex tensor filled in place via its real view.
    cval = complex(value)
    out_real = torch.view_as_real(out)
    N = out_real.numel()  # == 2 * out.numel()
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
    with torch_device_fn.device(out.device):
        fill_complex_scalar_kernel[grid_fn](
            out_real, N, float(cval.real), float(cval.imag)
        )
    return out


def _fill_complex_tensor(out, value):
    # `out` is a complex tensor filled in place from a 0-dim complex value tensor.
    value = value.to(device=out.device, dtype=out.dtype)
    out_real = torch.view_as_real(out)
    value_real = torch.view_as_real(value)
    N = out_real.numel()  # == 2 * out.numel()
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
    with torch_device_fn.device(out.device):
        fill_complex_tensor_kernel[grid_fn](out_real, N, value_real)
    return out


# ---------------------------------------------------------------------------
# Write-target routing (see nsc_docs/fill_operator_hazard.md).
#
# All tx81 fill kernels store through flat offsets, which is
# only correct when the written-to tensor is dense and non-overlapping
# (contiguous or permuted-dense) -- that stays the fast path. Everything else
# routes to a stride-aware kernel that addresses the target through its own
# sizes/strides, mirroring upstream ATen semantics exactly:
#   * non-dense views (slice/narrow, storage holes): each logical element is
#     written at its own strided offset;
#   * zero-stride / internally overlapping targets for the in-place `fill_`
#     overloads: the fill value is one constant, so writes through aliased
#     elements are order-independent and the final storage state is exact
#     (upstream ATen fill_ accepts such targets); only the out= overloads
#     reject overlapping outputs with "more than one element of the
#     written-to tensor refers to a single memory location".


@libentry()
@triton.jit(do_not_specialize=["value_scalar"])
def fill_strided_scalar_kernel(
    out_ptr,
    N,
    meta_ptr,  # int64[3*ndim]: sizes..., strides..., divs... (element units)
    value_scalar,
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    for block_start_offset in range(block_start, N, step):
        offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        # Decompose each linear index into per-dim indices and accumulate the
        # strided address: idx_j = (L // div_j) % size_j, where div_j is the
        # host-computed product of the sizes of dims > j (meta layout:
        # [sizes, strides, divs], 3*ndim entries). `ndim` is constexpr and the
        # loop is statically unrolled -- the TX lowering rejects both a
        # runtime-bound while loop and (for ndim == 1) the loop-carried rem
        # form of the last-digit-first decomposition.
        addr = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for j in tl.static_range(ndim):
            size = tl.load(meta_ptr + j)
            stride = tl.load(meta_ptr + ndim + j)
            div = tl.load(meta_ptr + 2 * ndim + j)
            idx = (offsets // div) % size
            addr = addr + idx * stride
        tl.store(out_ptr + addr, value_scalar, mask=mask)


@libentry()
@triton.jit
def fill_strided_tensor_kernel(
    out_ptr,
    N,
    meta_ptr,
    value_ptr,  # 0-dim value tensor
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    value_scalar = tl.load(value_ptr)  # load the value from the tensor.
    for block_start_offset in range(block_start, N, step):
        offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        addr = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for j in tl.static_range(ndim):
            size = tl.load(meta_ptr + j)
            stride = tl.load(meta_ptr + ndim + j)
            div = tl.load(meta_ptr + 2 * ndim + j)
            idx = (offsets // div) % size
            addr = addr + idx * stride
        tl.store(out_ptr + addr, value_scalar, mask=mask)


# Complex targets are filled through their real view [..., 2] (see the flat
# complex kernels above). The last dim of the real view is (2, stride 1), so
# the parity of the linear index selects the real/imag channel.
@libentry()
@triton.jit(do_not_specialize=["real_scalar", "imag_scalar"])
def fill_strided_complex_scalar_kernel(
    out_ptr,
    N,
    meta_ptr,
    real_scalar,
    imag_scalar,
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    for block_start_offset in range(block_start, N, step):
        offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        addr = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for j in tl.static_range(ndim):
            size = tl.load(meta_ptr + j)
            stride = tl.load(meta_ptr + ndim + j)
            div = tl.load(meta_ptr + 2 * ndim + j)
            idx = (offsets // div) % size
            addr = addr + idx * stride
        is_imag = (offsets % 2) == 1
        value_scalar = tl.where(is_imag, imag_scalar, real_scalar)
        tl.store(out_ptr + addr, value_scalar, mask=mask)


@libentry()
@triton.jit
def fill_strided_complex_tensor_kernel(
    out_ptr,
    N,
    meta_ptr,
    value_real_ptr,  # real view of the 0-dim complex value, layout [real, imag]
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    real_scalar = tl.load(value_real_ptr)
    imag_scalar = tl.load(value_real_ptr + 1)
    for block_start_offset in range(block_start, N, step):
        offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        addr = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
        for j in tl.static_range(ndim):
            size = tl.load(meta_ptr + j)
            stride = tl.load(meta_ptr + ndim + j)
            div = tl.load(meta_ptr + 2 * ndim + j)
            idx = (offsets // div) % size
            addr = addr + idx * stride
        is_imag = (offsets % 2) == 1
        value_scalar = tl.where(is_imag, imag_scalar, real_scalar)
        tl.store(out_ptr + addr, value_scalar, mask=mask)


_STRIDED_BLOCK = 1024


def _fill_target_allows_flat_store(target):
    """Return True when the flat-offset store kernel can write ``target``."""
    return target.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(
        target
    )


def _check_out_not_overlapping(out):
    """Out= overloads reject overlapping outputs, matching upstream ATen."""
    if has_internal_overlapping(out) is MemOverlap.Yes:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location. Please clone() the "
            "tensor before performing the operation."
        )


def _strided_meta(t):
    # int64[3*ndim] tensor on the target device: sizes..., strides...
    # (element units, matching triton pointer arithmetic), and divs... where
    # divs[j] = product of the sizes of dims > j (divs[-1] == 1), so the
    # kernel can decompose a linear index without loop-carried state.
    sizes = list(t.shape)
    divs = []
    acc = 1
    for size in reversed(sizes):
        divs.append(acc)
        acc *= size
    divs.reverse()
    return torch.tensor(
        sizes + list(t.stride()) + divs, dtype=torch.int64, device=t.device
    )


def _fill_strided(target, value):
    """Constant-fill a non-flat-store target through its own sizes/strides.

    Used for non-dense views and, by the in-place overloads, for zero-stride /
    internally overlapping views: the value is one constant, so aliased
    writes are order-independent and the final storage state is exact.
    ``value`` is a python scalar or a 0-dim tensor already on the target
    device.
    """
    if target.is_complex():
        out_real = torch.view_as_real(target)
        N = out_real.numel()
        ndim = out_real.dim()
        meta = _strided_meta(out_real)
        grid = (min(triton.cdiv(N, _STRIDED_BLOCK), TOTAL_CORE_NUM),)
        with torch_device_fn.device(target.device):
            if isinstance(value, torch.Tensor):
                value = value.to(device=target.device, dtype=target.dtype)
                value_real = torch.view_as_real(value)
                fill_strided_complex_tensor_kernel[grid](
                    out_real, N, meta, value_real, ndim, BLOCK_SIZE=_STRIDED_BLOCK
                )
            else:
                cval = complex(value)
                fill_strided_complex_scalar_kernel[grid](
                    out_real,
                    N,
                    meta,
                    float(cval.real),
                    float(cval.imag),
                    ndim,
                    BLOCK_SIZE=_STRIDED_BLOCK,
                )
        return target
    N = target.numel()
    ndim = target.dim()
    meta = _strided_meta(target)
    grid = (min(triton.cdiv(N, _STRIDED_BLOCK), TOTAL_CORE_NUM),)
    with torch_device_fn.device(target.device):
        if isinstance(value, torch.Tensor):
            fill_strided_tensor_kernel[grid](
                target, N, meta, value, ndim, BLOCK_SIZE=_STRIDED_BLOCK
            )
        else:
            fill_strided_scalar_kernel[grid](
                target, N, meta, value, ndim, BLOCK_SIZE=_STRIDED_BLOCK
            )
    return target


# ---------------------------------------------------------------------------
# Autograd support.
#
# The generic flag_gems.ops.fill wraps every entry point in autograd.Function
# (fill zeroes the gradient w.r.t. the input; the value gradient is the sum of
# the upstream grad). The tx81 specialization must provide the same
# guarantees, otherwise `fill_` under autograd leaks the pre-fill history
# (grad w.r.t. input becomes the upstream grad instead of zero) and value
# tensors never join the graph.
#
# The value-gradient helpers are reimplemented locally instead of imported
# from flag_gems.ops.fill: the generic `_GradSum.backward` fans the scalar grad
# back out through the generic pointwise fill kernel, which wedges the TX
# device (same failure family as aminmax/expand_copy, fixed in the same branch).
# Here the fan-out uses this module's flat fill kernel, which is device-safe.
class _GradSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.shape = input.shape
        ctx.dtype = input.dtype
        ctx.device = input.device
        return gems_sum(input)

    @staticmethod
    def backward(ctx, grad_output):
        empty = torch.empty(ctx.shape, dtype=ctx.dtype, device=ctx.device)
        return _FillTensor.apply(empty, grad_output)


def _value_gradient(grad_output, value_device):
    grad_value = (
        _GradSum.apply(grad_output)
        if torch.is_grad_enabled()
        else gems_sum(grad_output)
    )
    if grad_value.device != value_device:
        grad_value = grad_value.to(value_device)
    return grad_value


class _FillScalarInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.mark_dirty(input)
        return _fill_scalar_inplace_impl(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output), None


class _FillTensorInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.value_device = value.device
        ctx.mark_dirty(input)
        return _fill_tensor_inplace_impl(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            torch.zeros_like(grad_output),
            _value_gradient(grad_output, ctx.value_device),
        )


class _FillScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        return _fill_scalar_impl(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output), None


class _FillTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.value_device = value.device
        return _fill_tensor_impl(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            torch.zeros_like(grad_output),
            _value_gradient(grad_output, ctx.value_device),
        )


# ---------------------------------------------------------------------------
# Raw kernel launches (no autograd handling).
# ---------------------------------------------------------------------------


def _fill_tensor_impl(input, value):
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if value.device != input.device:
        return _fill_scalar_impl(input, value.item())
    out = torch.empty_like(input)
    if 0 in out.shape:
        return out
    if out.is_complex():
        return _fill_complex_tensor(out, value)
    N = out.numel()
    # grid = triton.cdiv(N, BLOCK_SIZE)
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)

    with torch_device_fn.device(input.device):
        fill_tensor_kernel[grid_fn](out, N, value)
    return out


def _fill_scalar_impl(input, value):
    out = torch.empty_like(input)
    if 0 in out.shape:
        return out
    if out.is_complex():
        return _fill_complex_scalar(out, value)
    if _FORCE_CUDAGRAPH:
        value = _round_scalar_to_dtype(value, out.dtype)
    N = out.numel()
    # grid = triton.cdiv(N, BLOCK_SIZE)
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)

    with torch_device_fn.device(input.device):
        fill_scalar_kernel[grid_fn](out, N, value)
    return out


def _fill_tensor_inplace_impl(self, value):
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if 0 in self.shape:
        return self
    if value.device != self.device:
        return _fill_scalar_inplace_impl(self, value.item())
    if not _fill_target_allows_flat_store(self):
        return _fill_strided(self, value)
    if self.is_complex():
        return _fill_complex_tensor(self, value)
    N = self.numel()
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)

    with torch_device_fn.device(self.device):
        fill_tensor_kernel[grid_fn](self, N, value)
    return self


def _fill_scalar_inplace_impl(self, value):
    if 0 in self.shape:
        return self
    if not _fill_target_allows_flat_store(self):
        # Constant fill through zero-stride/overlapping views is
        # order-independent (upstream ATen fill_ accepts such targets).
        return _fill_strided(self, value)
    if self.is_complex():
        return _fill_complex_scalar(self, value)
    if _FORCE_CUDAGRAPH:
        value = _round_scalar_to_dtype(value, self.dtype)
    N = self.numel()
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)

    with torch_device_fn.device(self.device):
        fill_scalar_kernel[grid_fn](self, N, value)
    return self


# ---------------------------------------------------------------------------
# Public entry points (autograd-aware).
# ---------------------------------------------------------------------------


def fill_tensor(input, value):
    logger.debug("GEMS_TSINGMICRO FILL_TENSOR")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if torch.is_grad_enabled() and (input.requires_grad or value.requires_grad):
        return _FillTensor.apply(input, value)
    return _fill_tensor_impl(input, value)


def fill_scalar(input, value):
    logger.debug("GEMS_TSINGMICRO FILL_SCALAR")
    if torch.is_grad_enabled() and input.requires_grad:
        return _FillScalar.apply(input, value)
    return _fill_scalar_impl(input, value)


def fill_scalar_out(input, value, *, out=None):
    logger.debug("GEMS_TSINGMICRO FILL_SCALAR_OUT")
    if out is None:
        return fill_scalar(input, value)
    if 0 in out.shape:
        return out
    if not _fill_target_allows_flat_store(out):
        _check_out_not_overlapping(out)
        _fill_strided(out, value)
        return out
    if out.is_complex():
        return _fill_complex_scalar(out, value)
    if _FORCE_CUDAGRAPH:
        value = _round_scalar_to_dtype(value, out.dtype)
    N = out.numel()
    # grid = triton.cdiv(N, BLOCK_SIZE)
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)

    with torch_device_fn.device(out.device):
        fill_scalar_kernel[grid_fn](out, N, value)
    return out


def fill_tensor_out(input, value, *, out=None):
    logger.debug("GEMS_TSINGMICRO FILL_TENSOR_OUT")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if out is None:
        return fill_tensor(input, value)
    if value.device != out.device:
        return fill_scalar_out(input, value.item(), out=out)
    if 0 in out.shape:
        return out
    if not _fill_target_allows_flat_store(out):
        _check_out_not_overlapping(out)
        _fill_strided(out, value)
        return out
    if out.is_complex():
        return _fill_complex_tensor(out, value)
    N = out.numel()
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)

    with torch_device_fn.device(out.device):
        fill_tensor_kernel[grid_fn](out, N, value)
    return out


def fill_tensor_(self, value):
    logger.debug("GEMS_TSINGMICRO FILL_TENSOR_")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if torch.is_grad_enabled() and (self.requires_grad or value.requires_grad):
        return _FillTensorInplace.apply(self, value)
    _fill_tensor_inplace_impl(self, value)
    torch.autograd.graph.increment_version(self)
    return self


def fill_scalar_(self, value):
    logger.debug("GEMS_TSINGMICRO FILL_SCALAR_")
    if torch.is_grad_enabled() and self.requires_grad:
        return _FillScalarInplace.apply(self, value)
    _fill_scalar_inplace_impl(self, value)
    torch.autograd.graph.increment_version(self)
    return self
