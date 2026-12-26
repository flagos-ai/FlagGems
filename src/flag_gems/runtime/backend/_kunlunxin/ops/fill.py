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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import heuristics_for_num_warps, volume

from ..utils.pointwise_dynamic import pointwise_dynamic
from .sum import (
    _TLE_AVAILABLE,
    _TLE_FLAT_COLS,
    _tle_row_geom,
    _tle_row_plan,
    _tle_row_reduce,
)
from .sum import sum as gems_sum

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseDtypeConvert=True,
)


fill_scalar_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseDtypeConvert=True,
    kunlunAutoGrid=True,
)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, "DEFAULT")],
    num_outputs=1,
    config=fill_scalar_config,
)
@triton.jit
def fill_scalar_func(inp, value_scalar):
    return tl.full(inp.shape, value_scalar, dtype=inp.dtype)


def fill_scalar(input, value):
    logger.debug("GEMS_KUNLUNXIN FILL")
    if torch.is_grad_enabled() and input.requires_grad:
        return _FillScalar.apply(input, value)
    return _fill_scalar(input, value)


def fill_scalar_out(input, value, *, out=None):
    # The generic ops/fill.py fill_scalar_out routes through a NO-config
    # pointwise kernel whose store is judged discrete (lm2gm offsetState=-1) on
    # XPU -> ~0.002-0.003 speedup on large shapes. Reuse the kunlunxin-tuned
    # fill_scalar_func (prefer_1d_tile) so the write is a contiguous block DMA.
    logger.debug("GEMS_KUNLUNXIN FILL_SCALAR_OUT")
    if out is None:
        return fill_scalar(input, value)
    with torch_device_fn.device(input.device):
        fill_scalar_func(input, value, out0=out)
    return out


def _check_value_0d(value):
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )


# ---------------------------------------------------------------------------
# Autograd support (fill_backward_).
#
# `torch.fill_` / `torch.fill` lower to `aten::fill_.Scalar|Tensor` whose
# autograd formula is registered by ATen.  FlagGems' `flag_gems.fill_*` entry
# points are called directly by the tests, so they must build the graph
# themselves -- otherwise `fill_` on a tensor that `requires_grad` silently
# detaches (the result has no `grad_fn`) and the subsequent `autograd.grad`
# either raises "One of the differentiated Tensors appears to not have been
# used in the graph" or returns the untouched upstream gradient instead of the
# fill derivative (d input = 0, d value = sum(grad_output)).
#
# These mirror `src/flag_gems/ops/fill.py` (same Function layout/backward
# semantics) but the forward kernels are the kunlunxin-tuned ones above.
# `gems_sum` is this backend's tuned `sum` (`_kunlunxin/ops/sum.py`); the
# generic `flag_gems.ops.sum` is ~20x slower on XPU (618us vs 35us for 16M
# fp16 elements), which would dominate the backward. The empty-input case is
# short-circuited because a reduction over 0 elements must be 0 (the
# value-side gradient of an empty fill) and the tuned kernel leaves the
# scalar uninitialized for 0 elements.
# ---------------------------------------------------------------------------


def _fill_scalar_(input, value):
    with torch_device_fn.device(input.device):
        fill_scalar_func(input, value, out0=input)
    return input


def _fill_tensor_(input, value):
    # See the NOTE above `fill_tensor`: the 0-d tensor path is materialized on
    # the host so the kernel takes a scalar (no per-lane 0-stride tensor load).
    _check_value_0d(value)
    return _fill_scalar_(input, value.item())


def _fill_scalar(input, value):
    out = torch.empty_like(input)
    with torch_device_fn.device(input.device):
        return fill_scalar_func(input, value, out0=out)


def _fill_tensor(input, value):
    _check_value_0d(value)
    return _fill_scalar(input, value.item())


# ---------------------------------------------------------------------------
# Value gradient (`d value = sum(grad_output)`).
#
# The tuned backend `sum` is a pipeline: `_tle_sum_flat` stages the rows through
# a tle descriptor kernel and a libentry tail kernel finishes the residue. The
# staging is what makes it fast on device (a pointer kernel over the same tiles
# measured 10x slower at 16.7M elements), but the plumbing around it costs host
# time on every call, and inside the autograd engine thread that host time is
# what the benchmark's latency is made of: the timed region ends when the
# benchmark's end event lands, so the gap between the last kernel and that event
# is measured too.
#
# This keeps the tle row stage for the big inputs and replaces the rest with one
# plain single-tile kernel -- the same proven shape `_kunlunxin/ops/sum.py` uses
# for its tail (one masked tile of <= 8192 lanes, fp32 accumulate) -- launched
# without the libentry wrapper:
#   * n <= 8192: that kernel alone (39us -> 17us wall, same 5.8us of device time);
#   * larger: tle row stage into an fp32 partial buffer, then that kernel on the
#     partials (interleaved do_bench: 15-45us less than `gems_sum` on 5 of the 6
#     benchmark shape/dtype combinations);
#   * anything else (non-contiguous, a residue, a second stage, a dtype outside
#     fp16/bf16/fp32, no tle) goes through `gems_sum` unchanged.
# ---------------------------------------------------------------------------
_FILL_VALUE_GRAD_ONESHOT = 8192


@triton.jit(
    do_not_specialize=["N"],
    do_not_specialize_on_alignment=["inp", "out"],
)
def _fill_value_grad_kernel(inp, out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(inp + offs, mask=offs < N, other=0).to(tl.float32)
    tl.store(out, tl.sum(vals).to(out.dtype.element_ty))


def _npo2(x):
    return 1 << (x - 1).bit_length() if x > 1 else 1


# A Triton JIT launch costs ~15-20us of host time, which is the largest part of the
# value gradient on the autograd engine thread (the kernel itself is ~6us at 64x64
# and ~35us at 16.7M). The flat launcher replays the compiled kernel's C entry
# directly (~5us). Everything the compiled kernel depends on is in the key: both
# dtypes, BLOCK and the (1,) grid; N is unspecialized and the pointer alignment
# specialization is disabled so a kernel bound once serves every tensor.
_VG_DRIVER = None
_VG_FLAT_LAUNCHERS = None
_VG_FLAT_RESOLVED = False
_VG_LAUNCHERS = {}


def _vg_launch(inp, out, n, block, device):
    global _VG_DRIVER, _VG_FLAT_LAUNCHERS, _VG_FLAT_RESOLVED
    if not _VG_FLAT_RESOLVED:
        _VG_DRIVER = triton.runtime.driver.active
        _VG_FLAT_LAUNCHERS = getattr(_VG_DRIVER, "flat_launchers", None)
        _VG_FLAT_RESOLVED = True
    if _VG_FLAT_LAUNCHERS is None:
        _fill_value_grad_kernel[(1,)](inp, out, n, block)
        return
    dkey = (device, inp.dtype, out.dtype, block)
    launch = _VG_LAUNCHERS.get(dkey)
    if launch is None:
        # The JIT launch above already ran the kernel on this first call; bind
        # the flat launcher and return instead of falling through and launching
        # the same reduction a second time.
        kernel = _fill_value_grad_kernel[(1,)](inp, out, n, block)
        key = (inp.dtype, out.dtype, block)
        _VG_FLAT_LAUNCHERS.bind(_fill_value_grad_kernel, key, kernel, (1,))
        launch, _ = _VG_FLAT_LAUNCHERS.acquire(_fill_value_grad_kernel, key)
        _VG_LAUNCHERS[dkey] = launch
        return
    launch(_VG_DRIVER.get_current_stream(device), inp.data_ptr(), out.data_ptr(), n)


def _fill_value_grad_on_device(grad_output, n, device, device_index):
    if n <= _FILL_VALUE_GRAD_ONESHOT:
        out = torch.empty((), dtype=grad_output.dtype, device=device)
        _vg_launch(grad_output, out, n, _npo2(n), device_index)
        return out
    cols = _TLE_FLAT_COLS
    rows = n // cols
    if not _TLE_AVAILABLE or rows * cols != n or rows > _FILL_VALUE_GRAD_ONESHOT:
        return gems_sum(grad_output)
    try:
        flat = grad_output.reshape(-1)
        mid = torch.empty((rows,), dtype=torch.float32, device=device)
        geom = _tle_row_geom(rows, cols, flat.element_size())
        plan = _tle_row_plan(rows, cols, cols, flat.dtype, torch.float32, geom)
        _tle_row_reduce(flat.view(rows, cols), mid, plan)
    except Exception as exc:  # noqa: BLE001
        # A compile gap leaves `out` unwritten, so falling back is safe.
        logger.debug(
            "GEMS_KUNLUNXIN FILL value-grad tle stage unavailable (%s); gems_sum",
            exc,
        )
        return gems_sum(grad_output)
    out = torch.empty((), dtype=grad_output.dtype, device=device)
    _vg_launch(mid, out, rows, _npo2(rows), device_index)
    return out


def _fill_value_grad(grad_output):
    if grad_output.is_neg():
        # A lazy negative view (`torch._neg_view`, `conj().imag`) can report a
        # contiguous layout while its storage still holds the un-negated
        # values, so every sum path below would read the wrong sign from
        # `data_ptr()`.  Materialise the logical tensor first.  Use the backend
        # neg kernel rather than generic `resolve_neg`: the latter's bf16 path
        # fails to compile on XPU (`TritonXPUDtypeConvert`), while this tuned
        # kernel handles all floating dtypes and strided views.
        from .neg import neg_func as _negate

        grad_output = _negate(grad_output)
    n = grad_output.numel()
    if (
        n < 2
        or not grad_output.is_contiguous()
        or grad_output.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return gems_sum(grad_output)
    device = grad_output.device
    device_index = device.index
    # `torch_device_fn.device()` costs ~5us of host time; only enter it when the
    # tensor is not on the current device.
    if device_index is not None and device_index != torch_device_fn.current_device():
        with torch_device_fn.device(device):
            return _fill_value_grad_on_device(grad_output, n, device, device_index)
    if device_index is None:
        device_index = torch_device_fn.current_device()
    return _fill_value_grad_on_device(grad_output, n, device, device_index)


class _GradSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.shape = input.shape
        ctx.dtype = input.dtype
        ctx.device = input.device
        if input.numel() == 0:
            return torch.zeros((), dtype=input.dtype, device=input.device)
        return _fill_value_grad(input)

    @staticmethod
    def backward(ctx, grad_output):
        empty = torch.empty(ctx.shape, dtype=ctx.dtype, device=ctx.device)
        return _FillTensor.apply(empty, grad_output)


# ---------------------------------------------------------------------------
# Zero gradient of the input (`d self = 0` for both fill variants).
#
# Return a fresh writable zero tensor per backward call, as ATen does.  A
# cached scalar expanded to `grad_output`'s shape is unsafe: for 1-element
# leaves (`()`, `(1,)`, `(1, 1)`) the expansion has no internal overlap, so
# AccumulateGrad can install the view directly as `x.grad` and a later
# `.backward()` accumulation mutates the cached scalar in place; for larger
# tensors `torch.autograd.grad` hands back a stride-0 view that rejects
# in-place gradient scaling/clipping.
# ---------------------------------------------------------------------------


def _check_inplace_input(input):
    """Reject leaf / view-of-leaf in-place fills before mutating `input`."""
    if not input.requires_grad:
        return
    if input.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if input._base is not None and input._base.is_leaf and input._base.requires_grad:
        raise RuntimeError(
            "a view of a leaf Variable that requires grad is being used in an in-place operation."
        )


def _supports_autograd(input):
    return input.is_floating_point() or input.is_complex()


def _value_gradient(grad_output, value_device, value_dtype):
    if grad_output.numel() == 0:
        grad_value = torch.zeros((), dtype=grad_output.dtype, device=grad_output.device)
    else:
        grad_value = (
            _GradSum.apply(grad_output)
            if torch.is_grad_enabled()
            else _fill_value_grad(grad_output)
        )
    # ATen returns the value-side gradient in the dtype/device of `value`
    # (e.g. sum of an fp16 grad_output differentiated through an fp32 value is
    # fp32), so match that here instead of returning grad_output's dtype.
    if grad_value.device != value_device or grad_value.dtype != value_dtype:
        grad_value = grad_value.to(device=value_device, dtype=value_dtype)
    return grad_value


class _FillScalarInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        _check_inplace_input(input)
        ctx.mark_dirty(input)
        return _fill_scalar_(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
        return grad_input, None


class _FillTensorInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        _check_inplace_input(input)
        ctx.value_device = value.device
        ctx.value_dtype = value.dtype
        ctx.mark_dirty(input)
        return _fill_tensor_(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
        grad_value = (
            _value_gradient(grad_output, ctx.value_device, ctx.value_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_input, grad_value


class _FillScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        return _fill_scalar(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
        return grad_input, None


class _FillTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, value):
        ctx.value_device = value.device
        ctx.value_dtype = value.dtype
        return _fill_tensor(input, value)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
        grad_value = (
            _value_gradient(grad_output, ctx.value_device, ctx.value_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_input, grad_value


# NOTE(KUNLUNXIN, 2026-09-19): the 0-d tensor `value` is materialized on the host
# (`value.item()`) and the fill is done by `fill_scalar_func`, whose `value` is a
# *scalar* argument (no per-lane tensor load of `value`).  This matches ATen's own
# semantics -- native `fill_.Tensor` is literally `self.fill_(value.item())` -- and
# avoids a reproducible device fault: the old `pointwise_dynamic(is_tensor=[True,
# True])` tensor-value path emitted a per-lane 0-stride tensor load of `value` at
# the full `tile_size`, which on this backend causes a device fault for 1-byte
# dtypes.  Deterministic at `int8 (1024, 1024)`: gems faulted, while both the
# native op and the scalar path (`aten.fill.Scalar`) were verified fine on the
# same shape/dtype.
def fill_tensor(input, value):
    logger.debug("GEMS_KUNLUNXIN FILL")
    _check_value_0d(value)
    if (
        torch.is_grad_enabled()
        and (input.requires_grad or value.requires_grad)
        and _supports_autograd(input)
    ):
        return _FillTensor.apply(input, value)
    return _fill_tensor(input, value)


@triton.jit
def _fill_tensor_out_kernel(out_ptr, n_elements, value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    tl.store(
        out_ptr + offs,
        tl.full([BLOCK_SIZE], value, dtype=out_ptr.dtype.element_ty),
        mask=mask,
    )


def fill_tensor_out(input, value, *, out=None):
    logger.debug("GEMS_KUNLUNXIN FILL_TENSOR_OUT")
    if out is None:
        return fill_tensor(input, value)
    _check_value_0d(value)
    N = volume(input.shape)
    grid_fn = (12, 1, 1)
    block_size = triton.next_power_of_2(triton.cdiv(N, 12))
    num_warps = heuristics_for_num_warps(block_size)
    with torch_device_fn.device(input.device):
        _fill_tensor_out_kernel[grid_fn](
            out,
            N,
            value.item(),
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            isCloseDtypeConvert=True,
        )
    return out


def fill_tensor_(self, value):
    logger.debug("GEMS_KUNLUNXIN FILL_TENSOR_")
    _check_value_0d(value)
    # The grad check has to come before the host-value shortcut: `_fill_tensor_`
    # reads `value` through `.item()`, which would drop the graph edge that the
    # mixed-dtype / double-backward tests differentiate through.
    if torch.is_grad_enabled() and (self.requires_grad or value.requires_grad):
        # Validate before `_fill_tensor_` writes: PyTorch's mark_dirty check
        # would only fire after `forward` has already clobbered `self`.
        _check_inplace_input(self)
        if _supports_autograd(self):
            return _FillTensorInplace.apply(self, value)
    _fill_tensor_(self, value)
    # The store bypasses the aten in-place kernel, so bump the version counter;
    # without it a later backward over a saved copy raises "variable needed for
    # gradient computation has been modified".
    torch.autograd.graph.increment_version(self)
    return self


def fill_scalar_(self, value):
    logger.debug("GEMS_KUNLUNXIN FILL_SCALAR_")
    if torch.is_grad_enabled() and self.requires_grad:
        _check_inplace_input(self)
        return _FillScalarInplace.apply(self, value)
    _fill_scalar_(self, value)
    torch.autograd.graph.increment_version(self)
    return self
