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
"""Kunlunxin (XPU) backend override for ``foreach_maximum_backward``.

Four XPU properties shape this specialization:

* A pointer read out of the metadata buffer and converted with
  ``int.to(pointer_type)`` carries no alignment information.  The XPU backend
  then emits one element-wide access per lane, and the measured latency is ~10x
  the same kernel launched with the pointers as ordinary arguments (16.5 ms vs
  1.4 ms on a 4096x4096 fp32 pair).  Direct pointer arguments plus a wide tile
  recover the vectorized access.
* The blocks of an XPU launch are tiled by the backend, so the Triton tile
  width is the scheduling knob; 32768 elements per program was the fastest
  measured width for the payloads of the acceptance shapes.
* A comparison whose right operand is a *runtime scalar argument* is lowered
  scalar-by-scalar: 4096x4096 fp32 took 0.84 ms versus 0.19 ms for the same two
  compares against a compile-time constant.  Subtracting the scalar first (a
  plain vector op) and comparing the vector against zero recovers the
  vectorized path.  ``x - s`` is zero exactly when ``x == s`` and keeps the
  sign of ``x - s`` otherwise, so the derivative is unchanged; the single
  exception is ``x == s == +/-inf``, where the difference is NaN.
  ``FINITE_SCALAR`` therefore selects the subtraction form only for a finite
  scalar and keeps the direct comparison for an infinite one.
* fp16 vector arithmetic is itself scalarized on this backend: the same
  subtraction took 0.80 ms in fp16 but 0.14 ms when both operands are widened
  to fp32 first.  fp16/bf16 values and a host-rounded scalar are exactly
  representable in fp32, so the direct kernel (fp16/bf16/fp32 only; fp64 stays
  on the shared metadata kernel) computes the difference there.

The scalar also has to be rounded on the host before the launch.  The XPU
lowering of a bf16 truncation keeps the fp32 value in the comparison: for
``x = bf16(0.3)`` and ``s = 0.3`` the tie compares unequal and receives the
full gradient.  Rounding on the host first makes the value exactly
representable, so every cast in the kernel is a no-op.
"""

import logging
import math
from typing import List, Sequence

import torch
import triton
import triton.language as tl

from flag_gems.ops.foreach_maximum_backward import _GRAD_DTYPES, _group_indices
from flag_gems.ops.foreach_maximum_backward import (
    _launch_group as _launch_group_metadata,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.foreach import check_tensor_list, tl_dtype

# Stage strided operands through the backend contiguous helper so they use the
# XPU copy kernel instead of the native contiguous path.
from .contiguous import contiguous as _contiguous

logger = logging.getLogger(__name__)

_DIRECT_BLOCK = 32768
_DIRECT_MAX_ELEMENTS = 1 << 31
_NUM_WARPS = 4


@libentry()
@triton.jit
def foreach_maximum_backward_direct_kernel(
    self_ptr,
    grad_ptr,
    out_ptr,
    n_elements,
    scalar_value: tl.float64,
    DT: tl.constexpr,
    EVEN: tl.constexpr,
    FINITE_SCALAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-tensor form with the three pointers passed as arguments.

    Same derivative as the shared metadata kernel, without the metadata
    indirection: ``EVEN`` (the count is a multiple of ``BLOCK``) drops the
    tail mask, which the XPU backend otherwise charges for on every access.
    """
    s = scalar_value.to(DT)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(self_ptr + idx)
        grad = tl.load(grad_ptr + idx)
    else:
        mask = idx < n_elements
        x = tl.load(self_ptr + idx, mask=mask, other=0.0)
        grad = tl.load(grad_ptr + idx, mask=mask, other=0.0)
    if FINITE_SCALAR:
        diff = x.to(tl.float32) - s.to(tl.float32)
        out = tl.where(diff == 0, grad * 0.5, grad)
        out = tl.where(diff < 0, 0.0, out)
    else:
        out = tl.where(x == s, grad * 0.5, grad)
        out = tl.where(x < s, 0.0, out)
    if EVEN:
        tl.store(out_ptr + idx, out)
    else:
        tl.store(out_ptr + idx, out, mask=mask)


_ROUNDED_SCALARS = {}


def _round_scalar(value: float, dtype: torch.dtype) -> float:
    key = (value, dtype)
    rounded = _ROUNDED_SCALARS.get(key)
    if rounded is None:
        rounded = float(torch.tensor(value, dtype=dtype).item())
        if len(_ROUNDED_SCALARS) >= 256:
            _ROUNDED_SCALARS.clear()
        _ROUNDED_SCALARS[key] = rounded
    return rounded


def _direct_block(n_elements: int) -> int:
    if n_elements >= _DIRECT_BLOCK:
        return _DIRECT_BLOCK
    block = 1024
    while block < n_elements:
        block <<= 1
    return block


def _launch_direct_tensor(x, grad, out, scalar, dtype, device):
    """Launch the direct-pointer kernel for one already-materialised triple."""
    n_elements = x.numel()
    if n_elements == 0:
        return
    scalar = _round_scalar(float(scalar), dtype)
    block = _direct_block(n_elements)
    with torch_device_fn.device(device):
        foreach_maximum_backward_direct_kernel[(triton.cdiv(n_elements, block),)](
            x,
            grad,
            out,
            n_elements,
            scalar,
            tl_dtype(dtype),
            EVEN=(n_elements % block == 0),
            FINITE_SCALAR=math.isfinite(scalar),
            BLOCK=block,
            num_warps=_NUM_WARPS,
        )


def _launch_group_direct(indices, self_list, grad_list, scalars, device, dtype):
    """One direct-pointer launch per tensor in a ``(device, dtype)`` group."""
    grad_out: List[torch.Tensor] = [None] * len(indices)
    for pos, i in enumerate(indices):
        x = _contiguous(self_list[i])
        grad = _contiguous(grad_list[i])
        out = torch.empty_like(x)
        grad_out[pos] = out
        _launch_direct_tensor(x, grad, out, scalars[i], dtype, device)
    return grad_out


def _single_backward_direct(grad_output, self_, scalar):
    """Lean backward for the autograd bridge's one-tensor case.

    Skips the list validation the public entry repeats -- the Function's own
    ``forward`` already produced these operands -- so the host path stays
    short enough for launch-bound shapes.
    """
    x = _contiguous(self_)
    grad = _contiguous(grad_output)
    out = torch.empty_like(x)
    _launch_direct_tensor(x, grad, out, scalar, x.dtype, x.device)
    return out


def foreach_maximum_backward(
    grad_output: Sequence[torch.Tensor],
    self_: Sequence[torch.Tensor],
    scalars,
) -> List[torch.Tensor]:
    """Gradient of ``torch._foreach_maximum(self, scalar(s))`` on Kunlunxin."""
    logger.debug("GEMS_KUNLUNXIN FOREACH_MAXIMUM_BACKWARD")
    grad_list = list(check_tensor_list(grad_output))
    self_list = list(check_tensor_list(self_))
    if len(grad_list) != len(self_list):
        raise RuntimeError(
            "Tensor list must have same number of elements as grad_output, "
            f"got {len(self_list)} and {len(grad_list)}"
        )
    for t in self_list:
        if t.dtype not in _GRAD_DTYPES:
            raise RuntimeError(
                f"foreach_maximum_backward: gradient dtype {t.dtype} is not "
                "differentiable (only float16, bfloat16, float32, float64 "
                "carry a gradient through _foreach_maximum)"
            )

    if isinstance(scalars, torch.Tensor):
        values = scalars.tolist()
    elif isinstance(scalars, Sequence) and not isinstance(scalars, (str, bytes)):
        values = list(scalars)
    else:
        values = [scalars] * len(self_list)
    if len(values) == 1 and len(self_list) != 1:
        values = values * len(self_list)
    if len(values) != len(self_list):
        raise RuntimeError(
            "Tensor list must have same number of elements as scalar list, "
            f"got {len(self_list)} and {len(values)}"
        )
    scalars = [float(v) for v in values]

    grad_self_out: List[torch.Tensor] = [None] * len(self_list)
    for (device, dtype), indices in _group_indices(self_list).items():
        # Round on the host to the tensor dtype; the kernels then cast an
        # exactly representable value and the bf16 lowering cannot change the
        # comparison operand.
        rounded = [_round_scalar(v, dtype) for v in scalars]
        max_numel = max(self_list[i].numel() for i in indices)
        if dtype is not torch.float64 and max_numel < _DIRECT_MAX_ELEMENTS:
            out = _launch_group_direct(
                indices, self_list, grad_list, rounded, device, dtype
            )
        else:
            out = _launch_group_metadata(
                indices, self_list, grad_list, rounded, device, dtype
            )
        for pos, i in enumerate(indices):
            grad_self_out[i] = out[pos]
    return grad_self_out


class ForeachMaximumFunction(torch.autograd.Function):
    """``_foreach_maximum`` forward paired with the XPU backward above."""

    @staticmethod
    def forward(self_, scalar):
        from flag_gems.ops._foreach_binary import _foreach_maximum_Scalar

        # The forward returns the one output tensor; autograd needs a Tensor
        # node to hang the graph on, not the wrapper's list.
        return _foreach_maximum_Scalar([self_], scalar)[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        self_, scalar = inputs
        ctx.save_for_backward(self_)
        ctx._foreach_scalar = scalar

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        self_, scalar = ctx.saved_tensors[0], ctx._foreach_scalar
        if self_.numel() < _DIRECT_MAX_ELEMENTS and self_.dtype is not torch.float64:
            grad_self = _single_backward_direct(grad_output, self_, scalar)
        else:
            grad_self = foreach_maximum_backward([grad_output], [self_], scalar)[0]
        return (grad_self, None)


def _patch_generic_wrapper():
    """Route the shared ``foreach_maximum_backward`` entry and bridge here.

    ``SpecOpRegistrar`` only replaces functions in the top-level ``flag_gems``
    namespace, and it skips the ``ForeachMaximumFunction`` class.  The tests
    and benchmark resolve both names through ``flag_gems`` while the generic
    class's ``backward`` resolves the module global of the shared ops module,
    so patch both namespaces to make the list API and the autograd bridge use
    this override (the same pattern as the other foreach overrides).
    """
    import sys

    _m = sys.modules.get("flag_gems.ops.foreach_maximum_backward")
    if _m is not None:
        _m.foreach_maximum_backward = foreach_maximum_backward
        _m.ForeachMaximumFunction = ForeachMaximumFunction
    import flag_gems

    flag_gems.foreach_maximum_backward = foreach_maximum_backward
    flag_gems.ForeachMaximumFunction = ForeachMaximumFunction


_patch_generic_wrapper()


__all__ = ["ForeachMaximumFunction", "foreach_maximum_backward"]
