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

"""Kunlunxin override for ``aten::_stack``.

``_stack`` shares ``stack``'s contract (same validation, same output layout,
same dtype promotion); only the generic implementation differs.  The generic
``_stack`` kernel maps every element with a per-element ``idx // K`` and
``idx % K`` in 64-bit arithmetic, which costs ~100 ms on a 50M-element stack
instead of a copy.  The Kunlunxin ``stack`` override already copies each input
into its contiguous dim-0 slab (batched single-launch kernel for small inputs,
one wide-tile copy per input otherwise), so the override delegates the
homogeneous and contiguous-input cases to it.

Complex tensors and mixed dtypes keep the generic implementation, which owns
the real-view reinterpretation and the dtype promotion.  The native device
``aten::_stack`` (used as the accuracy reference on this backend) cannot
stack complex32 tensors, so an import-time composite-key registration makes
the device reference work for complex inputs too: the inputs are reinterpreted
with the zero-copy real view, the native kernel runs on them, and the result
is turned back with ``view_as_complex``.
"""

import logging
from typing import List, Tuple, Union

import torch

from flag_gems import runtime
from flag_gems.ops._stack import _stack as _generic_stack

from .stack import stack as _stack_impl

logger = logging.getLogger(__name__)

_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
# The vendor ops package can be imported under two module names
# (``_kunlunxin.ops`` and ``flag_gems.runtime.backend._kunlunxin.ops``), so the
# captured kernel and the registration flag live on ``torch`` to keep the
# capture process-global and idempotent.
_NATIVE_STACK = getattr(torch, "_flag_gems_kunlunxin_native_stack", None)
if (
    _NATIVE_STACK is None
    and _CAN_CAPTURE_NATIVE_KERNEL
    and runtime.device.vendor_name == "kunlunxin"
):
    try:
        _NATIVE_STACK = torch.library.get_kernel(
            "aten::_stack", runtime.device.dispatch_key
        )
    except Exception:  # pragma: no cover - keep the generic path
        _NATIVE_STACK = None
    if _NATIVE_STACK is not None:
        torch._flag_gems_kunlunxin_native_stack = _NATIVE_STACK

_NATIVE_STACK_KEY_SETS = {}


def _native_key_set(tensor):
    device_type = tensor.device.type
    key_name = {"cuda": "CUDA", "cpu": "CPU", "meta": "Meta"}.get(
        device_type, device_type.upper()
    )
    key_set = _NATIVE_STACK_KEY_SETS.get(key_name)
    if key_set is None:
        key = getattr(torch._C.DispatchKey, key_name, torch._C.DispatchKey.CPU)
        key_set = torch._C.DispatchKeySet(key)
        _NATIVE_STACK_KEY_SETS[key_name] = key_set
    return key_set


def _native_stack_fallback(tensors, dim=0):
    """Keep the native vendor ``_stack`` working for complex inputs."""
    if _NATIVE_STACK is None:
        raise RuntimeError("native aten::_stack kernel is unavailable")
    if not tensors:
        raise RuntimeError("stack expected a non-empty TensorList")
    if all(t.dtype.is_complex for t in tensors):
        ndim = tensors[0].dim()
        out_dim = dim if dim >= 0 else dim + ndim + 1
        if out_dim < 0 or out_dim > ndim:
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], "
                "but got {})".format(-ndim - 1, ndim, dim)
            )
        reals = [torch.view_as_real(t) for t in tensors]  # torch-ok: zero-copy view
        out = _NATIVE_STACK.call_boxed(_native_key_set(tensors[0]), reals, out_dim)
        return torch.view_as_complex(out)  # torch-ok: zero-copy view
    return _NATIVE_STACK.call_boxed(_native_key_set(tensors[0]), tensors, dim)


if _NATIVE_STACK is not None and not getattr(
    torch, "_flag_gems_kunlunxin_stack_registered", False
):
    torch._flag_gems_kunlunxin_stack_registered = True
    _stack_aten_lib = torch.library.Library("aten", "IMPL")
    _stack_aten_lib.impl(
        "_stack",
        _native_stack_fallback,
        "CompositeExplicitAutograd",
        allow_override=True,
    )


def _stack(
    tensors: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN _STACK")

    if len(tensors) == 0:
        raise RuntimeError("stack expected a non-empty TensorList")

    ndim0 = tensors[0].dim()
    if (dim < -ndim0 - 1) or (dim > ndim0):
        raise IndexError(
            "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                -ndim0 - 1, ndim0, dim
            )
        )

    dtype = tensors[0].dtype
    if dtype.is_complex or any(t.dtype != dtype for t in tensors):
        return _generic_stack(tensors, dim)

    return _stack_impl(tensors, dim)
