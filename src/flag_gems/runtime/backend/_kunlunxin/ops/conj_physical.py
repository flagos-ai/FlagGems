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

from ._conj import _conj_materialize
from .conj_physical_backward_ import conj_physical_backward_
from .resolve_conj import resolve_conj

logger = logging.getLogger(__name__)


class ConjPhysicalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return _conj_physical_impl(input)

    @staticmethod
    def backward(ctx, grad_output):
        # ``conj_physical`` is its own derivative: the VJP is conj(grad_output).
        (input,) = ctx.saved_tensors
        return conj_physical_backward_(grad_output, input)


def _conj_physical_impl(input: torch.Tensor) -> torch.Tensor:
    if not input.is_complex():
        return input
    # Same behavior as the generic implementation: resolve a pending conjugate
    # bit first, since torch.view_as_real() (used by _conj) rejects unresolved
    # conj views. resolve_conj() is a no-op when the bit is not set.
    input = resolve_conj(input)
    return _conj_materialize(input)


def conj_physical(input: torch.Tensor) -> torch.Tensor:
    """Materialize the complex conjugate with the vendor stride-1 kernel."""
    logger.debug("GEMS_KUNLUNXIN CONJ_PHYSICAL")
    # The device-key override runs with the Autograd key falling through (see
    # _FULL_CONFIG), so this wrapper owns the differentiable path: without it
    # the result is detached from the input and autograd reports "element 0 of
    # tensors does not require grad".
    if torch.is_grad_enabled() and input.is_complex() and input.requires_grad:
        return ConjPhysicalFunction.apply(input)
    return _conj_physical_impl(input)
