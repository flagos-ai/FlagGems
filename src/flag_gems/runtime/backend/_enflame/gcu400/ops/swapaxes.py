# Copyright 2026, The FlagOS Contributors.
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
#
"""GCU400 ``swapaxes`` (zero-copy view, host-bound).

``swapaxes`` is an alias of ``transpose``: it launches no kernel, so the entire
cost is host-side dispatch plus one metadata view. ATen implements
``aten::swapaxes`` as ``Tensor.transpose``, so delegating to ``transpose``
reproduces the view contract (shape/stride/storage-offset transposition, storage
aliasing, the autograd view edge) and the ``IndexError`` text for negative or
out-of-range axes verbatim, without rebuilding the size/stride lists in Python.

The out-of-place ``transpose`` (``aten::transpose.int``) is not overridden on
this backend (only the in-place ``transpose_`` is), so ``torch.transpose``
resolves to the ATen native view and adds no second FlagGems dispatch hop. The
functional form is used instead of the ``Tensor.transpose`` method because the
instance-method attribute lookup is measurably slower on this runtime.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def swapaxes(self: torch.Tensor, axis0: int, axis1: int) -> torch.Tensor:
    """Return a view of ``self`` with ``axis0`` and ``axis1`` exchanged."""
    logger.debug("GEMS_ENFLAME_GCU400 SWAPAXES")
    return torch.transpose(self, axis0, axis1)
