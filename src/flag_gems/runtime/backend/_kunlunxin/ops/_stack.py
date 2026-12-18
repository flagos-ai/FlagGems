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
the real-view reinterpretation and the dtype promotion.
"""

import logging
from typing import List, Tuple, Union

import torch

from flag_gems.ops._stack import _stack as _generic_stack

from .stack import stack as _stack_impl

logger = logging.getLogger(__name__)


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
