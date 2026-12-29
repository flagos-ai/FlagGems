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

"""In-place clamp_max ScalarList with ordered writes for aliased views."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_binary import NO_BOOL
from flag_gems.utils.foreach import (
    _check_same_length,
    check_tensor_list,
    foreach_binary_scalar,
)
from flag_gems.utils.foreach_clamp import clamp_max_inplace

logger = logging.getLogger(__name__)


@triton.jit
def _clamp_max_scalar_fn(a, b):
    # Preserve the input on ties (including signed zeros) and propagate NaNs.
    if a.dtype == tl.bfloat16:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    return tl.where(b != b, b, tl.where(a > b, b, a))


def _write_clamp_max(tensors, bounds):
    # The shared autograd wrapper owns version counters. A staged copy_ must
    # not add a second increment for a non-contiguous destination.
    with torch._C._AutoDispatchBelowADInplaceOrView():
        foreach_binary_scalar(
            tensors, bounds, _clamp_max_scalar_fn, inplace=True, allowed_dtypes=NO_BOOL
        )


def _launch_clamp_max(tensors, bounds):
    # Staging overlapping views together would copy stale values back over
    # earlier results. Keep independent tensors on the batched executor.
    if len({t.untyped_storage() for t in tensors}) == len(tensors):
        _write_clamp_max(tensors, bounds)
        return
    for i, (tensor, bound) in enumerate(zip(tensors, bounds)):
        try:
            _write_clamp_max([tensor], [bound])
        except RuntimeError:
            # A late conversion error leaves earlier writes visible.
            torch.autograd.graph.increment_version(tensors[:i])
            raise


def _foreach_clamp_max__ScalarList(self, scalar):
    """Mutate each tensor with its corresponding upper bound."""
    logger.debug("GEMS FOREACH_CLAMP_MAX_SCALAR_LIST_")
    tensors = check_tensor_list(self)
    bounds = scalar if isinstance(scalar, (list, tuple)) else [scalar] * len(tensors)
    _check_same_length(tensors, bounds, "scalar list")
    return clamp_max_inplace(tensors, bounds, _launch_clamp_max)
