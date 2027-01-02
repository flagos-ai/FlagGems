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

from flag_gems.ops.mul import mul as _generic_mul

from ._mul_fast import try_fast_scalar_mul, try_fast_tensor_mul
from .mul import mul

logger = logging.getLogger(__name__)

_BYTE_DTYPES = (torch.int8, torch.uint8)


def _normalize_scalar(B):
    """Normalize a Python ``bool`` scalar to 0/1 for the shared scalar kernel."""
    if isinstance(B, bool):
        return int(B)
    return B


def multiply(A, B):
    """Out-of-place multiply (multiply), an alias for the kunlunxin mul.

    Contiguous, aligned, same-shape floating/byte tensors and floating tensors
    with a Python scalar take the tuned single-launch kernel in ``_mul_fast``;
    every other layout/dtype falls back to the kunlunxin ``mul`` pointwise
    path so broadcast, mixing, complex and non-contiguous semantics stay
    unchanged.
    """
    logger.debug("GEMS_KUNLUNXIN MULTIPLY")
    if not isinstance(A, torch.Tensor):
        raise ValueError("Unreachable.")
    if isinstance(B, torch.Tensor):
        result = try_fast_tensor_mul(A, B, None)
        if result is not None:
            return result
        if A.dtype is B.dtype and A.dtype in _BYTE_DTYPES:
            # The kunlunxin pointwise executor cannot lower a vector byte
            # multiply for broadcast/gather tiles; the generic mul kernels
            # widen to int32 and keep the wrap-around semantics.
            return _generic_mul(A, B)
    else:
        result = try_fast_scalar_mul(A, B, False)
        if result is not None:
            return result
    return mul(A, _normalize_scalar(B))
