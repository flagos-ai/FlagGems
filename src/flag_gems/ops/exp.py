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
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping
from flag_gems.utils.triton_lang_helper import tl_extra_shim

logger = logging.getLogger(__name__)


def _exp_out_resized(A, out, kernel_fn):
    if out.numel() != 0:
        if has_internal_overlapping(out) == MemOverlap.Yes:
            raise RuntimeError(
                "Pointwise Input arguments should not have internal overlapping."
            )
        warnings.warn(
            "An output with one or more elements was resized since its shape "
            "does not match the required output shape. This behavior is deprecated.",
            UserWarning,
            stacklevel=3,
        )
    out.resize_(A.shape)
    if out.numel() == 0:
        return out
    if torch._C._overlaps(A, out) and (
        A.dtype != out.dtype
        or A.stride() != out.stride()
        or A.storage_offset() != out.storage_offset()
    ):
        out.copy_(kernel_fn(A))
        return out
    return kernel_fn(A, out0=out)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def exp_func(x):
    if x.dtype == tl.float64:
        result = tl_extra_shim.exp(x)
    else:
        result = tl.exp(x.to(tl.float32))
    return result


def exp(A):
    logger.debug("GEMS EXP")
    return exp_func(A)


def exp_(A):
    logger.debug("GEMS EXP_")
    return exp_func(A, out0=A)


# exp.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
def exp_out(A, out):
    logger.debug("GEMS EXP_OUT")
    if out.shape != A.shape:
        return _exp_out_resized(A, out, exp_func)
    return exp_func(A, out0=out)
