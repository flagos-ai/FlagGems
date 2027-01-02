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

import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.type_utils import convert_scalar_to_dtype

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def clip_func(x, mini, maxi):
    return tl.minimum(
        maxi,
        tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clip_func_min(x, mini):
    return tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clip_func_max(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


def clip(A, mini=None, maxi=None):
    logger.debug("GEMS CLIP")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    # ATen casts integral scalars to the tensor's dtype before the op (with
    # its own overflow rules); match that so e.g. clip(uint8, min=-10) wraps
    # the bound instead of comparing in fp32.
    if maxi is not None:
        maxi = convert_scalar_to_dtype(maxi, A.dtype)
    if mini is not None:
        mini = convert_scalar_to_dtype(mini, A.dtype)
    if mini is None:
        return clip_func_max(A, maxi)
    elif maxi is None:
        return clip_func_min(A, mini)
    else:
        return clip_func(A, mini, maxi)


def clip_(A, mini=None, maxi=None):
    logger.debug("GEMS CLIP_")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    if maxi is not None:
        maxi = convert_scalar_to_dtype(maxi, A.dtype)
    if mini is not None:
        mini = convert_scalar_to_dtype(mini, A.dtype)
    if mini is None:
        return clip_func_max(A, maxi, out0=A)
    elif maxi is None:
        return clip_func_min(A, mini, out0=A)
    else:
        return clip_func(A, mini, maxi, out0=A)
