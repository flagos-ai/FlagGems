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
from functools import lru_cache

import torch

from flag_gems.ops.layernorm import layer_norm_persistent_kernel
from flag_gems.ops.native_layer_norm import native_layer_norm as _generic_norm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# The C550 chooses the same launch for varying FP16 rows at width 1280.
# Reuse the generic reduction without running the M-keyed tuner during decode.
# A separate LibEntry keeps its alignment guards and per-device cache.
_c550_layer_norm = libentry()(layer_norm_persistent_kernel.jit_function)


@lru_cache(maxsize=32)
def _is_c550(device):
    # Tensor devices carry an explicit index. Cache the hardware check
    # per device, never by the current stream or the dynamic row count.
    return "C550" in torch_device_fn.get_device_name(device)


def native_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    logger.debug("GEMS_METAX NATIVE_LAYER_NORM")
    shape = input.shape
    numel = input.numel()
    device = input.device
    if not (
        input.is_cuda
        and input.dtype == torch.float16
        and tuple(normalized_shape) == (1280,)
        and shape
        and shape[-1] == 1280
        and 0 < numel < 2**31
        and weight is not None
        and bias is not None
        and weight.dtype == bias.dtype == torch.float16
        and weight.device == bias.device == device
        and weight.shape == bias.shape == (1280,)
        and _is_c550(device)
    ):
        return _generic_norm(input, normalized_shape, weight, bias, eps)

    logger.debug("GEMS_METAX NATIVE_LAYER_NORM C550 FP16 1280")
    # A contiguous view can still carry a lazy negative bit invisible to Triton.
    if input.is_neg() or weight.is_neg() or bias.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        input = resolve_neg(input)
        weight = resolve_neg(weight)
        bias = resolve_neg(bias)

    x = input.contiguous()
    output = torch.empty_like(x)
    rows = numel // 1280
    stats_shape = shape[:-1] + (1,)
    mean = torch.empty(stats_shape, dtype=torch.float32, device=device)
    rstd = torch.empty_like(mean)
    with torch_device_fn.device(device):
        _c550_layer_norm[(rows, 1, 1)](
            x,
            output,
            weight.contiguous(),
            bias.contiguous(),
            mean,
            rstd,
            rows,
            1280,
            eps,
            2048,
            num_warps=4,
            num_stages=2,
        )
    return output, mean, rstd
