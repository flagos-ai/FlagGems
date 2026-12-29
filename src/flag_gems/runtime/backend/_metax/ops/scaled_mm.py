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

from flag_gems.ops.scaled_mm import _is_large_dense_fp8_pair
from flag_gems.ops.scaled_mm import _scaled_mm_impl as _generic_scaled_mm
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _is_c550(device):
    return "C550" in torch_device_fn.get_device_name(device)


def _scaled_mm_impl(self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out):
    args = self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    if not _is_large_dense_fp8_pair(self, mat2) or not _is_c550(self.device):
        return _generic_scaled_mm(*args)
    # The C550 compiler cannot lower direct FP8 dot for these formats.
    # Widen E4M3 once to avoid repeated conversions in the K loop. For
    # E5M2 pairs the inline FP16 path is faster than a separate launch.
    return _generic_scaled_mm(
        *args,
        widen=torch.float8_e4m3fn in (self.dtype, mat2.dtype),
        tile=(64, 64, 64),
        num_warps=4,
        num_stages=3,
    )


def scaled_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    logger.debug("GEMS_METAX SCALED_MM")
    # Match ATen GPU semantics: scale_result and the fast accumulation hint
    # do not change the mathematical result in this implementation.
    return _scaled_mm_impl(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, None
    )


def scaled_mm_out(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    logger.debug("GEMS_METAX SCALED_MM_OUT")
    return _scaled_mm_impl(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    )
