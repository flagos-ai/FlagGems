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

from flag_gems.ops._addmm_activation import _addmm_activation as _generic_activation

from ._mm_epilogue import sum_mm_epilogue

logger = logging.getLogger(__name__)


def _addmm_activation(bias, mat1, mat2, *, beta=1, alpha=1, use_gelu=False, out=None):
    if not (
        not use_gelu
        and out is None
        and mat1.ndim == mat2.ndim == 2
        and mat1.shape[1] == mat2.shape[0]
        and mat1.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mat1.is_contiguous()
        and (mat2.is_contiguous() or mat2.t().is_contiguous())
        and 0 < mat1.shape[0] * mat2.shape[1] < 2**31
        and all(
            t.device == mat1.device and t.dtype == mat1.dtype and 0 < t.numel() < 2**31
            for t in (bias, mat1, mat2)
        )
    ):
        return _generic_activation(
            bias, mat1, mat2, beta=beta, alpha=alpha, use_gelu=use_gelu, out=out
        )
    logger.debug("GEMS_HYGON _ADDMM_ACTIVATION")
    return sum_mm_epilogue(bias, mat1, mat2, alpha, beta, True)
