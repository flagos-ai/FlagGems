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
"""Kunlunxin override for ``aten::_cast_Double``.

The generic implementation allocates a contiguous output for strided inputs
whose layout is not non-overlapping-and-dense, while the native ``_cast_Double``
allocates the dense layout with the input's dimension permutation
(``infer_dense_strides``).  The vendor runtime's ``torch.empty_like`` falls
back to a contiguous allocation for such views, so the generic result failed
the stride assertions of tests/test_cast_Double (permuted_slice layout).

The override reuses the generic kernels and only derives the output strides
per ATen's preserve-format rule, the same pattern as the cast_Char override.
"""

import logging

import torch
import triton

from flag_gems.ops.cast_Double import _cast_double_kernel, _cast_double_strided
from flag_gems.ops.cast_Double import cast_Double as _generic_cast_Double
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.cast_Byte import _infer_dense_strides

logger = logging.getLogger(__name__)

__all__ = ["cast_Double"]

_SUPPORTED = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def cast_Double(self, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN CAST_DOUBLE")
    if self.dtype == torch.float64:
        return self
    if (
        self.device.type == "cpu"
        or self.layout != torch.strided
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or (self.requires_grad and torch.is_grad_enabled())
        or self.dtype not in _SUPPORTED
    ):
        # Unsupported inputs (complex/quantized/negative-view/sparse dtypes,
        # autograd-tracked inputs, CPU) take the generic fallback path.
        return _generic_cast_Double(self, non_blocking=non_blocking)
    n = self.numel()
    dense = self.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(self)
    if dense:
        out = torch.empty_strided(
            self.size(), self.stride(), dtype=torch.float64, device=self.device
        )
    else:
        # Match the reference _cast_Double output layout (infer_dense_strides).
        out = torch.empty_strided(
            self.size(),
            _infer_dense_strides(tuple(self.size()), self.stride()),
            dtype=torch.float64,
            device=self.device,
        )
    if n == 0:
        return out
    with torch_device_fn.device(self.device):
        grid = (triton.cdiv(n, 1024),)
        if dense:
            _cast_double_kernel[grid](self, out, n, BLOCK=1024)
        else:
            order = sorted(
                range(self.ndim), key=lambda dim: out.stride(dim), reverse=True
            )
            shape = tuple(self.shape[dim] for dim in order)
            strides = tuple(self.stride(dim) for dim in order)
            _cast_double_strided[grid](self, out, n, shape, strides, BLOCK=1024)
    return out
