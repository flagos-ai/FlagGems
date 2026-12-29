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

"""Ascend override for aten::_cast_Short.

NPU BiShengHIR does not support complex dtypes (complex64/complex128) in
Triton kernels: the ``hivm.hir.vbrc`` op rejects operands with complex
element types.  For complex inputs the real part is extracted on CPU and
the int16 result is moved back to the NPU device, matching the semantics of
the generic implementation (cast discards the imaginary component).

All non-complex inputs are forwarded to the generic Triton kernel.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def cast_Short(self, non_blocking=False):
    logger.debug("GEMS_ASCEND CAST_SHORT")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Short(): argument 'self' must be a Tensor, not "
            + type(self).__name__
        )
    if not isinstance(non_blocking, (bool, int, float)):
        raise TypeError(
            "_cast_Short(): argument 'non_blocking' must be a bool, not "
            + type(non_blocking).__name__
        )

    # Same-dtype contract: return the input object itself.
    if self.dtype == torch.int16:
        return self

    if self.is_complex():
        # BiShengHIR cannot compile kernels for complex/float64 operands.
        # Extract the real part on CPU and move the int16 result to the NPU.
        cpu_real = self.cpu().real
        cpu_out = cpu_real.to(torch.int16)
        return cpu_out.to(self.device)

    # Non-complex path: delegate to the generic Triton implementation.
    from flag_gems.ops.cast_Short import cast_Short as _generic_cast_Short

    return _generic_cast_Short(self, non_blocking)
