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

import torch

from flag_gems.ops.rms_norm_w8a16_fp8 import (
    rms_norm_w8a16_fp8 as _generic_rms_norm_w8a16_fp8,
)


def rms_norm_w8a16_fp8(
    x, normalized_shape, weight_fp8, weight_scale, eps=1e-5, group_size=128
):
    """FP8 W8A16 RMSNorm with GCU400 stride normalisation.

    The Triton kernels address the raw data pointers of the activation, the FP8
    weight and the per-group scales, so a strided tensor would make them read
    the repeated backing storage instead of the logical element order. Pass
    contiguous buffers to the kernels and keep the public result layout as the
    activation layout.
    """
    activation = x if x.is_contiguous() else x.contiguous()
    # Copy the FP8 payload byte-wise so that signed zeros and NaN encodings
    # survive the materialisation unchanged.
    if weight_fp8.is_contiguous():
        packed_weight = weight_fp8
    else:
        packed_weight = weight_fp8.view(torch.uint8).contiguous().view(weight_fp8.dtype)
    group_scale = (
        weight_scale if weight_scale.is_contiguous() else weight_scale.contiguous()
    )
    return _generic_rms_norm_w8a16_fp8(
        activation,
        normalized_shape,
        packed_weight,
        group_scale,
        eps=eps,
        group_size=group_size,
    )
