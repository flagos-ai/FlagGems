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

"""Pointwise policies for operators shared with the common implementation."""

from flag_gems.runtime.backend.pointwise import PointwiseOverride

from .utils.pointwise_dynamic import PointwiseDynamicFunction

_BACKEND = PointwiseOverride(implementation=PointwiseDynamicFunction)

POINTWISE_OVERRIDES = {
    "deprecated.silu_and_mul.silu_and_mul_kernel": _BACKEND,
    "ops.diagonal.copy_func": _BACKEND,
    "ops.elu.elu_backward_kernel_with_result": _BACKEND,
    "ops.elu.elu_backward_kernel_with_self": _BACKEND,
    "ops.glu.glu_backward_kernel": _BACKEND,
    "ops.isinf.isinf_func": _BACKEND,
    "ops.isnan.isnan_func": _BACKEND,
    "ops.log_sigmoid.log_sigmoid_forward": _BACKEND,
    "ops.mish_backward.mish_backward_kernel": _BACKEND,
    "ops.special_legendre_polynomial_p.special_legendre_polynomial_p_forward": _BACKEND,
    "ops.tanh.tanh_backward_kernel": _BACKEND,
    "ops.threshold_.threshold_func": _BACKEND,
    "ops.where.where_inner": _BACKEND,
}
