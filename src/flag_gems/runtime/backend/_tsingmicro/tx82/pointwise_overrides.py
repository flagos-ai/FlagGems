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
    "ops.__ilshift__.ilshift_kernel": _BACKEND,
    "ops._masked_scale._masked_scale_kernel": _BACKEND,
    "ops.abs.abs_func": _BACKEND,
    "ops.addcdiv.addcdiv_kernel": _BACKEND,
    "ops.addcmul._addcmul_kernel": _BACKEND,
    "ops.arccos.arccos_kernel": _BACKEND,
    "ops.asin.asin_kernel": _BACKEND,
    "ops.atan.atan_kernel": _BACKEND,
    "ops.bitwise_and.bitwise_and_func": _BACKEND,
    "ops.bitwise_and.bitwise_and_func_scalar": _BACKEND,
    "ops.bitwise_left_shift.bitwise_left_shift_kernel": _BACKEND,
    "ops.bitwise_left_shift.bitwise_left_shift_scalar_kernel": _BACKEND,
    "ops.bitwise_left_shift.bitwise_left_shift_scalar_tensor_kernel": _BACKEND,
    "ops.bitwise_not.bitwise_not_func": _BACKEND,
    "ops.bitwise_or.bitwise_or_func": _BACKEND,
    "ops.bitwise_or.bitwise_or_func_scalar": _BACKEND,
    "ops.bitwise_xor.bitwise_xor_func": _BACKEND,
    "ops.bitwise_xor.bitwise_xor_func_scalar": _BACKEND,
    "ops.cos.cos_func": _BACKEND,
    "ops.cosh.cosh_func": _BACKEND,
    "ops.diagonal.copy_func": _BACKEND,
    "ops.diagonal_copy.copy_func": _BACKEND,
    "ops.elu.elu_backward_kernel_with_result": _BACKEND,
    "ops.elu.elu_backward_kernel_with_self": _BACKEND,
    "ops.elu.elu_forward_kernel": _BACKEND,
    "ops.erf.erf_func": _BACKEND,
    "ops.exp2.exp2_func": _BACKEND,
    "ops.expm1.expm1_func": _BACKEND,
    "ops.floor.floor_func": _BACKEND,
    "ops.frac_.frac_func": _BACKEND,
    "ops.glu.glu_backward_kernel": _BACKEND,
    "ops.greater.greater_func": _BACKEND,
    "ops.greater.greater_func_scalar": _BACKEND,
    "ops.is_nonzero.is_nonzero_func": _BACKEND,
    "ops.isclose.isclose_func": _BACKEND,
    "ops.isfinite.isfinite_func": _BACKEND,
    "ops.isinf.isinf_func": _BACKEND,
    "ops.isnan.isnan_func": _BACKEND,
    "ops.isneginf.isneginf_func": _BACKEND,
    "ops.lerp.lerp_scalar_kernel_head": _BACKEND,
    "ops.lerp.lerp_scalar_kernel_tail": _BACKEND,
    "ops.lerp.lerp_tensor_kernel": _BACKEND,
    "ops.log10.log10_func": _BACKEND,
    "ops.log_sigmoid.log_sigmoid_forward": _BACKEND,
    "ops.logaddexp.logaddexp_func": _BACKEND,
    "ops.logaddexp2.logaddexp2_func": _BACKEND,
    "ops.logical_and.logical_and_func": _BACKEND,
    "ops.logical_and.logical_and_func_": _BACKEND,
    "ops.logical_or.logical_or_func": _BACKEND,
    "ops.mish.mish_func": _BACKEND,
    "ops.relu.relu_forward": _BACKEND,
    "ops.rrelu_with_noise_functional.rrelu_with_noise_forward": _BACKEND,
    "ops.rsqrt.rsqrt_func": _BACKEND,
    "ops.signbit.signbit_func": _BACKEND,
    "ops.tanh.tanh_backward_kernel": _BACKEND,
    "ops.tanh.tanh_kernel": _BACKEND,
    "ops.threshold.threshold_backward_kernel": _BACKEND,
    "ops.threshold.threshold_kernel": _BACKEND,
    "ops.threshold_.threshold_func": _BACKEND,
    "ops.trunc_.trunc_func": _BACKEND,
    "ops.xlogy.xlogy_func": _BACKEND,
    "ops.xlogy.xlogy_func_scalar_tensor": _BACKEND,
    "ops.xlogy.xlogy_func_tensor_scalar": _BACKEND,
}
