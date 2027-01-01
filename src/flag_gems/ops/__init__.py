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

from flag_gems.ops.__iand__ import __iand___scalar, __iand___tensor
from flag_gems.ops.__ilshift__ import __ilshift__
from flag_gems.ops.__irshift__ import __irshift__
from flag_gems.ops.__lshift__ import __lshift__
from flag_gems.ops.__rshift__ import __rshift__
from flag_gems.ops.__xor__ import xor_scalar  # noqa: F401
from flag_gems.ops.__xor__ import (  # noqa: F401
    xor,
    xor_,
    xor_scalar_,
    xor_scalar_tensor,
)
from flag_gems.ops._adaptive_avg_pool2d_backward import _adaptive_avg_pool2d_backward
from flag_gems.ops._adaptive_avg_pool3d import _adaptive_avg_pool3d
from flag_gems.ops._adaptive_avg_pool3d import (
    _adaptive_avg_pool3d_out as adaptive_avg_pool3d_out,
)
from flag_gems.ops._adaptive_avg_pool3d import adaptive_avg_pool3d
from flag_gems.ops._add_relu import _add_relu
from flag_gems.ops._add_relu_ import _add_relu_
from flag_gems.ops._addmm_activation import _addmm_activation, _addmm_activation_out
from flag_gems.ops._aminmax import _aminmax, _aminmax_out
from flag_gems.ops._amp_foreach_non_finite_check_and_unscale_ import (
    _amp_foreach_non_finite_check_and_unscale_,
)
from flag_gems.ops._amp_update_scale_ import _amp_update_scale_  # noqa: F401
from flag_gems.ops._batch_norm_impl_index import batch_norm_impl_index  # noqa: F401
from flag_gems.ops._batch_norm_impl_index import (
    batch_norm_impl_index as _batch_norm_impl_index,
)
from flag_gems.ops._batch_norm_impl_index_backward import (
    _batch_norm_impl_index_backward,
)
from flag_gems.ops._batch_norm_no_update import _batch_norm_no_update
from flag_gems.ops._batch_norm_with_update import _batch_norm_with_update
from flag_gems.ops._batch_norm_with_update_functional import (
    _batch_norm_with_update_functional,
)
from flag_gems.ops._cholesky_solve_helper import _cholesky_solve_helper
from flag_gems.ops._chunk_cat import chunk_cat as _chunk_cat
from flag_gems.ops._coalesce import _coalesce, _coalesce_out
from flag_gems.ops._coalesced_ import _coalesced_
from flag_gems.ops._compute_linear_combination import (
    _compute_linear_combination,
    _compute_linear_combination_out,
)
from flag_gems.ops._conj import _conj
from flag_gems.ops._conj_copy import _conj_copy, _conj_copy_out
from flag_gems.ops._conj_physical import _conj_physical, _conj_physical_out
from flag_gems.ops._convert_weight_to_int4pack import _convert_weight_to_int4pack
from flag_gems.ops._convolution_double_backward import _convolution_double_backward
from flag_gems.ops._convolution_mode import _convolution_mode
from flag_gems.ops._copy_from_and_resize import (
    _copy_from_and_resize,
    _copy_from_and_resize_out,
)
from flag_gems.ops._cslt_sparse_mm import _cslt_sparse_mm
from flag_gems.ops._ctc_loss import _ctc_loss, _ctc_loss_out
from flag_gems.ops._ctc_loss_backward import _ctc_loss_backward, _ctc_loss_backward_out
from flag_gems.ops._cummax_helper import _cummax_helper
from flag_gems.ops._cummin_helper import _cummin_helper
from flag_gems.ops._cummin_helper import _cummin_helper as cummin_helper
from flag_gems.ops._dimI import _dimI
from flag_gems.ops._dirichlet_grad import _dirichlet_grad
from flag_gems.ops._dyn_quant_matmul_4bit import _dyn_quant_matmul_4bit
from flag_gems.ops._dyn_quant_pack_4bit_weight import _dyn_quant_pack_4bit_weight
from flag_gems.ops._embedding_bag_dense_backward import _embedding_bag_dense_backward
from flag_gems.ops._embedding_bag_per_sample_weights_backward import (
    _embedding_bag_per_sample_weights_backward,
)
from flag_gems.ops._embedding_bag_sparse_backward import _embedding_bag_sparse_backward
from flag_gems.ops._euclidean_dist import _euclidean_dist
from flag_gems.ops._fake_quantize_learnable_per_channel_affine import (
    _fake_quantize_learnable_per_channel_affine,
)
from flag_gems.ops._fake_quantize_learnable_per_channel_affine_backward import (
    _fake_quantize_learnable_per_channel_affine_backward,
)
from flag_gems.ops._fake_quantize_learnable_per_tensor_affine import (
    _fake_quantize_learnable_per_tensor_affine,
)
from flag_gems.ops._fake_quantize_learnable_per_tensor_affine import (
    _fake_quantize_learnable_per_tensor_affine as fake_quantize_learnable_per_tensor_affine,
)
from flag_gems.ops._fake_quantize_learnable_per_tensor_affine_backward import (
    _fake_quantize_learnable_per_tensor_affine_backward,
)
from flag_gems.ops._fake_quantize_per_tensor_affine_cachemask_tensor_qparams import (
    _fake_quantize_per_tensor_affine_cachemask_tensor_qparams,
)
from flag_gems.ops._fft_c2r import _fft_c2r
from flag_gems.ops._fft_r2c import _fft_r2c
from flag_gems.ops._fill_mem_eff_dropout_mask_ import _fill_mem_eff_dropout_mask_
from flag_gems.ops._flash_attention_forward import _flash_attention_forward
from flag_gems.ops._foreach_binary import (
    _foreach_add__List,
    _foreach_add__Scalar,
    _foreach_add__ScalarList,
    _foreach_add__Tensor,
    _foreach_add_List,
    _foreach_add_Scalar,
    _foreach_add_ScalarList,
    _foreach_add_Tensor,
    _foreach_addcdiv__Scalar,
    _foreach_addcdiv__ScalarList,
    _foreach_addcdiv__Tensor,
    _foreach_addcdiv_Scalar,
    _foreach_addcdiv_ScalarList,
    _foreach_addcdiv_Tensor,
    _foreach_addcmul__Scalar,
    _foreach_addcmul__ScalarList,
    _foreach_addcmul__Tensor,
    _foreach_addcmul_Scalar,
    _foreach_addcmul_ScalarList,
    _foreach_addcmul_Tensor,
    _foreach_clamp_max__List,
    _foreach_clamp_max__Scalar,
    _foreach_clamp_max_List,
    _foreach_clamp_max_Scalar,
    _foreach_clamp_max_ScalarList,
    _foreach_clamp_min__List,
    _foreach_clamp_min__Scalar,
    _foreach_clamp_min__ScalarList,
    _foreach_clamp_min_List,
    _foreach_clamp_min_Scalar,
    _foreach_clamp_min_ScalarList,
    _foreach_copy,
    _foreach_copy_,
    _foreach_div__List,
    _foreach_div__Scalar,
    _foreach_div__ScalarList,
    _foreach_div__Tensor,
    _foreach_div_List,
    _foreach_div_Scalar,
    _foreach_div_ScalarList,
    _foreach_div_Tensor,
    _foreach_lerp__List,
    _foreach_lerp__Scalar,
    _foreach_lerp__ScalarList,
    _foreach_lerp_List,
    _foreach_lerp_Scalar,
    _foreach_lerp_ScalarList,
    _foreach_maximum__List,
    _foreach_maximum__Scalar,
    _foreach_maximum__ScalarList,
    _foreach_maximum_List,
    _foreach_maximum_Scalar,
    _foreach_maximum_ScalarList,
    _foreach_minimum__List,
    _foreach_minimum__Scalar,
    _foreach_minimum__ScalarList,
    _foreach_minimum_List,
    _foreach_minimum_Scalar,
    _foreach_minimum_ScalarList,
    _foreach_mul__List,
    _foreach_mul__Scalar,
    _foreach_mul__ScalarList,
    _foreach_mul__Tensor,
    _foreach_mul_List,
    _foreach_mul_Scalar,
    _foreach_mul_ScalarList,
    _foreach_mul_Tensor,
    _foreach_pow__List,
    _foreach_pow__Scalar,
    _foreach_pow__ScalarList,
    _foreach_pow_List,
    _foreach_pow_Scalar,
    _foreach_pow_ScalarAndTensor,
    _foreach_pow_ScalarList,
    _foreach_sub__List,
    _foreach_sub__Scalar,
    _foreach_sub__ScalarList,
    _foreach_sub_List,
    _foreach_sub_Scalar,
    _foreach_sub_ScalarList,
)
from flag_gems.ops._foreach_reduction import (
    _foreach_max,
    _foreach_norm,
    _foreach_zero,
    _foreach_zero_,
)
from flag_gems.ops._foreach_unary import (
    _foreach_abs,
    _foreach_abs_,
    _foreach_acos,
    _foreach_acos_,
    _foreach_asin,
    _foreach_asin_,
    _foreach_atan,
    _foreach_atan_,
    _foreach_ceil,
    _foreach_ceil_,
    _foreach_cos,
    _foreach_cos_,
    _foreach_cosh,
    _foreach_cosh_,
    _foreach_erf,
    _foreach_erf_,
    _foreach_erfc,
    _foreach_erfc_,
    _foreach_exp,
    _foreach_exp_,
    _foreach_expm1,
    _foreach_expm1_,
    _foreach_floor,
    _foreach_floor_,
    _foreach_frac,
    _foreach_frac_,
    _foreach_lgamma,
    _foreach_lgamma_,
    _foreach_log,
    _foreach_log1p,
    _foreach_log1p_,
    _foreach_log2,
    _foreach_log2_,
    _foreach_log10,
    _foreach_log10_,
    _foreach_log_,
    _foreach_neg,
    _foreach_neg_,
    _foreach_reciprocal,
    _foreach_reciprocal_,
    _foreach_round,
    _foreach_round_,
    _foreach_rsqrt,
    _foreach_rsqrt_,
    _foreach_sigmoid,
    _foreach_sigmoid_,
    _foreach_sign,
    _foreach_sign_,
    _foreach_sin,
    _foreach_sin_,
    _foreach_sinh,
    _foreach_sinh_,
    _foreach_sqrt,
    _foreach_sqrt_,
    _foreach_tan,
    _foreach_tan_,
    _foreach_tanh,
    _foreach_tanh_,
    _foreach_trunc,
    _foreach_trunc_,
)
from flag_gems.ops._functional_sym_constrain_range import (
    _functional_sym_constrain_range,
)
from flag_gems.ops._functional_sym_constrain_range_for_size import (
    _functional_sym_constrain_range_for_size,
)
from flag_gems.ops._fused_adagrad_ import _fused_adagrad_
from flag_gems.ops._fused_adam import _fused_adam, _fused_adam_
from flag_gems.ops._fused_adamw_ import _fused_adamw_, _fused_adamw__tensor_lr
from flag_gems.ops._fused_dropout import _fused_dropout
from flag_gems.ops._fused_moving_avg_obs_fq_helper import (
    _fused_moving_avg_obs_fq_helper,
)
from flag_gems.ops._fused_rms_norm import (  # noqa: F401
    _fused_rms_norm,
    _fused_rms_norm_backward,
    _fused_rms_norm_forward,
)
from flag_gems.ops._fused_sgd_ import _fused_sgd_, _fused_sgd__tensor_lr
from flag_gems.ops._fw_primal import _fw_primal
from flag_gems.ops._gather_sparse_backward import _gather_sparse_backward
from flag_gems.ops._has_compatible_shallow_copy_type import (
    _has_compatible_shallow_copy_type,
)
from flag_gems.ops._histogramdd_from_bin_cts import (
    _histogramdd_from_bin_cts,
    _histogramdd_from_bin_cts_out,
)
from flag_gems.ops._histogramdd_from_bin_tensors import (
    _histogramdd_from_bin_tensors,
    _histogramdd_from_bin_tensors_out,
)
from flag_gems.ops._indices import _indices
from flag_gems.ops._indices_copy import _indices_copy, _indices_copy_out
from flag_gems.ops._is_all_true import _is_all_true
from flag_gems.ops._is_any_true import _is_any_true
from flag_gems.ops._jagged_to_padded_dense_forward import (
    _jagged_to_padded_dense_forward,
)
from flag_gems.ops._linalg_det import _linalg_det, linalg_det_backward
from flag_gems.ops._linalg_eigh import _linalg_eigh
from flag_gems.ops._linalg_eigvals import _linalg_eigvals
from flag_gems.ops._linalg_slogdet import _linalg_slogdet
from flag_gems.ops._linalg_solve_ex import _linalg_solve_ex, linalg_solve_ex_backward
from flag_gems.ops._linalg_svd import _linalg_svd, linalg_svd_backward
from flag_gems.ops._list_to_tensor import _list_to_tensor
from flag_gems.ops._logcumsumexp import _logcumsumexp, _logcumsumexp_out
from flag_gems.ops._lu_with_info import _lu_with_info
from flag_gems.ops._make_dual import _make_dual
from flag_gems.ops._masked_scale import _masked_scale
from flag_gems.ops._masked_softmax import _masked_softmax
from flag_gems.ops._masked_softmax_backward import _masked_softmax_backward
from flag_gems.ops._native_batch_norm_legit_functional import (
    _native_batch_norm_legit_functional,
)
from flag_gems.ops._native_batch_norm_legit_no_training import (
    _native_batch_norm_legit_no_training,
    native_batch_norm_legit_no_training_backward,
)
from flag_gems.ops._nested_view_from_buffer_copy import _nested_view_from_buffer_copy
from flag_gems.ops._nested_view_from_jagged_copy import _nested_view_from_jagged_copy
from flag_gems.ops._pdist_backward import _pdist_backward
from flag_gems.ops._pdist_forward import _pdist_forward
from flag_gems.ops._philox_uniform_ import _philox_uniform_
from flag_gems.ops._pin_memory import _pin_memory
from flag_gems.ops._prelu_kernel import _prelu_kernel
from flag_gems.ops._prelu_kernel_backward import _prelu_kernel_backward
from flag_gems.ops._remove_batch_dim import _remove_batch_dim
from flag_gems.ops._reshape_alias_copy import _reshape_alias_copy
from flag_gems.ops._reshape_copy import _reshape_copy
from flag_gems.ops._reshape_from_tensor import _reshape_from_tensor
from flag_gems.ops._safe_softmax import _safe_softmax
from flag_gems.ops._safe_softmax import _safe_softmax as safe_softmax
from flag_gems.ops._saturate_weight_to_fp16 import _saturate_weight_to_fp16
from flag_gems.ops._scaled_dot_product_flash_attention import (
    _scaled_dot_product_flash_attention,
)
from flag_gems.ops._scaled_dot_product_fused_attention_overrideable_backward import (
    scaled_dot_product_fused_attention_overrideable_backward,
)
from flag_gems.ops._scaled_mm_v2 import _scaled_mm_v2
from flag_gems.ops._sobol_engine_scramble_ import _sobol_engine_scramble_
from flag_gems.ops._softmax import _softmax
from flag_gems.ops._sparse_addmm_backward import sparse_addmm_backward
from flag_gems.ops._sparse_log_softmax import _sparse_log_softmax
from flag_gems.ops._sparse_log_softmax import _sparse_log_softmax as sparse_log_softmax
from flag_gems.ops._sparse_log_softmax import (
    _sparse_log_softmax_int,
    _sparse_log_softmax_out,
    sparse_log_softmax_backward,
)
from flag_gems.ops._sparse_log_softmax_backward_data import (
    _sparse_log_softmax_backward_data,
    _sparse_log_softmax_backward_data_out,
)
from flag_gems.ops._sparse_semi_structured_apply import _sparse_semi_structured_apply
from flag_gems.ops._sparse_softmax import (
    _sparse_softmax,
    _sparse_softmax_int,
    _sparse_softmax_out,
)
from flag_gems.ops._spsolve import spsolve
from flag_gems.ops._stack import _stack
from flag_gems.ops._standard_gamma import (
    _standard_gamma_backward as standard_gamma_backward,
)
from flag_gems.ops._standard_gamma import standard_gamma
from flag_gems.ops._standard_gamma_grad import standard_gamma_grad
from flag_gems.ops._thnn_fused_lstm_cell import _thnn_fused_lstm_cell
from flag_gems.ops._thnn_fused_lstm_cell_backward_impl import (
    _thnn_fused_lstm_cell_backward_impl,
)
from flag_gems.ops._thnn_fused_lstm_cell_backward_impl import (
    _thnn_fused_lstm_cell_backward_impl as thnn_fused_lstm_cell_backward_impl,
)
from flag_gems.ops._transform_bias_rescale_qkv import _transform_bias_rescale_qkv
from flag_gems.ops._transformer_encoder_layer_fwd import _transformer_encoder_layer_fwd
from flag_gems.ops._unpack_dual import _unpack_dual
from flag_gems.ops._unsafe_masked_index import (
    _unsafe_masked_index,
    unsafe_masked_index_backward,
)
from flag_gems.ops._upsample_lanczos2d_aa_backward import (
    upsample_lanczos2d_aa_backward,
    upsample_lanczos2d_aa_backward_grad_input,
)
from flag_gems.ops._upsample_nearest_exact1d import _upsample_nearest_exact1d
from flag_gems.ops._upsample_nearest_exact2d_backward import (
    _upsample_nearest_exact2d_backward,
)
from flag_gems.ops._validate_sparse_csr_tensor_args import (
    _validate_sparse_csr_tensor_args,
)
from flag_gems.ops._values_copy import _values_copy, _values_copy_out
from flag_gems.ops._weight_norm import _weight_norm
from flag_gems.ops._weight_norm_differentiable_backward import (
    weight_norm_differentiable_backward,
)
from flag_gems.ops.abs import abs, abs_, abs_backward
from flag_gems.ops.absolute import absolute, absolute_
from flag_gems.ops.acos import acos, acos_backward  # noqa: F401
from flag_gems.ops.acos_ import acos_
from flag_gems.ops.acosh import (  # noqa: F401
    acosh,
    acosh_,
    acosh_backward,
    acosh_backward_,
)
from flag_gems.ops.adaptive_avg_pool1d import adaptive_avg_pool1d
from flag_gems.ops.adaptive_avg_pool2d import (
    _adaptive_avg_pool2d_out as adaptive_avg_pool2d_out,
)
from flag_gems.ops.adaptive_avg_pool2d import adaptive_avg_pool2d
from flag_gems.ops.adaptive_avg_pool3d_backward import (
    _adaptive_avg_pool3d_backward,
    adaptive_avg_pool3d_backward_grad_input,
)
from flag_gems.ops.adaptive_max_pool1d import adaptive_max_pool1d
from flag_gems.ops.adaptive_max_pool2d import adaptive_max_pool2d
from flag_gems.ops.adaptive_max_pool2d_backward import adaptive_max_pool2d_backward
from flag_gems.ops.adaptive_max_pool3d import adaptive_max_pool3d
from flag_gems.ops.adaptive_max_pool3d_backward import adaptive_max_pool3d_backward
from flag_gems.ops.add import add, add_, add_backward
from flag_gems.ops.addbmm import addbmm, addbmm_, addbmm_backward
from flag_gems.ops.addcdiv import addcdiv, addcdiv_, addcdiv_backward, addcdiv_out
from flag_gems.ops.addcmul import addcmul, addcmul_, addcmul_backward, addcmul_out
from flag_gems.ops.addmm import addmm
from flag_gems.ops.addmm import addmm as addmm_vector_bias
from flag_gems.ops.addmm import addmm_backward, addmm_dtype, addmm_dtype_out
from flag_gems.ops.addmm import addmm_out
from flag_gems.ops.addmm import addmm_out as addmm_out_vector_bias
from flag_gems.ops.addmm_ import addmm_
from flag_gems.ops.addmv import addmv, addmv_backward, addmv_out
from flag_gems.ops.addmv_ import addmv_
from flag_gems.ops.addr import addr, addr_backward
from flag_gems.ops.addr_ import addr_
from flag_gems.ops.adjoint import adjoint
from flag_gems.ops.affine_grid_generator import affine_grid_generator
from flag_gems.ops.affine_grid_generator_backward import affine_grid_generator_backward
from flag_gems.ops.alias import alias, alias_backward
from flag_gems.ops.alias_copy import alias_copy, alias_copy_out
from flag_gems.ops.all import all, all_dim, all_dims
from flag_gems.ops.alpha_dropout import alpha_dropout
from flag_gems.ops.alpha_dropout_ import alpha_dropout_
from flag_gems.ops.amax import amax, amax_backward
from flag_gems.ops.amin import amin, amin_, amin_backward
from flag_gems.ops.aminmax import aminmax, aminmax_backward
from flag_gems.ops.aminmax_out import aminmax_out
from flag_gems.ops.and_scalar import and_scalar
from flag_gems.ops.and_tensor import and_tensor
from flag_gems.ops.angle import angle, angle_backward
from flag_gems.ops.any import any, any_dim, any_dims
from flag_gems.ops.arange import arange, arange_start
from flag_gems.ops.arccos import arccos, arccos_
from flag_gems.ops.arccosh import arccosh, arccosh_out
from flag_gems.ops.arccosh_ import arccosh_
from flag_gems.ops.arcsin import arcsin, arcsin_, arcsin_out
from flag_gems.ops.arcsinh import arcsinh, arcsinh_out
from flag_gems.ops.arcsinh_ import arcsinh_
from flag_gems.ops.arctan2 import arctan2, arctan2_
from flag_gems.ops.arctan_ import arctan, arctan_
from flag_gems.ops.arctanh import arctanh, arctanh_out
from flag_gems.ops.arctanh_ import arctanh_
from flag_gems.ops.argmax import argmax
from flag_gems.ops.argmin import argmin
from flag_gems.ops.argsort import argsort
from flag_gems.ops.argwhere import argwhere
from flag_gems.ops.as_strided_copy import as_strided_copy, as_strided_copy_out
from flag_gems.ops.as_strided_scatter import (
    as_strided_scatter,
    as_strided_scatter_backward,
)
from flag_gems.ops.asin import asin, asin_, asin_backward
from flag_gems.ops.asinh import asinh, asinh_out
from flag_gems.ops.asinh_ import asinh_
from flag_gems.ops.assert_async import _assert_async
from flag_gems.ops.atan import atan, atan_
from flag_gems.ops.atan2 import atan2, atan2_out
from flag_gems.ops.atan2_ import atan2_
from flag_gems.ops.atanh import atanh, atanh_
from flag_gems.ops.atleast_1d import run as atleast_1d
from flag_gems.ops.atleast_2d import atleast_2d
from flag_gems.ops.atleast_3d import run as atleast_3d
from flag_gems.ops.attention import (  # noqa: F401
    ScaleDotProductAttention,
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
    scaled_dot_product_attention,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from flag_gems.ops.avg_pool1d import avg_pool1d
from flag_gems.ops.avg_pool2d import avg_pool2d, avg_pool2d_backward
from flag_gems.ops.avg_pool3d import avg_pool3d, avg_pool3d_backward
from flag_gems.ops.baddbmm import baddbmm, baddbmm_out
from flag_gems.ops.baddbmm_ import baddbmm_
from flag_gems.ops.bartlett_window import bartlett_window
from flag_gems.ops.batch_norm import batch_norm, batch_norm_backward
from flag_gems.ops.batch_norm_backward_elemt import batch_norm_backward_elemt
from flag_gems.ops.batch_norm_backward_reduce import batch_norm_backward_reduce
from flag_gems.ops.batch_norm_elemt import batch_norm_elemt
from flag_gems.ops.batch_norm_gather_stats import batch_norm_gather_stats
from flag_gems.ops.batch_norm_gather_stats_with_counts import (
    batch_norm_gather_stats_with_counts,
)
from flag_gems.ops.batch_norm_no_update_backward import batch_norm_no_update_backward
from flag_gems.ops.batch_norm_stats import batch_norm_stats
from flag_gems.ops.batch_norm_update_stats import batch_norm_update_stats
from flag_gems.ops.bernoulli import bernoulli
from flag_gems.ops.bernoulli_ import bernoulli_
from flag_gems.ops.bilinear import bilinear
from flag_gems.ops.binary_cross_entropy import (
    binary_cross_entropy,
    binary_cross_entropy_out,
)
from flag_gems.ops.binary_cross_entropy_backward import binary_cross_entropy_backward
from flag_gems.ops.binary_cross_entropy_with_logits import (
    binary_cross_entropy_with_logits,
)
from flag_gems.ops.bincount import bincount
from flag_gems.ops.binomial import binomial, binomial_out
from flag_gems.ops.bitwise_and import (
    bitwise_and_scalar,
    bitwise_and_scalar_,
    bitwise_and_scalar_tensor,
    bitwise_and_tensor,
    bitwise_and_tensor_,
)
from flag_gems.ops.bitwise_left_shift import bitwise_left_shift, bitwise_left_shift_
from flag_gems.ops.bitwise_not import bitwise_not, bitwise_not_
from flag_gems.ops.bitwise_or import (
    bitwise_or_scalar,
    bitwise_or_scalar_,
    bitwise_or_scalar_tensor,
    bitwise_or_tensor,
    bitwise_or_tensor_,
)
from flag_gems.ops.bitwise_right_shift import bitwise_right_shift, bitwise_right_shift_
from flag_gems.ops.bitwise_xor import (
    bitwise_xor_scalar,
    bitwise_xor_scalar_,
    bitwise_xor_scalar_tensor,
    bitwise_xor_tensor,
    bitwise_xor_tensor_,
)
from flag_gems.ops.blackman_window import blackman_window, blackman_window_periodic
from flag_gems.ops.block_diag import block_diag
from flag_gems.ops.bmm import bmm, bmm_out
from flag_gems.ops.bmm_w8a8 import bmm_w8a8
from flag_gems.ops.bmm_w8a8_fp8 import bmm_w8a8_fp8
from flag_gems.ops.bucketize import bucketize
from flag_gems.ops.can_cast import can_cast
from flag_gems.ops.cartesian_prod import run as cartesian_prod
from flag_gems.ops.cast_Byte import cast_Byte
from flag_gems.ops.cast_Char import cast_Char
from flag_gems.ops.cast_Double import cast_Double
from flag_gems.ops.cast_Float import cast_Float
from flag_gems.ops.cast_Half import cast_Half
from flag_gems.ops.cast_Int import cast_Int
from flag_gems.ops.cast_Long import cast_Long
from flag_gems.ops.cast_Short import cast_Short
from flag_gems.ops.cat import cat, cat_out
from flag_gems.ops.cauchy import cauchy, cauchy_
from flag_gems.ops.ccol_indices import ccol_indices
from flag_gems.ops.ccol_indices_copy import ccol_indices_copy, ccol_indices_copy_out
from flag_gems.ops.cdist import _cdist_backward, _cdist_forward, cdist
from flag_gems.ops.ceil import ceil, ceil_, ceil_out
from flag_gems.ops.celu import celu, celu_
from flag_gems.ops.chain_matmul import chain_matmul_out
from flag_gems.ops.chain_matmul import run as chain_matmul
from flag_gems.ops.chalf import chalf
from flag_gems.ops.channel_shuffle import channel_shuffle
from flag_gems.ops.cholesky import cholesky
from flag_gems.ops.cholesky_inverse import cholesky_inverse
from flag_gems.ops.cholesky_solve import cholesky_solve, cholesky_solve_out
from flag_gems.ops.cholesky_solve_backward import cholesky_solve_backward
from flag_gems.ops.choose_qparams_optimized import choose_qparams_optimized
from flag_gems.ops.choose_qparams_per_tensor import choose_qparams_per_tensor
from flag_gems.ops.chunk import chunk
from flag_gems.ops.chunk_backward import chunk_backward
from flag_gems.ops.clamp import (
    clamp,
    clamp_,
    clamp_min,
    clamp_min_,
    clamp_tensor,
    clamp_tensor_,
)
from flag_gems.ops.clamp_backward import clamp_backward
from flag_gems.ops.clamp_max import clamp_max, clamp_max_  # noqa: F401
from flag_gems.ops.clamp_max_backward import clamp_max_backward
from flag_gems.ops.clamp_min_backward import clamp_min_backward
from flag_gems.ops.clip import clip, clip_
from flag_gems.ops.clone import clone
from flag_gems.ops.coalesce import coalesce
from flag_gems.ops.col2im import col2im
from flag_gems.ops.col2im_backward import col2im_backward
from flag_gems.ops.col_indices import col_indices
from flag_gems.ops.col_indices_copy import col_indices_copy, col_indices_copy_out
from flag_gems.ops.column_stack import column_stack, column_stack_out
from flag_gems.ops.combinations import combinations
from flag_gems.ops.complex_backward import complex_backward
from flag_gems.ops.concat import concat
from flag_gems.ops.concatenate import concatenate
from flag_gems.ops.conj import conj
from flag_gems.ops.conj_physical import conj_physical
from flag_gems.ops.conj_physical_ import conj_physical_
from flag_gems.ops.conj_physical_backward_ import conj_physical_backward_
from flag_gems.ops.constant_pad_nd_backward import constant_pad_nd_backward
from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.conv1d import conv1d
from flag_gems.ops.conv2d import conv2d
from flag_gems.ops.conv3d import conv3d
from flag_gems.ops.conv_depthwise2d import _conv_depthwise2d
from flag_gems.ops.conv_depthwise2d_backward import conv_depthwise2d_backward
from flag_gems.ops.conv_depthwise3d import conv_depthwise3d
from flag_gems.ops.conv_depthwise3d_backward import conv_depthwise3d_backward
from flag_gems.ops.conv_tbc import conv_tbc, conv_tbc_out
from flag_gems.ops.conv_tbc_backward import conv_tbc_backward
from flag_gems.ops.conv_transpose1d import conv_transpose1d
from flag_gems.ops.conv_transpose2d import conv_transpose2d
from flag_gems.ops.conv_transpose3d import conv_transpose3d
from flag_gems.ops.convert_indices_from_coo_to_csr import (
    _convert_indices_from_coo_to_csr,
    _convert_indices_from_coo_to_csr_out,
)
from flag_gems.ops.convert_indices_from_csr_to_coo import (
    _convert_indices_from_csr_to_coo,
    _convert_indices_from_csr_to_coo_out,
)
from flag_gems.ops.convolution import convolution
from flag_gems.ops.convolution_backward import (
    convolution_backward,
    convolution_backward_out,
)
from flag_gems.ops.convolution_backward_overrideable import (
    convolution_backward_overrideable,
    convolution_backward_overrideable_out,
)
from flag_gems.ops.convolution_overrideable import (
    convolution_overrideable,
    convolution_overrideable_out,
)
from flag_gems.ops.convolution_overrideable_backward import (
    convolution_overrideable_backward,
)
from flag_gems.ops.copy import copy, copy_
from flag_gems.ops.copy_sparse_to_sparse_ import copy_sparse_to_sparse_
from flag_gems.ops.copysign import copysign, copysign_out
from flag_gems.ops.copysign_ import copysign_
from flag_gems.ops.copysign_backward import copysign_backward
from flag_gems.ops.corrcoef import corrcoef
from flag_gems.ops.cos import cos, cos_
from flag_gems.ops.cos_backward import cos_backward
from flag_gems.ops.cosh import cosh, cosh_, cosh_out
from flag_gems.ops.cosh_backward import cosh_backward
from flag_gems.ops.cosine_embedding_loss import cosine_embedding_loss
from flag_gems.ops.cosine_similarity import cosine_similarity
from flag_gems.ops.count_nonzero import count_nonzero
from flag_gems.ops.cov import cov
from flag_gems.ops.cross import cross, cross_out
from flag_gems.ops.cross_attention import cross_attention
from flag_gems.ops.crow_indices import crow_indices
from flag_gems.ops.crow_indices_copy import crow_indices_copy
from flag_gems.ops.ctc_loss import ctc_loss
from flag_gems.ops.cudnn_affine_grid_generator import (
    cudnn_affine_grid_generator,
    cudnn_affine_grid_generator_out,
)
from flag_gems.ops.cudnn_affine_grid_generator_backward import (
    cudnn_affine_grid_generator_backward,
    cudnn_affine_grid_generator_backward_out,
)
from flag_gems.ops.cudnn_attention_backward import cudnn_attention_backward
from flag_gems.ops.cudnn_attention_forward import cudnn_attention_forward
from flag_gems.ops.cudnn_batch_norm import cudnn_batch_norm, cudnn_batch_norm_out
from flag_gems.ops.cudnn_batch_norm_backward import cudnn_batch_norm_backward
from flag_gems.ops.cudnn_convolution import cudnn_convolution
from flag_gems.ops.cudnn_convolution_add_relu import (
    cudnn_convolution_add_relu,
    cudnn_convolution_add_relu_out,
)
from flag_gems.ops.cudnn_convolution_backward import cudnn_convolution_backward
from flag_gems.ops.cudnn_convolution_relu import (
    cudnn_convolution_relu,
    cudnn_convolution_relu_out,
)
from flag_gems.ops.cudnn_convolution_transpose import cudnn_convolution_transpose
from flag_gems.ops.cudnn_convolution_transpose_backward import (
    cudnn_convolution_transpose_backward,
)
from flag_gems.ops.cudnn_ctc_loss import cudnn_ctc_loss
from flag_gems.ops.cudnn_grid_sampler import cudnn_grid_sampler, cudnn_grid_sampler_out
from flag_gems.ops.cudnn_grid_sampler_backward import (
    cudnn_grid_sampler_backward,
    cudnn_grid_sampler_backward_out,
)
from flag_gems.ops.cudnn_rnn import cudnn_rnn
from flag_gems.ops.cudnn_rnn_backward import cudnn_rnn_backward
from flag_gems.ops.cudnn_rnn_flatten_weight import (
    cudnn_rnn_flatten_weight,
    cudnn_rnn_flatten_weight_out,
)
from flag_gems.ops.cummax import cummax, cummaxmin_backward
from flag_gems.ops.cummin import cummin
from flag_gems.ops.cumprod import cumprod, cumprod_, cumprod_backward
from flag_gems.ops.cumsum import cumsum, cumsum_out, normed_cumsum
from flag_gems.ops.cumsum_ import cumsum_
from flag_gems.ops.cumsum_backward import CumsumFunction  # noqa: F401
from flag_gems.ops.cumsum_backward import cumsum_backward
from flag_gems.ops.cumulative_trapezoid import cumulative_trapezoid
from flag_gems.ops.deg2rad import deg2rad, deg2rad_, deg2rad_out
from flag_gems.ops.deg2rad_backward import deg2rad_backward
from flag_gems.ops.dense_dim import dense_dim
from flag_gems.ops.dequantize import dequantize
from flag_gems.ops.det import det
from flag_gems.ops.detach_copy import detach_copy
from flag_gems.ops.diag import diag
from flag_gems.ops.diag_embed import diag_embed
from flag_gems.ops.diag_embed_backward import diag_embed_backward
from flag_gems.ops.diagflat import run as diagflat
from flag_gems.ops.diagonal import diagonal_backward
from flag_gems.ops.diagonal_copy import diagonal_copy
from flag_gems.ops.diagonal_scatter import diagonal_scatter
from flag_gems.ops.diagonal_scatter_backward import diagonal_scatter_backward
from flag_gems.ops.diff import diff
from flag_gems.ops.digamma_ import digamma, digamma_
from flag_gems.ops.digamma_backward import digamma_backward
from flag_gems.ops.dim import dim
from flag_gems.ops.dim_arange import _dim_arange as dim_arange
from flag_gems.ops.dimV import _dimV as dimV
from flag_gems.ops.dist import dist
from flag_gems.ops.div import floor_divide
from flag_gems.ops.div import floor_divide as floor_divide_tensor
from flag_gems.ops.div import floor_divide_
from flag_gems.ops.div import floor_divide_ as floor_divide_tensor_
from flag_gems.ops.div import true_divide_out
from flag_gems.ops.div_backward import DivFunction  # noqa: F401
from flag_gems.ops.div_backward import div_backward
from flag_gems.ops.div_scalar_mode import div_scalar_mode, div_scalar_mode_
from flag_gems.ops.div_tensor_mode import (
    div_mode,
    div_mode_,
    div_tensor_mode,
    div_tensor_mode_,
)
from flag_gems.ops.divide import divide
from flag_gems.ops.dot import dot
from flag_gems.ops.dot_backward import DotFunction  # noqa: F401
from flag_gems.ops.dot_backward import dot_backward
from flag_gems.ops.dropout import dropout, dropout_backward  # noqa: F401
from flag_gems.ops.dropout_ import dropout_
from flag_gems.ops.dstack import run as dstack
from flag_gems.ops.efficientzerotensor import (
    _efficientzerotensor,
    _efficientzerotensor_out,
    efficientzerotensor,
)
from flag_gems.ops.elu import elu, elu_, elu_backward, elu_backward_out
from flag_gems.ops.embedding import embedding, embedding_backward
from flag_gems.ops.embedding_bag import (
    _embedding_bag,
    _embedding_bag_forward_only,
    embedding_bag,
)
from flag_gems.ops.embedding_bag_backward import _embedding_bag_backward
from flag_gems.ops.embedding_dense_backward import embedding_dense_backward
from flag_gems.ops.embedding_renorm_ import embedding_renorm_
from flag_gems.ops.embedding_renorm_backward import embedding_renorm_backward
from flag_gems.ops.embedding_sparse_backward import embedding_sparse_backward
from flag_gems.ops.embedding_spmdm import embedding_spmdm
from flag_gems.ops.embedding_spmdm_grad import embedding_spmdm_grad
from flag_gems.ops.empty import empty
from flag_gems.ops.empty_affine_quantized import (
    _empty_affine_quantized,
    _empty_affine_quantized_out,
)
from flag_gems.ops.empty_per_channel_affine_quantized import (
    _empty_per_channel_affine_quantized,
)
from flag_gems.ops.empty_permuted import empty_permuted
from flag_gems.ops.eq import eq, eq_scalar, equal
from flag_gems.ops.eq_ import eq_, eq_scalar_
from flag_gems.ops.erf import erf, erf_
from flag_gems.ops.erf_backward import ErfFunction  # noqa: F401
from flag_gems.ops.erf_backward import erf_backward
from flag_gems.ops.erfc_backward import erfc_backward
from flag_gems.ops.erfinv_ import erfinv, erfinv_
from flag_gems.ops.erfinv_backward import ErfinvFunction  # noqa: F401
from flag_gems.ops.erfinv_backward import erfinv_backward
from flag_gems.ops.euclidean_dist_backward import euclidean_dist_backward
from flag_gems.ops.exp import exp, exp_, exp_out
from flag_gems.ops.exp2 import exp2, exp2_
from flag_gems.ops.expand_copy import expand_copy
from flag_gems.ops.expm1 import expm1, expm1_, expm1_out
from flag_gems.ops.exponential import exponential
from flag_gems.ops.exponential_ import exponential_
from flag_gems.ops.eye import eye
from flag_gems.ops.eye_m import eye_m
from flag_gems.ops.fake_quantize_per_channel_affine import (
    fake_quantize_per_channel_affine,
)
from flag_gems.ops.fake_quantize_per_channel_affine_cachemask import (
    fake_quantize_per_channel_affine_cachemask,
    fake_quantize_per_channel_affine_cachemask_out,
)
from flag_gems.ops.fake_quantize_per_channel_affine_cachemask_backward import (
    fake_quantize_per_channel_affine_cachemask_backward,
)
from flag_gems.ops.fake_quantize_per_tensor_affine import (
    fake_quantize_per_tensor_affine,
)
from flag_gems.ops.fake_quantize_per_tensor_affine_cachemask import (
    fake_quantize_per_tensor_affine_cachemask,
    fake_quantize_per_tensor_affine_cachemask_out,
)
from flag_gems.ops.fake_quantize_per_tensor_affine_cachemask_backward import (
    fake_quantize_per_tensor_affine_cachemask_backward,
)
from flag_gems.ops.feature_alpha_dropout import feature_alpha_dropout
from flag_gems.ops.feature_alpha_dropout_ import feature_alpha_dropout_
from flag_gems.ops.feature_dropout import feature_dropout, feature_dropout_
from flag_gems.ops.fft import fft  # noqa: F401
from flag_gems.ops.fft_c2r_backward import fft_c2r_backward
from flag_gems.ops.fft_ifftshift import fft_ifftshift
from flag_gems.ops.fft_irfftn import fft_irfftn
from flag_gems.ops.fft_rfft import fft_rfft
from flag_gems.ops.fill import (
    fill_scalar,
    fill_scalar_,
    fill_scalar_out,
    fill_tensor,
    fill_tensor_,
    fill_tensor_out,
)
from flag_gems.ops.fill_diagonal_ import fill_diagonal_
from flag_gems.ops.fix import fix
from flag_gems.ops.fix_ import fix_
from flag_gems.ops.flash_attention_backward import (
    efficient_attention_backward,
    flash_attention_backward,
    scaled_dot_product_cudnn_attention_backward,
    scaled_dot_product_efficient_attention_backward,
    scaled_dot_product_flash_attention_backward,
)
from flag_gems.ops.flatten_dense_tensors import flatten_dense_tensors
from flag_gems.ops.flip import flip
from flag_gems.ops.fliplr import fliplr
from flag_gems.ops.flipud import flipud
from flag_gems.ops.float_power_ import (
    float_power_,
    float_power_scalar_tensor,
    float_power_scalar_tensor_out,
    float_power_tensor_scalar,
    float_power_tensor_scalar_,
    float_power_tensor_scalar_out,
    float_power_tensor_tensor,
    float_power_tensor_tensor_,
    float_power_tensor_tensor_out,
)
from flag_gems.ops.floor import floor, floor_out
from flag_gems.ops.floor_ import floor_
from flag_gems.ops.fmax import fmax, fmax_out
from flag_gems.ops.fmin import fmin, fmin_backward, fmin_out
from flag_gems.ops.fmod import fmod_scalar, fmod_scalar_, fmod_tensor, fmod_tensor_
from flag_gems.ops.fmod_ import fmod_
from flag_gems.ops.foreach_clamp_max_scalar_list_ import _foreach_clamp_max__ScalarList
from flag_gems.ops.foreach_maximum_backward import (  # noqa: F401
    ForeachMaximumFunction,
    foreach_maximum_backward,
)
from flag_gems.ops.foreach_norm_backward import foreach_norm_backward
from flag_gems.ops.fp8_matmul import fp8_matmul  # noqa: F401
from flag_gems.ops.frac_ import frac, frac_
from flag_gems.ops.fractional_max_pool2d import (
    fractional_max_pool2d,
    fractional_max_pool2d_backward,
)
from flag_gems.ops.fractional_max_pool3d import fractional_max_pool3d
from flag_gems.ops.fractional_max_pool3d_backward import fractional_max_pool3d_backward
from flag_gems.ops.frexp import frexp
from flag_gems.ops.frobenius_norm import frobenius_norm
from flag_gems.ops.full import full
from flag_gems.ops.full_like import full_like
from flag_gems.ops.fused_dropout_backward import FusedDropoutFunction  # noqa: F401
from flag_gems.ops.fused_dropout_backward import fused_dropout_backward
from flag_gems.ops.fused_moving_avg_obs_fake_quant import (
    fused_moving_avg_obs_fake_quant,
)
from flag_gems.ops.fused_moving_avg_obs_fq_helper_backward import (
    fused_moving_avg_obs_fq_helper_backward,
)
from flag_gems.ops.fw_primal_copy import _fw_primal_copy, _fw_primal_copy_out
from flag_gems.ops.gather import gather, gather_backward
from flag_gems.ops.gather_block_quantized import gather_block_quantized
from flag_gems.ops.gcd import gcd, gcd_out
from flag_gems.ops.gcd_ import gcd_  # noqa: F401
from flag_gems.ops.ge import ge, ge_scalar
from flag_gems.ops.ge_ import ge_backward_, ge_scalar_, ge_tensor_
from flag_gems.ops.gelu import gelu, gelu_, gelu_backward
from flag_gems.ops.geometric import geometric, geometric_
from flag_gems.ops.geqrf import geqrf, geqrf_backward
from flag_gems.ops.ger import run as ger
from flag_gems.ops.glu import glu, glu_backward
from flag_gems.ops.glu_backward_jvp import glu_backward_jvp
from flag_gems.ops.glu_jvp import glu_jvp
from flag_gems.ops.gradient import gradient
from flag_gems.ops.greater import (
    greater,
    greater_out,
    greater_scalar,
    greater_scalar_out,
)
from flag_gems.ops.greater_ import greater_
from flag_gems.ops.greater_equal import (
    greater_equal,
    greater_equal_,
    greater_equal_scalar,
    greater_equal_scalar_,
    greater_equal_tensor_,
)
from flag_gems.ops.grid_sample import grid_sample  # noqa: F401
from flag_gems.ops.grid_sampler import grid_sampler
from flag_gems.ops.grid_sampler_2d import grid_sampler_2d
from flag_gems.ops.grid_sampler_2d_backward import grid_sampler_2d_backward
from flag_gems.ops.grid_sampler_3d import grid_sampler_3d
from flag_gems.ops.grid_sampler_3d_backward import grid_sampler_3d_backward
from flag_gems.ops.group_gemm import group_mm
from flag_gems.ops.grouped_mm_backward import grouped_mm_backward
from flag_gems.ops.groupnorm import group_norm, group_norm_backward
from flag_gems.ops.gru import gru, gru_data
from flag_gems.ops.gru_cell import gru_cell
from flag_gems.ops.gt import gt, gt_backward_, gt_scalar, gt_scalar_, gt_tensor_
from flag_gems.ops.hadamard_transform import (  # noqa: F401
    hadamard_transform,
    hadamard_transform_12N,
    hadamard_transform_20N,
    hadamard_transform_28N,
    hadamard_transform_40N,
)
from flag_gems.ops.hamming_window import (
    hamming_window,
    hamming_window_periodic,
    hamming_window_periodic_alpha,
    hamming_window_periodic_alpha_beta,
)
from flag_gems.ops.hardshrink import hardshrink, hardshrink_out
from flag_gems.ops.hardshrink_backward import (
    hardshrink_backward,
    hardshrink_backward_grad_input,
)
from flag_gems.ops.hardsigmoid import hardsigmoid, hardsigmoid_out
from flag_gems.ops.hardsigmoid_ import hardsigmoid_
from flag_gems.ops.hardsigmoid_backward import hardsigmoid_backward
from flag_gems.ops.hardswish import hardswish, hardswish_out
from flag_gems.ops.hardswish_ import hardswish_
from flag_gems.ops.hardswish_backward import hardswish_backward
from flag_gems.ops.hardtanh import hardtanh, hardtanh_out
from flag_gems.ops.hardtanh_ import hardtanh_
from flag_gems.ops.hardtanh_backward import hardtanh_backward
from flag_gems.ops.has_same_storage_numel import (
    _has_same_storage_numel as has_same_storage_numel,
)
from flag_gems.ops.hash_tensor import hash_tensor
from flag_gems.ops.heaviside import heaviside_out  # noqa: F401
from flag_gems.ops.heaviside import heaviside
from flag_gems.ops.heaviside_ import heaviside_
from flag_gems.ops.hinge_embedding_loss import hinge_embedding_loss
from flag_gems.ops.histc import histc
from flag_gems.ops.histogram import histogram_bin_ct, histogram_bins_tensor
from flag_gems.ops.histogramdd import histogramdd
from flag_gems.ops.hspmm import hspmm
from flag_gems.ops.hstack import hstack
from flag_gems.ops.huber_loss import huber_loss, huber_loss_out
from flag_gems.ops.hypot import hypot, hypot_out
from flag_gems.ops.hypot_ import hypot_
from flag_gems.ops.i0 import i0, i0_backward, i0_out  # noqa: F401
from flag_gems.ops.i0_ import i0_
from flag_gems.ops.igamma import igamma, igamma_backward
from flag_gems.ops.igamma_ import igamma_
from flag_gems.ops.igammac import igammac, igammac_backward, igammac_out
from flag_gems.ops.igammac_ import igammac_
from flag_gems.ops.im2col import im2col, im2col_backward
from flag_gems.ops.index import index, index_backward
from flag_gems.ops.index_add import index_add, index_add_, index_add_backward
from flag_gems.ops.index_copy_ import index_copy, index_copy_, index_copy_backward
from flag_gems.ops.index_fill import (  # noqa: F401
    index_fill,
    index_fill_,
    index_fill_backward,
)
from flag_gems.ops.index_put import (
    _index_put_impl_,
    index_put,
    index_put_,
    index_put_backward,
)
from flag_gems.ops.index_put_impl_backward_ import index_put_impl_backward_
from flag_gems.ops.index_reduce import (  # noqa: F401
    index_reduce,
    index_reduce_,
    index_reduce_backward,
    index_reduce_out,
)
from flag_gems.ops.index_select import index_select
from flag_gems.ops.index_select_backward import index_select_backward
from flag_gems.ops.indices import indices
from flag_gems.ops.indices_copy import indices_copy, indices_copy_out
from flag_gems.ops.infinitely_differentiable_gelu_backward import (
    infinitely_differentiable_gelu_backward,
)
from flag_gems.ops.inner import inner
from flag_gems.ops.int_mm import int_mm, int_mm_out
from flag_gems.ops.int_repr import int_repr
from flag_gems.ops.inverse import inverse
from flag_gems.ops.ior_scalar import ior_scalar
from flag_gems.ops.ior_tensor import ior_tensor
from flag_gems.ops.is_nonzero import is_nonzero
from flag_gems.ops.is_same_size import is_same_size
from flag_gems.ops.isclose import allclose, isclose
from flag_gems.ops.isfinite import isfinite
from flag_gems.ops.isin import isin
from flag_gems.ops.isinf import isinf
from flag_gems.ops.isnan import isnan
from flag_gems.ops.isneginf import isneginf, isneginf_out
from flag_gems.ops.isposinf import isposinf
from flag_gems.ops.isreal import isreal
from flag_gems.ops.istft import istft
from flag_gems.ops.kaiser_window import (
    kaiser_window,
    kaiser_window_beta,
    kaiser_window_periodic,
)
from flag_gems.ops.kl_div import kl_div
from flag_gems.ops.kron import kron
from flag_gems.ops.kthvalue import kthvalue, kthvalue_backward
from flag_gems.ops.l1_loss import l1_loss
from flag_gems.ops.layernorm import layer_norm, layer_norm_backward
from flag_gems.ops.lcm import lcm, lcm_
from flag_gems.ops.ldexp import ldexp, ldexp_backward, ldexp_out  # noqa: F401
from flag_gems.ops.ldexp_ import ldexp_
from flag_gems.ops.ldl_factor_ex import ldl_factor_ex
from flag_gems.ops.le import le, le_scalar
from flag_gems.ops.le_ import le_, le_scalar_
from flag_gems.ops.leaky_relu import (
    leaky_relu,
    leaky_relu_,
    leaky_relu_backward,
    leaky_relu_backward_,
    leaky_relu_out,
)
from flag_gems.ops.lerp import (  # noqa: F401
    lerp_backward,
    lerp_scalar,
    lerp_scalar_,
    lerp_tensor,
    lerp_tensor_,
)
from flag_gems.ops.less_ import less_, less_scalar_
from flag_gems.ops.less_equal import less_equal, less_equal_scalar
from flag_gems.ops.less_equal_ import less_equal_, less_equal_scalar_
from flag_gems.ops.lgamma_ import lgamma, lgamma_, lgamma_backward  # noqa: F401
from flag_gems.ops.lift_fresh_copy import (  # noqa: F401
    lift_fresh_copy,
    lift_fresh_copy_out,
)
from flag_gems.ops.linalg__powsum import linalg__powsum
from flag_gems.ops.linalg_cholesky import linalg_cholesky
from flag_gems.ops.linalg_cholesky_ex import (
    linalg_cholesky_ex,
    linalg_cholesky_ex_backward,
)
from flag_gems.ops.linalg_cond import linalg_cond, linalg_cond_p_str
from flag_gems.ops.linalg_cross import (
    linalg_cross,
    linalg_cross_backward,
    linalg_cross_out,
)
from flag_gems.ops.linalg_det import linalg_det, linalg_det_out
from flag_gems.ops.linalg_eig import linalg_eig, linalg_eig_backward
from flag_gems.ops.linalg_eigh import linalg_eigh, linalg_eigh_backward
from flag_gems.ops.linalg_eigvals import linalg_eigvals, linalg_eigvals_out
from flag_gems.ops.linalg_eigvalsh import linalg_eigvalsh, linalg_eigvalsh_out
from flag_gems.ops.linalg_householder_product import (
    linalg_householder_product,
    linalg_householder_product_backward,
)
from flag_gems.ops.linalg_inv import linalg_inv
from flag_gems.ops.linalg_inv_ex import linalg_inv_ex, linalg_inv_ex_backward
from flag_gems.ops.linalg_ldl_factor import ldl_factor
from flag_gems.ops.linalg_ldl_solve import linalg_ldl_solve
from flag_gems.ops.linalg_lstsq import linalg_lstsq, linalg_lstsq_backward
from flag_gems.ops.linalg_lu import linalg_lu, linalg_lu_out
from flag_gems.ops.linalg_lu_backward import linalg_lu_backward
from flag_gems.ops.linalg_lu_factor import linalg_lu_factor, linalg_lu_factor_out
from flag_gems.ops.linalg_lu_factor_ex import (
    linalg_lu_factor_ex,
    linalg_lu_factor_ex_backward,
    linalg_lu_factor_ex_out,
)
from flag_gems.ops.linalg_lu_solve import linalg_lu_solve, linalg_lu_solve_backward
from flag_gems.ops.linalg_matmul import linalg_matmul
from flag_gems.ops.linalg_matrix_exp import (
    linalg_matrix_exp,
    linalg_matrix_exp_backward,
    linalg_matrix_exp_out,
)
from flag_gems.ops.linalg_matrix_norm import linalg_matrix_norm, linalg_matrix_norm_out
from flag_gems.ops.linalg_matrix_power import (
    linalg_matrix_power,
    linalg_matrix_power_out,
)
from flag_gems.ops.linalg_matrix_rank import (
    linalg_matrix_rank,
    linalg_matrix_rank_out,
    linalg_matrix_rank_tol,
    linalg_matrix_rank_tol_out,
)
from flag_gems.ops.linalg_matrix_sqrth import (
    linalg_matrix_sqrth,
    linalg_matrix_sqrth_backward,
    linalg_matrix_sqrth_out,
)
from flag_gems.ops.linalg_multi_dot import linalg_multi_dot, linalg_multi_dot_out
from flag_gems.ops.linalg_norm import linalg_norm
from flag_gems.ops.linalg_pinv import linalg_pinv, linalg_pinv_backward, linalg_pinv_out
from flag_gems.ops.linalg_polar import (
    linalg_polar,
    linalg_polar_backward,
    linalg_polar_out,
)
from flag_gems.ops.linalg_qr import linalg_qr, linalg_qr_backward, linalg_qr_out
from flag_gems.ops.linalg_slogdet import linalg_slogdet
from flag_gems.ops.linalg_solve import linalg_solve
from flag_gems.ops.linalg_solve_ex import linalg_solve_ex
from flag_gems.ops.linalg_solve_triangular import (
    linalg_solve_triangular,
    linalg_solve_triangular_backward,
    linalg_solve_triangular_out,
)
from flag_gems.ops.linalg_svd import linalg_svd
from flag_gems.ops.linalg_svdvals import linalg_svdvals
from flag_gems.ops.linalg_tensorinv import linalg_tensorinv, linalg_tensorinv_out
from flag_gems.ops.linalg_tensorsolve import linalg_tensorsolve
from flag_gems.ops.linalg_vander import linalg_vander
from flag_gems.ops.linalg_vecdot import linalg_vecdot, linalg_vecdot_out
from flag_gems.ops.linear import linear
from flag_gems.ops.linear_backward import linear_backward
from flag_gems.ops.linspace import linspace
from flag_gems.ops.log import log, log_backward
from flag_gems.ops.log1p import log1p, log1p_backward, log1p_out
from flag_gems.ops.log1p_ import log1p_
from flag_gems.ops.log2 import log2, log2_, log2_backward
from flag_gems.ops.log10 import log10, log10_, log10_backward, log10_out
from flag_gems.ops.log_ import log_
from flag_gems.ops.log_normal import log_normal, log_normal_backward_
from flag_gems.ops.log_normal_ import log_normal_
from flag_gems.ops.log_sigmoid import log_sigmoid
from flag_gems.ops.log_sigmoid_backward import (
    log_sigmoid_backward,
    log_sigmoid_backward_out,
)
from flag_gems.ops.log_sigmoid_forward import (
    log_sigmoid_forward,
    log_sigmoid_forward_backward,
)
from flag_gems.ops.log_softmax import (
    log_softmax,
    log_softmax_backward,
    log_softmax_backward_out,
    log_softmax_out,
)
from flag_gems.ops.logaddexp import logaddexp, logaddexp_backward, logaddexp_out
from flag_gems.ops.logaddexp2 import logaddexp2, logaddexp2_backward, logaddexp2_out
from flag_gems.ops.logcumsumexp import (
    logcumsumexp,
    logcumsumexp_backward,
    logcumsumexp_out,
)
from flag_gems.ops.logdet import logdet
from flag_gems.ops.logical_and import logical_and, logical_and_
from flag_gems.ops.logical_not import logical_not, logical_not_
from flag_gems.ops.logical_or import logical_or, logical_or_
from flag_gems.ops.logical_xor import logical_xor
from flag_gems.ops.logical_xor_ import logical_xor_
from flag_gems.ops.logit import logit, logit_out
from flag_gems.ops.logit_ import logit_
from flag_gems.ops.logit_backward import logit_backward
from flag_gems.ops.logspace import logspace
from flag_gems.ops.logsumexp import logsumexp, logsumexp_backward
from flag_gems.ops.lstm import lstm
from flag_gems.ops.lstm_cell import lstm_cell
from flag_gems.ops.lt import lt, lt_scalar
from flag_gems.ops.lt_ import lt_, lt_scalar_
from flag_gems.ops.lu_solve import lu_solve, lu_solve_out
from flag_gems.ops.lu_unpack import lu_unpack, lu_unpack_backward, lu_unpack_out
from flag_gems.ops.make_dual_copy import _make_dual_copy, _make_dual_copy_out
from flag_gems.ops.make_per_channel_quantized_tensor import (
    _make_per_channel_quantized_tensor,
)
from flag_gems.ops.make_per_tensor_quantized_tensor import (
    _make_per_tensor_quantized_tensor,
    _make_per_tensor_quantized_tensor_out,
)
from flag_gems.ops.margin_ranking_loss import margin_ranking_loss
from flag_gems.ops.masked_fill import masked_fill, masked_fill_
from flag_gems.ops.masked_scatter import masked_scatter, masked_scatter_
from flag_gems.ops.masked_scatter_backward import masked_scatter_backward
from flag_gems.ops.masked_select import masked_select
from flag_gems.ops.masked_select_backward import masked_select_backward
from flag_gems.ops.matmul import matmul, matmul_out
from flag_gems.ops.matmul_backward import matmul_backward
from flag_gems.ops.matrix_exp import matrix_exp
from flag_gems.ops.matrix_exp_backward import matrix_exp_backward
from flag_gems.ops.matrix_H import matrix_H
from flag_gems.ops.matrix_power import matrix_power, matrix_power_out
from flag_gems.ops.max import evenly_distribute_backward, max, max_backward, max_dim
from flag_gems.ops.max_pool1d import max_pool1d
from flag_gems.ops.max_pool1d_with_indices import max_pool1d_with_indices
from flag_gems.ops.max_pool2d_with_indices import (
    max_pool2d_backward,
    max_pool2d_with_indices,
    max_pool2d_with_indices_backward,
)
from flag_gems.ops.max_pool3d import max_pool3d, max_pool3d_backward
from flag_gems.ops.max_pool3d_with_indices import max_pool3d_with_indices
from flag_gems.ops.max_pool3d_with_indices_backward import (
    max_pool3d_with_indices_backward,
)
from flag_gems.ops.max_unpool2d import max_unpool2d, max_unpool2d_backward
from flag_gems.ops.max_unpool3d import max_unpool3d, max_unpool3d_backward
from flag_gems.ops.maximum import maximum, maximum_backward
from flag_gems.ops.mean import mean, mean_backward, mean_dim
from flag_gems.ops.median import (
    median,
    median_backward,
    median_dim,
    median_dim_values,
    median_out,
)
from flag_gems.ops.mH import mH
from flag_gems.ops.min import min, min_backward, min_dim
from flag_gems.ops.minimum import minimum, minimum_backward
from flag_gems.ops.miopen_batch_norm import miopen_batch_norm
from flag_gems.ops.miopen_batch_norm_backward import miopen_batch_norm_backward
from flag_gems.ops.mish import mish, mish_
from flag_gems.ops.mish_backward import mish_backward
from flag_gems.ops.mixed_dtypes_linear import mixed_dtypes_linear
from flag_gems.ops.mkldnn_reorder_conv2d_weight import (
    mkldnn_reorder_conv2d_weight,
    mkldnn_reorder_conv2d_weight_out,
)
from flag_gems.ops.mkldnn_rnn_layer import mkldnn_rnn_layer
from flag_gems.ops.mm import mm, mm_backward, mm_out, router_gemm
from flag_gems.ops.mode import mode, mode_backward
from flag_gems.ops.moveaxis import moveaxis
from flag_gems.ops.movedim import movedim
from flag_gems.ops.mse_loss import mse_loss
from flag_gems.ops.mse_loss_backward import mse_loss_backward
from flag_gems.ops.msort import msort, msort_out
from flag_gems.ops.mT import mT
from flag_gems.ops.mul import mul, mul_, mul_backward
from flag_gems.ops.mul_scalar import mul_scalar
from flag_gems.ops.multi_margin_loss import (
    multi_margin_loss,
    multi_margin_loss_backward,
    multi_margin_loss_backward_out,
    multi_margin_loss_out,
)
from flag_gems.ops.multilabel_margin_loss import multilabel_margin_loss
from flag_gems.ops.multilabel_margin_loss_backward import (
    multilabel_margin_loss_backward,
)
from flag_gems.ops.multilabel_margin_loss_forward import (
    multilabel_margin_loss_forward,
    multilabel_margin_loss_forward_backward,
)
from flag_gems.ops.multinomial import multinomial
from flag_gems.ops.multiply import multiply
from flag_gems.ops.multiply_ import multiply_
from flag_gems.ops.mv import mv, mv_backward
from flag_gems.ops.mvlgamma import mvlgamma, mvlgamma_backward
from flag_gems.ops.mvlgamma_ import mvlgamma_
from flag_gems.ops.nan_to_num import nan_to_num
from flag_gems.ops.nan_to_num_ import nan_to_num_
from flag_gems.ops.nanmean import nanmean, nanmean_out
from flag_gems.ops.nanmedian import (
    nanmedian,
    nanmedian_dim,
    nanmedian_dim_values,
    nanmedian_out,
)
from flag_gems.ops.nanquantile import (
    nanquantile,
    nanquantile_out,
    nanquantile_scalar,
    nanquantile_scalar_out,
)
from flag_gems.ops.nansum import nansum, nansum_out
from flag_gems.ops.narrow_copy import narrow_copy
from flag_gems.ops.native_batch_norm import native_batch_norm
from flag_gems.ops.native_batch_norm_legit import (
    _bn_legit_bwd_run as native_batch_norm_legit_backward,
)
from flag_gems.ops.native_batch_norm_legit import (
    _native_batch_norm_legit,
    _native_batch_norm_legit_no_stats,
    _native_batch_norm_legit_no_stats_out,
    _native_batch_norm_legit_out,
    native_batch_norm_legit,
    native_batch_norm_legit_no_stats,
    native_batch_norm_legit_no_stats_out,
    native_batch_norm_legit_out,
)
from flag_gems.ops.native_channel_shuffle import native_channel_shuffle
from flag_gems.ops.native_dropout_backward import native_dropout_backward
from flag_gems.ops.native_group_norm import native_group_norm
from flag_gems.ops.native_layer_norm import native_layer_norm
from flag_gems.ops.native_multi_head_attention import (
    _native_multi_head_attention,
    native_multi_head_attention,
)
from flag_gems.ops.native_norm import native_norm
from flag_gems.ops.ne import ne, ne_scalar
from flag_gems.ops.ne_ import ne_, ne_scalar_
from flag_gems.ops.neg import neg, neg_
from flag_gems.ops.neg_view_copy import (
    _neg_view_copy,
    _neg_view_copy_out,
    neg_view_copy,
    neg_view_copy_out,
)
from flag_gems.ops.negative import negative
from flag_gems.ops.negative_ import negative_
from flag_gems.ops.nested_compute_contiguous_strides_offsets import (
    nested_compute_contiguous_strides_offsets,
)
from flag_gems.ops.nested_from_padded import (
    _nested_from_padded,
    nested_from_padded,
    nested_from_padded_backward,
)
from flag_gems.ops.nested_from_padded_and_nested_example import (
    _nested_from_padded_and_nested_example,
    nested_from_padded_and_nested_example,
)
from flag_gems.ops.nested_from_padded_tensor import _nested_from_padded_tensor
from flag_gems.ops.nested_from_padded_tensor import (
    _nested_from_padded_tensor_backward as nested_from_padded_tensor_backward,
)
from flag_gems.ops.nested_from_padded_tensor import nested_from_padded_tensor
from flag_gems.ops.nested_select_backward import (
    _nested_select_backward,
    nested_select_backward,
)
from flag_gems.ops.nested_sum_backward import _nested_sum_backward, nested_sum_backward
from flag_gems.ops.nested_tensor_from_mask import (
    _nested_tensor_from_mask,
    nested_tensor_from_mask,
    nested_tensor_from_mask_backward,
)
from flag_gems.ops.nested_tensor_from_mask_left_aligned import (
    _nested_tensor_from_mask_left_aligned,
    nested_tensor_from_mask_left_aligned,
)
from flag_gems.ops.nested_tensor_from_tensor_list import (
    _nested_tensor_from_tensor_list,
    nested_tensor_from_tensor_list,
)
from flag_gems.ops.nested_tensor_size import _nested_tensor_size, nested_tensor_size
from flag_gems.ops.nested_tensor_softmax_with_shape import (
    _nested_tensor_softmax_with_shape,
    nested_tensor_softmax_with_shape,
)
from flag_gems.ops.nested_tensor_storage_offsets import nested_tensor_storage_offsets
from flag_gems.ops.nested_tensor_strides import (
    _nested_tensor_strides,
    nested_tensor_strides,
)
from flag_gems.ops.nested_to_padded_tensor import nested_to_padded_tensor
from flag_gems.ops.nested_view_from_buffer import (
    _nested_view_from_buffer,
    nested_view_from_buffer,
)
from flag_gems.ops.nested_view_from_buffer_backward import (  # noqa: F401
    _nested_view_from_buffer_backward,
    nested_view_from_buffer_backward,
)
from flag_gems.ops.nested_view_from_jagged import (
    _nested_view_from_jagged,
    nested_view_from_jagged,
)
from flag_gems.ops.new_full import new_full
from flag_gems.ops.new_ones import new_ones
from flag_gems.ops.new_zeros import new_zeros, new_zeros_out
from flag_gems.ops.new_zeros_with_same_feature_meta import (
    _new_zeros_with_same_feature_meta,
    new_zeros_with_same_feature_meta,
)
from flag_gems.ops.nextafter import nextafter, nextafter_
from flag_gems.ops.nll_loss2d import nll_loss2d
from flag_gems.ops.nll_loss_nd import nll_loss_nd_backward, nll_loss_nd_forward
from flag_gems.ops.nllloss import (
    nll_loss2d_backward,
    nll_loss2d_forward,
    nll_loss_backward,
    nll_loss_forward,
)
from flag_gems.ops.nnpack_spatial_convolution import nnpack_spatial_convolution
from flag_gems.ops.nnz import _nnz, nnz
from flag_gems.ops.nonzero import nonzero
from flag_gems.ops.nonzero_numpy import nonzero_numpy
from flag_gems.ops.nonzero_static import nonzero_static, nonzero_static_out
from flag_gems.ops.norm import norm, norm_scalar, norm_scalaropt_dim
from flag_gems.ops.norm_except_dim import norm_except_dim
from flag_gems.ops.normal import (
    normal_,
    normal_float_tensor,
    normal_tensor_float,
    normal_tensor_tensor,
)
from flag_gems.ops.normal_functional import normal_functional
from flag_gems.ops.not_equal import not_equal, not_equal_scalar
from flag_gems.ops.not_equal_ import not_equal_, not_equal_scalar_  # noqa: F401
from flag_gems.ops.nuclear_norm import nuclear_norm
from flag_gems.ops.numpy_T import numpy_T
from flag_gems.ops.one_hot import one_hot
from flag_gems.ops.ones import ones
from flag_gems.ops.ones_like import ones_like
from flag_gems.ops.or_scalar import or_scalar
from flag_gems.ops.or_tensor import or_tensor
from flag_gems.ops.orgqr import orgqr, orgqr_out
from flag_gems.ops.ormqr import ormqr
from flag_gems.ops.pack_padded_sequence import (
    _pack_padded_sequence,
    pack_padded_sequence,
)
from flag_gems.ops.pad import constant_pad_nd, pad
from flag_gems.ops.pad_circular import _pad_circular, pad_circular
from flag_gems.ops.pad_enum import _pad_enum, pad_enum
from flag_gems.ops.pad_packed_sequence import _pad_packed_sequence, pad_packed_sequence
from flag_gems.ops.pad_sequence import pad_sequence
from flag_gems.ops.padded_dense_to_jagged_forward import _padded_dense_to_jagged_forward
from flag_gems.ops.pairwise_distance import pairwise_distance
from flag_gems.ops.pdist import pdist, pdist_backward
from flag_gems.ops.permute_copy import permute_copy
from flag_gems.ops.philox_normal_ import _philox_normal_, philox_normal_
from flag_gems.ops.pin_memory import pin_memory
from flag_gems.ops.pinverse import pinverse
from flag_gems.ops.pixel_shuffle import pixel_shuffle
from flag_gems.ops.pixel_unshuffle import pixel_unshuffle, pixel_unshuffle_out
from flag_gems.ops.poisson import poisson
from flag_gems.ops.poisson_nll_loss import poisson_nll_loss
from flag_gems.ops.polar import polar, polar_backward
from flag_gems.ops.polygamma import polygamma, polygamma_, polygamma_out
from flag_gems.ops.pow import (
    pow_scalar,
    pow_tensor_scalar,
    pow_tensor_scalar_,
    pow_tensor_tensor,
    pow_tensor_tensor_,
)
from flag_gems.ops.prelu import prelu
from flag_gems.ops.prod import prod, prod_dim
from flag_gems.ops.put import put, put_backward, put_out
from flag_gems.ops.put_ import put_
from flag_gems.ops.quantile import quantile
from flag_gems.ops.quantize_per_channel import (
    quantize_per_channel,
    quantize_per_channel_out,
)
from flag_gems.ops.quantize_per_tensor import (
    quantize_per_tensor,
    quantize_per_tensor_out,
)
from flag_gems.ops.quantized_batch_norm import (
    quantized_batch_norm,
    quantized_batch_norm_out,
)
from flag_gems.ops.quantized_gru import (  # noqa: F401
    quantized_gru_data,
    quantized_gru_impl,
    quantized_gru_input,
)
from flag_gems.ops.quantized_lstm import quantized_lstm
from flag_gems.ops.quantized_max_pool1d import (
    quantized_max_pool1d,
    quantized_max_pool1d_out,
)
from flag_gems.ops.quantized_max_pool2d import (
    quantized_max_pool2d,
    quantized_max_pool2d_out,
)
from flag_gems.ops.quantized_max_pool3d import (
    quantized_max_pool3d,
    quantized_max_pool3d_out,
)
from flag_gems.ops.rad2deg import rad2deg, rad2deg_, rad2deg_backward
from flag_gems.ops.rand import rand
from flag_gems.ops.rand_like import rand_like
from flag_gems.ops.randint import randint
from flag_gems.ops.randint_like import randint_like
from flag_gems.ops.randn import randn
from flag_gems.ops.randn_like import randn_like
from flag_gems.ops.random_ import random_, random_from_, random_to_
from flag_gems.ops.random_backward_ import random_backward_
from flag_gems.ops.randperm import randperm
from flag_gems.ops.range import range
from flag_gems.ops.ravel import ravel
from flag_gems.ops.real import real, real_conjugate, real_device  # noqa: F401
from flag_gems.ops.reciprocal import (  # noqa: F401
    reciprocal,
    reciprocal_,
    reciprocal_backward,
)
from flag_gems.ops.reflection_pad1d import reflection_pad1d, reflection_pad1d_out
from flag_gems.ops.reflection_pad1d_backward import reflection_pad1d_backward
from flag_gems.ops.reflection_pad2d import reflection_pad2d, reflection_pad2d_out
from flag_gems.ops.reflection_pad2d_backward import reflection_pad2d_backward
from flag_gems.ops.reflection_pad3d import (  # noqa: F401
    reflection_pad3d,
    reflection_pad3d_out,
)
from flag_gems.ops.reflection_pad3d_backward import reflection_pad3d_backward
from flag_gems.ops.relu import relu, relu_, relu_backward
from flag_gems.ops.relu6 import relu6
from flag_gems.ops.relu6_ import relu6_
from flag_gems.ops.remainder import remainder, remainder_, remainder_backward
from flag_gems.ops.renorm import renorm, renorm_backward
from flag_gems.ops.renorm_ import renorm_
from flag_gems.ops.repeat import repeat, repeat_backward
from flag_gems.ops.repeat_interleave import (
    repeat_interleave_self_int,
    repeat_interleave_self_tensor,
    repeat_interleave_tensor,
)
from flag_gems.ops.replication_pad1d import replication_pad1d, replication_pad1d_out
from flag_gems.ops.replication_pad1d_backward import replication_pad1d_backward
from flag_gems.ops.replication_pad2d import replication_pad2d, replication_pad2d_out
from flag_gems.ops.replication_pad2d_backward import (
    replication_pad2d_backward,
    replication_pad2d_backward_grad_input,
)
from flag_gems.ops.replication_pad3d import replication_pad3d
from flag_gems.ops.replication_pad3d_backward import replication_pad3d_backward
from flag_gems.ops.reshape_as import reshape_as
from flag_gems.ops.resize import resize, resize_
from flag_gems.ops.resize_as import resize_as, resize_as_
from flag_gems.ops.resize_as_sparse_ import resize_as_sparse_
from flag_gems.ops.resize_output import _resize_output, resize_output
from flag_gems.ops.resize_output_ import _resize_output_, resize_output_
from flag_gems.ops.resolve_conj import resolve_conj
from flag_gems.ops.resolve_neg import resolve_neg
from flag_gems.ops.rms_norm import (  # noqa: F401
    rms_norm,
    rms_norm_backward,
    rms_norm_forward,
)
from flag_gems.ops.rms_norm_w8a16_fp8 import rms_norm_w8a16_fp8  # noqa: F401
from flag_gems.ops.rnn_relu import rnn_relu
from flag_gems.ops.rnn_relu_cell import rnn_relu_cell
from flag_gems.ops.rnn_tanh import rnn_tanh, rnn_tanh_data
from flag_gems.ops.rnn_tanh_cell import rnn_tanh_cell
from flag_gems.ops.roll import roll, roll_backward
from flag_gems.ops.rot90 import rot90, rot90_backward
from flag_gems.ops.round import round, round_, round_backward, round_out
from flag_gems.ops.row_indices_copy import row_indices_copy, row_indices_copy_out
from flag_gems.ops.row_stack import row_stack, row_stack_out
from flag_gems.ops.rowwise_prune import _rowwise_prune, rowwise_prune
from flag_gems.ops.rrelu import rrelu
from flag_gems.ops.rrelu_ import rrelu_
from flag_gems.ops.rrelu_with_noise import rrelu_with_noise, rrelu_with_noise_
from flag_gems.ops.rrelu_with_noise_backward import rrelu_with_noise_backward
from flag_gems.ops.rrelu_with_noise_functional import rrelu_with_noise_functional
from flag_gems.ops.rsqrt import rsqrt, rsqrt_, rsqrt_backward
from flag_gems.ops.rsub import rsub_backward, rsub_scalar, rsub_tensor
from flag_gems.ops.sample_dirichlet import _sample_dirichlet, sample_dirichlet
from flag_gems.ops.scalar_tensor import scalar_tensor
from flag_gems.ops.scaled_dot_product_attention_math import (
    _scaled_dot_product_attention_math,
    scaled_dot_product_attention_math,
)
from flag_gems.ops.scaled_dot_product_attention_math_for_mps import (
    _scaled_dot_product_attention_math_for_mps,
    scaled_dot_product_attention_math_for_mps,
)
from flag_gems.ops.scaled_dot_product_cudnn_attention import (
    _scaled_dot_product_cudnn_attention,
    scaled_dot_product_cudnn_attention,
)
from flag_gems.ops.scaled_dot_product_efficient_attention import (
    _scaled_dot_product_efficient_attention,
    scaled_dot_product_efficient_attention,
)
from flag_gems.ops.scaled_dot_product_fused_attention_overrideable import (
    _scaled_dot_product_fused_attention_overrideable,
    scaled_dot_product_fused_attention_overrideable,
)
from flag_gems.ops.scaled_grouped_mm import scaled_grouped_mm
from flag_gems.ops.scaled_grouped_mm_v2 import (
    _scaled_grouped_mm_v2,
    scaled_grouped_mm_v2,
)
from flag_gems.ops.scaled_mm import scaled_mm, scaled_mm_out
from flag_gems.ops.scaled_softmax import scaled_softmax_backward, scaled_softmax_forward
from flag_gems.ops.scatter import scatter, scatter_, scatter_backward
from flag_gems.ops.scatter_add import scatter_add, scatter_add_, scatter_add_backward
from flag_gems.ops.scatter_reduce import (
    scatter_reduce,
    scatter_reduce_,
    scatter_reduce_backward,
    scatter_reduce_out,
)
from flag_gems.ops.searchsorted import (
    searchsorted,
    searchsorted_out,
    searchsorted_scalar,
    searchsorted_scalar_out,
)
from flag_gems.ops.segment_reduce import (
    _segment_reduce_backward,
    _segment_reduce_backward_out,
    segment_reduce,
    segment_reduce_out,
)
from flag_gems.ops.select_backward import select_backward
from flag_gems.ops.select_copy import select_copy
from flag_gems.ops.select_scatter import select_scatter, select_scatter_backward
from flag_gems.ops.selu import selu
from flag_gems.ops.selu_ import selu_
from flag_gems.ops.set_ import (
    set_default,
    set_source_tensor,
    set_source_tensor_storage_offset,
)
from flag_gems.ops.sgn import sgn, sgn_backward, sgn_out
from flag_gems.ops.sgn_ import sgn_
from flag_gems.ops.shape_as_tensor import shape_as_tensor
from flag_gems.ops.sigmoid import sigmoid, sigmoid_, sigmoid_backward
from flag_gems.ops.sign import sign, sign_, sign_backward, sign_out
from flag_gems.ops.signbit import signbit, signbit_out
from flag_gems.ops.silu import silu, silu_, silu_backward, silu_backward_out
from flag_gems.ops.sin import sin, sin_, sin_backward
from flag_gems.ops.sinc import sinc, sinc_, sinc_backward
from flag_gems.ops.sinh import sinh, sinh_, sinh_backward
from flag_gems.ops.slice_backward import slice_backward
from flag_gems.ops.slice_copy import slice_copy, slice_copy_out
from flag_gems.ops.slice_scatter import slice_scatter, slice_scatter_backward
from flag_gems.ops.slogdet import slogdet
from flag_gems.ops.slow_conv2d_backward import _slow_conv2d_backward
from flag_gems.ops.slow_conv2d_backward import (
    _slow_conv2d_backward as slow_conv2d_forward_backward,
)
from flag_gems.ops.slow_conv2d_backward import slow_conv2d_backward
from flag_gems.ops.slow_conv2d_forward import _slow_conv2d_forward, slow_conv2d_forward
from flag_gems.ops.slow_conv_dilated2d import (
    slow_conv_dilated2d,
    slow_conv_dilated2d_out,
)
from flag_gems.ops.slow_conv_dilated2d_backward import slow_conv_dilated2d_backward
from flag_gems.ops.slow_conv_dilated3d import (
    slow_conv_dilated3d,
    slow_conv_dilated3d_out,
)
from flag_gems.ops.slow_conv_dilated3d_backward import slow_conv_dilated3d_backward
from flag_gems.ops.slow_conv_transpose2d import slow_conv_transpose2d
from flag_gems.ops.slow_conv_transpose2d_backward import slow_conv_transpose2d_backward
from flag_gems.ops.slow_conv_transpose3d import slow_conv_transpose3d
from flag_gems.ops.slow_conv_transpose3d_backward import slow_conv_transpose3d_backward
from flag_gems.ops.smm import smm
from flag_gems.ops.smooth_l1_loss import (
    smooth_l1_loss,
    smooth_l1_loss_backward,
    smooth_l1_loss_out,
)
from flag_gems.ops.sobol_engine_ff_ import _sobol_engine_ff_, sobol_engine_ff_
from flag_gems.ops.sobol_engine_initialize_state_ import (
    _sobol_engine_initialize_state_,
    sobol_engine_initialize_state_,
)
from flag_gems.ops.soft_margin_loss import (  # noqa: F401
    soft_margin_loss,
    soft_margin_loss_out,
)
from flag_gems.ops.soft_margin_loss_backward import soft_margin_loss_backward
from flag_gems.ops.softmax import (
    softmax,
    softmax_backward,
    softmax_backward_out,
    softmax_out,
)
from flag_gems.ops.softplus import softplus, softplus_backward, softplus_backward_out
from flag_gems.ops.softshrink import softshrink, softshrink_out
from flag_gems.ops.softshrink_backward import (
    softshrink_backward,
    softshrink_backward_out,
)
from flag_gems.ops.sort import sort, sort_backward, sort_stable
from flag_gems.ops.sparse_addmm import (
    _sparse_addmm,
    _sparse_addmm_out,
    sparse_addmm,
    sparse_addmm_out,
)
from flag_gems.ops.sparse_broadcast_to import sparse_broadcast_to
from flag_gems.ops.sparse_broadcast_to_copy import sparse_broadcast_to_copy
from flag_gems.ops.sparse_bsc_tensor import sparse_bsc_tensor
from flag_gems.ops.sparse_bsc_tensor_unsafe import sparse_bsc_tensor_unsafe
from flag_gems.ops.sparse_bsr_tensor import sparse_bsr_tensor
from flag_gems.ops.sparse_bsr_tensor_unsafe import sparse_bsr_tensor_unsafe
from flag_gems.ops.sparse_compressed_tensor import sparse_compressed_tensor
from flag_gems.ops.sparse_compressed_tensor_unsafe import (
    sparse_compressed_tensor_unsafe,
)
from flag_gems.ops.sparse_compressed_tensor_with_dims import (
    sparse_compressed_tensor_with_dims,
)
from flag_gems.ops.sparse_coo_tensor import sparse_coo_tensor
from flag_gems.ops.sparse_coo_tensor_unsafe import sparse_coo_tensor_unsafe
from flag_gems.ops.sparse_coo_tensor_with_dims import (
    sparse_coo_tensor_with_dims,
    sparse_coo_tensor_with_dims_out,
)
from flag_gems.ops.sparse_coo_tensor_with_dims_and_tensors import (
    sparse_coo_tensor_with_dims_and_tensors,
    sparse_coo_tensor_with_dims_and_tensors_backward,
    sparse_coo_tensor_with_dims_and_tensors_out,
)
from flag_gems.ops.sparse_csc_tensor import sparse_csc_tensor
from flag_gems.ops.sparse_csc_tensor_unsafe import sparse_csc_tensor_unsafe
from flag_gems.ops.sparse_csr_prod import sparse_csr_prod, sparse_csr_prod_out
from flag_gems.ops.sparse_csr_sum import sparse_csr_sum, sparse_csr_sum_out
from flag_gems.ops.sparse_csr_tensor import sparse_csr_tensor
from flag_gems.ops.sparse_csr_tensor_unsafe import sparse_csr_tensor_unsafe
from flag_gems.ops.sparse_dim import sparse_dim
from flag_gems.ops.sparse_mask import sparse_mask, sparse_mask_out
from flag_gems.ops.sparse_mask_projection import (
    _sparse_mask_projection,
    _sparse_mask_projection_out,
    sparse_mask_projection,
)
from flag_gems.ops.sparse_mm import _sparse_mm, sparse_mm
from flag_gems.ops.sparse_mm_reduce_impl import (
    _sparse_mm_reduce_impl,
    sparse_mm_reduce_impl,
)
from flag_gems.ops.sparse_mm_reduce_impl_backward import (
    _sparse_mm_reduce_impl_backward,
    sparse_mm_reduce_impl_backward,
)
from flag_gems.ops.sparse_resize_ import sparse_resize_
from flag_gems.ops.sparse_resize_and_clear_ import sparse_resize_and_clear_
from flag_gems.ops.sparse_sampled_addmm import (
    sparse_sampled_addmm,
    sparse_sampled_addmm_out,
)
from flag_gems.ops.sparse_semi_structured_addmm import (
    _sparse_semi_structured_addmm,
    sparse_semi_structured_addmm,
)
from flag_gems.ops.sparse_semi_structured_apply_dense import (
    _sparse_semi_structured_apply_dense,
    sparse_semi_structured_apply_dense,
)
from flag_gems.ops.sparse_semi_structured_linear import (
    _sparse_semi_structured_linear,
    sparse_semi_structured_linear,
)
from flag_gems.ops.sparse_semi_structured_mm import (
    _sparse_semi_structured_mm,
    sparse_semi_structured_mm,
)
from flag_gems.ops.sparse_semi_structured_tile import (
    _sparse_semi_structured_tile,
    sparse_semi_structured_tile,
)
from flag_gems.ops.sparse_softmax_backward_data import (
    _sparse_softmax_backward_data,
    _sparse_softmax_backward_data_out,
    sparse_softmax_backward_data,
)
from flag_gems.ops.sparse_sparse_matmul import (
    _sparse_sparse_matmul,
    _sparse_sparse_matmul_out,
    sparse_sparse_matmul,
    sparse_sparse_matmul_backward,
)
from flag_gems.ops.sparse_sum import (
    _sparse_sum,
    _sparse_sum_dim,
    _sparse_sum_dim_dtype,
    _sparse_sum_dim_out,
    _sparse_sum_dtype,
    sparse_sum,
)
from flag_gems.ops.sparse_sum_backward import (
    _sparse_sum_backward,
    _sparse_sum_backward_out,
    sparse_sum_backward,
)
from flag_gems.ops.spdiags import spdiags
from flag_gems.ops.special_airy_ai import special_airy_ai, special_airy_ai_out
from flag_gems.ops.special_bessel_j0 import special_bessel_j0
from flag_gems.ops.special_bessel_j1 import special_bessel_j1
from flag_gems.ops.special_bessel_y0 import special_bessel_y0
from flag_gems.ops.special_bessel_y1 import special_bessel_y1
from flag_gems.ops.special_chebyshev_polynomial_t import (
    special_chebyshev_polynomial_t,
    special_chebyshev_polynomial_t_out,
)
from flag_gems.ops.special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from flag_gems.ops.special_chebyshev_polynomial_v import special_chebyshev_polynomial_v
from flag_gems.ops.special_chebyshev_polynomial_w import (
    special_chebyshev_polynomial_w,
    special_chebyshev_polynomial_w_out,
)
from flag_gems.ops.special_digamma import special_digamma
from flag_gems.ops.special_entr import special_entr
from flag_gems.ops.special_erf import special_erf
from flag_gems.ops.special_erfc import erfc, erfc_, special_erfc
from flag_gems.ops.special_erfcx import special_erfcx
from flag_gems.ops.special_erfinv import (
    special_erfinv,
    special_erfinv_,
    special_erfinv_out,
)
from flag_gems.ops.special_exp2 import special_exp2
from flag_gems.ops.special_expit import special_expit
from flag_gems.ops.special_expm1 import special_expm1
from flag_gems.ops.special_gammainc import special_gammainc
from flag_gems.ops.special_gammaincc import special_gammaincc
from flag_gems.ops.special_gammaln import special_gammaln, special_gammaln_out
from flag_gems.ops.special_hermite_polynomial_h import special_hermite_polynomial_h
from flag_gems.ops.special_hermite_polynomial_he import special_hermite_polynomial_he
from flag_gems.ops.special_i0 import special_i0, special_i0_out
from flag_gems.ops.special_i0e import special_i0e, special_i0e_out
from flag_gems.ops.special_i1 import special_i1, special_i1_out
from flag_gems.ops.special_i1e import special_i1e, special_i1e_backward, special_i1e_out
from flag_gems.ops.special_laguerre_polynomial_l import (
    special_laguerre_polynomial_l,
    special_laguerre_polynomial_l_out,
)
from flag_gems.ops.special_legendre_polynomial_p import special_legendre_polynomial_p
from flag_gems.ops.special_log1p import special_log1p, special_log1p_out
from flag_gems.ops.special_log_ndtr import special_log_ndtr
from flag_gems.ops.special_log_softmax import special_log_softmax
from flag_gems.ops.special_logit import special_logit, special_logit_out
from flag_gems.ops.special_logsumexp import special_logsumexp
from flag_gems.ops.special_modified_bessel_i0 import (
    special_modified_bessel_i0,
    special_modified_bessel_i0_out,
)
from flag_gems.ops.special_modified_bessel_i1 import (
    special_modified_bessel_i1,
    special_modified_bessel_i1_out,
)
from flag_gems.ops.special_modified_bessel_k0 import (
    special_modified_bessel_k0,
    special_modified_bessel_k0_out,
)
from flag_gems.ops.special_modified_bessel_k1 import (
    special_modified_bessel_k1,
    special_modified_bessel_k1_out,
)
from flag_gems.ops.special_multigammaln import special_multigammaln
from flag_gems.ops.special_ndtr import special_ndtr
from flag_gems.ops.special_ndtri import special_ndtri
from flag_gems.ops.special_psi import special_psi, special_psi_out
from flag_gems.ops.special_round import special_round, special_round_out
from flag_gems.ops.special_scaled_modified_bessel_k0 import (
    special_scaled_modified_bessel_k0,
    special_scaled_modified_bessel_k0_out,
)
from flag_gems.ops.special_scaled_modified_bessel_k1 import (
    special_scaled_modified_bessel_k1,
    special_scaled_modified_bessel_k1_out,
)
from flag_gems.ops.special_shifted_chebyshev_polynomial_t import (
    special_shifted_chebyshev_polynomial_t,
)
from flag_gems.ops.special_shifted_chebyshev_polynomial_u import (
    special_shifted_chebyshev_polynomial_u,
    special_shifted_chebyshev_polynomial_u_,
)
from flag_gems.ops.special_shifted_chebyshev_polynomial_v import (
    special_shifted_chebyshev_polynomial_v,
)
from flag_gems.ops.special_shifted_chebyshev_polynomial_w import (
    special_shifted_chebyshev_polynomial_w,
)
from flag_gems.ops.special_sinc import special_sinc
from flag_gems.ops.special_softmax import special_softmax
from flag_gems.ops.special_spherical_bessel_j0 import special_spherical_bessel_j0
from flag_gems.ops.special_xlog1py import special_xlog1py
from flag_gems.ops.special_xlogy import special_xlogy, special_xlogy_
from flag_gems.ops.special_zeta import (
    special_zeta,
    special_zeta_out,
    special_zeta_scalar_tensor,
    special_zeta_scalar_tensor_out,
    special_zeta_tensor_scalar,
    special_zeta_tensor_scalar_out,
)
from flag_gems.ops.split_copy import split_copy
from flag_gems.ops.split_with_sizes_copy import split_with_sizes_copy
from flag_gems.ops.sqrt import sqrt, sqrt_, sqrt_backward
from flag_gems.ops.square import square, square_, square_out
from flag_gems.ops.squeeze import squeeze
from flag_gems.ops.squeeze_ import squeeze_, squeeze__dim, squeeze__dims
from flag_gems.ops.squeeze_copy import squeeze_copy
from flag_gems.ops.sspaddmm import sspaddmm, sspaddmm_out
from flag_gems.ops.stack import stack
from flag_gems.ops.std import std, std_backward
from flag_gems.ops.std_mean import (
    std_mean,
    std_mean_correction,
    std_mean_correction_names,
    std_mean_correction_out,
    std_mean_dim,
    std_mean_names_dim,
)
from flag_gems.ops.stft import stft, stft_center
from flag_gems.ops.sub import sub, sub_, sub_backward
from flag_gems.ops.subtract_ import subtract, subtract_
from flag_gems.ops.sum import sum, sum_dim, sum_dim_out, sum_out
from flag_gems.ops.sum_to_size import sum_to_size
from flag_gems.ops.svd import svd
from flag_gems.ops.swapaxes import swapaxes
from flag_gems.ops.swapaxes_ import swapaxes_
from flag_gems.ops.swapdims import swapdims
from flag_gems.ops.swapdims_ import swapdims_
from flag_gems.ops.sym_size import sym_size, sym_size_int
from flag_gems.ops.t_copy import t_copy, t_copy_out
from flag_gems.ops.take import take, take_out
from flag_gems.ops.take_along_dim import take_along_dim, take_along_dim_out
from flag_gems.ops.tan import tan, tan_
from flag_gems.ops.tanh import tanh, tanh_, tanh_backward
from flag_gems.ops.te_rmsnorm import te_rmsnorm_bwd, te_rmsnorm_fwd
from flag_gems.ops.tensordot import tensordot, tensordot_out
from flag_gems.ops.thnn_conv2d import thnn_conv2d
from flag_gems.ops.thnn_differentiable_gru_cell_backward import (
    _thnn_differentiable_gru_cell_backward,
    thnn_differentiable_gru_cell_backward,
)
from flag_gems.ops.thnn_differentiable_lstm_cell_backward import (
    _thnn_differentiable_lstm_cell_backward,
)
from flag_gems.ops.thnn_fused_gru_cell import (
    _thnn_fused_gru_cell,
    _thnn_fused_gru_cell_out,
    thnn_fused_gru_cell,
    thnn_fused_gru_cell_out,
)
from flag_gems.ops.thnn_fused_gru_cell_backward import (
    _thnn_fused_gru_cell_backward,
    _thnn_fused_gru_cell_backward_out,
)
from flag_gems.ops.thnn_fused_lstm_cell_backward import (
    _thnn_fused_lstm_cell_backward,
    thnn_fused_lstm_cell_backward,
)
from flag_gems.ops.threshold import threshold, threshold_backward, threshold_backward_
from flag_gems.ops.threshold_ import threshold_
from flag_gems.ops.tile import tile
from flag_gems.ops.to import to_copy, to_copy_backward
from flag_gems.ops.to_dense_backward import to_dense_backward
from flag_gems.ops.to_sparse_backward import to_sparse_backward
from flag_gems.ops.to_sparse_semi_structured import to_sparse_semi_structured
from flag_gems.ops.topk import topk
from flag_gems.ops.topk_backward import topk_backward
from flag_gems.ops.topk_w8a16_fp8 import topk_w8a16_fp8  # noqa: F401
from flag_gems.ops.trace import trace
from flag_gems.ops.trace_backward import trace_backward
from flag_gems.ops.transpose_ import transpose_
from flag_gems.ops.transpose_copy import transpose_copy
from flag_gems.ops.trapezoid import trapezoid_x
from flag_gems.ops.trapz import trapz
from flag_gems.ops.triangular_indices import tril_indices, triu_indices
from flag_gems.ops.triangular_solve import triangular_solve, triangular_solve_out
from flag_gems.ops.triangular_solve_backward import triangular_solve_backward
from flag_gems.ops.tril import tril, tril_, tril_out
from flag_gems.ops.tril_backward import tril_backward
from flag_gems.ops.trilinear import _trilinear, _trilinear_out, trilinear_backward
from flag_gems.ops.triplet_margin_loss import triplet_margin_loss
from flag_gems.ops.triu import triu, triu_
from flag_gems.ops.triu_backward import triu_backward
from flag_gems.ops.true_divide import true_divide, true_divide_tensor
from flag_gems.ops.true_divide_ import true_divide_, true_divide_tensor_
from flag_gems.ops.trunc_ import trunc, trunc_
from flag_gems.ops.trunc_backward import trunc_backward
from flag_gems.ops.unbind_copy import unbind_copy
from flag_gems.ops.underscore_sobol_engine_draw import underscore_sobol_engine_draw
from flag_gems.ops.unflatten_dense_tensors import unflatten_dense_tensors
from flag_gems.ops.unfold_backward import unfold_backward
from flag_gems.ops.unfold_copy import unfold_copy
from flag_gems.ops.uniform import uniform, uniform_
from flag_gems.ops.uniform_backward import uniform_backward
from flag_gems.ops.unique import _unique2
from flag_gems.ops.unique_consecutive import unique_consecutive
from flag_gems.ops.unique_dim import unique_dim
from flag_gems.ops.unique_dim_consecutive import unique_dim_consecutive
from flag_gems.ops.unsafe_index import unsafe_index, unsafe_index_backward
from flag_gems.ops.unsafe_index_put import unsafe_index_put, unsafe_index_put_backward
from flag_gems.ops.unsafe_masked_index_put_accumulate import (
    _unsafe_masked_index_put_accumulate,
    unsafe_masked_index_put_accumulate,
    unsafe_masked_index_put_accumulate_backward,
)
from flag_gems.ops.unsafe_view import unsafe_view, unsafe_view_backward
from flag_gems.ops.upsample_bicubic2d import upsample_bicubic2d
from flag_gems.ops.upsample_bicubic2d_aa import _upsample_bicubic2d_aa
from flag_gems.ops.upsample_bicubic2d_aa_backward import _upsample_bicubic2d_aa_backward
from flag_gems.ops.upsample_bicubic2d_backward import (
    upsample_bicubic2d_backward,
    upsample_bicubic2d_backward_grad_input,
)
from flag_gems.ops.upsample_bilinear2d import upsample_bilinear2d
from flag_gems.ops.upsample_bilinear2d_aa import (
    _upsample_bilinear2d_aa,
    upsample_bilinear2d_aa,
)
from flag_gems.ops.upsample_bilinear2d_aa_backward import (
    _upsample_bilinear2d_aa_backward,
    upsample_bilinear2d_aa_backward,
)
from flag_gems.ops.upsample_bilinear2d_backward import (
    upsample_bilinear2d_backward,
    upsample_bilinear2d_backward_grad_input,
)
from flag_gems.ops.upsample_lanczos2d_aa import (
    _upsample_lanczos2d_aa,
    _upsample_lanczos2d_aa_out,
    _upsample_lanczos2d_aa_vec,
)
from flag_gems.ops.upsample_linear1d import upsample_linear1d
from flag_gems.ops.upsample_linear1d_backward import upsample_linear1d_backward
from flag_gems.ops.upsample_nearest1d import upsample_nearest1d
from flag_gems.ops.upsample_nearest1d_backward import (
    upsample_nearest1d_backward,
    upsample_nearest1d_backward_grad_input,
)
from flag_gems.ops.upsample_nearest2d import upsample_nearest2d
from flag_gems.ops.upsample_nearest2d_backward import (
    upsample_nearest2d_backward,
    upsample_nearest2d_backward_grad_input,
)
from flag_gems.ops.upsample_nearest3d import upsample_nearest3d
from flag_gems.ops.upsample_nearest3d_backward import (
    upsample_nearest3d_backward,
    upsample_nearest3d_backward_grad_input,
)
from flag_gems.ops.upsample_nearest_exact1d_backward import (
    _upsample_nearest_exact1d_backward,
    _upsample_nearest_exact1d_backward_grad_input,
    upsample_nearest_exact1d_backward,
    upsample_nearest_exact1d_backward_grad_input,
)
from flag_gems.ops.upsample_nearest_exact2d import (
    _upsample_nearest_exact2d,
    upsample_nearest_exact2d,
)
from flag_gems.ops.upsample_nearest_exact3d import (
    _upsample_nearest_exact3d,
    upsample_nearest_exact3d,
)
from flag_gems.ops.upsample_nearest_exact3d_backward import (
    _upsample_nearest_exact3d_backward,
    _upsample_nearest_exact3d_backward_grad_input,
    upsample_nearest_exact3d_backward,
)
from flag_gems.ops.upsample_trilinear3d import upsample_trilinear3d
from flag_gems.ops.upsample_trilinear3d_backward import upsample_trilinear3d_backward
from flag_gems.ops.validate_compressed_sparse_indices import (
    _validate_compressed_sparse_indices,
    validate_compressed_sparse_indices,
)
from flag_gems.ops.validate_sparse_bsc_tensor_args import (
    _validate_sparse_bsc_tensor_args,
    validate_sparse_bsc_tensor_args,
)
from flag_gems.ops.validate_sparse_bsr_tensor_args import (
    _validate_sparse_bsr_tensor_args,
    validate_sparse_bsr_tensor_args,
)
from flag_gems.ops.validate_sparse_compressed_tensor_args import (
    _validate_sparse_compressed_tensor_args,
    validate_sparse_compressed_tensor_args,
)
from flag_gems.ops.validate_sparse_coo_tensor_args import (
    _validate_sparse_coo_tensor_args,
    validate_sparse_coo_tensor_args,
)
from flag_gems.ops.validate_sparse_csc_tensor_args import (
    _validate_sparse_csc_tensor_args,
    validate_sparse_csc_tensor_args,
)
from flag_gems.ops.value_selecting_reduction_backward import (
    value_selecting_reduction_backward,
)
from flag_gems.ops.values import _values as values
from flag_gems.ops.values_backward import values_backward
from flag_gems.ops.values_coo import values_coo
from flag_gems.ops.values_copy import values_copy, values_copy_out
from flag_gems.ops.vander import vander
from flag_gems.ops.var import var, var_correction, var_dim
from flag_gems.ops.var_mean import var_mean
from flag_gems.ops.var_mean_backward import var_mean_backward
from flag_gems.ops.vdot import vdot
from flag_gems.ops.vdot_backward import vdot_backward
from flag_gems.ops.vector_norm import (
    linalg_vector_norm,
    linalg_vector_norm_backward,
    vector_norm,
)
from flag_gems.ops.version import version
from flag_gems.ops.view_as_complex_copy import view_as_complex_copy
from flag_gems.ops.view_as_real_copy import view_as_real_copy
from flag_gems.ops.view_copy import view_copy
from flag_gems.ops.vstack import vstack
from flag_gems.ops.weight_int4pack_mm import weight_int4pack_mm
from flag_gems.ops.weight_int4pack_mm_with_scales_and_zeros import (
    _weight_int4pack_mm_with_scales_and_zeros,
    weight_int4pack_mm_with_scales_and_zeros,
)
from flag_gems.ops.weight_int8pack_mm import weight_int8pack_mm
from flag_gems.ops.weightnorm import (
    weight_norm_interface,
    weight_norm_interface_backward,
)
from flag_gems.ops.where import (  # noqa: F401
    where_scalar_other,
    where_scalar_self,
    where_self,
    where_self_out,
)
from flag_gems.ops.where_backward import where_backward
from flag_gems.ops.wrapped_linear_prepack import unpack_linear_weight  # noqa: F401
from flag_gems.ops.wrapped_linear_prepack import (
    _wrapped_linear_prepack,
    wrapped_linear_prepack,
)
from flag_gems.ops.wrapped_quantized_linear_prepacked import (
    _wrapped_quantized_linear_prepacked,
    wrapped_quantized_linear_prepacked,
)
from flag_gems.ops.xlogy import (
    xlogy,
    xlogy_out,
    xlogy_scalar_tensor,
    xlogy_scalar_tensor_out,
    xlogy_tensor_scalar,
    xlogy_tensor_scalar_out,
)
from flag_gems.ops.xlogy_ import xlogy_, xlogy_tensor_scalar_
from flag_gems.ops.xlogy_backward import xlogy_backward
from flag_gems.ops.zero import zero, zero_out
from flag_gems.ops.zero_backward import zero_backward
from flag_gems.ops.zeros import zero_, zeros
from flag_gems.ops.zeros_like import zeros_like

# Keep the operator IDs and the ATen overload names bound to the same kernels.
# Public aliases: the conf/operators.yaml ids compute_linear_combination{,_out}
# require same-named __all__ exports once their operator is touched by a PR
# (tools/ci_checks/check_exported_symbols.py).
compute_linear_combination = _compute_linear_combination
compute_linear_combination_out = _compute_linear_combination_out
foreach_acos = _foreach_acos
foreach_add_tensor = _foreach_add_Tensor
foreach_add_tensor_ = _foreach_add__Tensor
foreach_addcdiv_tensor = _foreach_addcdiv_Tensor
foreach_addcmul_tensor = _foreach_addcmul_Tensor
foreach_addcmul_tensor_ = _foreach_addcmul__Tensor
foreach_asin = _foreach_asin
foreach_ceil_ = _foreach_ceil_
foreach_erfc = _foreach_erfc
foreach_erfc_ = _foreach_erfc_
foreach_lgamma = _foreach_lgamma
foreach_lgamma_ = _foreach_lgamma_
foreach_log_ = _foreach_log_
foreach_sign = _foreach_sign
foreach_zero = _foreach_zero
foreach_zero_ = _foreach_zero_
fused_adamw_ = _fused_adamw_
fused_adamw__tensor_lr = _fused_adamw__tensor_lr
fused_sgd_ = _fused_sgd_

__all__ = [
    "__iand___scalar",
    "__iand___tensor",
    "__ilshift__",
    "__irshift__",
    "__lshift__",
    "__rshift__",
    "_adaptive_avg_pool2d_backward",
    "_adaptive_avg_pool3d",
    "_adaptive_avg_pool3d_backward",
    "_add_relu",
    "_add_relu_",
    "_addmm_activation",
    "_addmm_activation_out",
    "_aminmax",
    "_aminmax_out",
    "_amp_foreach_non_finite_check_and_unscale_",
    "_amp_update_scale_",
    "_assert_async",
    "_batch_norm_impl_index",
    "_batch_norm_impl_index_backward",
    "_batch_norm_no_update",
    "_batch_norm_with_update",
    "_batch_norm_with_update_functional",
    "_cdist_backward",
    "_cdist_forward",
    "_cholesky_solve_helper",
    "_chunk_cat",
    "_coalesce",
    "_coalesce_out",
    "_coalesced_",
    "_compute_linear_combination",
    "_compute_linear_combination_out",
    "_conj",
    "_conj_copy",
    "_conj_copy_out",
    "_conj_physical",
    "_conj_physical_out",
    "_conv_depthwise2d",
    "_convert_indices_from_coo_to_csr",
    "_convert_indices_from_coo_to_csr_out",
    "_convert_indices_from_csr_to_coo",
    "_convert_indices_from_csr_to_coo_out",
    "_convert_weight_to_int4pack",
    "_convolution_double_backward",
    "_convolution_mode",
    "_copy_from_and_resize",
    "_copy_from_and_resize_out",
    "_cslt_sparse_mm",
    "_ctc_loss",
    "_ctc_loss_backward",
    "_ctc_loss_backward_out",
    "_ctc_loss_out",
    "_cummax_helper",
    "_cummin_helper",
    "_dimI",
    "_dirichlet_grad",
    "_dyn_quant_matmul_4bit",
    "_dyn_quant_pack_4bit_weight",
    "_efficientzerotensor",
    "_efficientzerotensor_out",
    "_embedding_bag",
    "_embedding_bag_backward",
    "_embedding_bag_dense_backward",
    "_embedding_bag_forward_only",
    "_embedding_bag_per_sample_weights_backward",
    "_embedding_bag_sparse_backward",
    "_empty_affine_quantized",
    "_empty_affine_quantized_out",
    "_empty_per_channel_affine_quantized",
    "_euclidean_dist",
    "_fake_quantize_learnable_per_channel_affine",
    "_fake_quantize_learnable_per_channel_affine_backward",
    "_fake_quantize_learnable_per_tensor_affine",
    "_fake_quantize_learnable_per_tensor_affine_backward",
    "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
    "_fft_c2r",
    "_fft_r2c",
    "_fill_mem_eff_dropout_mask_",
    "_flash_attention_forward",
    "_foreach_abs",
    "_foreach_abs_",
    "_foreach_acos",
    "_foreach_acos_",
    "_foreach_add__List",
    "_foreach_add__Scalar",
    "_foreach_add__ScalarList",
    "_foreach_add__Tensor",
    "_foreach_add_List",
    "_foreach_add_Scalar",
    "_foreach_add_ScalarList",
    "_foreach_add_Tensor",
    "_foreach_addcdiv__Scalar",
    "_foreach_addcdiv__ScalarList",
    "_foreach_addcdiv__Tensor",
    "_foreach_addcdiv_Scalar",
    "_foreach_addcdiv_ScalarList",
    "_foreach_addcdiv_Tensor",
    "_foreach_addcmul__Scalar",
    "_foreach_addcmul__ScalarList",
    "_foreach_addcmul__Tensor",
    "_foreach_addcmul_Scalar",
    "_foreach_addcmul_ScalarList",
    "_foreach_addcmul_Tensor",
    "_foreach_asin",
    "_foreach_asin_",
    "_foreach_atan",
    "_foreach_atan_",
    "_foreach_ceil",
    "_foreach_ceil_",
    "_foreach_clamp_max__List",
    "_foreach_clamp_max__Scalar",
    "_foreach_clamp_max__ScalarList",
    "_foreach_clamp_max_List",
    "_foreach_clamp_max_Scalar",
    "_foreach_clamp_max_ScalarList",
    "_foreach_clamp_min__List",
    "_foreach_clamp_min__Scalar",
    "_foreach_clamp_min__ScalarList",
    "_foreach_clamp_min_List",
    "_foreach_clamp_min_Scalar",
    "_foreach_clamp_min_ScalarList",
    "_foreach_copy",
    "_foreach_copy_",
    "_foreach_cos",
    "_foreach_cos_",
    "_foreach_cosh",
    "_foreach_cosh_",
    "_foreach_div__List",
    "_foreach_div__Scalar",
    "_foreach_div__ScalarList",
    "_foreach_div__Tensor",
    "_foreach_div_List",
    "_foreach_div_Scalar",
    "_foreach_div_ScalarList",
    "_foreach_div_Tensor",
    "_foreach_erf",
    "_foreach_erf_",
    "_foreach_erfc",
    "_foreach_erfc_",
    "_foreach_exp",
    "_foreach_exp_",
    "_foreach_expm1",
    "_foreach_expm1_",
    "_foreach_floor",
    "_foreach_floor_",
    "_foreach_frac",
    "_foreach_frac_",
    "_foreach_lerp__List",
    "_foreach_lerp__Scalar",
    "_foreach_lerp__ScalarList",
    "_foreach_lerp_List",
    "_foreach_lerp_Scalar",
    "_foreach_lerp_ScalarList",
    "_foreach_lgamma",
    "_foreach_lgamma_",
    "_foreach_log",
    "_foreach_log10",
    "_foreach_log10_",
    "_foreach_log1p",
    "_foreach_log1p_",
    "_foreach_log2",
    "_foreach_log2_",
    "_foreach_log_",
    "_foreach_max",
    "_foreach_maximum__List",
    "_foreach_maximum__Scalar",
    "_foreach_maximum__ScalarList",
    "_foreach_maximum_List",
    "_foreach_maximum_Scalar",
    "_foreach_maximum_ScalarList",
    "_foreach_minimum__List",
    "_foreach_minimum__Scalar",
    "_foreach_minimum__ScalarList",
    "_foreach_minimum_List",
    "_foreach_minimum_Scalar",
    "_foreach_minimum_ScalarList",
    "_foreach_mul__List",
    "_foreach_mul__Scalar",
    "_foreach_mul__ScalarList",
    "_foreach_mul__Tensor",
    "_foreach_mul_List",
    "_foreach_mul_Scalar",
    "_foreach_mul_ScalarList",
    "_foreach_mul_Tensor",
    "_foreach_neg",
    "_foreach_neg_",
    "_foreach_norm",
    "_foreach_pow__List",
    "_foreach_pow__Scalar",
    "_foreach_pow__ScalarList",
    "_foreach_pow_List",
    "_foreach_pow_Scalar",
    "_foreach_pow_ScalarAndTensor",
    "_foreach_pow_ScalarList",
    "_foreach_reciprocal",
    "_foreach_reciprocal_",
    "_foreach_round",
    "_foreach_round_",
    "_foreach_rsqrt",
    "_foreach_rsqrt_",
    "_foreach_sigmoid",
    "_foreach_sigmoid_",
    "_foreach_sign",
    "_foreach_sign_",
    "_foreach_sin",
    "_foreach_sin_",
    "_foreach_sinh",
    "_foreach_sinh_",
    "_foreach_sqrt",
    "_foreach_sqrt_",
    "_foreach_sub__List",
    "_foreach_sub__Scalar",
    "_foreach_sub__ScalarList",
    "_foreach_sub_List",
    "_foreach_sub_Scalar",
    "_foreach_sub_ScalarList",
    "_foreach_tan",
    "_foreach_tan_",
    "_foreach_tanh",
    "_foreach_tanh_",
    "_foreach_trunc",
    "_foreach_trunc_",
    "_foreach_zero",
    "_foreach_zero_",
    "_functional_sym_constrain_range",
    "_functional_sym_constrain_range_for_size",
    "_fused_adagrad_",
    "_fused_adam",
    "_fused_adam_",
    "_fused_adamw_",
    "_fused_adamw__tensor_lr",
    "_fused_dropout",
    "_fused_moving_avg_obs_fq_helper",
    "_fused_rms_norm",
    "_fused_rms_norm_backward",
    "_fused_sgd_",
    "_fused_sgd__tensor_lr",
    "_fw_primal",
    "_fw_primal_copy",
    "_fw_primal_copy_out",
    "_gather_sparse_backward",
    "_has_compatible_shallow_copy_type",
    "_histogramdd_from_bin_cts",
    "_histogramdd_from_bin_cts_out",
    "_histogramdd_from_bin_tensors",
    "_histogramdd_from_bin_tensors_out",
    "_index_put_impl_",
    "_indices",
    "_indices_copy",
    "_indices_copy_out",
    "_is_all_true",
    "_is_any_true",
    "_jagged_to_padded_dense_forward",
    "_linalg_det",
    "_linalg_eigh",
    "_linalg_eigvals",
    "_linalg_slogdet",
    "_linalg_solve_ex",
    "_linalg_svd",
    "_list_to_tensor",
    "_logcumsumexp",
    "_logcumsumexp_out",
    "_lu_with_info",
    "_make_dual",
    "_make_dual_copy",
    "_make_dual_copy_out",
    "_make_per_channel_quantized_tensor",
    "_make_per_tensor_quantized_tensor",
    "_make_per_tensor_quantized_tensor_out",
    "_masked_scale",
    "_masked_softmax",
    "_masked_softmax_backward",
    "_native_batch_norm_legit",
    "_native_batch_norm_legit_functional",
    "_native_batch_norm_legit_no_stats",
    "_native_batch_norm_legit_no_stats_out",
    "_native_batch_norm_legit_no_training",
    "_native_batch_norm_legit_out",
    "_native_multi_head_attention",
    "_neg_view_copy",
    "_neg_view_copy_out",
    "_nested_from_padded",
    "_nested_from_padded_and_nested_example",
    "_nested_from_padded_tensor",
    "_nested_select_backward",
    "_nested_sum_backward",
    "_nested_tensor_from_mask",
    "_nested_tensor_from_mask_left_aligned",
    "_nested_tensor_from_tensor_list",
    "_nested_tensor_size",
    "_nested_tensor_softmax_with_shape",
    "_nested_tensor_strides",
    "_nested_view_from_buffer",
    "_nested_view_from_buffer_backward",
    "_nested_view_from_buffer_copy",
    "_nested_view_from_jagged",
    "_nested_view_from_jagged_copy",
    "_new_zeros_with_same_feature_meta",
    "_nnz",
    "_pack_padded_sequence",
    "_pad_circular",
    "_pad_enum",
    "_pad_packed_sequence",
    "_padded_dense_to_jagged_forward",
    "_pdist_backward",
    "_pdist_forward",
    "_philox_normal_",
    "_philox_uniform_",
    "_pin_memory",
    "_prelu_kernel",
    "_prelu_kernel_backward",
    "_remove_batch_dim",
    "_reshape_alias_copy",
    "_reshape_copy",
    "_reshape_from_tensor",
    "_resize_output",
    "_resize_output_",
    "_rowwise_prune",
    "_safe_softmax",
    "_sample_dirichlet",
    "_saturate_weight_to_fp16",
    "_scaled_dot_product_attention_math",
    "_scaled_dot_product_attention_math_for_mps",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_fused_attention_overrideable",
    "_scaled_grouped_mm_v2",
    "_scaled_mm_v2",
    "_segment_reduce_backward",
    "_segment_reduce_backward_out",
    "_slow_conv2d_backward",
    "_slow_conv2d_forward",
    "_sobol_engine_ff_",
    "_sobol_engine_initialize_state_",
    "_sobol_engine_scramble_",
    "_softmax",
    "_sparse_addmm",
    "_sparse_addmm_out",
    "_sparse_log_softmax",
    "_sparse_log_softmax_backward_data",
    "_sparse_log_softmax_backward_data_out",
    "_sparse_log_softmax_int",
    "_sparse_log_softmax_out",
    "_sparse_mask_projection",
    "_sparse_mask_projection_out",
    "_sparse_mm",
    "_sparse_mm_reduce_impl",
    "_sparse_mm_reduce_impl_backward",
    "_sparse_semi_structured_addmm",
    "_sparse_semi_structured_apply",
    "_sparse_semi_structured_apply_dense",
    "_sparse_semi_structured_linear",
    "_sparse_semi_structured_mm",
    "_sparse_semi_structured_tile",
    "_sparse_softmax",
    "_sparse_softmax_backward_data",
    "_sparse_softmax_backward_data_out",
    "_sparse_softmax_int",
    "_sparse_softmax_out",
    "_sparse_sparse_matmul",
    "_sparse_sparse_matmul_out",
    "_sparse_sum",
    "_sparse_sum_backward",
    "_sparse_sum_backward_out",
    "_sparse_sum_dim",
    "_sparse_sum_dim_dtype",
    "_sparse_sum_dim_out",
    "_sparse_sum_dtype",
    "_stack",
    "_thnn_differentiable_gru_cell_backward",
    "_thnn_differentiable_lstm_cell_backward",
    "_thnn_fused_gru_cell",
    "_thnn_fused_gru_cell_backward",
    "_thnn_fused_gru_cell_backward_out",
    "_thnn_fused_gru_cell_out",
    "_thnn_fused_lstm_cell",
    "_thnn_fused_lstm_cell_backward",
    "_thnn_fused_lstm_cell_backward_impl",
    "_transform_bias_rescale_qkv",
    "_transformer_encoder_layer_fwd",
    "_trilinear",
    "_trilinear_out",
    "_unique2",
    "_unpack_dual",
    "_unsafe_masked_index",
    "_unsafe_masked_index_put_accumulate",
    "_upsample_bicubic2d_aa",
    "_upsample_bicubic2d_aa_backward",
    "_upsample_bilinear2d_aa",
    "_upsample_bilinear2d_aa_backward",
    "_upsample_lanczos2d_aa",
    "_upsample_lanczos2d_aa_out",
    "_upsample_lanczos2d_aa_vec",
    "_upsample_nearest_exact1d",
    "_upsample_nearest_exact1d_backward",
    "_upsample_nearest_exact1d_backward_grad_input",
    "_upsample_nearest_exact2d",
    "_upsample_nearest_exact2d_backward",
    "_upsample_nearest_exact3d",
    "_upsample_nearest_exact3d_backward",
    "_upsample_nearest_exact3d_backward_grad_input",
    "_validate_compressed_sparse_indices",
    "_validate_sparse_bsc_tensor_args",
    "_validate_sparse_bsr_tensor_args",
    "_validate_sparse_compressed_tensor_args",
    "_validate_sparse_coo_tensor_args",
    "_validate_sparse_csc_tensor_args",
    "_validate_sparse_csr_tensor_args",
    "_values_copy",
    "_values_copy_out",
    "_weight_int4pack_mm_with_scales_and_zeros",
    "_weight_norm",
    "_wrapped_linear_prepack",
    "_wrapped_quantized_linear_prepacked",
    "abs",
    "abs_",
    "abs_backward",
    "absolute",
    "absolute_",
    "acos",
    "acos_",
    "acos_backward",
    "acosh",
    "acosh_",
    "acosh_backward",
    "acosh_backward_",
    "adaptive_avg_pool1d",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool2d_out",
    "adaptive_avg_pool3d",
    "adaptive_avg_pool3d_backward_grad_input",
    "adaptive_avg_pool3d_out",
    "adaptive_max_pool1d",
    "adaptive_max_pool2d",
    "adaptive_max_pool2d_backward",
    "adaptive_max_pool3d",
    "adaptive_max_pool3d_backward",
    "add",
    "add_",
    "add_backward",
    "addbmm",
    "addbmm_",
    "addbmm_backward",
    "addcdiv",
    "addcdiv_",
    "addcdiv_backward",
    "addcdiv_out",
    "addcmul",
    "addcmul_",
    "addcmul_backward",
    "addcmul_out",
    "addmm",
    "addmm_",
    "addmm_backward",
    "addmm_dtype",
    "addmm_dtype_out",
    "addmm_out",
    "addmm_out_vector_bias",
    "addmm_vector_bias",
    "addmv",
    "addmv_",
    "addmv_backward",
    "addmv_out",
    "addr",
    "addr_",
    "addr_backward",
    "adjoint",
    "affine_grid_generator",
    "affine_grid_generator_backward",
    "alias",
    "alias_backward",
    "alias_copy",
    "alias_copy_out",
    "all",
    "all_dim",
    "all_dims",
    "allclose",
    "alpha_dropout",
    "alpha_dropout_",
    "amax",
    "amax_backward",
    "amin",
    "amin_",
    "amin_backward",
    "aminmax",
    "aminmax_backward",
    "aminmax_out",
    "and_scalar",
    "and_tensor",
    "angle",
    "angle_backward",
    "any",
    "any_dim",
    "any_dims",
    "arange",
    "arange_start",
    "arccos",
    "arccos_",
    "arccosh",
    "arccosh_",
    "arccosh_out",
    "arcsin",
    "arcsin_",
    "arcsin_out",
    "arcsinh",
    "arcsinh_",
    "arcsinh_out",
    "arctan",
    "arctan2",
    "arctan2_",
    "arctan_",
    "arctanh",
    "arctanh_",
    "arctanh_out",
    "argmax",
    "argmin",
    "argsort",
    "argwhere",
    "as_strided_copy",
    "as_strided_copy_out",
    "as_strided_scatter",
    "as_strided_scatter_backward",
    "asin",
    "asin_",
    "asin_backward",
    "asinh",
    "asinh_",
    "asinh_out",
    "atan",
    "atan2",
    "atan2_",
    "atan2_out",
    "atan_",
    "atanh",
    "atanh_",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "avg_pool1d",
    "avg_pool2d",
    "avg_pool2d_backward",
    "avg_pool3d",
    "avg_pool3d_backward",
    "baddbmm",
    "baddbmm_",
    "baddbmm_out",
    "bartlett_window",
    "batch_norm",
    "batch_norm_backward",
    "batch_norm_backward_elemt",
    "batch_norm_backward_reduce",
    "batch_norm_elemt",
    "batch_norm_gather_stats",
    "batch_norm_gather_stats_with_counts",
    "batch_norm_impl_index",
    "batch_norm_no_update_backward",
    "batch_norm_stats",
    "batch_norm_update_stats",
    "bernoulli",
    "bernoulli_",
    "bilinear",
    "binary_cross_entropy",
    "binary_cross_entropy_backward",
    "binary_cross_entropy_out",
    "binary_cross_entropy_with_logits",
    "bincount",
    "binomial",
    "binomial_out",
    "bitwise_and_scalar",
    "bitwise_and_scalar_",
    "bitwise_and_scalar_tensor",
    "bitwise_and_tensor",
    "bitwise_and_tensor_",
    "bitwise_left_shift",
    "bitwise_left_shift_",
    "bitwise_not",
    "bitwise_not_",
    "bitwise_or_scalar",
    "bitwise_or_scalar_",
    "bitwise_or_scalar_tensor",
    "bitwise_or_tensor",
    "bitwise_or_tensor_",
    "bitwise_right_shift",
    "bitwise_right_shift_",
    "bitwise_xor_scalar",
    "bitwise_xor_scalar_",
    "bitwise_xor_scalar_tensor",
    "bitwise_xor_tensor",
    "bitwise_xor_tensor_",
    "blackman_window",
    "blackman_window_periodic",
    "block_diag",
    "bmm",
    "bmm_out",
    "bmm_w8a8",
    "bmm_w8a8_fp8",
    "bucketize",
    "can_cast",
    "cartesian_prod",
    "cast_Byte",
    "cast_Char",
    "cast_Double",
    "cast_Float",
    "cast_Half",
    "cast_Int",
    "cast_Long",
    "cast_Short",
    "cat",
    "cat_out",
    "cauchy",
    "cauchy_",
    "ccol_indices",
    "ccol_indices_copy",
    "ccol_indices_copy_out",
    "cdist",
    "ceil",
    "ceil_",
    "ceil_out",
    "celu",
    "celu_",
    "chain_matmul",
    "chain_matmul_out",
    "chalf",
    "channel_shuffle",
    "cholesky",
    "cholesky_inverse",
    "cholesky_solve",
    "cholesky_solve_backward",
    "cholesky_solve_out",
    "choose_qparams_optimized",
    "choose_qparams_per_tensor",
    "chunk",
    "chunk_backward",
    "clamp",
    "clamp_",
    "clamp_backward",
    "clamp_max",
    "clamp_max_",
    "clamp_max_backward",
    "clamp_min",
    "clamp_min_",
    "clamp_min_backward",
    "clamp_tensor",
    "clamp_tensor_",
    "clip",
    "clip_",
    "clone",
    "coalesce",
    "col2im",
    "col2im_backward",
    "col_indices",
    "col_indices_copy",
    "col_indices_copy_out",
    "column_stack",
    "column_stack_out",
    "combinations",
    "complex_backward",
    "compute_linear_combination",
    "compute_linear_combination_out",
    "concat",
    "concatenate",
    "conj",
    "conj_physical",
    "conj_physical_",
    "conj_physical_backward_",
    "constant_pad_nd",
    "constant_pad_nd_backward",
    "contiguous",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_depthwise2d_backward",
    "conv_depthwise3d",
    "conv_depthwise3d_backward",
    "conv_tbc",
    "conv_tbc_backward",
    "conv_tbc_out",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "convolution",
    "convolution_backward",
    "convolution_backward_out",
    "convolution_backward_overrideable",
    "convolution_backward_overrideable_out",
    "convolution_overrideable",
    "convolution_overrideable_backward",
    "convolution_overrideable_out",
    "copy",
    "copy_",
    "copy_sparse_to_sparse_",
    "copysign",
    "copysign_",
    "copysign_backward",
    "copysign_out",
    "corrcoef",
    "cos",
    "cos_",
    "cos_backward",
    "cosh",
    "cosh_",
    "cosh_backward",
    "cosh_out",
    "cosine_embedding_loss",
    "cosine_similarity",
    "count_nonzero",
    "cov",
    "cross",
    "cross_attention",
    "cross_out",
    "crow_indices",
    "crow_indices_copy",
    "ctc_loss",
    "cudnn_affine_grid_generator",
    "cudnn_affine_grid_generator_backward",
    "cudnn_affine_grid_generator_backward_out",
    "cudnn_affine_grid_generator_out",
    "cudnn_attention_backward",
    "cudnn_attention_forward",
    "cudnn_batch_norm",
    "cudnn_batch_norm_backward",
    "cudnn_batch_norm_out",
    "cudnn_convolution",
    "cudnn_convolution_add_relu",
    "cudnn_convolution_add_relu_out",
    "cudnn_convolution_backward",
    "cudnn_convolution_relu",
    "cudnn_convolution_relu_out",
    "cudnn_convolution_transpose",
    "cudnn_convolution_transpose_backward",
    "cudnn_ctc_loss",
    "cudnn_grid_sampler",
    "cudnn_grid_sampler_backward",
    "cudnn_grid_sampler_backward_out",
    "cudnn_grid_sampler_out",
    "cudnn_rnn",
    "cudnn_rnn_backward",
    "cudnn_rnn_flatten_weight",
    "cudnn_rnn_flatten_weight_out",
    "cummax",
    "cummaxmin_backward",
    "cummin",
    "cummin_helper",
    "cumprod",
    "cumprod_",
    "cumprod_backward",
    "cumsum",
    "cumsum_",
    "cumsum_backward",
    "cumsum_out",
    "CumsumFunction",
    "cumulative_trapezoid",
    "deg2rad",
    "deg2rad_",
    "deg2rad_backward",
    "deg2rad_out",
    "dense_dim",
    "dequantize",
    "det",
    "detach_copy",
    "diag",
    "diag_embed",
    "diag_embed_backward",
    "diagflat",
    "diagonal_backward",
    "diagonal_copy",
    "diagonal_scatter",
    "diagonal_scatter_backward",
    "diff",
    "digamma",
    "digamma_",
    "digamma_backward",
    "dim",
    "dim_arange",
    "dimV",
    "dist",
    "div_backward",
    "div_mode",
    "div_mode_",
    "div_scalar_mode",
    "div_scalar_mode_",
    "div_tensor_mode",
    "div_tensor_mode_",
    "DivFunction",
    "divide",
    "dot",
    "dot_backward",
    "DotFunction",
    "dropout",
    "dropout_",
    "dstack",
    "efficient_attention_backward",
    "efficientzerotensor",
    "elu",
    "elu_",
    "elu_backward",
    "elu_backward_out",
    "embedding",
    "embedding_backward",
    "embedding_bag",
    "embedding_dense_backward",
    "embedding_renorm_",
    "embedding_renorm_backward",
    "embedding_sparse_backward",
    "embedding_spmdm",
    "embedding_spmdm_grad",
    "empty",
    "empty_permuted",
    "eq",
    "eq_",
    "eq_scalar",
    "eq_scalar_",
    "equal",
    "erf",
    "erf_",
    "erf_backward",
    "erfc",
    "erfc_",
    "erfc_backward",
    "ErfFunction",
    "erfinv",
    "erfinv_",
    "erfinv_backward",
    "ErfinvFunction",
    "euclidean_dist_backward",
    "evenly_distribute_backward",
    "exp",
    "exp2",
    "exp2_",
    "exp_",
    "exp_out",
    "expand_copy",
    "expm1",
    "expm1_",
    "expm1_out",
    "exponential",
    "exponential_",
    "eye",
    "eye_m",
    "fake_quantize_learnable_per_tensor_affine",
    "fake_quantize_per_channel_affine",
    "fake_quantize_per_channel_affine_cachemask",
    "fake_quantize_per_channel_affine_cachemask_backward",
    "fake_quantize_per_channel_affine_cachemask_out",
    "fake_quantize_per_tensor_affine",
    "fake_quantize_per_tensor_affine_cachemask",
    "fake_quantize_per_tensor_affine_cachemask_backward",
    "fake_quantize_per_tensor_affine_cachemask_out",
    "feature_alpha_dropout",
    "feature_alpha_dropout_",
    "feature_dropout",
    "feature_dropout_",
    "fft",
    "fft_c2r_backward",
    "fft_ifftshift",
    "fft_irfftn",
    "fft_rfft",
    "fill_diagonal_",
    "fill_scalar",
    "fill_scalar_",
    "fill_scalar_out",
    "fill_tensor",
    "fill_tensor_",
    "fill_tensor_out",
    "fix",
    "fix_",
    "flash_attention_backward",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flash_attn_varlen_opt_func",
    "flatten_dense_tensors",
    "flip",
    "fliplr",
    "flipud",
    "float_power_",
    "float_power_scalar_tensor",
    "float_power_scalar_tensor_out",
    "float_power_tensor_scalar",
    "float_power_tensor_scalar_",
    "float_power_tensor_scalar_out",
    "float_power_tensor_tensor",
    "float_power_tensor_tensor_",
    "float_power_tensor_tensor_out",
    "floor",
    "floor_",
    "floor_divide",
    "floor_divide_",
    "floor_divide_tensor",
    "floor_divide_tensor_",
    "floor_out",
    "fmax",
    "fmax_out",
    "fmin",
    "fmin_backward",
    "fmin_out",
    "fmod_",
    "fmod_scalar",
    "fmod_scalar_",
    "fmod_tensor",
    "fmod_tensor_",
    "foreach_acos",
    "foreach_add_tensor",
    "foreach_add_tensor_",
    "foreach_addcdiv_tensor",
    "foreach_addcmul_tensor",
    "foreach_addcmul_tensor_",
    "foreach_asin",
    "foreach_ceil_",
    "foreach_erfc",
    "foreach_erfc_",
    "foreach_lgamma",
    "foreach_lgamma_",
    "foreach_log_",
    "foreach_maximum_backward",
    "foreach_norm_backward",
    "foreach_sign",
    "foreach_zero",
    "foreach_zero_",
    "ForeachMaximumFunction",
    "frac",
    "frac_",
    "fractional_max_pool2d",
    "fractional_max_pool2d_backward",
    "fractional_max_pool3d",
    "fractional_max_pool3d_backward",
    "frexp",
    "frobenius_norm",
    "full",
    "full_like",
    "fused_adamw_",
    "fused_adamw__tensor_lr",
    "fused_dropout_backward",
    "fused_moving_avg_obs_fake_quant",
    "fused_moving_avg_obs_fq_helper_backward",
    "fused_sgd_",
    "FusedDropoutFunction",
    "gather",
    "gather_backward",
    "gather_block_quantized",
    "gcd",
    "gcd_",
    "gcd_out",
    "ge",
    "ge_backward_",
    "ge_scalar",
    "ge_scalar_",
    "ge_tensor_",
    "gelu",
    "gelu_",
    "gelu_backward",
    "geometric",
    "geometric_",
    "geqrf",
    "geqrf_backward",
    "ger",
    "glu",
    "glu_backward",
    "glu_backward_jvp",
    "glu_jvp",
    "gradient",
    "greater",
    "greater_",
    "greater_equal",
    "greater_equal_",
    "greater_equal_scalar",
    "greater_equal_scalar_",
    "greater_equal_tensor_",
    "greater_out",
    "greater_scalar",
    "greater_scalar_out",
    "grid_sample",
    "grid_sampler",
    "grid_sampler_2d",
    "grid_sampler_2d_backward",
    "grid_sampler_3d",
    "grid_sampler_3d_backward",
    "group_mm",
    "group_norm",
    "group_norm_backward",
    "grouped_mm_backward",
    "gru",
    "gru_cell",
    "gru_data",
    "gt",
    "gt_backward_",
    "gt_scalar",
    "gt_scalar_",
    "gt_tensor_",
    "hadamard_transform",
    "hadamard_transform_12N",
    "hadamard_transform_20N",
    "hadamard_transform_28N",
    "hadamard_transform_40N",
    "hamming_window",
    "hamming_window_periodic",
    "hamming_window_periodic_alpha",
    "hamming_window_periodic_alpha_beta",
    "hardshrink",
    "hardshrink_backward",
    "hardshrink_backward_grad_input",
    "hardshrink_out",
    "hardsigmoid",
    "hardsigmoid_",
    "hardsigmoid_backward",
    "hardsigmoid_out",
    "hardswish",
    "hardswish_",
    "hardswish_backward",
    "hardswish_out",
    "hardtanh",
    "hardtanh_",
    "hardtanh_backward",
    "hardtanh_out",
    "has_same_storage_numel",
    "hash_tensor",
    "heaviside",
    "heaviside_",
    "heaviside_out",
    "hinge_embedding_loss",
    "histc",
    "histogram_bin_ct",
    "histogram_bins_tensor",
    "histogramdd",
    "hspmm",
    "hstack",
    "huber_loss",
    "huber_loss_out",
    "hypot",
    "hypot_",
    "hypot_out",
    "i0",
    "i0_",
    "i0_backward",
    "i0_out",
    "igamma",
    "igamma_",
    "igamma_backward",
    "igammac",
    "igammac_",
    "igammac_backward",
    "igammac_out",
    "im2col",
    "im2col_backward",
    "index",
    "index_add",
    "index_add_",
    "index_add_backward",
    "index_backward",
    "index_copy",
    "index_copy_",
    "index_copy_backward",
    "index_fill",
    "index_fill_",
    "index_fill_backward",
    "index_put",
    "index_put_",
    "index_put_backward",
    "index_put_impl_backward_",
    "index_reduce",
    "index_reduce_",
    "index_reduce_backward",
    "index_reduce_out",
    "index_select",
    "index_select_backward",
    "indices",
    "indices_copy",
    "indices_copy_out",
    "infinitely_differentiable_gelu_backward",
    "inner",
    "int_mm",
    "int_mm_out",
    "int_repr",
    "inverse",
    "ior_scalar",
    "ior_tensor",
    "is_nonzero",
    "is_same_size",
    "isclose",
    "isfinite",
    "isin",
    "isinf",
    "isnan",
    "isneginf",
    "isneginf_out",
    "isposinf",
    "isreal",
    "istft",
    "kaiser_window",
    "kaiser_window_beta",
    "kaiser_window_periodic",
    "kl_div",
    "kron",
    "kthvalue",
    "kthvalue_backward",
    "l1_loss",
    "layer_norm",
    "layer_norm_backward",
    "lcm",
    "lcm_",
    "ldexp",
    "ldexp_",
    "ldexp_backward",
    "ldexp_out",
    "ldl_factor",
    "ldl_factor_ex",
    "le",
    "le_",
    "le_scalar",
    "le_scalar_",
    "leaky_relu",
    "leaky_relu_",
    "leaky_relu_backward",
    "leaky_relu_backward_",
    "leaky_relu_out",
    "lerp_backward",
    "lerp_scalar",
    "lerp_scalar_",
    "lerp_tensor",
    "lerp_tensor_",
    "less_",
    "less_equal",
    "less_equal_",
    "less_equal_scalar",
    "less_equal_scalar_",
    "less_scalar_",
    "lgamma",
    "lgamma_",
    "lgamma_backward",
    "lift_fresh_copy",
    "linalg__powsum",
    "linalg_cholesky",
    "linalg_cholesky_ex",
    "linalg_cholesky_ex_backward",
    "linalg_cond",
    "linalg_cond_p_str",
    "linalg_cross",
    "linalg_cross_backward",
    "linalg_cross_out",
    "linalg_det",
    "linalg_det_backward",
    "linalg_det_out",
    "linalg_eig",
    "linalg_eig_backward",
    "linalg_eigh",
    "linalg_eigh_backward",
    "linalg_eigvals",
    "linalg_eigvals_out",
    "linalg_eigvalsh",
    "linalg_eigvalsh_out",
    "linalg_householder_product",
    "linalg_householder_product_backward",
    "linalg_inv",
    "linalg_inv_ex",
    "linalg_inv_ex_backward",
    "linalg_ldl_solve",
    "linalg_lstsq",
    "linalg_lstsq_backward",
    "linalg_lu",
    "linalg_lu_backward",
    "linalg_lu_factor",
    "linalg_lu_factor_ex",
    "linalg_lu_factor_ex_backward",
    "linalg_lu_factor_ex_out",
    "linalg_lu_factor_out",
    "linalg_lu_out",
    "linalg_lu_solve",
    "linalg_lu_solve_backward",
    "linalg_matmul",
    "linalg_matrix_exp",
    "linalg_matrix_exp_backward",
    "linalg_matrix_exp_out",
    "linalg_matrix_norm",
    "linalg_matrix_norm_out",
    "linalg_matrix_power",
    "linalg_matrix_power_out",
    "linalg_matrix_rank",
    "linalg_matrix_rank_out",
    "linalg_matrix_rank_tol",
    "linalg_matrix_rank_tol_out",
    "linalg_matrix_sqrth",
    "linalg_matrix_sqrth_backward",
    "linalg_matrix_sqrth_out",
    "linalg_multi_dot",
    "linalg_multi_dot_out",
    "linalg_norm",
    "linalg_pinv",
    "linalg_pinv_backward",
    "linalg_pinv_out",
    "linalg_polar",
    "linalg_polar_backward",
    "linalg_polar_out",
    "linalg_qr",
    "linalg_qr_backward",
    "linalg_qr_out",
    "linalg_slogdet",
    "linalg_solve",
    "linalg_solve_ex",
    "linalg_solve_ex_backward",
    "linalg_solve_triangular",
    "linalg_solve_triangular_backward",
    "linalg_solve_triangular_out",
    "linalg_svd",
    "linalg_svd_backward",
    "linalg_svdvals",
    "linalg_tensorinv",
    "linalg_tensorinv_out",
    "linalg_tensorsolve",
    "linalg_vander",
    "linalg_vecdot",
    "linalg_vecdot_out",
    "linalg_vector_norm",
    "linalg_vector_norm_backward",
    "linear",
    "linear_backward",
    "linspace",
    "log",
    "log10",
    "log10_",
    "log10_backward",
    "log10_out",
    "log1p",
    "log1p_",
    "log1p_backward",
    "log1p_out",
    "log2",
    "log2_",
    "log2_backward",
    "log_",
    "log_backward",
    "log_normal",
    "log_normal_",
    "log_normal_backward_",
    "log_sigmoid",
    "log_sigmoid_backward",
    "log_sigmoid_backward_out",
    "log_sigmoid_forward",
    "log_sigmoid_forward_backward",
    "log_softmax",
    "log_softmax_backward",
    "log_softmax_backward_out",
    "log_softmax_out",
    "logaddexp",
    "logaddexp2",
    "logaddexp2_backward",
    "logaddexp2_out",
    "logaddexp_backward",
    "logaddexp_out",
    "logcumsumexp",
    "logcumsumexp_backward",
    "logcumsumexp_out",
    "logdet",
    "logical_and",
    "logical_and_",
    "logical_not",
    "logical_not_",
    "logical_or",
    "logical_or_",
    "logical_xor",
    "logical_xor_",
    "logit",
    "logit_",
    "logit_backward",
    "logit_out",
    "logspace",
    "logsumexp",
    "logsumexp_backward",
    "lstm",
    "lstm_cell",
    "lt",
    "lt_",
    "lt_scalar",
    "lt_scalar_",
    "lu_solve",
    "lu_solve_out",
    "lu_unpack",
    "lu_unpack_backward",
    "lu_unpack_out",
    "margin_ranking_loss",
    "masked_fill",
    "masked_fill_",
    "masked_scatter",
    "masked_scatter_",
    "masked_scatter_backward",
    "masked_select",
    "masked_select_backward",
    "matmul",
    "matmul_backward",
    "matmul_out",
    "matrix_exp",
    "matrix_exp_backward",
    "matrix_H",
    "matrix_power",
    "matrix_power_out",
    "max",
    "max_backward",
    "max_dim",
    "max_pool1d",
    "max_pool1d_with_indices",
    "max_pool2d_backward",
    "max_pool2d_with_indices",
    "max_pool2d_with_indices_backward",
    "max_pool3d",
    "max_pool3d_backward",
    "max_pool3d_with_indices",
    "max_pool3d_with_indices_backward",
    "max_unpool2d",
    "max_unpool2d_backward",
    "max_unpool3d",
    "max_unpool3d_backward",
    "maximum",
    "maximum_backward",
    "mean",
    "mean_backward",
    "mean_dim",
    "median",
    "median_backward",
    "median_dim",
    "median_dim_values",
    "median_out",
    "mH",
    "min",
    "min_backward",
    "min_dim",
    "minimum",
    "minimum_backward",
    "miopen_batch_norm",
    "miopen_batch_norm_backward",
    "mish",
    "mish_",
    "mish_backward",
    "mixed_dtypes_linear",
    "mkldnn_reorder_conv2d_weight",
    "mkldnn_reorder_conv2d_weight_out",
    "mkldnn_rnn_layer",
    "mm",
    "mm_backward",
    "mm_out",
    "mode",
    "mode_backward",
    "moveaxis",
    "movedim",
    "mse_loss",
    "mse_loss_backward",
    "msort",
    "msort_out",
    "mT",
    "mul",
    "mul_",
    "mul_backward",
    "mul_scalar",
    "multi_margin_loss",
    "multi_margin_loss_backward",
    "multi_margin_loss_backward_out",
    "multi_margin_loss_out",
    "multilabel_margin_loss",
    "multilabel_margin_loss_backward",
    "multilabel_margin_loss_forward",
    "multilabel_margin_loss_forward_backward",
    "multinomial",
    "multiply",
    "multiply_",
    "mv",
    "mv_backward",
    "mvlgamma",
    "mvlgamma_",
    "mvlgamma_backward",
    "nan_to_num",
    "nan_to_num_",
    "nanmean",
    "nanmean_out",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "nanquantile",
    "nanquantile_out",
    "nanquantile_scalar",
    "nanquantile_scalar_out",
    "nansum",
    "nansum_out",
    "narrow_copy",
    "native_batch_norm",
    "native_batch_norm_legit",
    "native_batch_norm_legit_backward",
    "native_batch_norm_legit_no_stats",
    "native_batch_norm_legit_no_stats_out",
    "native_batch_norm_legit_no_training_backward",
    "native_batch_norm_legit_out",
    "native_channel_shuffle",
    "native_dropout_backward",
    "native_group_norm",
    "native_layer_norm",
    "native_multi_head_attention",
    "native_norm",
    "ne",
    "ne_",
    "ne_scalar",
    "ne_scalar_",
    "neg",
    "neg_",
    "neg_view_copy",
    "neg_view_copy_out",
    "negative",
    "negative_",
    "nested_compute_contiguous_strides_offsets",
    "nested_from_padded",
    "nested_from_padded_and_nested_example",
    "nested_from_padded_backward",
    "nested_from_padded_tensor",
    "nested_from_padded_tensor_backward",
    "nested_select_backward",
    "nested_sum_backward",
    "nested_tensor_from_mask",
    "nested_tensor_from_mask_backward",
    "nested_tensor_from_mask_left_aligned",
    "nested_tensor_from_tensor_list",
    "nested_tensor_size",
    "nested_tensor_softmax_with_shape",
    "nested_tensor_storage_offsets",
    "nested_tensor_strides",
    "nested_to_padded_tensor",
    "nested_view_from_buffer",
    "nested_view_from_buffer_backward",
    "nested_view_from_jagged",
    "new_full",
    "new_ones",
    "new_zeros",
    "new_zeros_out",
    "new_zeros_with_same_feature_meta",
    "nextafter",
    "nextafter_",
    "nll_loss2d",
    "nll_loss2d_backward",
    "nll_loss2d_forward",
    "nll_loss_backward",
    "nll_loss_forward",
    "nll_loss_nd_backward",
    "nll_loss_nd_forward",
    "nnpack_spatial_convolution",
    "nnz",
    "nonzero",
    "nonzero_numpy",
    "nonzero_static",
    "nonzero_static_out",
    "norm",
    "norm_except_dim",
    "norm_scalar",
    "norm_scalaropt_dim",
    "normal_",
    "normal_float_tensor",
    "normal_functional",
    "normal_tensor_float",
    "normal_tensor_tensor",
    "normed_cumsum",
    "not_equal",
    "not_equal_",
    "not_equal_scalar",
    "not_equal_scalar_",
    "nuclear_norm",
    "numpy_T",
    "one_hot",
    "ones",
    "ones_like",
    "or_scalar",
    "or_tensor",
    "orgqr",
    "orgqr_out",
    "ormqr",
    "pack_padded_sequence",
    "pad",
    "pad_circular",
    "pad_enum",
    "pad_packed_sequence",
    "pad_sequence",
    "pairwise_distance",
    "pdist",
    "pdist_backward",
    "permute_copy",
    "philox_normal_",
    "pin_memory",
    "pinverse",
    "pixel_shuffle",
    "pixel_unshuffle",
    "pixel_unshuffle_out",
    "poisson",
    "poisson_nll_loss",
    "polar",
    "polar_backward",
    "polygamma",
    "polygamma_",
    "polygamma_out",
    "pow_scalar",
    "pow_tensor_scalar",
    "pow_tensor_scalar_",
    "pow_tensor_tensor",
    "pow_tensor_tensor_",
    "prelu",
    "prod",
    "prod_dim",
    "put",
    "put_",
    "put_backward",
    "put_out",
    "quantile",
    "quantize_per_channel",
    "quantize_per_channel_out",
    "quantize_per_tensor",
    "quantize_per_tensor_out",
    "quantized_batch_norm",
    "quantized_batch_norm_out",
    "quantized_gru_data",
    "quantized_gru_input",
    "quantized_lstm",
    "quantized_max_pool1d",
    "quantized_max_pool1d_out",
    "quantized_max_pool2d",
    "quantized_max_pool2d_out",
    "quantized_max_pool3d",
    "quantized_max_pool3d_out",
    "rad2deg",
    "rad2deg_",
    "rad2deg_backward",
    "rand",
    "rand_like",
    "randint",
    "randint_like",
    "randn",
    "randn_like",
    "random_",
    "random_backward_",
    "random_from_",
    "random_to_",
    "randperm",
    "range",
    "ravel",
    "real",
    "reciprocal",
    "reciprocal_",
    "reciprocal_backward",
    "reflection_pad1d",
    "reflection_pad1d_backward",
    "reflection_pad1d_out",
    "reflection_pad2d",
    "reflection_pad2d_backward",
    "reflection_pad2d_out",
    "reflection_pad3d",
    "reflection_pad3d_backward",
    "reflection_pad3d_out",
    "relu",
    "relu6",
    "relu6_",
    "relu_",
    "relu_backward",
    "remainder",
    "remainder_",
    "remainder_backward",
    "renorm",
    "renorm_",
    "renorm_backward",
    "repeat",
    "repeat_backward",
    "repeat_interleave_self_int",
    "repeat_interleave_self_tensor",
    "repeat_interleave_tensor",
    "replication_pad1d",
    "replication_pad1d_backward",
    "replication_pad1d_out",
    "replication_pad2d",
    "replication_pad2d_backward",
    "replication_pad2d_backward_grad_input",
    "replication_pad2d_out",
    "replication_pad3d",
    "replication_pad3d_backward",
    "reshape_as",
    "resize",
    "resize_",
    "resize_as",
    "resize_as_",
    "resize_as_sparse_",
    "resize_output",
    "resize_output_",
    "resolve_conj",
    "resolve_neg",
    "rms_norm",
    "rms_norm_w8a16_fp8",
    "rnn_relu",
    "rnn_relu_cell",
    "rnn_tanh",
    "rnn_tanh_cell",
    "rnn_tanh_data",
    "roll",
    "roll_backward",
    "rot90",
    "rot90_backward",
    "round",
    "round_",
    "round_backward",
    "round_out",
    "router_gemm",
    "row_indices_copy",
    "row_indices_copy_out",
    "row_stack",
    "row_stack_out",
    "rowwise_prune",
    "rrelu",
    "rrelu_",
    "rrelu_with_noise",
    "rrelu_with_noise_",
    "rrelu_with_noise_backward",
    "rrelu_with_noise_functional",
    "rsqrt",
    "rsqrt_",
    "rsqrt_backward",
    "rsub_backward",
    "rsub_scalar",
    "rsub_tensor",
    "safe_softmax",
    "sample_dirichlet",
    "scalar_tensor",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "scaled_dot_product_attention_math",
    "scaled_dot_product_attention_math_for_mps",
    "scaled_dot_product_cudnn_attention",
    "scaled_dot_product_cudnn_attention_backward",
    "scaled_dot_product_efficient_attention",
    "scaled_dot_product_efficient_attention_backward",
    "scaled_dot_product_flash_attention_backward",
    "scaled_dot_product_fused_attention_overrideable",
    "scaled_dot_product_fused_attention_overrideable_backward",
    "scaled_grouped_mm",
    "scaled_grouped_mm_v2",
    "scaled_mm",
    "scaled_mm_out",
    "scaled_softmax_backward",
    "scaled_softmax_forward",
    "scatter",
    "scatter_",
    "scatter_add",
    "scatter_add_",
    "scatter_add_backward",
    "scatter_backward",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_reduce_backward",
    "scatter_reduce_out",
    "searchsorted",
    "searchsorted_out",
    "searchsorted_scalar",
    "searchsorted_scalar_out",
    "segment_reduce",
    "segment_reduce_out",
    "select_backward",
    "select_copy",
    "select_scatter",
    "select_scatter_backward",
    "selu",
    "selu_",
    "set_default",
    "set_source_tensor",
    "set_source_tensor_storage_offset",
    "sgn",
    "sgn_",
    "sgn_backward",
    "sgn_out",
    "shape_as_tensor",
    "sigmoid",
    "sigmoid_",
    "sigmoid_backward",
    "sign",
    "sign_",
    "sign_backward",
    "sign_out",
    "signbit",
    "signbit_out",
    "silu",
    "silu_",
    "silu_backward",
    "silu_backward_out",
    "sin",
    "sin_",
    "sin_backward",
    "sinc",
    "sinc_",
    "sinc_backward",
    "sinh",
    "sinh_",
    "sinh_backward",
    "slice_backward",
    "slice_copy",
    "slice_copy_out",
    "slice_scatter",
    "slice_scatter_backward",
    "slogdet",
    "slow_conv2d_backward",
    "slow_conv2d_forward",
    "slow_conv2d_forward_backward",
    "slow_conv_dilated2d",
    "slow_conv_dilated2d_backward",
    "slow_conv_dilated2d_out",
    "slow_conv_dilated3d",
    "slow_conv_dilated3d_backward",
    "slow_conv_dilated3d_out",
    "slow_conv_transpose2d",
    "slow_conv_transpose2d_backward",
    "slow_conv_transpose3d",
    "slow_conv_transpose3d_backward",
    "smm",
    "smooth_l1_loss",
    "smooth_l1_loss_backward",
    "smooth_l1_loss_out",
    "sobol_engine_ff_",
    "sobol_engine_initialize_state_",
    "soft_margin_loss",
    "soft_margin_loss_backward",
    "softmax",
    "softmax_backward",
    "softmax_backward_out",
    "softmax_out",
    "softplus",
    "softplus_backward",
    "softplus_backward_out",
    "softshrink",
    "softshrink_backward",
    "softshrink_backward_out",
    "softshrink_out",
    "sort",
    "sort_backward",
    "sort_stable",
    "sparse_addmm",
    "sparse_addmm_backward",
    "sparse_addmm_out",
    "sparse_broadcast_to",
    "sparse_broadcast_to_copy",
    "sparse_bsc_tensor",
    "sparse_bsc_tensor_unsafe",
    "sparse_bsr_tensor",
    "sparse_bsr_tensor_unsafe",
    "sparse_compressed_tensor",
    "sparse_compressed_tensor_unsafe",
    "sparse_compressed_tensor_with_dims",
    "sparse_coo_tensor",
    "sparse_coo_tensor_unsafe",
    "sparse_coo_tensor_with_dims",
    "sparse_coo_tensor_with_dims_and_tensors",
    "sparse_coo_tensor_with_dims_and_tensors_backward",
    "sparse_coo_tensor_with_dims_and_tensors_out",
    "sparse_coo_tensor_with_dims_out",
    "sparse_csc_tensor",
    "sparse_csc_tensor_unsafe",
    "sparse_csr_prod",
    "sparse_csr_prod_out",
    "sparse_csr_sum",
    "sparse_csr_sum_out",
    "sparse_csr_tensor",
    "sparse_csr_tensor_unsafe",
    "sparse_dim",
    "sparse_log_softmax",
    "sparse_log_softmax_backward",
    "sparse_mask",
    "sparse_mask_out",
    "sparse_mask_projection",
    "sparse_mm",
    "sparse_mm_reduce_impl",
    "sparse_mm_reduce_impl_backward",
    "sparse_resize_",
    "sparse_resize_and_clear_",
    "sparse_sampled_addmm",
    "sparse_sampled_addmm_out",
    "sparse_semi_structured_addmm",
    "sparse_semi_structured_apply_dense",
    "sparse_semi_structured_linear",
    "sparse_semi_structured_mm",
    "sparse_semi_structured_tile",
    "sparse_softmax_backward_data",
    "sparse_sparse_matmul",
    "sparse_sparse_matmul_backward",
    "sparse_sum",
    "sparse_sum_backward",
    "spdiags",
    "special_airy_ai",
    "special_airy_ai_out",
    "special_bessel_j0",
    "special_bessel_j1",
    "special_bessel_y0",
    "special_bessel_y1",
    "special_chebyshev_polynomial_t",
    "special_chebyshev_polynomial_t_out",
    "special_chebyshev_polynomial_u",
    "special_chebyshev_polynomial_v",
    "special_chebyshev_polynomial_w",
    "special_chebyshev_polynomial_w_out",
    "special_digamma",
    "special_entr",
    "special_erf",
    "special_erfc",
    "special_erfcx",
    "special_erfinv",
    "special_erfinv_",
    "special_erfinv_out",
    "special_exp2",
    "special_expit",
    "special_expm1",
    "special_gammainc",
    "special_gammaincc",
    "special_gammaln",
    "special_gammaln_out",
    "special_hermite_polynomial_h",
    "special_hermite_polynomial_he",
    "special_i0",
    "special_i0_out",
    "special_i0e",
    "special_i0e_out",
    "special_i1",
    "special_i1_out",
    "special_i1e",
    "special_i1e_backward",
    "special_i1e_out",
    "special_laguerre_polynomial_l",
    "special_laguerre_polynomial_l_out",
    "special_legendre_polynomial_p",
    "special_log1p",
    "special_log1p_out",
    "special_log_ndtr",
    "special_log_softmax",
    "special_logit",
    "special_logit_out",
    "special_logsumexp",
    "special_modified_bessel_i0",
    "special_modified_bessel_i0_out",
    "special_modified_bessel_i1",
    "special_modified_bessel_i1_out",
    "special_modified_bessel_k0",
    "special_modified_bessel_k0_out",
    "special_modified_bessel_k1",
    "special_modified_bessel_k1_out",
    "special_multigammaln",
    "special_ndtr",
    "special_ndtri",
    "special_psi",
    "special_psi_out",
    "special_round",
    "special_round_out",
    "special_scaled_modified_bessel_k0",
    "special_scaled_modified_bessel_k0_out",
    "special_scaled_modified_bessel_k1",
    "special_scaled_modified_bessel_k1_out",
    "special_shifted_chebyshev_polynomial_t",
    "special_shifted_chebyshev_polynomial_u",
    "special_shifted_chebyshev_polynomial_u_",
    "special_shifted_chebyshev_polynomial_v",
    "special_shifted_chebyshev_polynomial_w",
    "special_sinc",
    "special_softmax",
    "special_spherical_bessel_j0",
    "special_xlog1py",
    "special_xlogy",
    "special_xlogy_",
    "special_zeta",
    "special_zeta_out",
    "special_zeta_scalar_tensor",
    "special_zeta_scalar_tensor_out",
    "special_zeta_tensor_scalar",
    "special_zeta_tensor_scalar_out",
    "split_copy",
    "split_with_sizes_copy",
    "spsolve",
    "sqrt",
    "sqrt_",
    "sqrt_backward",
    "square",
    "square_",
    "square_out",
    "squeeze",
    "squeeze_",
    "squeeze__dim",
    "squeeze__dims",
    "squeeze_copy",
    "sspaddmm",
    "sspaddmm_out",
    "stack",
    "standard_gamma",
    "standard_gamma_backward",
    "standard_gamma_grad",
    "std",
    "std_backward",
    "std_mean",
    "std_mean_correction",
    "std_mean_correction_names",
    "std_mean_correction_out",
    "std_mean_dim",
    "std_mean_names_dim",
    "stft",
    "stft_center",
    "sub",
    "sub_",
    "sub_backward",
    "subtract",
    "subtract_",
    "sum",
    "sum_dim",
    "sum_dim_out",
    "sum_out",
    "sum_to_size",
    "svd",
    "swapaxes",
    "swapaxes_",
    "swapdims",
    "swapdims_",
    "sym_size",
    "sym_size_int",
    "t_copy",
    "t_copy_out",
    "take",
    "take_along_dim",
    "take_along_dim_out",
    "take_out",
    "tan",
    "tan_",
    "tanh",
    "tanh_",
    "tanh_backward",
    "te_rmsnorm_bwd",
    "te_rmsnorm_fwd",
    "tensordot",
    "tensordot_out",
    "thnn_conv2d",
    "thnn_differentiable_gru_cell_backward",
    "thnn_fused_gru_cell",
    "thnn_fused_gru_cell_out",
    "thnn_fused_lstm_cell_backward",
    "thnn_fused_lstm_cell_backward_impl",
    "threshold",
    "threshold_",
    "threshold_backward",
    "threshold_backward_",
    "tile",
    "to_copy",
    "to_copy_backward",
    "to_dense_backward",
    "to_sparse_backward",
    "to_sparse_semi_structured",
    "topk",
    "topk_backward",
    "topk_w8a16_fp8",
    "trace",
    "trace_backward",
    "transpose_",
    "transpose_copy",
    "trapezoid_x",
    "trapz",
    "triangular_solve",
    "triangular_solve_backward",
    "triangular_solve_out",
    "tril",
    "tril_",
    "tril_backward",
    "tril_indices",
    "tril_out",
    "trilinear_backward",
    "triplet_margin_loss",
    "triu",
    "triu_",
    "triu_backward",
    "triu_indices",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "true_divide_tensor",
    "true_divide_tensor_",
    "trunc",
    "trunc_",
    "trunc_backward",
    "unbind_copy",
    "underscore_sobol_engine_draw",
    "unflatten_dense_tensors",
    "unfold_backward",
    "unfold_copy",
    "uniform",
    "uniform_",
    "uniform_backward",
    "unique_consecutive",
    "unique_dim",
    "unique_dim_consecutive",
    "unpack_linear_weight",
    "unsafe_index",
    "unsafe_index_backward",
    "unsafe_index_put",
    "unsafe_index_put_backward",
    "unsafe_masked_index_backward",
    "unsafe_masked_index_put_accumulate",
    "unsafe_masked_index_put_accumulate_backward",
    "unsafe_view",
    "unsafe_view_backward",
    "upsample_bicubic2d",
    "upsample_bicubic2d_backward",
    "upsample_bicubic2d_backward_grad_input",
    "upsample_bilinear2d",
    "upsample_bilinear2d_aa",
    "upsample_bilinear2d_aa_backward",
    "upsample_bilinear2d_backward",
    "upsample_bilinear2d_backward_grad_input",
    "upsample_lanczos2d_aa_backward",
    "upsample_lanczos2d_aa_backward_grad_input",
    "upsample_linear1d",
    "upsample_linear1d_backward",
    "upsample_nearest1d",
    "upsample_nearest1d_backward",
    "upsample_nearest1d_backward_grad_input",
    "upsample_nearest2d",
    "upsample_nearest2d_backward",
    "upsample_nearest2d_backward_grad_input",
    "upsample_nearest3d",
    "upsample_nearest3d_backward",
    "upsample_nearest3d_backward_grad_input",
    "upsample_nearest_exact1d_backward",
    "upsample_nearest_exact1d_backward_grad_input",
    "upsample_nearest_exact2d",
    "upsample_nearest_exact3d",
    "upsample_nearest_exact3d_backward",
    "upsample_trilinear3d",
    "upsample_trilinear3d_backward",
    "validate_compressed_sparse_indices",
    "validate_sparse_bsc_tensor_args",
    "validate_sparse_bsr_tensor_args",
    "validate_sparse_compressed_tensor_args",
    "validate_sparse_coo_tensor_args",
    "validate_sparse_csc_tensor_args",
    "value_selecting_reduction_backward",
    "values",
    "values_backward",
    "values_coo",
    "values_copy",
    "values_copy_out",
    "vander",
    "var",
    "var_correction",
    "var_dim",
    "var_mean",
    "var_mean_backward",
    "vdot",
    "vdot_backward",
    "vector_norm",
    "version",
    "view_as_complex_copy",
    "view_as_real_copy",
    "view_copy",
    "vstack",
    "weight_int4pack_mm",
    "weight_int4pack_mm_with_scales_and_zeros",
    "weight_int8pack_mm",
    "weight_norm_differentiable_backward",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "where_backward",
    "where_scalar_other",
    "where_scalar_self",
    "where_self",
    "where_self_out",
    "wrapped_linear_prepack",
    "wrapped_quantized_linear_prepacked",
    "xlogy",
    "xlogy_",
    "xlogy_backward",
    "xlogy_out",
    "xlogy_scalar_tensor",
    "xlogy_scalar_tensor_out",
    "xlogy_tensor_scalar",
    "xlogy_tensor_scalar_",
    "xlogy_tensor_scalar_out",
    "xor",
    "xor_",
    "xor_scalar",
    "xor_scalar_",
    "zero",
    "zero_",
    "zero_backward",
    "zero_out",
    "zeros",
    "zeros_like",
]
