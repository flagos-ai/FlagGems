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

import flag_gems as _flag_gems

from .__iand__ import __iand___scalar, __iand___tensor  # noqa: F401
from .__irshift__ import __irshift__  # noqa: F401
from .__lshift__ import __lshift__  # noqa: F401
from .__rshift__ import __rshift__  # noqa: F401
from ._amp_foreach_non_finite_check_and_unscale_ import (
    _amp_foreach_non_finite_check_and_unscale_,
)
from ._batch_norm_impl_index import batch_norm_impl_index
from ._batch_norm_impl_index import batch_norm_impl_index as _batch_norm_impl_index
from ._batch_norm_no_update import _batch_norm_no_update
from ._batch_norm_with_update_functional import _batch_norm_with_update_functional
from ._cholesky_solve_helper import _cholesky_solve_helper
from ._compute_linear_combination import _compute_linear_combination
from ._compute_linear_combination_out import _compute_linear_combination_out
from ._conj import _conj  # noqa: F401
from ._convert_weight_to_int4pack import _convert_weight_to_int4pack  # noqa: F401
from ._convolution_mode import _convolution_mode  # noqa: F401
from ._ctc_loss import _ctc_loss, _ctc_loss_out
from ._ctc_loss_backward import _ctc_loss_backward, _ctc_loss_backward_out
from ._cummax_helper import _cummax_helper
from ._cummin_helper import _cummin_helper
from ._dirichlet_grad import _dirichlet_grad, _dirichlet_grad_into  # noqa: F401
from ._dyn_quant_pack_4bit_weight import _dyn_quant_pack_4bit_weight
from ._embedding_bag_dense_backward import _embedding_bag_dense_backward
from ._embedding_bag_per_sample_weights_backward import (  # noqa: F401
    _embedding_bag_per_sample_weights_backward,
)
from ._euclidean_dist import _euclidean_dist
from ._fake_quantize_learnable_per_tensor_affine import (  # noqa: F401
    _fake_quantize_learnable_per_tensor_affine,
)
from ._fake_quantize_per_tensor_affine_cachemask_tensor_qparams import (  # noqa: F401
    _fake_quantize_per_tensor_affine_cachemask_tensor_qparams,
)
from ._flash_attention_forward import _flash_attention_forward
from ._foreach_abs_ import _foreach_abs_
from ._foreach_add_list import _foreach_add_List
from ._foreach_add_list_ import _foreach_add__List
from ._foreach_addcdiv_ import (
    _foreach_addcdiv__Scalar,
    _foreach_addcdiv__ScalarList,
    _foreach_addcdiv__Tensor,
)
from ._foreach_addcdiv_scalar import _foreach_addcdiv_Scalar
from ._foreach_addcmul_scalar_list import _foreach_addcmul_ScalarList
from ._foreach_atan import _foreach_atan, _foreach_atan_
from ._foreach_binary import (  # noqa: F401
    _foreach_addcdiv_ScalarList,
    _foreach_addcdiv_Tensor,
    _foreach_addcmul__Scalar,
    _foreach_addcmul__ScalarList,
    _foreach_addcmul__Tensor,
    _foreach_addcmul_Tensor,
    _foreach_lerp__List,
    _foreach_lerp_List,
    _foreach_mul_List,
    _foreach_sub_List,
)
from ._foreach_binary_scalar import (  # noqa: F401
    _foreach_add__Scalar,
    _foreach_add__ScalarList,
    _foreach_clamp_max__Scalar,
    _foreach_clamp_max__ScalarList,
    _foreach_clamp_max_Scalar,
    _foreach_clamp_max_ScalarList,
    _foreach_clamp_min__Scalar,
    _foreach_clamp_min__ScalarList,
    _foreach_clamp_min_Scalar,
    _foreach_clamp_min_ScalarList,
    _foreach_div__Scalar,
    _foreach_div__ScalarList,
    _foreach_maximum__Scalar,
    _foreach_maximum__ScalarList,
    _foreach_maximum_Scalar,
    _foreach_maximum_ScalarList,
    _foreach_minimum__Scalar,
    _foreach_minimum__ScalarList,
    _foreach_minimum_Scalar,
    _foreach_minimum_ScalarList,
    _foreach_mul__Scalar,
    _foreach_mul__ScalarList,
    _foreach_sub__Scalar,
    _foreach_sub__ScalarList,
)
from ._foreach_binary_tensor import (  # noqa: F401
    _foreach_add__Tensor,
    _foreach_add_Tensor,
    _foreach_mul__Tensor,
    _foreach_mul_Tensor,
)
from ._foreach_ceil import _foreach_ceil
from ._foreach_ceil_ import _foreach_ceil_
from ._foreach_clamp_min_ import _foreach_clamp_min__List  # noqa: F401
from ._foreach_clamp_min_list import _foreach_clamp_min_List  # noqa: F401
from ._foreach_copy import _foreach_copy  # noqa: F401
from ._foreach_copy_ import _foreach_copy_
from ._foreach_erfc import _foreach_erfc
from ._foreach_erfc_ import _foreach_erfc_
from ._foreach_exp_ import _foreach_exp_  # noqa: F401
from ._foreach_expm1 import _foreach_expm1, _foreach_expm1_  # noqa: F401
from ._foreach_floor import _foreach_floor
from ._foreach_floor_ import _foreach_floor_
from ._foreach_frac_ import _foreach_frac_  # noqa: F401
from ._foreach_log import _foreach_log, _foreach_log_  # noqa: F401
from ._foreach_math import (
    _foreach_asin,
    _foreach_asin_,
    _foreach_lgamma,
    _foreach_lgamma_,
    _foreach_log2,
    _foreach_log2_,
)
from ._foreach_maximum_list import _foreach_maximum_List
from ._foreach_maximum_list_ import _foreach_maximum__List  # noqa: F401
from ._foreach_minimum_list import _foreach_minimum_List  # noqa: F401
from ._foreach_minimum_list_ import _foreach_minimum__List  # noqa: F401
from ._foreach_mul_list_ import _foreach_mul__List
from ._foreach_neg import _foreach_neg, _foreach_neg_
from ._foreach_pow_binary_scalar import (  # noqa: F401
    _foreach_pow__Scalar,
    _foreach_pow__ScalarList,
    _foreach_pow_Scalar,
    _foreach_pow_ScalarAndTensor,
    _foreach_pow_ScalarList,
)
from ._foreach_pow_list import _foreach_pow_List  # noqa: F401
from ._foreach_pow_list_ import _foreach_pow__List  # noqa: F401
from ._foreach_reciprocal_ import _foreach_reciprocal_
from ._foreach_reduction import (  # noqa: F401
    _foreach_max,
    _foreach_norm,
    _foreach_norm_Scalar,
)
from ._foreach_round import _foreach_round
from ._foreach_round_ import _foreach_round_
from ._foreach_scalar_out import (  # noqa: F401
    _foreach_add_Scalar,
    _foreach_add_ScalarList,
    _foreach_div_Scalar,
    _foreach_div_ScalarList,
    _foreach_mul_Scalar,
    _foreach_mul_ScalarList,
    _foreach_sub_Scalar,
    _foreach_sub_ScalarList,
)
from ._foreach_sigmoid import _foreach_sigmoid
from ._foreach_sigmoid_ import _foreach_sigmoid_
from ._foreach_sign import _foreach_sign
from ._foreach_sign_ import _foreach_sign_
from ._foreach_sin import _foreach_sin  # noqa: F401
from ._foreach_sin_ import _foreach_sin_  # noqa: F401
from ._foreach_sinh_ import _foreach_sinh_  # noqa: F401
from ._foreach_sqrt import _foreach_sqrt
from ._foreach_sub_list_ import _foreach_sub__List
from ._foreach_tan import _foreach_tan  # noqa: F401
from ._foreach_tan_ import _foreach_tan_  # noqa: F401
from ._foreach_tanh_ import _foreach_tanh_  # noqa: F401
from ._foreach_ternary_scalar import (  # noqa: F401
    _foreach_addcmul_Scalar,
    _foreach_lerp__Scalar,
    _foreach_lerp__ScalarList,
    _foreach_lerp_Scalar,
    _foreach_lerp_ScalarList,
)
from ._foreach_unary import (  # noqa: F401
    _foreach_cos,
    _foreach_cos_,
    _foreach_cosh,
    _foreach_cosh_,
    _foreach_exp,
    _foreach_log10,
    _foreach_log10_,
    _foreach_rsqrt,
    _foreach_rsqrt_,
    _foreach_sqrt_,
    _foreach_tanh,
)
from ._foreach_unary_out import _foreach_abs, _foreach_reciprocal
from ._foreach_zero import _foreach_zero, _foreach_zero_  # noqa: F401
from ._functional_sym_constrain_range import _functional_sym_constrain_range
from ._functional_sym_constrain_range_for_size import (
    _functional_sym_constrain_range_for_size,
)
from ._fused_adagrad_ import _fused_adagrad_  # noqa: F401
from ._fused_adam import _fused_adam, _fused_adam_
from ._fused_rms_norm import _fused_rms_norm, _fused_rms_norm_backward  # noqa: F401
from ._fused_sgd_ import _fused_sgd_, _fused_sgd__tensor_lr  # noqa: F401
from ._is_all_true import _is_all_true
from ._is_any_true import _is_any_true
from ._jagged_to_padded_dense_forward import (  # noqa: F401
    _jagged_to_padded_dense_forward,
)
from ._logcumsumexp import _logcumsumexp, _logcumsumexp_out  # noqa: F401
from ._lu_with_info import _lu_with_info
from ._make_dual_copy import _make_dual_copy  # noqa: F401
from ._masked_scale import _masked_scale  # noqa: F401
from ._native_batch_norm_legit_no_training import _native_batch_norm_legit_no_training
from ._nested_view_from_buffer_copy import _nested_view_from_buffer_copy
from ._nested_view_from_buffer_copy import (
    _nested_view_from_buffer_copy as nested_view_from_buffer_copy,
)
from ._nested_view_from_jagged_copy import _nested_view_from_jagged_copy
from ._padded_dense_to_jagged_forward import (  # noqa: F401
    _padded_dense_to_jagged_forward,
)
from ._pdist_backward import _pdist_backward
from ._pdist_forward import _pdist_forward, pdist
from ._prelu_kernel import _prelu_kernel  # noqa: F401
from ._prelu_kernel_backward import _prelu_kernel_backward  # noqa: F401
from ._reshape_from_tensor import _reshape_from_tensor  # noqa: F401
from ._sparse_semi_structured_apply import _sparse_semi_structured_apply  # noqa: F401
from ._sparse_softmax import (  # noqa: F401
    _sparse_softmax,
    _sparse_softmax_int,
    _sparse_softmax_out,
    coalesce,
)
from ._stack import _stack  # noqa: F401
from ._thnn_fused_lstm_cell import _thnn_fused_lstm_cell
from ._thnn_fused_lstm_cell_backward_impl import _thnn_fused_lstm_cell_backward_impl
from ._transform_bias_rescale_qkv import _transform_bias_rescale_qkv
from ._unsafe_masked_index import _unsafe_masked_index, unsafe_masked_index_backward
from ._upsample_lanczos2d_aa_backward import (  # noqa: F401
    upsample_lanczos2d_aa_backward,
    upsample_lanczos2d_aa_backward_grad_input,
)
from ._upsample_nearest_exact2d_backward import _upsample_nearest_exact2d_backward
from ._validate_sparse_csr_tensor_args import (  # noqa: F401
    _validate_sparse_csr_tensor_args,
)
from ._weight_norm_differentiable_backward import (  # noqa: F401
    weight_norm_differentiable_backward,
)
from .abs import abs, abs_, abs_backward
from .absolute import absolute, absolute_
from .acos import acos, acos_
from .acosh import acosh, acosh_, acosh_backward  # noqa: F401
from .adaptive_avg_pool1d import adaptive_avg_pool1d
from .adaptive_avg_pool2d import adaptive_avg_pool2d, adaptive_avg_pool2d_out
from .adaptive_avg_pool2d_backward import _adaptive_avg_pool2d_backward
from .adaptive_avg_pool3d import (  # noqa: F401
    _adaptive_avg_pool3d,
    adaptive_avg_pool3d,
    adaptive_avg_pool3d_out,
)
from .adaptive_avg_pool3d_backward import (  # noqa: F401
    _adaptive_avg_pool3d_backward,
    adaptive_avg_pool3d_backward_grad_input,
)
from .adaptive_max_pool1d import adaptive_max_pool1d  # noqa: F401
from .adaptive_max_pool2d import adaptive_max_pool2d
from .adaptive_max_pool2d_backward import adaptive_max_pool2d_backward
from .adaptive_max_pool3d import adaptive_max_pool3d
from .adaptive_max_pool3d_backward import adaptive_max_pool3d_backward
from .add import add, add_, add_backward
from .add_relu import _add_relu, _add_relu_  # noqa: F401
from .addbmm import addbmm, addbmm_  # noqa: F401
from .addcdiv import addcdiv, addcdiv_, addcdiv_out
from .addcmul import addcmul, addcmul_, addcmul_out
from .addcmul_backward import addcmul_backward
from .addmm import addmm, addmm_dtype, addmm_dtype_out, addmm_out  # noqa: F401
from .addmm_ import addmm_
from .addmm_activation import _addmm_activation
from .addmm_activation_out import _addmm_activation_out
from .addmv import addmv, addmv_, addmv_backward, addmv_out  # noqa: F401
from .addr import addr, addr_backward
from .addr_ import addr_
from .affine_grid_generator import affine_grid_generator  # noqa: F401
from .affine_grid_generator_backward import affine_grid_generator_backward  # noqa: F401
from .alias import alias_backward
from .alias_copy import alias_copy, alias_copy_out
from .all import all, all_dim, all_dims
from .alpha_dropout import alpha_dropout  # noqa: F401
from .alpha_dropout_ import alpha_dropout_  # noqa: F401
from .amax import amax
from .amax_backward import amax_backward
from .amin import amin, amin_, amin_backward
from .aminmax import aminmax
from .aminmax_reduce_all import _aminmax
from .and_scalar import and_scalar
from .and_tensor import and_tensor
from .angle import angle
from .any import any, any_dim, any_dims
from .apply_repetition_penalties import apply_repetition_penalties
from .arange import arange, arange_start
from .arccos import arccos, arccos_
from .arccosh import arccosh_  # noqa: F401
from .arcsin import arcsin, arcsin_, arcsin_out
from .arcsinh import arcsinh, arcsinh_, arcsinh_out  # noqa: F401
from .arctan import arctan, arctan_
from .arctan2 import arctan2, arctan2_
from .arctanh import arctanh, arctanh_, arctanh_out  # noqa: F401
from .argmax import argmax
from .argmin import argmin
from .argsort import argsort, argsort_stable  # noqa: F401
from .argwhere import argwhere
from .as_strided_copy import as_strided_copy, as_strided_copy_out
from .as_strided_scatter import as_strided_scatter
from .asin import asin, asin_
from .asinh_ import asinh_  # noqa: F401
from .assert_async import _assert_async
from .atan import atan, atan_
from .atan2 import atan2, atan2_
from .atan2_out import atan2_out
from .atanh import atanh, atanh_  # noqa: F401
from .attention import (  # noqa: F401
    ScaleDotProductAttention,
    _scaled_dot_product_attention_math,
    _scaled_dot_product_attention_math_for_mps,
    _scaled_dot_product_cudnn_attention,
    _scaled_dot_product_flash_attention,
    cudnn_attention_forward,
    efficient_attention_backward,
    flash_attention_forward,
    flash_attn_varlen_func,
    scaled_dot_product_attention,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    scaled_dot_product_attention_math,
    scaled_dot_product_attention_math_for_mps,
    scaled_dot_product_cudnn_attention,
    scaled_dot_product_efficient_attention_backward,
)
from .avg_pool1d import avg_pool1d
from .avg_pool2d import avg_pool2d, avg_pool2d_backward
from .avg_pool3d import avg_pool3d
from .avg_pool3d_backward import avg_pool3d_backward
from .baddbmm import baddbmm, baddbmm_, baddbmm_backward, baddbmm_out
from .batch_norm import batch_norm, batch_norm_backward
from .batch_norm_backward_elemt import batch_norm_backward_elemt  # noqa: F401
from .batch_norm_backward_reduce import batch_norm_backward_reduce  # noqa: F401
from .batch_norm_no_update import batch_norm_no_update
from .batch_norm_stats import batch_norm_stats
from .batch_norm_update_stats import batch_norm_update_stats
from .bernoulli import bernoulli
from .bernoulli_ import bernoulli_
from .binary_cross_entropy import binary_cross_entropy, binary_cross_entropy_out
from .binary_cross_entropy_backward import binary_cross_entropy_backward
from .binary_cross_entropy_with_logits import binary_cross_entropy_with_logits
from .bitwise_and import (
    bitwise_and_scalar,
    bitwise_and_scalar_,
    bitwise_and_scalar_tensor,
    bitwise_and_tensor,
    bitwise_and_tensor_,
)
from .bitwise_left_shift import bitwise_left_shift, bitwise_left_shift_
from .bitwise_not import bitwise_not, bitwise_not_
from .bitwise_or import (
    bitwise_or_scalar,
    bitwise_or_scalar_,
    bitwise_or_scalar_tensor,
    bitwise_or_tensor,
    bitwise_or_tensor_,
)
from .bitwise_right_shift import bitwise_right_shift, bitwise_right_shift_  # noqa: F401
from .bitwise_xor import (  # noqa: F401
    bitwise_xor_scalar,
    bitwise_xor_scalar_,
    bitwise_xor_scalar_tensor,
    bitwise_xor_tensor,
    xor_,
    xor_scalar_,
    xor_scalar_tensor,
)
from .bitwise_xor_tensor_ import bitwise_xor_tensor_
from .blackman_window import blackman_window, blackman_window_periodic  # noqa: F401
from .block_diag import block_diag  # noqa: F401
from .bmm import bmm, bmm_out
from .bucketize import bucketize
from .cast_Byte import cast_Byte  # noqa: F401
from .cast_Char import cast_Char  # noqa: F401
from .cast_Double import cast_Double  # noqa: F401
from .cast_Float import cast_Float  # noqa: F401
from .cast_Half import cast_Half  # noqa: F401
from .cast_Int import cast_Int  # noqa: F401
from .cast_Long import cast_Long  # noqa: F401
from .cast_Short import cast_Short  # noqa: F401
from .cat import cat, cat_out
from .cauchy import cauchy, cauchy_  # noqa: F401
from .ccol_indices_copy import ccol_indices_copy, ccol_indices_copy_out  # noqa: F401
from .cdist import _cdist_forward, cdist
from .cdist_backward import _cdist_backward
from .ceil import ceil, ceil_, ceil_out
from .celu import celu, celu_
from .chain_matmul import chain_matmul, chain_matmul_out
from .channel_shuffle import channel_shuffle
from .cholesky_inverse import cholesky_inverse
from .cholesky_solve import cholesky_solve, cholesky_solve_out
from .choose_qparams_optimized import choose_qparams_optimized
from .choose_qparams_per_tensor import choose_qparams_per_tensor  # noqa: F401
from .chunk_cat import chunk_cat  # noqa: F401
from .chunk_cat import chunk_cat as _chunk_cat
from .chunk_gated_delta_rule_fwd import chunk_gated_delta_rule_fwd  # noqa: F401
from .clamp import (
    clamp,
    clamp_,
    clamp_max,
    clamp_max_,
    clamp_min,
    clamp_min_,
    clamp_tensor,
    clamp_tensor_,
)
from .clip import clip, clip_
from .clone import clone  # noqa: F401
from .col2im import col2im
from .col_indices_copy import col_indices_copy, col_indices_copy_out
from .column_stack import column_stack, column_stack_out
from .concatenate import concatenate
from .conj import conj
from .conj_physical import conj_physical
from .conj_physical_ import conj_physical_  # noqa: F401
from .conj_physical_backward_ import conj_physical_backward_
from .contiguous import contiguous
from .conv1d import conv1d
from .conv2d import conv2d
from .conv3d import conv3d
from .conv_depthwise2d import _conv_depthwise2d
from .conv_tbc import conv_tbc, conv_tbc_out  # noqa: F401
from .conv_transpose1d import conv_transpose1d
from .conv_transpose2d import conv_transpose2d
from .conv_transpose3d import conv_transpose3d
from .convert_indices_from_csr_to_coo import (  # noqa: F401
    _convert_indices_from_csr_to_coo,
)
from .convert_indices_from_csr_to_coo_out import (  # noqa: F401
    _convert_indices_from_csr_to_coo_out,
)
from .convolution import convolution  # noqa: F401
from .convolution_double_backward import _convolution_double_backward  # noqa: F401
from .convolution_overrideable_backward import convolution_overrideable_backward
from .copy import copy, copy_
from .copy_sparse_to_sparse_ import copy_sparse_to_sparse_
from .copysign import copysign, copysign_out
from .copysign_ import copysign_
from .copysign_backward_klx import copysign_backward
from .corrcoef import corrcoef
from .cos import cos, cos_
from .cosh import cosh, cosh_, cosh_out  # noqa: F401
from .cosine_embedding_loss import cosine_embedding_loss
from .count_nonzero import count_nonzero
from .cov import cov
from .cudnn_batch_norm import cudnn_batch_norm  # noqa: F401
from .cudnn_batch_norm_backward import cudnn_batch_norm_backward  # noqa: F401
from .cudnn_convolution import cudnn_convolution  # noqa: F401
from .cudnn_convolution_add_relu import (  # noqa: F401
    cudnn_convolution_add_relu,
    cudnn_convolution_add_relu_out,
)
from .cudnn_convolution_relu import (  # noqa: F401
    cudnn_convolution_relu,
    cudnn_convolution_relu_out,
)
from .cudnn_convolution_transpose import cudnn_convolution_transpose  # noqa: F401
from .cudnn_ctc_loss import cudnn_ctc_loss  # noqa: F401
from .cudnn_grid_sampler_backward import (  # noqa: F401
    cudnn_grid_sampler_backward,
    cudnn_grid_sampler_backward_out,
)
from .cummax import cummax
from .cummaxmin_backward import cummaxmin_backward
from .cummin import cummin
from .cumprod import cumprod, cumprod_
from .cumprod_backward import cumprod_backward
from .cumsum import cumsum, cumsum_out, normed_cumsum
from .cumsum_ import cumsum_
from .cumsum_backward import cumsum_backward
from .deg2rad import deg2rad, deg2rad_, deg2rad_out
from .deg2rad_backward import deg2rad_backward
from .dequantize import dequantize
from .det import det
from .detach_copy import detach_copy
from .diag import diag
from .diag_embed import diag_embed
from .diagflat import diagflat
from .diagonal import diagonal_backward
from .diagonal_copy import diagonal_copy
from .diagonal_scatter import diagonal_scatter
from .diagonal_scatter_backward import diagonal_scatter_backward
from .diff import diff
from .digamma import digamma
from .digamma_ import digamma_
from .dist import dist
from .div import (
    div_mode,
    div_mode_,
    divide,
    floor_divide,
    floor_divide_,
    remainder,
    remainder_,
    true_divide,
    true_divide_,
    true_divide_out,
    true_divide_tensor,
    true_divide_tensor_,
)
from .div_backward import div_backward
from .dot import dot
from .dot_backward import dot_backward
from .dropout import dropout, dropout_backward  # noqa: F401
from .dropout_ import dropout_  # noqa: F401
from .dstack import dstack  # noqa: F401
from .einsum import einsum
from .elu import elu, elu_, elu_backward
from .embedding import embedding, embedding_backward, embedding_dense_backward
from .embedding_bag import _embedding_bag, _embedding_bag_forward_only, embedding_bag
from .embedding_renorm_ import embedding_renorm_
from .embedding_spmdm import embedding_spmdm
from .embedding_spmdm_grad import embedding_spmdm_grad
from .empty import empty  # noqa: F401
from .empty_permuted import empty_permuted  # noqa: F401
from .eq import eq, eq_, eq_scalar, eq_scalar_
from .erf import erf, erf_, special_erf
from .erfc import erfc, erfc_, special_erfc  # noqa: F401
from .erfinv import erfinv
from .erfinv_ import erfinv_  # noqa: F401
from .exp import exp, exp_, exp_out
from .exp2 import exp2, exp2_
from .expand_copy import expand_copy
from .expm1 import expm1, expm1_, expm1_out
from .exponential import exponential  # noqa: F401
from .exponential_ import exponential_
from .eye import eye
from .eye_m import eye_m
from .fake_quantize_learnable_per_channel_affine import (
    _fake_quantize_learnable_per_channel_affine,
)
from .fake_quantize_per_channel_affine import (  # noqa: F401
    fake_quantize_per_channel_affine,
)
from .fake_quantize_per_channel_affine_cachemask import (  # noqa: F401
    fake_quantize_per_channel_affine_cachemask,
    fake_quantize_per_channel_affine_cachemask_out,
)
from .fake_quantize_per_channel_affine_cachemask_backward import (  # noqa: F401
    fake_quantize_per_channel_affine_cachemask_backward,
)
from .fake_quantize_per_tensor_affine import (  # noqa: F401
    fake_quantize_per_tensor_affine,
)
from .fake_quantize_per_tensor_affine_cachemask_backward import (  # noqa: F401
    fake_quantize_per_tensor_affine_cachemask_backward,
)
from .feature_alpha_dropout import feature_alpha_dropout
from .feature_alpha_dropout_ import feature_alpha_dropout_
from .feature_dropout import feature_dropout, feature_dropout_
from .fft_ifftshift import fft_ifftshift
from .fft_irfftn import fft_irfftn  # noqa: F401
from .fft_rfft import fft_rfft  # noqa: F401
from .fill import (
    fill_scalar,
    fill_scalar_,
    fill_scalar_out,
    fill_tensor,
    fill_tensor_,
    fill_tensor_out,
)
from .fix import fix, fix_out  # noqa: F401
from .fix_ import fix_  # noqa: F401
from .flatten_dense_tensors import flatten_dense_tensors
from .flip import flip
from .fliplr import fliplr
from .flipud import flipud  # noqa: F401
from .float_power_ import (  # noqa: F401  (registered via _FULL_CONFIG)
    float_power_scalar_tensor,
    float_power_scalar_tensor_out,
    float_power_tensor_scalar,
    float_power_tensor_scalar_,
    float_power_tensor_scalar_out,
    float_power_tensor_tensor_,
    float_power_tensor_tensor_out,
)
from .float_power_tensor_tensor import float_power_tensor_tensor
from .floor import floor, floor_, floor_out
from .fmax import fmax, fmax_out
from .fmin import fmin, fmin_out
from .fmod import fmod_scalar, fmod_scalar_, fmod_tensor, fmod_tensor_
from .foreach_acos import _foreach_acos, _foreach_acos_  # noqa: F401
from .foreach_clamp_max_list_ import _foreach_clamp_max__List  # noqa: F401
from .foreach_div import (  # noqa: F401
    _foreach_div__List,
    _foreach_div__Tensor,
    _foreach_div_List,
    _foreach_div_Tensor,
)
from .foreach_erf import _foreach_erf, _foreach_erf_  # noqa: F401
from .foreach_log1p import _foreach_log1p, _foreach_log1p_  # noqa: F401
from .foreach_maximum_backward import foreach_maximum_backward  # noqa: F401
from .fractional_max_pool2d import fractional_max_pool2d, fractional_max_pool2d_backward
from .fractional_max_pool3d import fractional_max_pool3d
from .fractional_max_pool3d_backward import fractional_max_pool3d_backward
from .frexp import frexp
from .frobenius_norm import frobenius_norm
from .full import full
from .full_like import full_like
from .fused_experts_impl import (
    fused_experts_impl,
    inplace_fused_experts,
    outplace_fused_experts,
)
from .fused_moving_avg_obs_fake_quant import (  # noqa: F401
    fused_moving_avg_obs_fake_quant,
)
from .fw_primal_copy import _fw_primal_copy, _fw_primal_copy_out  # noqa: F401
from .gather import gather, gather_backward
from .gcd import gcd, gcd_out
from .gcd_inplace import gcd_
from .ge import (
    ge,
    ge_scalar,
    greater_equal,
    greater_equal_,
    greater_equal_scalar,
    greater_equal_scalar_,
    greater_equal_tensor_,
)
from .ge_backward_ import ge_backward_
from .gelu import gelu, gelu_, gelu_backward
from .geometric import geometric, geometric_  # noqa: F401
from .geqrf import geqrf
from .ger import ger  # noqa: F401
from .glu import glu, glu_backward
from .gradient import gradient
from .greater import greater, greater_out, greater_scalar, greater_scalar_out
from .greater_ import greater_
from .grid_sample import grid_sample  # noqa: F401
from .grid_sampler import grid_sampler
from .grid_sampler_2d import grid_sampler_2d
from .grid_sampler_2d_backward import grid_sampler_2d_backward
from .grid_sampler_3d import grid_sampler_3d
from .grid_sampler_3d_backward import grid_sampler_3d_backward
from .grouped_mm import group_mm
from .groupnorm import group_norm, group_norm_backward
from .gru import gru, gru_data
from .gru_cell import gru_cell
from .gt import gt, gt_scalar, gt_scalar_, gt_tensor_
from .hadamard_transform import hadamard_transform  # noqa: F401
from .hardshrink import hardshrink, hardshrink_out
from .hardshrink_backward import (  # noqa: F401
    hardshrink_backward,
    hardshrink_backward_grad_input,
)
from .hardsigmoid import hardsigmoid, hardsigmoid_, hardsigmoid_out
from .hardsigmoid_backward import hardsigmoid_backward  # noqa: F401
from .hardswish_ import hardswish_  # noqa: F401
from .hardtanh import hardtanh, hardtanh_out  # noqa: F401
from .hardtanh_ import hardtanh_  # noqa: F401
from .hardtanh_backward import hardtanh_backward  # noqa: F401
from .hash_tensor import hash_tensor
from .heaviside_ import heaviside_  # noqa: F401
from .hinge_embedding_loss import hinge_embedding_loss
from .histc import histc
from .histogramdd import histogramdd
from .histogramdd_from_bin_cts import (
    _histogramdd_from_bin_cts,
    _histogramdd_from_bin_cts_out,
)
from .hstack import hstack
from .hypot import hypot, hypot_, hypot_out
from .i0 import i0, i0_out
from .i0_ import i0_
from .igamma_ import igamma_  # noqa: F401
from .igammac import igammac, igammac_out
from .igammac_ import igammac_
from .im2col import im2col
from .index import index
from .index_add import index_add, index_add_
from .index_copy_ import (  # noqa: F401  (registered via _FULL_CONFIG)
    index_copy,
    index_copy_,
)
from .index_fill import index_fill, index_fill_  # noqa: F401
from .index_put import index_put, index_put_
from .index_put_impl import _index_put_impl_
from .index_reduce import index_reduce_
from .index_reduce_functional import (
    index_reduce,
    index_reduce_backward,
    index_reduce_out,
)
from .index_select import index_select
from .index_select_backward import index_select_backward
from .indices_copy import indices_copy, indices_copy_out  # noqa: F401
from .infinitely_differentiable_gelu_backward import (
    infinitely_differentiable_gelu_backward,
)
from .int_mm import int_mm, int_mm_out  # noqa: F401
from .int_repr import int_repr
from .inverse import inverse
from .ior_scalar import ior_scalar
from .ior_tensor import ior_tensor
from .is_same_size import is_same_size  # noqa: F401
from .isclose import allclose, isclose
from .isfinite import isfinite
from .isin import isin
from .isinf import isinf
from .isnan import isnan
from .isneginf import isneginf, isneginf_out
from .isposinf import isposinf
from .isreal import isreal  # noqa: F401
from .istft import istft
from .ixor import ixor
from .jagged_to_padded_dense_forward import jagged_to_padded_dense_forward
from .kaiser_window import kaiser_window, kaiser_window_beta, kaiser_window_periodic
from .kl_div import kl_div  # noqa: F401
from .kron import kron
from .kthvalue import kthvalue
from .l1_loss import l1_loss  # noqa: F401
from .layernorm import layer_norm, layer_norm_backward
from .lcm import lcm, lcm_
from .ldexp import ldexp, ldexp_, ldexp_out  # noqa: F401
from .le import le, le_, le_scalar, le_scalar_
from .leaky_relu import leaky_relu, leaky_relu_, leaky_relu_backward, leaky_relu_out
from .lerp import lerp_scalar, lerp_scalar_, lerp_tensor, lerp_tensor_
from .less_equal import less_equal, less_equal_scalar
from .less_equal_ import less_equal_, less_equal_scalar_
from .lgamma import lgamma, lgamma_
from .lift_fresh_copy import lift_fresh_copy
from .linalg_cholesky import linalg_cholesky
from .linalg_cross import linalg_cross, linalg_cross_out
from .linalg_det import linalg_det, linalg_det_out
from .linalg_det_backward import _linalg_det, _linalg_det_impl, linalg_det_backward
from .linalg_eigh import _linalg_eigh, linalg_eigh  # noqa: F401
from .linalg_eigvalsh import linalg_eigvalsh, linalg_eigvalsh_out
from .linalg_householder_product import linalg_householder_product
from .linalg_inv import linalg_inv
from .linalg_inv_ex import linalg_inv_ex
from .linalg_ldl_factor import ldl_factor
from .linalg_ldl_factor_ex import ldl_factor_ex
from .linalg_ldl_solve import linalg_ldl_solve
from .linalg_lstsq import linalg_lstsq
from .linalg_lu import linalg_lu, linalg_lu_out  # noqa: F401
from .linalg_lu_factor import linalg_lu_factor, linalg_lu_factor_out
from .linalg_lu_factor_ex import linalg_lu_factor_ex, linalg_lu_factor_ex_out
from .linalg_lu_solve import linalg_lu_solve
from .linalg_matrix_exp import linalg_matrix_exp, linalg_matrix_exp_out
from .linalg_matrix_norm import linalg_matrix_norm, linalg_matrix_norm_out
from .linalg_matrix_rank import (
    linalg_matrix_rank,
    linalg_matrix_rank_out,
    linalg_matrix_rank_tol,
    linalg_matrix_rank_tol_out,
)
from .linalg_multi_dot import linalg_multi_dot_out
from .linalg_multi_dot_kernel import linalg_multi_dot
from .linalg_norm import linalg_norm
from .linalg_polar import linalg_polar, linalg_polar_out
from .linalg_qr import linalg_qr, linalg_qr_out
from .linalg_slogdet import linalg_slogdet
from .linalg_solve import linalg_solve
from .linalg_solve_ex import _linalg_solve_ex, linalg_solve_ex  # noqa: F401
from .linalg_solve_triangular import (
    linalg_solve_triangular,
    linalg_solve_triangular_out,
)
from .linalg_svd import linalg_svd
from .linalg_svd_backward import _linalg_svd, linalg_svd_backward
from .linalg_svdvals import linalg_svdvals
from .linalg_tensorinv import linalg_tensorinv, linalg_tensorinv_out
from .linalg_tensorsolve import linalg_tensorsolve
from .linalg_vander import linalg_vander
from .linear import linear
from .linear_backward import linear_backward
from .linspace import linspace
from .log import log
from .log1p import log1p, log1p_
from .log2 import log2, log2_
from .log10 import log10, log10_, log10_out  # noqa: F401
from .log_ import log_  # noqa: F401
from .log_sigmoid import log_sigmoid
from .log_sigmoid_backward import log_sigmoid_backward, log_sigmoid_backward_out
from .log_sigmoid_forward import log_sigmoid_forward
from .log_softmax import (
    log_softmax,
    log_softmax_backward,
    log_softmax_backward_out,
    log_softmax_out,
)
from .logaddexp import logaddexp, logaddexp_out
from .logaddexp2 import logaddexp2
from .logaddexp2_out import logaddexp2_out
from .logcumsumexp import logcumsumexp, logcumsumexp_out
from .logdet import logdet
from .logical_and import logical_and, logical_and_
from .logical_not import logical_not, logical_not_
from .logical_or import logical_or, logical_or_
from .logical_xor import logical_xor, logical_xor_
from .logit import logit, logit_out
from .logit_ import logit_
from .logit_backward import logit_backward  # noqa: F401  (registered via _FULL_CONFIG)
from .logspace import logspace
from .logsumexp import logsumexp
from .lstm import lstm
from .lstm_cell import lstm_cell
from .lt import less_, less_scalar_, lt, lt_, lt_scalar, lt_scalar_
from .lu_solve import lu_solve, lu_solve_out
from .lu_unpack import lu_unpack, lu_unpack_backward, lu_unpack_out
from .make_dual_copy import _make_dual_copy_out  # noqa: F401
from .margin_ranking_loss import margin_ranking_loss
from .masked_fill import masked_fill, masked_fill_
from .masked_scatter import masked_scatter, masked_scatter_
from .masked_scatter_backward import masked_scatter_backward
from .masked_select import masked_select
from .masked_select_backward import masked_select_backward
from .matmul_bf16 import matmul_bf16  # noqa: F401
from .matmul_int8 import matmul_int8  # noqa: F401
from .matmuladd import matmuladd
from .matrix_exp_backward import matrix_exp_backward
from .matrix_power import matrix_power, matrix_power_out
from .max import evenly_distribute_backward, max, max_backward, max_dim
from .max_pool1d_with_indices import max_pool1d, max_pool1d_with_indices  # noqa: F401
from .max_pool2d_with_indices import (
    max_pool2d_backward,
    max_pool2d_with_indices,
    max_pool2d_with_indices_backward,
)
from .max_pool3d_backward import max_pool3d_with_indices_backward
from .max_pool3d_with_indices import (  # noqa: F401
    max_pool3d_backward,
    max_pool3d_with_indices,
)
from .max_unpool2d import max_unpool2d, max_unpool2d_backward  # noqa: F401
from .max_unpool3d import max_unpool3d, max_unpool3d_backward  # noqa: F401
from .maximum import maximum
from .mean import mean, mean_dim
from .median import median, median_dim, median_dim_values, median_out
from .min import min, min_dim
from .minimum import minimum
from .miopen_batch_norm import miopen_batch_norm
from .miopen_batch_norm_backward import miopen_batch_norm_backward
from .mish import mish, mish_
from .mish_backward import mish_backward
from .mixed_dtypes_linear import mixed_dtypes_linear
from .mm import mm, mm_out
from .mode import mode
from .moe_load_balance_loss import moe_load_balance_loss
from .moe_sum import moe_sum
from .mse_loss import mse_loss
from .mse_loss_backward import mse_loss_backward
from .msort import msort, msort_out  # noqa: F401
from .mul import mul, mul_
from .multi_margin_loss import (
    multi_margin_loss,
    multi_margin_loss_backward,
    multi_margin_loss_backward_out,
    multi_margin_loss_out,
)
from .multilabel_margin_loss import multilabel_margin_loss
from .multilabel_margin_loss_backward import multilabel_margin_loss_backward
from .multilabel_margin_loss_forward import multilabel_margin_loss_forward
from .multinomial import multinomial
from .multiply import multiply
from .multiply_ import multiply_
from .mv import mv, mv_cluster  # noqa: F401
from .mvlgamma import mvlgamma
from .mvlgamma_ import mvlgamma_
from .nan_to_num import nan_to_num
from .nan_to_num_inplace import nan_to_num_
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .nanquantile import (  # noqa: F401
    nanquantile,
    nanquantile_out,
    nanquantile_scalar,
    nanquantile_scalar_out,
)
from .nansum import nansum, nansum_out
from .narrow_copy import narrow_copy
from .native_batch_norm import native_batch_norm
from .native_batch_norm_legit import (
    _native_batch_norm_legit,
    _native_batch_norm_legit_no_stats,
    _native_batch_norm_legit_no_stats_out,
    _native_batch_norm_legit_out,
    native_batch_norm_legit,
    native_batch_norm_legit_no_stats,
    native_batch_norm_legit_no_stats_out,
    native_batch_norm_legit_out,
)
from .native_batch_norm_legit_functional import (
    _native_batch_norm_legit_functional,
    native_batch_norm_legit_functional,
)
from .native_batch_norm_legit_no_training import native_batch_norm_legit_no_training
from .native_channel_shuffle import native_channel_shuffle
from .native_dropout_backward import native_dropout_backward
from .native_group_norm import native_group_norm
from .native_layer_norm import native_layer_norm
from .ne import ne, ne_, ne_scalar, ne_scalar_
from .neg import neg, neg_
from .neg_view_copy import (
    _neg_view_copy,
    _neg_view_copy_out,
    neg_view_copy,
    neg_view_copy_out,
)
from .negative import negative
from .negative_ import negative_
from .nested_select_backward import (  # noqa: F401
    _nested_select_backward,
    nested_select_backward,
)
from .nested_tensor_from_mask import _nested_tensor_from_mask, nested_tensor_from_mask
from .nested_tensor_from_mask_left_aligned import (  # noqa: F401
    _nested_tensor_from_mask_left_aligned,
    nested_tensor_from_mask_left_aligned,
)
from .nested_tensor_from_tensor_list import (
    _nested_tensor_from_tensor_list,
    nested_tensor_from_tensor_list,
)
from .nested_view_from_buffer_backward import (
    _nested_view_from_buffer_backward,
    nested_view_from_buffer_backward,
)
from .new_full import new_full
from .new_ones import new_ones
from .new_zeros import new_zeros
from .new_zeros_with_same_feature_meta import (
    _new_zeros_with_same_feature_meta,
    new_zeros_with_same_feature_meta,
)
from .nextafter import nextafter, nextafter_
from .nllloss import (
    nll_loss2d,
    nll_loss2d_backward,
    nll_loss2d_forward,
    nll_loss2d_forward_backward,
    nll_loss_backward,
    nll_loss_forward,
    nll_loss_forward_backward,
    nll_loss_nd_backward,
    nll_loss_nd_forward,
)
from .nnpack_spatial_convolution import nnpack_spatial_convolution
from .nonzero import nonzero
from .nonzero_numpy import nonzero_numpy
from .nonzero_static import nonzero_static, nonzero_static_out  # noqa: F401
from .norm import norm, norm_scalar, norm_scalaropt_dim
from .norm_except_dim import norm_except_dim  # noqa: F401
from .normal import (
    normal_,
    normal_float_tensor,
    normal_tensor_float,
    normal_tensor_tensor,
)
from .normal_functional import normal_functional
from .not_equal import not_equal, not_equal_scalar
from .nuclear_norm import nuclear_norm  # noqa: F401
from .one_hot import one_hot
from .ones import ones
from .ones_like import ones_like
from .or_scalar import or_scalar
from .or_tensor import or_tensor
from .orgqr import orgqr, orgqr_out
from .ormqr import ormqr
from .pack_padded_sequence import _pack_padded_sequence, pack_padded_sequence
from .pad import constant_pad_nd, pad
from .pad_circular import _pad_circular, pad_circular  # noqa: F401
from .pad_enum import _pad_enum, pad_enum
from .pad_packed_sequence import _pad_packed_sequence, pad_packed_sequence
from .pad_sequence import pad_sequence
from .pairwise_distance import pairwise_distance
from .pdist_forward import pdist_forward
from .permute_copy import permute_copy
from .pinverse import pinverse  # noqa: F401
from .pixel_unshuffle import pixel_unshuffle, pixel_unshuffle_out
from .polar import polar
from .polygamma import polygamma, polygamma_, polygamma_out
from .pow import (
    pow_scalar,
    pow_tensor_scalar,
    pow_tensor_scalar_,
    pow_tensor_tensor,
    pow_tensor_tensor_,
)
from .prelu import prelu
from .prod import prod, prod_dim
from .quantile import quantile
from .quantize_per_tensor import (  # noqa: F401
    quantize_per_tensor,
    quantize_per_tensor_out,
)
from .quantized_batch_norm import (  # noqa: F401
    quantized_batch_norm,
    quantized_batch_norm_out,
)
from .quantized_lstm import quantized_lstm
from .quantized_max_pool3d import quantized_max_pool3d, quantized_max_pool3d_out
from .rad2deg import rad2deg, rad2deg_
from .rand import rand
from .rand_like import rand_like
from .randint_like import randint_like
from .randn import randn
from .randn_like import randn_like
from .randperm import randperm
from .range import range  # noqa: F401
from .ravel import ravel
from .reciprocal import reciprocal, reciprocal_
from .reflection_pad1d import reflection_pad1d, reflection_pad1d_out
from .reflection_pad1d_backward import reflection_pad1d_backward
from .reflection_pad2d import reflection_pad2d, reflection_pad2d_out
from .reflection_pad2d_backward import reflection_pad2d_backward
from .reflection_pad3d import reflection_pad3d, reflection_pad3d_out  # noqa: F401
from .reflection_pad3d_backward import reflection_pad3d_backward
from .relu import relu, relu_
from .relu6 import relu6, relu6_  # noqa: F401
from .renorm import renorm, renorm_
from .repeat import repeat
from .repeat_interleave import (
    repeat_interleave_self_int,
    repeat_interleave_self_tensor,
    repeat_interleave_tensor,
)
from .replication_pad1d import replication_pad1d, replication_pad1d_out
from .replication_pad2d import replication_pad2d, replication_pad2d_out
from .replication_pad2d_backward import (
    replication_pad2d_backward,
    replication_pad2d_backward_grad_input,
)
from .replication_pad3d import replication_pad3d  # noqa: F401
from .replication_pad3d_backward import replication_pad3d_backward  # noqa: F401
from .resize import resize, resize_
from .resize_as import resize_as  # noqa: F401
from .resize_output import (  # noqa: F401
    _resize_output,
    _resize_output_,
    resize_output,
    resize_output_,
)
from .resolve_conj import resolve_conj
from .resolve_neg import resolve_neg
from .rms_norm import rms_norm, rms_norm_backward, rms_norm_forward  # noqa: F401
from .rnn_relu import rnn_relu
from .rnn_relu_cell import rnn_relu_cell  # noqa: F401
from .rnn_tanh import rnn_tanh
from .rnn_tanh_cell import rnn_tanh_cell  # noqa: F401
from .roll import roll
from .rot90 import rot90
from .round import round, round_, round_out
from .row_indices_copy import row_indices_copy, row_indices_copy_out
from .row_stack import row_stack, row_stack_out  # noqa: F401
from .rowwise_prune import _rowwise_prune, rowwise_prune  # noqa: F401
from .rrelu_ import rrelu_  # noqa: F401
from .rrelu_with_noise import rrelu_with_noise, rrelu_with_noise_  # noqa: F401
from .rrelu_with_noise_backward import rrelu_with_noise_backward
from .rsqrt import rsqrt, rsqrt_
from .rsub import rsub, rsub_scalar, rsub_tensor  # noqa: F401
from .safe_softmax import _safe_softmax
from .scalar_tensor import scalar_tensor
from .scaled_dot_product_efficient_attention import (
    _scaled_dot_product_efficient_attention,
    scaled_dot_product_efficient_attention,
)
from .scaled_dot_product_fused_attention_overrideable import (
    _scaled_dot_product_fused_attention_overrideable,
    scaled_dot_product_fused_attention_overrideable,
)
from .scaled_grouped_mm import scaled_grouped_mm
from .scaled_modified_bessel_k0 import (
    special_scaled_modified_bessel_k0 as _scaled_bessel_k0_fn,
)
from .scaled_softmax import scaled_softmax_backward, scaled_softmax_forward
from .scatter import scatter, scatter_
from .scatter_add_ import scatter_add, scatter_add_
from .scatter_reduce import (
    scatter_reduce,
    scatter_reduce_,
    scatter_reduce_backward,
    scatter_reduce_out,
)
from .searchsorted import (
    searchsorted,
    searchsorted_out,
    searchsorted_scalar,
    searchsorted_scalar_out,
)
from .segment_reduce import (
    _segment_reduce_backward,
    _segment_reduce_backward_out,
    segment_reduce,
    segment_reduce_out,
)
from .select_backward import select_backward
from .select_scatter import select_scatter
from .selu import selu, selu_
from .sgn import sgn, sgn_out
from .sgn_ import sgn_
from .sigmoid import sigmoid, sigmoid_, sigmoid_backward
from .sign import sign, sign_out
from .sign_ import sign_  # noqa: F401
from .signbit import signbit, signbit_out
from .silu import silu, silu_, silu_backward
from .sin import sin, sin_
from .sinc import sinc, sinc_, special_sinc
from .sinh import sinh, sinh_  # noqa: F401
from .slice_backward import slice_backward
from .slice_copy import slice_copy, slice_copy_out  # noqa: F401
from .slice_scatter import slice_scatter
from .slow_conv2d_forward import _slow_conv2d_forward, slow_conv2d_forward  # noqa: F401
from .slow_conv_dilated2d import (  # noqa: F401
    slow_conv_dilated2d,
    slow_conv_dilated2d_out,
)
from .slow_conv_dilated3d import slow_conv_dilated3d, slow_conv_dilated3d_out
from .smooth_l1_loss import smooth_l1_loss, smooth_l1_loss_backward, smooth_l1_loss_out
from .sobol_engine_ff_ import _sobol_engine_ff_, sobol_engine_ff_  # noqa: F401
from .soft_margin_loss import soft_margin_loss, soft_margin_loss_out  # noqa: F401
from .soft_margin_loss_backward import soft_margin_loss_backward
from .softmax import softmax, softmax_backward, softmax_backward_out, softmax_out
from .softplus import softplus, softplus_backward, softplus_backward_out
from .softshrink import softshrink, softshrink_out
from .sort import sort, sort_stable
from .sparse_broadcast_to import sparse_broadcast_to  # noqa: F401
from .sparse_broadcast_to_copy import sparse_broadcast_to_copy  # noqa: F401
from .sparse_bsc_tensor_unsafe import sparse_bsc_tensor_unsafe  # noqa: F401
from .sparse_compressed_tensor import sparse_compressed_tensor  # noqa: F401
from .sparse_coo_tensor import sparse_coo_tensor  # noqa: F401
from .sparse_coo_tensor_with_dims_and_tensors import (  # noqa: F401
    sparse_coo_tensor_with_dims_and_tensors,
    sparse_coo_tensor_with_dims_and_tensors_backward,
    sparse_coo_tensor_with_dims_and_tensors_out,
)
from .sparse_csr_prod import sparse_csr_prod, sparse_csr_prod_out  # noqa: F401
from .sparse_mask import sparse_mask, sparse_mask_out  # noqa: F401
from .sparse_mask_projection import (  # noqa: F401
    _sparse_mask_projection,
    _sparse_mask_projection_out,
    sparse_mask_projection,
)
from .sparse_mm_reduce_impl import (  # noqa: F401
    _sparse_mm_reduce_impl,
    sparse_mm_reduce_impl,
)
from .sparse_sampled_addmm import (  # noqa: F401
    sparse_sampled_addmm,
    sparse_sampled_addmm_out,
)
from .sparse_semi_structured_apply_dense import (  # noqa: F401
    _sparse_semi_structured_apply_dense,
    sparse_semi_structured_apply_dense,
)
from .sparse_semi_structured_linear import (  # noqa: F401
    _sparse_semi_structured_linear,
    sparse_semi_structured_linear,
)
from .sparse_semi_structured_mm import (  # noqa: F401
    _sparse_semi_structured_mm,
    sparse_semi_structured_mm,
)
from .sparse_softmax_backward_data import (  # noqa: F401
    _sparse_softmax_backward_data,
    _sparse_softmax_backward_data_out,
    sparse_softmax_backward_data,
)
from .sparse_sparse_matmul import (  # noqa: F401
    _sparse_sparse_matmul,
    _sparse_sparse_matmul_out,
    sparse_sparse_matmul,
)
from .sparse_sum_backward import (  # noqa: F401
    _sparse_sum_backward,
    _sparse_sum_backward_out,
    sparse_sum_backward,
)
from .special_bessel_j0 import special_bessel_j0
from .special_bessel_j1 import special_bessel_j1
from .special_bessel_y0 import special_bessel_y0
from .special_bessel_y1 import special_bessel_y1
from .special_chebyshev_polynomial_t import (  # noqa: F401
    special_chebyshev_polynomial_t,
    special_chebyshev_polynomial_t_out,
)
from .special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from .special_chebyshev_polynomial_v import special_chebyshev_polynomial_v
from .special_chebyshev_polynomial_w import (
    special_chebyshev_polynomial_w,
    special_chebyshev_polynomial_w_out,
)
from .special_digamma import special_digamma
from .special_erfcx import special_erfcx
from .special_erfinv import special_erfinv, special_erfinv_, special_erfinv_out
from .special_exp2 import special_exp2
from .special_expit import special_expit
from .special_expm1 import special_expm1
from .special_gammainc import special_gammainc
from .special_gammaincc import special_gammaincc
from .special_gammaln import special_gammaln
from .special_gammaln_out import special_gammaln_out
from .special_hermite_polynomial_h import special_hermite_polynomial_h
from .special_i0 import special_i0, special_i0_out  # noqa: F401
from .special_i0e import special_i0e, special_i0e_out
from .special_i1 import special_i1, special_i1_out  # noqa: F401
from .special_i1e import special_i1e, special_i1e_out
from .special_legendre_polynomial_p import special_legendre_polynomial_p
from .special_log1p import special_log1p  # noqa: F401  (kunlunxin override)
from .special_log1p import special_log1p_out
from .special_log_ndtr import special_log_ndtr, special_log_ndtr_  # noqa: F401
from .special_log_softmax import special_log_softmax
from .special_logit import special_logit, special_logit_out  # noqa: F401
from .special_logsumexp import special_logsumexp
from .special_modified_bessel_i0 import (  # noqa: F401
    special_modified_bessel_i0,
    special_modified_bessel_i0_out,
)
from .special_modified_bessel_i1 import (
    special_modified_bessel_i1,
    special_modified_bessel_i1_out,
)
from .special_modified_bessel_k0 import (
    special_modified_bessel_k0,
    special_modified_bessel_k0_out,
)
from .special_multigammaln import special_multigammaln
from .special_ndtr import special_ndtr
from .special_ndtri import special_ndtri
from .special_round import special_round, special_round_out
from .special_scaled_modified_bessel_k0 import (  # noqa: F401
    special_scaled_modified_bessel_k0_out,
)
from .special_scaled_modified_bessel_k1 import (  # noqa: F401
    special_scaled_modified_bessel_k1,
    special_scaled_modified_bessel_k1_out,
)
from .special_shifted_chebyshev_polynomial_t import (
    special_shifted_chebyshev_polynomial_t,
)
from .special_shifted_chebyshev_polynomial_u import (
    special_shifted_chebyshev_polynomial_u,
    special_shifted_chebyshev_polynomial_u_,
)
from .special_shifted_chebyshev_polynomial_v import (
    special_shifted_chebyshev_polynomial_v,
)
from .special_shifted_chebyshev_polynomial_w import (
    special_shifted_chebyshev_polynomial_w,
)
from .special_softmax import special_softmax
from .special_spherical_bessel_j0 import special_spherical_bessel_j0  # noqa: F401
from .special_xlog1py import special_xlog1py
from .special_zeta import (
    special_zeta,
    special_zeta_out,
    special_zeta_scalar_tensor,
    special_zeta_scalar_tensor_out,
    special_zeta_tensor_scalar,
    special_zeta_tensor_scalar_out,
)
from .split_copy import split_copy
from .split_with_sizes_copy import split_with_sizes_copy  # noqa: F401
from .spsolve import spsolve
from .sqrt import sqrt, sqrt_
from .square import square, square_out
from .square_ import square_
from .squeeze_copy import squeeze_copy  # noqa: F401
from .sspaddmm import sspaddmm, sspaddmm_out  # noqa: F401
from .stack import stack
from .stage_deepseek_v4_mega_moe_inputs import stage_deepseek_v4_mega_moe_inputs
from .std import std
from .std_mean import std_mean_correction  # noqa: F401
from .stft import stft, stft_center  # noqa: F401
from .sub import sub, sub_, subtract, subtract_
from .sum import sum, sum_dim, sum_dim_out, sum_out
from .t_copy import t_copy, t_copy_out
from .take import take, take_out
from .take_along_dim import take_along_dim_kernel  # noqa: F401
from .tan import tan, tan_
from .tanh import tanh, tanh_, tanh_backward
from .te_rmsnorm import te_rmsnorm_bwd, te_rmsnorm_fwd
from .tensordot_out import tensordot_out  # noqa: F401
from .thnn_differentiable_gru_cell_backward import (  # noqa: F401
    _thnn_differentiable_gru_cell_backward,
    thnn_differentiable_gru_cell_backward,
)
from .thnn_differentiable_lstm_cell_backward import (  # noqa: F401
    _thnn_differentiable_lstm_cell_backward,
)
from .thnn_fused_gru_cell import (
    _thnn_fused_gru_cell,
    _thnn_fused_gru_cell_out,
    thnn_fused_gru_cell,
    thnn_fused_gru_cell_out,
)
from .thnn_fused_gru_cell_backward import (
    _thnn_fused_gru_cell_backward,
    _thnn_fused_gru_cell_backward_out,
)
from .thnn_fused_lstm_cell_backward import (
    _thnn_fused_lstm_cell_backward,
    thnn_fused_lstm_cell_backward,
)
from .threshold import threshold, threshold_, threshold_backward
from .tile import tile
from .to import to_copy
from .to_dense_backward import to_dense_backward  # noqa: F401
from .topk import topk
from .trace import trace
from .transpose_copy import transpose_copy
from .trapezoid import trapezoid_x  # noqa: F401
from .trapz import trapz  # noqa: F401
from .triangular_solve import triangular_solve, triangular_solve_out  # noqa: F401
from .tril import tril, tril_, tril_out
from .tril_indices import tril_indices  # noqa: F401
from .triplet_margin_loss import triplet_margin_loss  # noqa: F401
from .triu import triu, triu_
from .triu_indices import triu_indices  # noqa: F401
from .trunc import trunc, trunc_
from .unbind_copy import unbind_copy  # noqa: F401
from .unfold_copy import unfold_copy
from .uniform import uniform_  # noqa: F401
from .unique import _unique2
from .unique_consecutive import unique_consecutive
from .unique_dim import unique_dim
from .unique_dim_consecutive import unique_dim_consecutive
from .unsafe_index import unsafe_index, unsafe_index_backward
from .unsafe_index_put import unsafe_index_put, unsafe_index_put_backward
from .unsafe_masked_index_put_accumulate import (
    _unsafe_masked_index_put_accumulate,
    unsafe_masked_index_put_accumulate,
)
from .upsample_bicubic2d_aa import _upsample_bicubic2d_aa
from .upsample_bicubic2d_aa_backward import _upsample_bicubic2d_aa_backward
from .upsample_bilinear2d import upsample_bilinear2d  # noqa: F401
from .upsample_bilinear2d_aa import (  # noqa: F401
    _upsample_bilinear2d_aa,
    upsample_bilinear2d_aa,
)
from .upsample_bilinear2d_backward import (  # noqa: F401
    upsample_bilinear2d_backward,
    upsample_bilinear2d_backward_grad_input,
)
from .upsample_lanczos2d_aa import (  # noqa: F401
    _upsample_lanczos2d_aa,
    _upsample_lanczos2d_aa_out,
    _upsample_lanczos2d_aa_vec,
)
from .upsample_linear1d import upsample_linear1d
from .upsample_linear1d_backward import upsample_linear1d_backward
from .upsample_nearest1d import upsample_nearest1d
from .upsample_nearest1d_backward import (  # noqa: F401
    upsample_nearest1d_backward,
    upsample_nearest1d_backward_grad_input,
)
from .upsample_nearest2d import upsample_nearest2d
from .upsample_nearest2d_backward import (
    upsample_nearest2d_backward,
    upsample_nearest2d_backward_grad_input,
)
from .upsample_nearest3d import upsample_nearest3d
from .upsample_nearest3d_backward import (
    upsample_nearest3d_backward,
    upsample_nearest3d_backward_grad_input,
)
from .upsample_nearest_exact1d import upsample_nearest_exact1d
from .upsample_nearest_exact1d_backward import (  # noqa: F401
    _upsample_nearest_exact1d_backward,
    _upsample_nearest_exact1d_backward_grad_input,
    upsample_nearest_exact1d_backward,
    upsample_nearest_exact1d_backward_grad_input,
)
from .upsample_nearest_exact2d import (
    _upsample_nearest_exact2d,
    _upsample_nearest_exact2d_out,
    upsample_nearest_exact2d,
    upsample_nearest_exact2d_out,
)
from .upsample_nearest_exact2d_backward import upsample_nearest_exact2d_backward
from .upsample_nearest_exact3d import (
    _upsample_nearest_exact3d,
    upsample_nearest_exact3d,
)
from .upsample_nearest_exact3d_backward import (  # noqa: F401
    _upsample_nearest_exact3d_backward,
    upsample_nearest_exact3d_backward,
)
from .upsample_nearest_exact3d_backward_grad_input import (
    _upsample_nearest_exact3d_backward_grad_input,
)
from .upsample_trilinear3d import upsample_trilinear3d
from .upsample_trilinear3d_backward import upsample_trilinear3d_backward  # noqa: F401
from .validate_compressed_sparse_indices import (  # noqa: F401
    _validate_compressed_sparse_indices,
    validate_compressed_sparse_indices,
)
from .validate_sparse_bsc_tensor_args import (  # noqa: F401
    _validate_sparse_bsc_tensor_args,
    validate_sparse_bsc_tensor_args,
)
from .validate_sparse_bsr_tensor_args import (  # noqa: F401
    _validate_sparse_bsr_tensor_args,
    validate_sparse_bsr_tensor_args,
)
from .validate_sparse_compressed_tensor_args import (  # noqa: F401
    _validate_sparse_compressed_tensor_args,
    validate_sparse_compressed_tensor_args,
)
from .validate_sparse_coo_tensor_args import (  # noqa: F401
    _validate_sparse_coo_tensor_args,
    validate_sparse_coo_tensor_args,
)
from .validate_sparse_csc_tensor_args import (  # noqa: F401
    _validate_sparse_csc_tensor_args,
    validate_sparse_csc_tensor_args,
)
from .value_selecting_reduction_backward import value_selecting_reduction_backward
from .values_copy import values_copy, values_copy_out
from .vander import vander  # noqa: F401
from .var import var, var_correction, var_dim
from .var_mean import var_mean
from .vdot import vdot
from .vector_norm import vector_norm
from .view_as_complex_copy import view_as_complex_copy  # noqa: F401
from .view_as_real_copy import view_as_real_copy  # noqa: F401
from .view_copy import view_copy
from .vstack import vstack
from .weight_int4pack_mm import weight_int4pack_mm  # noqa: F401
from .weight_int8pack_mm import weight_int8pack_mm
from .weight_norm import _weight_norm
from .weightnorm import weight_norm_interface, weight_norm_interface_backward
from .where import (  # noqa: F401
    where_scalar_other,
    where_scalar_self,
    where_self,
    where_self_out,
)
from .wrapped_linear_prepack import _wrapped_linear_prepack, wrapped_linear_prepack
from .wrapped_quantized_linear_prepacked import (  # noqa: F401
    _wrapped_quantized_linear_prepacked,
    wrapped_quantized_linear_prepacked,
)
from .xlogy import (
    xlogy,
    xlogy_,
    xlogy_out,
    xlogy_scalar_tensor,
    xlogy_scalar_tensor_out,
    xlogy_tensor_scalar,
    xlogy_tensor_scalar_,
    xlogy_tensor_scalar_out,
)
from .xor import xor, xor_scalar
from .zero import zero, zero_, zero_out
from .zeros import zeros
from .zeros_like import zeros_like

_upsample_lanczos2d_aa_ops_patched = False


def _patch_upsample_lanczos2d_aa_ops_module():
    """Route ``flag_gems.ops.upsample_lanczos2d_aa`` to the vendor kernels.

    ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``, but the
    KernelGen-generated ``tests/test_upsample_lanczos2d_aa.py`` and
    ``benchmark/test_upsample_lanczos2d_aa.py`` import the ops submodule
    directly (``from flag_gems.ops.upsample_lanczos2d_aa import ...``), so
    without this explicit patch the vendor kernels would never be exercised
    (the generic kernels do not compile on XPU).  Same rationale as
    ``_patch_sobol_engine_ff_ops_module``; the ``setattr`` is process-global and
    idempotent, and ``flag_gems.ops`` is fully imported before the vendor
    registrar runs.
    """
    global _upsample_lanczos2d_aa_ops_patched
    if _upsample_lanczos2d_aa_ops_patched:
        return
    _upsample_lanczos2d_aa_ops_patched = True

    from flag_gems.ops import upsample_lanczos2d_aa as _generic_lanczos

    _generic_lanczos._upsample_lanczos2d_aa = _upsample_lanczos2d_aa
    _generic_lanczos._upsample_lanczos2d_aa_out = _upsample_lanczos2d_aa_out
    _generic_lanczos._upsample_lanczos2d_aa_vec = _upsample_lanczos2d_aa_vec


_patch_upsample_lanczos2d_aa_ops_module()

_upsample_nearest2d_backward_ops_patched = False


def _patch_upsample_nearest2d_backward_ops_module():
    """Route ``flag_gems.ops.upsample_nearest2d_backward*`` to the vendor kernels.

    ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``, but the
    master tests and benchmarks call ``flag_gems.ops.upsample_nearest2d_backward``
    and ``flag_gems.ops.upsample_nearest2d_backward_grad_input`` directly.
    """
    global _upsample_nearest2d_backward_ops_patched
    if _upsample_nearest2d_backward_ops_patched:
        return
    _upsample_nearest2d_backward_ops_patched = True

    import importlib

    _generic_module = importlib.import_module(
        "flag_gems.ops.upsample_nearest2d_backward"
    )
    _generic_module.upsample_nearest2d_backward = upsample_nearest2d_backward
    _generic_module.upsample_nearest2d_backward_grad_input = (
        upsample_nearest2d_backward_grad_input
    )
    try:
        import flag_gems
    except ImportError:
        return
    if getattr(flag_gems, "ops", None) is not None:
        setattr(
            flag_gems.ops,
            "upsample_nearest2d_backward",
            upsample_nearest2d_backward,
        )
        setattr(
            flag_gems.ops,
            "upsample_nearest2d_backward_grad_input",
            upsample_nearest2d_backward_grad_input,
        )


_patch_upsample_nearest2d_backward_ops_module()

_lu_unpack_ops_patched = False


def _patch_lu_unpack_ops_module():
    """Route ``flag_gems.ops.lu_unpack.lu_unpack_backward`` to the vendor kernel.

    ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``, but the
    master ``tests/test_lu_unpack.py`` imports the standalone backward directly
    (``from flag_gems.ops.lu_unpack import lu_unpack_backward``), so without
    this explicit patch the direct-entry test would keep exercising the generic
    kernel, which produces wrong values on XPU.  The vendor function is the same
    candidate-backed implementation the autograd path uses.  Same rationale as
    ``_patch_upsample_lanczos2d_aa_ops_module``; the assignment is process-global
    and idempotent, and ``flag_gems.ops`` is fully imported before the vendor
    registrar runs.
    """
    global _lu_unpack_ops_patched
    if _lu_unpack_ops_patched:
        return
    _lu_unpack_ops_patched = True

    import importlib

    from .lu_unpack import lu_unpack_backward as _vendor_lu_unpack_backward

    _generic_lu_unpack = importlib.import_module("flag_gems.ops.lu_unpack")
    _generic_lu_unpack.lu_unpack_backward = _vendor_lu_unpack_backward


_patch_lu_unpack_ops_module()

# Importing from the submodule above rebinds this name to the module; rebind
# the function so the vendor override is registered.
special_scaled_modified_bessel_k0 = _scaled_bessel_k0_fn

make_dual_copy = _make_dual_copy
reshape_from_tensor = _reshape_from_tensor
sparse_softmax = _sparse_softmax

__all__ = [
    "__iand___scalar",
    "__iand___tensor",
    "__irshift__",
    "__lshift__",
    "__rshift__",
    "_adaptive_avg_pool2d_backward",
    "_adaptive_avg_pool3d",
    "_adaptive_avg_pool3d_backward",
    "_addmm_activation",
    "_addmm_activation_out",
    "_aminmax",
    "_amp_foreach_non_finite_check_and_unscale_",
    "_assert_async",
    "_batch_norm_impl_index",
    "_batch_norm_no_update",
    "_batch_norm_with_update_functional",
    "_cdist_backward",
    "_cdist_forward",
    "_cholesky_solve_helper",
    "_chunk_cat",
    "_compute_linear_combination",
    "_compute_linear_combination_out",
    "_conj",
    "_conv_depthwise2d",
    "_convert_weight_to_int4pack",
    "_convolution_double_backward",
    "_convolution_mode",
    "_ctc_loss",
    "_ctc_loss_backward",
    "_ctc_loss_backward_out",
    "_ctc_loss_out",
    "_cummax_helper",
    "_cummin_helper",
    "_dyn_quant_pack_4bit_weight",
    "_embedding_bag",
    "_embedding_bag_dense_backward",
    "_embedding_bag_forward_only",
    "_euclidean_dist",
    "_fake_quantize_learnable_per_channel_affine",
    "_fake_quantize_learnable_per_tensor_affine",
    "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
    "_flash_attention_forward",
    "_foreach_abs",
    "_foreach_abs_",
    "_foreach_acos",
    "_foreach_acos_",
    "_foreach_add__List",
    "_foreach_add__Scalar",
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
    "_foreach_clamp_min__List",
    "_foreach_clamp_min__ScalarList",
    "_foreach_clamp_min_List",
    "_foreach_copy",
    "_foreach_copy_",
    "_foreach_cos",
    "_foreach_cos_",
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
    "_foreach_log1p",
    "_foreach_log1p_",
    "_foreach_log2",
    "_foreach_log2_",
    "_foreach_log_",
    "_foreach_max",
    "_foreach_maximum__List",
    "_foreach_maximum_List",
    "_foreach_mul__List",
    "_foreach_mul__ScalarList",
    "_foreach_mul__Tensor",
    "_foreach_mul_List",
    "_foreach_mul_Scalar",
    "_foreach_mul_ScalarList",
    "_foreach_mul_Tensor",
    "_foreach_neg",
    "_foreach_neg_",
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
    "_foreach_sqrt",
    "_foreach_sqrt_",
    "_foreach_sub__List",
    "_foreach_sub__ScalarList",
    "_foreach_sub_List",
    "_foreach_sub_Scalar",
    "_foreach_sub_ScalarList",
    "_foreach_tan",
    "_foreach_tan_",
    "_foreach_tanh_",
    "_foreach_zero",
    "_foreach_zero_",
    "_functional_sym_constrain_range",
    "_functional_sym_constrain_range_for_size",
    "_fused_adagrad_",
    "_fused_adam",
    "_fused_adam_",
    "_fused_sgd_",
    "_fused_sgd__tensor_lr",
    "_histogramdd_from_bin_cts",
    "_histogramdd_from_bin_cts_out",
    "_index_put_impl_",
    "_is_all_true",
    "_is_any_true",
    "_linalg_det",
    "_linalg_solve_ex",
    "_linalg_svd",
    "_logcumsumexp",
    "_logcumsumexp_out",
    "_lu_with_info",
    "_make_dual_copy",
    "_native_batch_norm_legit",
    "_native_batch_norm_legit_functional",
    "_native_batch_norm_legit_no_stats",
    "_native_batch_norm_legit_no_stats_out",
    "_native_batch_norm_legit_no_training",
    "_native_batch_norm_legit_out",
    "_neg_view_copy",
    "_neg_view_copy_out",
    "_nested_select_backward",
    "_nested_tensor_from_mask",
    "_nested_tensor_from_mask_left_aligned",
    "_nested_tensor_from_tensor_list",
    "_nested_view_from_buffer_backward",
    "_nested_view_from_buffer_copy",
    "_nested_view_from_jagged_copy",
    "_new_zeros_with_same_feature_meta",
    "_pack_padded_sequence",
    "_pad_circular",
    "_pad_enum",
    "_pad_packed_sequence",
    "_padded_dense_to_jagged_forward",
    "_pdist_backward",
    "_pdist_forward",
    "_reshape_from_tensor",
    "_resize_output",
    "_resize_output_",
    "_rowwise_prune",
    "_safe_softmax",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_fused_attention_overrideable",
    "_segment_reduce_backward",
    "_segment_reduce_backward_out",
    "_slow_conv2d_forward",
    "_sparse_mask_projection",
    "_sparse_mask_projection_out",
    "_sparse_mm_reduce_impl",
    "_sparse_semi_structured_apply",
    "_sparse_semi_structured_apply_dense",
    "_sparse_semi_structured_linear",
    "_sparse_softmax",
    "_sparse_softmax_backward_data",
    "_sparse_softmax_backward_data_out",
    "_sparse_softmax_int",
    "_sparse_softmax_out",
    "_sparse_sparse_matmul",
    "_sparse_sparse_matmul_out",
    "_sparse_sum_backward",
    "_sparse_sum_backward_out",
    "_stack",
    "_thnn_fused_gru_cell",
    "_thnn_fused_gru_cell_backward",
    "_thnn_fused_gru_cell_backward_out",
    "_thnn_fused_gru_cell_out",
    "_thnn_fused_lstm_cell",
    "_thnn_fused_lstm_cell_backward",
    "_thnn_fused_lstm_cell_backward_impl",
    "_transform_bias_rescale_qkv",
    "_unique2",
    "_unsafe_masked_index",
    "_unsafe_masked_index_put_accumulate",
    "_upsample_bicubic2d_aa",
    "_upsample_bicubic2d_aa_backward",
    "_upsample_lanczos2d_aa",
    "_upsample_lanczos2d_aa_out",
    "_upsample_lanczos2d_aa_vec",
    "_upsample_nearest_exact2d",
    "_upsample_nearest_exact2d_backward",
    "_upsample_nearest_exact2d_out",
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
    "adaptive_avg_pool1d",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool2d_out",
    "adaptive_avg_pool3d",
    "adaptive_avg_pool3d_backward_grad_input",
    "adaptive_avg_pool3d_out",
    "adaptive_max_pool2d",
    "adaptive_max_pool2d_backward",
    "adaptive_max_pool3d",
    "adaptive_max_pool3d_backward",
    "add",
    "add_",
    "add_backward",
    "addbmm",
    "addbmm_",
    "addcdiv",
    "addcdiv_",
    "addcdiv_out",
    "addcmul",
    "addcmul_",
    "addcmul_backward",
    "addcmul_out",
    "addmm",
    "addmm_",
    "addmm_out",
    "addmv",
    "addmv_",
    "addmv_backward",
    "addmv_out",
    "addr",
    "addr_",
    "addr_backward",
    "affine_grid_generator_backward",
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
    "and_scalar",
    "and_tensor",
    "angle",
    "any",
    "any_dim",
    "any_dims",
    "apply_repetition_penalties",
    "arange",
    "arange_start",
    "arccos",
    "arccos_",
    "arcsin",
    "arcsin_",
    "arcsin_out",
    "arctan",
    "arctan2",
    "arctan2_",
    "arctan_",
    "argmax",
    "argmin",
    "argsort",
    "argwhere",
    "as_strided_copy",
    "as_strided_copy_out",
    "as_strided_scatter",
    "asin",
    "asin_",
    "atan",
    "atan2",
    "atan2_",
    "atan2_out",
    "atan_",
    "avg_pool1d",
    "avg_pool2d",
    "avg_pool2d_backward",
    "avg_pool3d",
    "avg_pool3d_backward",
    "baddbmm",
    "baddbmm_",
    "baddbmm_backward",
    "baddbmm_out",
    "batch_norm",
    "batch_norm_backward",
    "batch_norm_impl_index",
    "batch_norm_no_update",
    "batch_norm_stats",
    "batch_norm_update_stats",
    "bernoulli",
    "bernoulli_",
    "binary_cross_entropy",
    "binary_cross_entropy_backward",
    "binary_cross_entropy_out",
    "binary_cross_entropy_with_logits",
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
    "bitwise_xor_scalar",
    "bitwise_xor_scalar_",
    "bitwise_xor_scalar_tensor",
    "bitwise_xor_tensor",
    "bitwise_xor_tensor_",
    "bmm",
    "bmm_out",
    "bucketize",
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
    "cdist",
    "ceil",
    "ceil_",
    "ceil_out",
    "celu",
    "celu_",
    "chain_matmul",
    "chain_matmul_out",
    "channel_shuffle",
    "cholesky_inverse",
    "cholesky_solve",
    "cholesky_solve_out",
    "choose_qparams_optimized",
    "chunk_cat",
    "chunk_gated_delta_rule_fwd",
    "clamp",
    "clamp_",
    "clamp_max",
    "clamp_max_",
    "clamp_min",
    "clamp_min_",
    "clamp_tensor",
    "clamp_tensor_",
    "clip",
    "clip_",
    "clone",
    "coalesce",
    "col2im",
    "col_indices_copy",
    "col_indices_copy_out",
    "column_stack",
    "column_stack_out",
    "concatenate",
    "conj",
    "conj_physical",
    "conj_physical_backward_",
    "constant_pad_nd",
    "contiguous",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_tbc",
    "conv_tbc_out",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "convolution_overrideable_backward",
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
    "cosine_embedding_loss",
    "count_nonzero",
    "cov",
    "cudnn_ctc_loss",
    "cudnn_grid_sampler_backward",
    "cudnn_grid_sampler_backward_out",
    "cummax",
    "cummaxmin_backward",
    "cummin",
    "cumprod",
    "cumprod_",
    "cumprod_backward",
    "cumsum",
    "cumsum_",
    "cumsum_backward",
    "cumsum_out",
    "deg2rad",
    "deg2rad_",
    "deg2rad_backward",
    "deg2rad_out",
    "dequantize",
    "det",
    "detach_copy",
    "diag",
    "diag_embed",
    "diagflat",
    "diagonal_backward",
    "diagonal_copy",
    "diagonal_scatter",
    "diagonal_scatter_backward",
    "diff",
    "digamma",
    "digamma_",
    "dist",
    "div_backward",
    "div_mode",
    "div_mode_",
    "divide",
    "dot",
    "dot_backward",
    "dropout",
    "dstack",
    "efficient_attention_backward",
    "einsum",
    "elu",
    "elu_",
    "elu_backward",
    "embedding",
    "embedding_backward",
    "embedding_bag",
    "embedding_dense_backward",
    "embedding_renorm_",
    "embedding_spmdm",
    "embedding_spmdm_grad",
    "eq",
    "eq_",
    "eq_scalar",
    "eq_scalar_",
    "erf",
    "erf_",
    "erfc",
    "erfc_",
    "erfinv",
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
    "fake_quantize_per_channel_affine",
    "fake_quantize_per_channel_affine_cachemask",
    "fake_quantize_per_channel_affine_cachemask_backward",
    "fake_quantize_per_channel_affine_cachemask_out",
    "fake_quantize_per_tensor_affine",
    "fake_quantize_per_tensor_affine_cachemask_backward",
    "feature_alpha_dropout",
    "feature_alpha_dropout_",
    "feature_dropout",
    "feature_dropout_",
    "fft_ifftshift",
    "fft_irfftn",
    "fft_rfft",
    "fill_scalar",
    "fill_scalar_",
    "fill_scalar_out",
    "fill_tensor",
    "fill_tensor_",
    "fill_tensor_out",
    "fix",
    "fix_",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flatten_dense_tensors",
    "flip",
    "fliplr",
    "flipud",
    "float_power_tensor_tensor",
    "floor",
    "floor_",
    "floor_divide",
    "floor_divide_",
    "floor_out",
    "fmax",
    "fmax_out",
    "fmin",
    "fmin_out",
    "fmod_scalar",
    "fmod_scalar_",
    "fmod_tensor",
    "fmod_tensor_",
    "foreach_maximum_backward",
    "fractional_max_pool2d",
    "fractional_max_pool2d_backward",
    "fractional_max_pool3d",
    "fractional_max_pool3d_backward",
    "frexp",
    "frobenius_norm",
    "full",
    "full_like",
    "fused_experts_impl",
    "fused_moving_avg_obs_fake_quant",
    "gather",
    "gather_backward",
    "gcd",
    "gcd_",
    "gcd_out",
    "ge",
    "ge_backward_",
    "ge_scalar",
    "gelu",
    "gelu_",
    "gelu_backward",
    "geometric",
    "geometric_",
    "geqrf",
    "glu",
    "glu_backward",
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
    "gru",
    "gru_cell",
    "gru_data",
    "gt",
    "gt_scalar",
    "gt_scalar_",
    "gt_tensor_",
    "hadamard_transform",
    "hardshrink",
    "hardshrink_backward",
    "hardshrink_backward_grad_input",
    "hardshrink_out",
    "hardsigmoid",
    "hardsigmoid_",
    "hardsigmoid_out",
    "hash_tensor",
    "hinge_embedding_loss",
    "histc",
    "histogramdd",
    "hstack",
    "hypot",
    "hypot_",
    "hypot_out",
    "i0",
    "i0_",
    "i0_out",
    "igammac",
    "igammac_",
    "igammac_out",
    "im2col",
    "index",
    "index_add",
    "index_add_",
    "index_copy_",
    "index_put",
    "index_put_",
    "index_reduce",
    "index_reduce_",
    "index_reduce_backward",
    "index_reduce_out",
    "index_select",
    "index_select_backward",
    "indices_copy",
    "indices_copy_out",
    "infinitely_differentiable_gelu_backward",
    "inplace_fused_experts",
    "int_repr",
    "inverse",
    "ior_scalar",
    "ior_tensor",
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
    "ixor",
    "jagged_to_padded_dense_forward",
    "kaiser_window",
    "kaiser_window_beta",
    "kaiser_window_periodic",
    "kl_div",
    "kron",
    "kthvalue",
    "l1_loss",
    "layer_norm",
    "layer_norm_backward",
    "lcm",
    "lcm_",
    "ldl_factor",
    "ldl_factor_ex",
    "le",
    "le_",
    "le_scalar",
    "le_scalar_",
    "leaky_relu",
    "leaky_relu_",
    "leaky_relu_backward",
    "leaky_relu_out",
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
    "lift_fresh_copy",
    "linalg_cholesky",
    "linalg_cross",
    "linalg_cross_out",
    "linalg_det",
    "linalg_det_backward",
    "linalg_det_out",
    "linalg_eigvalsh",
    "linalg_eigvalsh_out",
    "linalg_householder_product",
    "linalg_inv",
    "linalg_inv_ex",
    "linalg_ldl_solve",
    "linalg_lstsq",
    "linalg_lu",
    "linalg_lu_factor",
    "linalg_lu_factor_ex",
    "linalg_lu_factor_ex_out",
    "linalg_lu_factor_out",
    "linalg_lu_out",
    "linalg_lu_solve",
    "linalg_matrix_exp",
    "linalg_matrix_exp_out",
    "linalg_matrix_norm",
    "linalg_matrix_norm_out",
    "linalg_matrix_rank",
    "linalg_matrix_rank_out",
    "linalg_matrix_rank_tol",
    "linalg_matrix_rank_tol_out",
    "linalg_multi_dot",
    "linalg_multi_dot_out",
    "linalg_norm",
    "linalg_polar",
    "linalg_polar_out",
    "linalg_qr",
    "linalg_qr_out",
    "linalg_slogdet",
    "linalg_solve",
    "linalg_solve_ex",
    "linalg_solve_triangular",
    "linalg_solve_triangular_out",
    "linalg_svd",
    "linalg_svd_backward",
    "linalg_svdvals",
    "linalg_tensorinv",
    "linalg_tensorinv_out",
    "linalg_tensorsolve",
    "linalg_vander",
    "linear",
    "linear_backward",
    "linspace",
    "log",
    "log1p",
    "log1p_",
    "log2",
    "log2_",
    "log_sigmoid",
    "log_sigmoid_backward",
    "log_sigmoid_backward_out",
    "log_sigmoid_forward",
    "log_softmax",
    "log_softmax_backward",
    "log_softmax_backward_out",
    "log_softmax_out",
    "logaddexp",
    "logaddexp2",
    "logaddexp2_out",
    "logaddexp_out",
    "logcumsumexp",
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
    "logit_out",
    "logspace",
    "logsumexp",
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
    "make_dual_copy",
    "margin_ranking_loss",
    "masked_fill",
    "masked_fill_",
    "masked_scatter",
    "masked_scatter_",
    "masked_scatter_backward",
    "masked_select",
    "masked_select_backward",
    "matmuladd",
    "matrix_exp_backward",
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
    "max_pool3d_with_indices",
    "max_pool3d_with_indices_backward",
    "max_unpool2d",
    "max_unpool2d_backward",
    "max_unpool3d",
    "max_unpool3d_backward",
    "maximum",
    "mean",
    "mean_dim",
    "median",
    "median_dim",
    "median_dim_values",
    "median_out",
    "min",
    "min_dim",
    "minimum",
    "miopen_batch_norm",
    "miopen_batch_norm_backward",
    "mish",
    "mish_",
    "mish_backward",
    "mixed_dtypes_linear",
    "mm",
    "mm_out",
    "mode",
    "moe_load_balance_loss",
    "moe_sum",
    "mse_loss",
    "mse_loss_backward",
    "msort",
    "msort_out",
    "mul",
    "mul_",
    "multi_margin_loss",
    "multi_margin_loss_backward",
    "multi_margin_loss_backward_out",
    "multi_margin_loss_out",
    "multilabel_margin_loss",
    "multilabel_margin_loss_backward",
    "multilabel_margin_loss_forward",
    "multinomial",
    "multiply",
    "multiply_",
    "mv",
    "mvlgamma",
    "mvlgamma_",
    "nan_to_num",
    "nan_to_num_",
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
    "native_batch_norm_legit_functional",
    "native_batch_norm_legit_no_stats",
    "native_batch_norm_legit_no_stats_out",
    "native_batch_norm_legit_no_training",
    "native_batch_norm_legit_out",
    "native_channel_shuffle",
    "native_dropout_backward",
    "native_group_norm",
    "native_layer_norm",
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
    "nested_select_backward",
    "nested_tensor_from_mask",
    "nested_tensor_from_mask_left_aligned",
    "nested_tensor_from_tensor_list",
    "nested_view_from_buffer_backward",
    "nested_view_from_buffer_copy",
    "new_full",
    "new_ones",
    "new_zeros",
    "new_zeros_with_same_feature_meta",
    "nextafter",
    "nextafter_",
    "nll_loss2d",
    "nll_loss2d_backward",
    "nll_loss2d_forward",
    "nll_loss2d_forward_backward",
    "nll_loss_backward",
    "nll_loss_forward",
    "nll_loss_forward_backward",
    "nll_loss_nd_backward",
    "nll_loss_nd_forward",
    "nnpack_spatial_convolution",
    "nonzero",
    "nonzero_numpy",
    "norm",
    "norm_scalar",
    "norm_scalaropt_dim",
    "normal_",
    "normal_float_tensor",
    "normal_functional",
    "normal_tensor_float",
    "normal_tensor_tensor",
    "normed_cumsum",
    "not_equal",
    "not_equal_scalar",
    "nuclear_norm",
    "one_hot",
    "ones",
    "ones_like",
    "or_scalar",
    "or_tensor",
    "orgqr",
    "orgqr_out",
    "ormqr",
    "outplace_fused_experts",
    "pack_padded_sequence",
    "pad",
    "pad_circular",
    "pad_enum",
    "pad_packed_sequence",
    "pad_sequence",
    "pairwise_distance",
    "pdist",
    "pdist_forward",
    "permute_copy",
    "pinverse",
    "pixel_unshuffle",
    "pixel_unshuffle_out",
    "polar",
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
    "quantile",
    "quantize_per_tensor",
    "quantize_per_tensor_out",
    "quantized_batch_norm",
    "quantized_batch_norm_out",
    "quantized_lstm",
    "quantized_max_pool3d",
    "quantized_max_pool3d_out",
    "rad2deg",
    "rad2deg_",
    "rand",
    "rand_like",
    "randint_like",
    "randn",
    "randn_like",
    "randperm",
    "ravel",
    "reciprocal",
    "reciprocal_",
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
    "relu_",
    "remainder",
    "remainder_",
    "renorm",
    "renorm_",
    "repeat",
    "repeat_interleave_self_int",
    "repeat_interleave_self_tensor",
    "repeat_interleave_tensor",
    "replication_pad1d",
    "replication_pad1d_out",
    "replication_pad2d",
    "replication_pad2d_backward",
    "replication_pad2d_backward_grad_input",
    "replication_pad2d_out",
    "reshape_from_tensor",
    "resize",
    "resize_",
    "resize_as",
    "resize_output",
    "resize_output_",
    "resolve_conj",
    "resolve_neg",
    "rms_norm",
    "rnn_relu",
    "rnn_relu_cell",
    "rnn_tanh",
    "rnn_tanh_cell",
    "roll",
    "rot90",
    "round",
    "round_",
    "round_out",
    "row_indices_copy",
    "row_indices_copy_out",
    "row_stack",
    "row_stack_out",
    "rowwise_prune",
    "rrelu_",
    "rrelu_with_noise",
    "rrelu_with_noise_",
    "rrelu_with_noise_backward",
    "rsqrt",
    "rsqrt_",
    "rsub_scalar",
    "rsub_tensor",
    "scalar_tensor",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "scaled_dot_product_efficient_attention",
    "scaled_dot_product_efficient_attention_backward",
    "scaled_dot_product_fused_attention_overrideable",
    "scaled_grouped_mm",
    "scaled_softmax_backward",
    "scaled_softmax_forward",
    "scatter",
    "scatter_",
    "scatter_add",
    "scatter_add_",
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
    "select_scatter",
    "selu",
    "selu_",
    "sgn",
    "sgn_",
    "sgn_out",
    "sigmoid",
    "sigmoid_",
    "sigmoid_backward",
    "sign",
    "sign_",
    "sign_out",
    "signbit",
    "signbit_out",
    "silu",
    "silu_",
    "silu_backward",
    "sin",
    "sin_",
    "sinc",
    "sinc_",
    "slice_backward",
    "slice_copy",
    "slice_copy_out",
    "slice_scatter",
    "slow_conv2d_forward",
    "slow_conv_dilated3d",
    "slow_conv_dilated3d_out",
    "smooth_l1_loss",
    "smooth_l1_loss_backward",
    "smooth_l1_loss_out",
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
    "softshrink_out",
    "sort",
    "sort_stable",
    "sparse_broadcast_to",
    "sparse_broadcast_to_copy",
    "sparse_coo_tensor",
    "sparse_coo_tensor_with_dims_and_tensors",
    "sparse_coo_tensor_with_dims_and_tensors_backward",
    "sparse_coo_tensor_with_dims_and_tensors_out",
    "sparse_csr_prod",
    "sparse_csr_prod_out",
    "sparse_mask",
    "sparse_mask_out",
    "sparse_mask_projection",
    "sparse_mm_reduce_impl",
    "sparse_semi_structured_apply_dense",
    "sparse_semi_structured_linear",
    "sparse_softmax",
    "sparse_softmax_backward_data",
    "sparse_sparse_matmul",
    "sparse_sum_backward",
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
    "special_i0",
    "special_i0_out",
    "special_i0e",
    "special_i0e_out",
    "special_i1e",
    "special_i1e_out",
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
    "special_multigammaln",
    "special_ndtr",
    "special_ndtri",
    "special_round",
    "special_round_out",
    "special_scaled_modified_bessel_k0",
    "special_scaled_modified_bessel_k1",
    "special_scaled_modified_bessel_k1_out",
    "special_shifted_chebyshev_polynomial_t",
    "special_shifted_chebyshev_polynomial_u",
    "special_shifted_chebyshev_polynomial_u_",
    "special_shifted_chebyshev_polynomial_v",
    "special_shifted_chebyshev_polynomial_w",
    "special_sinc",
    "special_softmax",
    "special_xlog1py",
    "special_zeta",
    "special_zeta_out",
    "special_zeta_scalar_tensor",
    "special_zeta_scalar_tensor_out",
    "special_zeta_tensor_scalar",
    "special_zeta_tensor_scalar_out",
    "split_copy",
    "spsolve",
    "sqrt",
    "sqrt_",
    "square",
    "square_",
    "square_out",
    "squeeze_copy",
    "stack",
    "stage_deepseek_v4_mega_moe_inputs",
    "std",
    "std_mean_correction",
    "stft",
    "stft_center",
    "sub",
    "sub_",
    "subtract",
    "subtract_",
    "sum",
    "sum_dim",
    "sum_dim_out",
    "sum_out",
    "t_copy",
    "t_copy_out",
    "take",
    "take_out",
    "tan",
    "tan_",
    "tanh",
    "tanh_",
    "tanh_backward",
    "te_rmsnorm_bwd",
    "te_rmsnorm_fwd",
    "thnn_fused_gru_cell",
    "thnn_fused_gru_cell_out",
    "thnn_fused_lstm_cell_backward",
    "threshold",
    "threshold_",
    "threshold_backward",
    "tile",
    "to_copy",
    "to_dense_backward",
    "topk",
    "trace",
    "transpose_copy",
    "trapezoid_x",
    "trapz",
    "triangular_solve",
    "triangular_solve_out",
    "tril",
    "tril_",
    "tril_indices",
    "tril_out",
    "triplet_margin_loss",
    "triu",
    "triu_",
    "triu_indices",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "true_divide_tensor",
    "true_divide_tensor_",
    "trunc",
    "trunc_",
    "unfold_copy",
    "uniform_",
    "unique_consecutive",
    "unique_dim",
    "unique_dim_consecutive",
    "unsafe_index",
    "unsafe_index_backward",
    "unsafe_index_put",
    "unsafe_index_put_backward",
    "unsafe_masked_index_backward",
    "unsafe_masked_index_put_accumulate",
    "upsample_bilinear2d",
    "upsample_bilinear2d_backward",
    "upsample_bilinear2d_backward_grad_input",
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
    "upsample_nearest_exact1d",
    "upsample_nearest_exact2d",
    "upsample_nearest_exact2d_backward",
    "upsample_nearest_exact2d_out",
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
    "values_copy",
    "values_copy_out",
    "var",
    "var_correction",
    "var_dim",
    "var_mean",
    "vdot",
    "vector_norm",
    "view_copy",
    "vstack",
    "weight_int4pack_mm",
    "weight_int8pack_mm",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "where_scalar_other",
    "where_scalar_self",
    "where_self",
    "where_self_out",
    "wrapped_linear_prepack",
    "wrapped_quantized_linear_prepacked",
    "xlogy",
    "xlogy_",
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
    "zero_out",
    "zeros",
    "zeros_like",
]


def _patch_adaptive_max_pool3d_functional():
    """Route torch.nn.functional.adaptive_max_pool3d to the Gems forward.

    The vendor XDNN wrapper on this stack rejects bfloat16 and returns
    uninitialized index memory for float16/float32, so the corresponding
    ``adaptive_max_pool3d_backward`` (registered for CUDA dispatch) would
    receive garbage indices.  Only the tests/benchmark of this op family call
    the functional, so the patch scope is limited; applied at import time,
    mirroring the ``_sunrise`` vendor monkey patches.  Must stay in this
    module (not ``_kunlunxin/__init__.py``): the package __init__ is loaded
    before ``flag_gems.runtime`` finishes initializing.
    """
    import torch.nn.functional as F

    from .adaptive_max_pool3d import adaptive_max_pool3d as _gems_fwd

    if getattr(F.adaptive_max_pool3d, "_flag_gems_kunlunxin_patched", False):
        return

    _orig = F.adaptive_max_pool3d

    def _wrapped(input, output_size, return_indices=False):
        # CPU tensors (the ``--ref cpu`` reference path of the harness) must
        # keep the original functional: the Gems kernels only run on CUDA.
        if input.device.type != "cuda":
            return _orig(input, output_size, return_indices=return_indices)
        return _gems_fwd(input, output_size, return_indices=return_indices)

    _wrapped._flag_gems_kunlunxin_patched = True
    F.adaptive_max_pool3d = _wrapped


_patch_adaptive_max_pool3d_functional()

_adaptive_max_pool2d_aten_lib = None


def _patch_adaptive_max_pool2d_aten():
    """Route ``torch.ops.aten.adaptive_max_pool2d`` (CUDA) to the Gems forward.

    The vendor XDNN wrapper on this stack returns uninitialized index memory
    for float16/float32/bfloat16 (the output values are correct, the indices
    are garbage), so a ``adaptive_max_pool2d_backward`` whose reference
    consumes those indices either faults or disagrees with ATen.  The Gems
    ``adaptive_max_pool2d`` forward kernel computes ATen-exact flat spatial
    indices (``h * W + w``, same window math and tie-break); registering it
    for the CUDA dispatch key makes every ``torch.ops.aten.adaptive_max_pool2d``
    call produce valid indices, both inside and outside ``use_gems()``
    scopes.  The registration is process-global (the Library handle is held in
    this module); the ``use_gems()`` registrar re-registers the same function
    for the same key, so there is no conflict.
    """
    global _adaptive_max_pool2d_aten_lib
    if _adaptive_max_pool2d_aten_lib is not None:
        return

    import torch

    from .adaptive_max_pool2d import adaptive_max_pool2d as _gems_fwd

    _adaptive_max_pool2d_aten_lib = torch.library.Library("aten", "IMPL")
    _adaptive_max_pool2d_aten_lib.impl(
        "adaptive_max_pool2d", _gems_fwd, "CUDA", allow_override=True
    )


_patch_adaptive_max_pool2d_aten()

_adaptive_max_pool3d_aten_lib = None


def _patch_adaptive_max_pool3d_aten():
    """Route ``torch.ops.aten.adaptive_max_pool3d`` (CUDA) to the Gems forward.

    The vendor XDNN wrapper on this stack returns uninitialized index memory
    for float16/float32 and rejects bfloat16, so a ``adaptive_max_pool3d_backward``
    whose reference consumes those indices either faults or disagrees with
    ATen.  The Gems ``adaptive_max_pool3d`` forward kernel computes ATen-exact
    flat spatial indices (``d * H * W + h * W + w``, same window math and
    tie-break); registering it for the CUDA dispatch key makes every
    ``torch.ops.aten.adaptive_max_pool3d`` call produce valid indices, both
    inside and outside ``use_gems()`` scopes, so the vendor backward
    (``adaptive_max_pool3d_backward``) can consume them directly instead of
    recomputing them.  The registration is process-global (the Library handle
    is held in this module); the ``use_gems()`` registrar re-registers the
    backward for the same key, so there is no conflict.
    """
    global _adaptive_max_pool3d_aten_lib
    if _adaptive_max_pool3d_aten_lib is not None:
        return

    import torch

    from .adaptive_max_pool3d import adaptive_max_pool3d as _gems_fwd_impl

    def _gems_fwd(input, output_size):
        # ATen adaptive_max_pool3d always returns (output, indices); the Gems
        # forward returns the indices only when asked.
        return _gems_fwd_impl(input, output_size, return_indices=True)

    _adaptive_max_pool3d_aten_lib = torch.library.Library("aten", "IMPL")
    _adaptive_max_pool3d_aten_lib.impl(
        "adaptive_max_pool3d", _gems_fwd, "CUDA", allow_override=True
    )


_patch_adaptive_max_pool3d_aten()


_sobol_engine_ff_ops_patched = False
_sobol_engine_ff_aten_lib = None


def _patch_sobol_engine_ff_ops_module():
    """Route ``flag_gems.ops.sobol_engine_ff_`` and the ATen dispatch to the
    vendor kernel.

    1. ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``, but
       ``tests/test_sobol_engine_ff_.py`` (KernelGen-generated) calls the ops
       submodule directly (``flag_gems.ops.sobol_engine_ff_``), so the vendor
       kernel would never be exercised without this explicit patch.  The
       ``setattr`` is process-global and idempotent; ``flag_gems.ops`` is
       already fully imported when this module is loaded (``flag_gems/__init__.py``
       does ``from flag_gems.ops import *`` before the vendor registrar runs).
    2. The ATen op ``_sobol_engine_ff_`` has no CUDA kernel on this stack
       (``_dispatch_has_kernel_for_dispatch_key(... CUDA)`` is False; a plain
       call on a CUDA tensor falls through to the XDNN codegen shim and
       segfaults, as noted in ``tests/test_sobol_engine_ff_.py``), and
       ``use_gems()``'s ``lib.impl`` registration never takes effect.  The
       import-time ``Library("aten", "IMPL")`` registration below (same pattern
       as ``cast_Byte`` / ``_patch_adaptive_max_pool{2,3}d_aten``) makes
       ``torch.ops.aten._sobol_engine_ff_`` on CUDA use the vendor kernel.
    """
    global _sobol_engine_ff_ops_patched, _sobol_engine_ff_aten_lib
    if _sobol_engine_ff_ops_patched:
        return
    _sobol_engine_ff_ops_patched = True

    import flag_gems

    # Guard against an unusual import order where flag_gems.ops is not yet
    # bound; in that case the SpecOpRegistrar top-level swap still applies.
    if getattr(flag_gems, "ops", None) is not None:
        setattr(flag_gems.ops, "_sobol_engine_ff_", _sobol_engine_ff_)

    # ATen dispatch (CUDA) -> vendor kernel; the Library handle must be kept
    # alive for the process lifetime.
    import torch

    _sobol_engine_ff_aten_lib = torch.library.Library("aten", "IMPL")
    _sobol_engine_ff_aten_lib.impl(
        "_sobol_engine_ff_",
        "sobol_engine_ff_",
        _sobol_engine_ff_,
        "CUDA",
        allow_override=True,
    )


_patch_sobol_engine_ff_ops_module()

# --- Route flag_gems.ops._fused_rms_norm_backward to the vendor kernel ---------
# ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``; the
# benchmark / tests that call the ops submodule directly
# (``flag_gems.ops._fused_rms_norm_backward``, e.g.
# ``benchmark/test_fused_rms_norm.py``) would otherwise hit the generic
# implementation, whose 2D axis-0 ``tl.sum`` in the dw kernel does not legalize
# on the current XPU triton (``TritonXPUUnrollControl`` pipeline failure).  The
# ``setattr`` is process-global and idempotent; same pattern as
# ``_patch_sobol_engine_ff_ops_module``.
_fused_rms_norm_backward_ops_patched = False


def _patch_fused_rms_norm_backward_ops_module():
    global _fused_rms_norm_backward_ops_patched
    if _fused_rms_norm_backward_ops_patched:
        return
    _fused_rms_norm_backward_ops_patched = True

    import flag_gems

    # Guard against an unusual import order where flag_gems.ops is not yet
    # bound; in that case the SpecOpRegistrar top-level swap still applies.
    if getattr(flag_gems, "ops", None) is not None:
        setattr(flag_gems.ops, "_fused_rms_norm_backward", _fused_rms_norm_backward)


_patch_fused_rms_norm_backward_ops_module()


# --- Route DivFunction.backward to the vendor div_backward kernel ---------------
# ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.div_backward``, but
# ``DivFunction.backward`` (the autograd bridge that tests/benchmark call) looks
# the name up in ``flag_gems.ops.div_backward``'s module globals.  Without this
# explicit patch the benchmark would keep timing the generic kernel, whose
# three ``tl.math.div_rn`` calls per element are ~2.5x slower on XPU.  Same
# process-global, idempotent pattern as ``_patch_lu_unpack_ops_module``.
_div_backward_ops_patched = False


def _patch_div_backward_ops_module():
    global _div_backward_ops_patched
    if _div_backward_ops_patched:
        return
    _div_backward_ops_patched = True

    import importlib

    _generic_div_backward = importlib.import_module("flag_gems.ops.div_backward")
    _generic_div_backward.div_backward = div_backward


_patch_div_backward_ops_module()


# --- Route ge_backward_ (including _GeInplace.backward) to the vendor kernel ----
# ``_GeInplace.backward`` in flag_gems.ops.ge_ resolves ``ge_backward_`` through
# its module globals; SpecOpRegistrar only swaps the top-level
# ``flag_gems.ge_backward_``.  Patch the module global so both the public API
# and the in-place autograd bridge use the XPU zero-fill kernel (the generic
# masked kernel is ~5-6x slower on large gradients and skips DY when NX == 0).
_ge_backward_ops_patched = False


def _patch_ge_backward_ops_module():
    global _ge_backward_ops_patched
    if _ge_backward_ops_patched:
        return
    _ge_backward_ops_patched = True

    import importlib

    try:
        _ge_backward_module = importlib.import_module("flag_gems.ops.ge_")
    except ImportError:
        # ``flag_gems.ops`` is not bound yet when a backend is imported
        # directly as a package; the SpecOpRegistrar top-level swap still
        # applies in that case.
        return
    _ge_backward_module.ge_backward_ = ge_backward_


_patch_ge_backward_ops_module()


# --- Route flag_gems.ops.cumsum_backward.cumsum_backward to the vendor kernel ----
# ``aten::cumsum`` has no dedicated backward op, so the gradient comes from the
# ``CumsumFunction`` autograd node in ``flag_gems.ops.cumsum_backward``, which
# resolves ``cumsum_backward`` through its own module globals.  SpecOpRegistrar
# only swaps the top-level ``flag_gems.cumsum_backward``, so
# ``tests/test_cumsum_backward.py`` and ``benchmark/test_cumsum_backward.py``
# would otherwise keep the common kernel (whose 2D axis-0 ``tl.cumsum``
# mis-computes on this backend).  Same pattern as the gcu400 backend.
_cumsum_backward_ops_patched = False


def _patch_cumsum_backward_ops_module():
    global _cumsum_backward_ops_patched
    if _cumsum_backward_ops_patched:
        return
    _cumsum_backward_ops_patched = True

    import importlib

    try:
        # ``flag_gems.ops`` re-exports the *function* under the same name, which
        # shadows the submodule attribute (``import flag_gems.ops.cumsum_backward
        # as m`` would bind the function), so resolve the module through
        # ``sys.modules`` instead.
        _cumsum_backward_module = importlib.import_module(
            "flag_gems.ops.cumsum_backward"
        )
    except ImportError:
        # ``flag_gems.ops`` is not bound yet when a backend is imported
        # directly as a package; the SpecOpRegistrar top-level swap still
        # applies in that case.
        return
    _cumsum_backward_module.cumsum_backward = cumsum_backward


_patch_cumsum_backward_ops_module()


# SpecOpRegistrar only replaces top-level names. Direct calls through
# flag_gems.ops expose LU(A) and use the backend's own backward.
if _flag_gems.vendor_name == "kunlunxin":
    _flag_gems.ops._linalg_det = _linalg_det_impl
    _flag_gems.ops.linalg_det_backward = linalg_det_backward


# --- Route flag_gems.ops.remainder.* to the vendor kernels ----------------------
# ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.remainder`` /
# ``flag_gems.remainder_``, while ``tests/test_remainder_nonfinite.py`` resolves
# ``flag_gems.ops.remainder`` through ``importlib.import_module`` and calls the
# module's ``remainder`` / ``remainder_`` / ``rem_tt`` / ``rem_ts`` / ``rem_st``
# directly.  Without this patch those direct entries run the generic Triton
# kernel, whose XPU float lowering loses the signed zero of fmod, flushes
# subnormal dividends and returns NaN for finite/infinite divisors.  The vendor
# kernels implement the full ATen contract (see ``_remainder_kunlunxin`` in
# ``div.py``).  Same process-global, idempotent pattern as the cumsum_backward
# patch above.
_remainder_ops_patched = False


def _patch_remainder_ops_module():
    global _remainder_ops_patched
    if _remainder_ops_patched:
        return
    _remainder_ops_patched = True

    import importlib

    try:
        _remainder_module = importlib.import_module("flag_gems.ops.remainder")
    except ImportError:
        return
    from .div import rem_st, rem_ts, rem_tt

    _remainder_module.rem_tt = rem_tt
    _remainder_module.rem_ts = rem_ts
    _remainder_module.rem_st = rem_st
    _remainder_module.remainder = remainder
    _remainder_module.remainder_ = remainder_


_patch_remainder_ops_module()


# --- Route aten::upsample_bilinear2d_backward.grad_input to Gems ----------------
# The native XPU kernel rejects a mismatched ``grad_input`` dtype with a
# torch_xmlir ``ValueError: Check failed, expected dtype Float but got dtype
# Half`` where the ATen contract (and the FlagGems wrapper) raises
# ``RuntimeError``.  Registering the Gems wrapper for the CUDA dispatch key at
# import time makes the op follow the ATen error contract both inside and
# outside ``use_gems()`` scopes; ``use_gems()`` re-registers the same function
# for the same key, so there is no conflict.
_upsample_bilinear2d_backward_aten_lib = None


def _patch_upsample_bilinear2d_backward_aten():
    global _upsample_bilinear2d_backward_aten_lib
    if _upsample_bilinear2d_backward_aten_lib is not None:
        return

    import torch

    from flag_gems.ops.upsample_bilinear2d_backward import (
        upsample_bilinear2d_backward_grad_input as _gems_grad_input,
    )

    _upsample_bilinear2d_backward_aten_lib = torch.library.Library("aten", "IMPL")
    _upsample_bilinear2d_backward_aten_lib.impl(
        "upsample_bilinear2d_backward.grad_input",
        _gems_grad_input,
        "CUDA",
        allow_override=True,
    )


_patch_upsample_bilinear2d_backward_aten()
# Kunlunxin has no vendor FFT library, so point the STFT path at the Triton
# direct-DFT engine.  Imported and executed here (not at package import) so the
# shared flag_gems.ops.stft module, when already imported, can be patched too.
from ..stft_fft import install as _install_kunlunxin_fft  # noqa: E402

_install_kunlunxin_fft()
del _install_kunlunxin_fft


# --- Route flag_gems.ops.linalg_eigvalsh* to the vendor kernel -----------------
# ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``; the master
# tests call ``flag_gems.ops.linalg_eigvalsh_out`` directly (the .out entry),
# and the ops submodule can be imported by name, so route the package
# attributes to the kunlunxin scalar-register Jacobi kernel while leaving the
# generic module intact for the n > 8 fallback.  Idempotent process-global
# assignment; ``flag_gems.ops`` is already fully imported when the vendor
# registrar runs.
_linalg_eigvalsh_ops_patched = False


def _patch_linalg_eigvalsh_ops_module():
    global _linalg_eigvalsh_ops_patched
    if _linalg_eigvalsh_ops_patched:
        return
    _linalg_eigvalsh_ops_patched = True

    import flag_gems

    if getattr(flag_gems, "ops", None) is not None:
        setattr(flag_gems.ops, "linalg_eigvalsh", linalg_eigvalsh)
        setattr(flag_gems.ops, "linalg_eigvalsh_out", linalg_eigvalsh_out)


_patch_linalg_eigvalsh_ops_module()


# --- Route flag_gems.ops.unsafe_index_put to the vendor kernels ----------------
# Some tests and benchmark helpers call ``flag_gems.ops.unsafe_index_put``
# directly; SpecOpRegistrar only swaps the top-level ``flag_gems`` name, so
# point the ops package attribute at the same vendor wrapper.
_unsafe_index_put_ops_patched = False


def _patch_unsafe_index_put_ops_module():
    global _unsafe_index_put_ops_patched
    if _unsafe_index_put_ops_patched:
        return
    _unsafe_index_put_ops_patched = True

    import flag_gems

    if getattr(flag_gems, "ops", None) is not None:
        flag_gems.ops.unsafe_index_put = unsafe_index_put
        flag_gems.ops.unsafe_index_put_backward = unsafe_index_put_backward


_patch_unsafe_index_put_ops_module()


# --- Route flag_gems.ops.upsample_bilinear2d_backward to the vendor kernel ----
# ``SpecOpRegistrar`` only swaps the top-level ``flag_gems.<name>``, but the
# master tests and benchmarks call ``flag_gems.ops.upsample_bilinear2d_backward``
# (and pass it as ``gems_op``) directly, so without this explicit patch the
# generic implementation would keep running instead of the vendor kernels.
# Same process-global, idempotent pattern as the patches above.
_upsample_bilinear2d_backward_ops_patched = False


def _patch_upsample_bilinear2d_backward_ops_module():
    global _upsample_bilinear2d_backward_ops_patched
    if _upsample_bilinear2d_backward_ops_patched:
        return
    _upsample_bilinear2d_backward_ops_patched = True

    import flag_gems

    if getattr(flag_gems, "ops", None) is not None:
        setattr(
            flag_gems.ops,
            "upsample_bilinear2d_backward",
            upsample_bilinear2d_backward,
        )
        setattr(
            flag_gems.ops,
            "upsample_bilinear2d_backward_grad_input",
            upsample_bilinear2d_backward_grad_input,
        )


_patch_upsample_bilinear2d_backward_ops_module()
