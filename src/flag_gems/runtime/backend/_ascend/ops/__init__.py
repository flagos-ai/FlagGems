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

from .. import native_runtime
from .__iand__ import __iand___scalar
from .__ilshift__ import __ilshift__
from .__xor__ import xor_
from ._adaptive_avg_pool3d_backward import (
    _adaptive_avg_pool3d_backward,
    adaptive_avg_pool3d_backward_grad_input,
)
from ._add_relu import _add_relu
from ._conj_copy import _conj_copy, _conj_copy_out
from ._convolution_double_backward import _convolution_double_backward
from ._cummin_helper import _cummin_helper
from ._cummin_helper import _cummin_helper as cummin_helper
from ._dyn_quant_matmul_4bit import _dyn_quant_matmul_4bit
from ._euclidean_dist import _euclidean_dist
from ._functional_sym_constrain_range import _functional_sym_constrain_range
from ._functional_sym_constrain_range_for_size import (
    _functional_sym_constrain_range_for_size,
)
from ._is_all_true import _is_all_true
from ._pad_enum import _pad_enum
from ._prelu_kernel import _prelu_kernel
from ._prelu_kernel_backward import _prelu_kernel_backward
from ._prelu_kernel_backward import _prelu_kernel_backward as prelu_kernel_backward
from ._safe_softmax import _safe_softmax
from ._scaled_dot_product_flash_attention import _scaled_dot_product_flash_attention
from ._transform_bias_rescale_qkv import _transform_bias_rescale_qkv
from ._upsample_nearest_exact3d_backward import _upsample_nearest_exact3d_backward
from .absolute import absolute
from .absolute_ import absolute_
from .acos_ import acos_
from .acosh import acosh
from .acosh_ import acosh_
from .adaptive_avg_pool2d import adaptive_avg_pool2d
from .adaptive_avg_pool3d_out import (
    _adaptive_avg_pool3d,
    adaptive_avg_pool3d,
    adaptive_avg_pool3d_out,
)
from .adaptive_max_pool2d import adaptive_max_pool2d
from .adaptive_max_pool3d import adaptive_max_pool3d
from .add import add
from .add_relu_ import add_relu_
from .addbmm import addbmm
from .addcdiv_ import addcdiv_
from .addmm import addmm, addmm_dtype, addmm_dtype_out, addmm_out
from .addr import addr
from .affine_grid_generator import affine_grid_generator
from .alias_copy import alias_copy
from .alias_copy_out import alias_copy_out
from .all import all, all_dim, all_dims
from .alpha_dropout import alpha_dropout
from .alpha_dropout_ import alpha_dropout_
from .amax import amax
from .amin import amin
from .amin_ import amin_
from .aminmax import _aminmax, _aminmax_out, aminmax
from .and_scalar import and_scalar
from .and_tensor import and_tensor
from .angle import angle
from .any import any, any_dim
from .any_dims import any_dims
from .arange import arange, arange_start
from .arccos import arccos
from .arccos_ import arccos_
from .arccosh_ import arccosh_
from .arccosh_out import arccosh_out
from .arcsin import arcsin
from .arcsin_ import arcsin_
from .arcsinh import arcsinh
from .arcsinh_ import arcsinh_
from .arcsinh_out import arcsinh_out
from .arctan import arctan
from .arctan2 import arctan2_
from .arctan_ import arctan_
from .arctanh import arctanh
from .arctanh_out import arctanh_out
from .argmax import argmax
from .argmin import argmin
from .argsort import argsort
from .as_strided_scatter import as_strided_scatter
from .asin import asin
from .asin_ import asin_
from .asinh_ import asinh_
from .atan2 import atan2
from .atan2_ import atan2_
from .atanh_ import atanh_
from .attention import (  # noqa: F401
    ScaleDotProductAttention,
    _flash_attention_forward,
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
    scaled_dot_product_attention,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from .avg_pool3d import avg_pool3d
from .avg_pool3d_backward import avg_pool3d_backward
from .baddbmm import baddbmm
from .batch_norm_backward_elemt import batch_norm_backward_elemt
from .beam_search_score_ import beam_search_score_
from .bernoulli import bernoulli, bernoulli_
from .bilinear import bilinear
from .binary_cross_entropy_with_logits import binary_cross_entropy_with_logits
from .bitwise_and_scalar import bitwise_and_scalar
from .bitwise_and_scalar_ import bitwise_and_scalar_
from .bitwise_and_scalar_tensor import bitwise_and_scalar_tensor
from .bitwise_and_tensor import bitwise_and_tensor
from .bitwise_and_tensor_ import bitwise_and_tensor_
from .bitwise_or_scalar import bitwise_or_scalar
from .bitwise_or_scalar_ import bitwise_or_scalar_
from .bitwise_or_scalar_tensor import bitwise_or_scalar_tensor
from .bitwise_or_tensor import bitwise_or_tensor
from .bitwise_or_tensor_ import bitwise_or_tensor_
from .bitwise_xor import (
    bitwise_xor_scalar,
    bitwise_xor_scalar_,
    bitwise_xor_scalar_tensor,
    bitwise_xor_tensor,
)
from .bitwise_xor_tensor_ import bitwise_xor_tensor_
from .block_diag import block_diag
from .bmm import bmm
from .bmm_out import bmm_out
from .bmm_w8a8_int8 import bmm_w8a8_int8  # noqa: F401
from .bmm_w8a8_int8 import bmm_w8a8_int8 as bmm_w8a8
from .bucketize import bucketize
from .cast_Long import cast_Long  # noqa: F401
from .cast_Short import cast_Short  # noqa: F401
from .cat import cat, cat_out
from .ceil_out import ceil_out
from .chalf import chalf
from .cholesky_solve import cholesky_solve, cholesky_solve_out
from .choose_qparams_optimized import choose_qparams_optimized
from .chunk_backward import chunk_backward
from .chunk_cat import chunk_cat
from .clamp_max import clamp_max
from .clamp_max_ import clamp_max_
from .clamp_tensor import clamp_tensor
from .clamp_tensor_ import clamp_tensor_
from .clip_ import clip_
from .clone import clone
from .col2im import col2im
from .column_stack_out import column_stack_out
from .concat import concat
from .concatenate import concatenate
from .constant_pad_nd_backward import constant_pad_nd_backward
from .conv2d import conv2d
from .conv_depthwise3d import conv_depthwise3d
from .conv_tbc import conv_tbc, conv_tbc_out
from .conv_transpose3d import conv_transpose3d
from .convolution import convolution
from .convolution_backward import convolution_backward, convolution_backward_out
from .convolution_backward_overrideable import (
    convolution_backward_overrideable,
    convolution_backward_overrideable_out,
)
from .convolution_overrideable import (
    convolution_overrideable,
    convolution_overrideable_out,
)
from .copy import copy, copy_
from .corrcoef import corrcoef
from .cosh_ import cosh_
from .cosh_out import cosh_out
from .cosine_embedding_loss import cosine_embedding_loss
from .count_nonzero import count_nonzero
from .cov import cov
from .cross import cross
from .cross_out import cross_out
from .cudnn_convolution import cudnn_convolution
from .cummax import cummax
from .cummaxmin_backward import cummaxmin_backward
from .cummin import cummin
from .cumsum import cumsum, normed_cumsum
from .cumsum_ import cumsum_
from .cumulative_trapezoid import cumulative_trapezoid
from .deg2rad import deg2rad
from .deg2rad_ import deg2rad_
from .deg2rad_out import deg2rad_out
from .diag import diag
from .diag_embed import diag_embed
from .diagflat import diagflat
from .diagonal import diagonal_backward
from .diagonal_copy import diagonal_copy
from .diagonal_scatter import diagonal_scatter
from .diff import diff
from .dim_arange import dim_arange
from .dist import dist
from .div_backward import div_backward
from .div_tensor_mode import div_mode, div_mode_, div_tensor_mode, div_tensor_mode_
from .divide import divide
from .dot import dot
from .dropout_ import dropout_
from .embedding import embedding
from .embedding_bag import _embedding_bag, _embedding_bag_forward_only
from .embedding_bag_backward import _embedding_bag_backward
from .embedding_bag_per_sample_weights_backward import (
    _embedding_bag_per_sample_weights_backward,
)
from .embedding_spmdm import embedding_spmdm
from .eq_ import eq_
from .eq_scalar_ import eq_scalar_
from .erfc import erfc
from .erfc_ import erfc_
from .erfinv import erfinv
from .erfinv_ import erfinv_
from .euclidean_dist import euclidean_dist
from .exp_out import exp_out
from .expand_copy import expand_copy
from .expm1_ import expm1_
from .expm1_out import expm1_out
from .exponential import exponential
from .exponential_ import exponential_
from .fake_quantize_per_channel_affine_cachemask_out import (
    fake_quantize_per_channel_affine_cachemask_out,
)
from .fake_quantize_per_tensor_affine_cachemask_out import (
    fake_quantize_per_tensor_affine_cachemask,
    fake_quantize_per_tensor_affine_cachemask_out,
)
from .feature_dropout import feature_dropout
from .feature_dropout_ import feature_dropout_
from .fft_ifftshift import fft_ifftshift
from .fill import fill_scalar, fill_scalar_, fill_tensor, fill_tensor_
from .fill_diagonal_ import fill_diagonal_
from .fill_scalar_out import fill_scalar_out
from .fill_tensor_out import fill_tensor_out
from .fix import fix
from .fix_ import fix_
from .flash_api import mha_fwd, mha_varlan_fwd, mha_varlan_fwd_opt  # noqa: F401
from .flash_attention_backward import flash_attention_backward
from .flatten_dense_tensors import flatten_dense_tensors
from .flip import flip
from .float_power_ import float_power_tensor_scalar_, float_power_tensor_tensor_
from .float_power_scalar_tensor import float_power_scalar_tensor
from .float_power_scalar_tensor_out import float_power_scalar_tensor_out
from .float_power_tensor_scalar import float_power_tensor_scalar
from .float_power_tensor_scalar_out import float_power_tensor_scalar_out
from .float_power_tensor_tensor import float_power_tensor_tensor
from .float_power_tensor_tensor_out import float_power_tensor_tensor_out
from .floor import floor
from .floor_ import floor_
from .floor_divide import floor_divide, floor_divide_
from .floor_out import floor_out
from .fmod_scalar_ import fmod_scalar_
from .foreach_abs import foreach_abs
from .foreach_abs_ import foreach_abs_
from .foreach_acos_ import foreach_acos_
from .foreach_add_scalar_list_ import foreach_add_scalar_list_
from .foreach_addcdiv_scalar import foreach_addcdiv_scalar, foreach_addcdiv_scalar_list
from .foreach_addcdiv_scalar_ import foreach_addcdiv_scalar_
from .foreach_addcdiv_scalar_list_ import foreach_addcdiv_scalar_list_
from .foreach_addcmul_scalar import (
    foreach_addcmul_scalar,
    foreach_addcmul_scalar_list,
    foreach_addcmul_scalar_list_,
)
from .foreach_addcmul_scalar_ import foreach_addcmul_scalar_
from .foreach_asin_ import foreach_asin_
from .foreach_atan_ import foreach_atan_
from .foreach_ceil import foreach_ceil
from .foreach_clamp_max_scalar_list_ import (
    _foreach_clamp_max__ScalarList,
    foreach_clamp_max_scalar_list_,
)
from .foreach_copy import foreach_copy
from .foreach_copy_ import _foreach_copy_, foreach_copy_
from .foreach_cos_ import foreach_cos_
from .foreach_cosh import foreach_cosh
from .foreach_cosh_ import foreach_cosh_
from .foreach_div_list import foreach_div_list
from .foreach_div_scalar import foreach_div_scalar
from .foreach_div_scalar_ import foreach_div_scalar_
from .foreach_div_scalar_list import foreach_div_scalar_list
from .foreach_div_scalar_list_ import foreach_div_scalar_list_
from .foreach_div_tensor import foreach_div_tensor
from .foreach_div_tensor_ import foreach_div_tensor_
from .foreach_erf_ import foreach_erf_
from .foreach_exp import foreach_exp
from .foreach_exp_ import foreach_exp_
from .foreach_expm1 import foreach_expm1
from .foreach_expm1_ import foreach_expm1_
from .foreach_floor_ import foreach_floor_
from .foreach_lerp import (
    foreach_lerp_list,
    foreach_lerp_list_,
    foreach_lerp_scalar,
    foreach_lerp_scalar_,
    foreach_lerp_scalar_list,
    foreach_lerp_scalar_list_,
)
from .foreach_log1p_ import foreach_log1p_
from .foreach_log2_ import foreach_log2_
from .foreach_log10_ import foreach_log10_
from .foreach_maximum_scalar_list_ import foreach_maximum_scalar_list_
from .foreach_minimum_list_ import foreach_minimum_list_
from .foreach_mul_scalar_list_ import foreach_mul_scalar_list_
from .foreach_mul_tensor import foreach_mul_tensor
from .foreach_mul_tensor_ import foreach_mul_tensor_
from .foreach_neg import _foreach_neg, foreach_neg  # noqa: F401
from .foreach_neg_ import _foreach_neg_, foreach_neg_  # noqa: F401
from .foreach_pow_list import foreach_pow_list
from .foreach_pow_list_ import foreach_pow_list_
from .foreach_pow_scalar import (
    foreach_pow_scalar,
    foreach_pow_scalar_and_tensor,
    foreach_pow_scalar_list,
)
from .foreach_pow_scalar_ import foreach_pow_scalar_
from .foreach_pow_scalar_list_ import foreach_pow_scalar_list_
from .foreach_reciprocal_ import foreach_reciprocal_
from .foreach_round import _foreach_round, foreach_round  # noqa: F401
from .foreach_round_ import _foreach_round_, foreach_round_  # noqa: F401
from .foreach_rsqrt import foreach_rsqrt
from .foreach_rsqrt_ import foreach_rsqrt_
from .foreach_sigmoid_ import foreach_sigmoid_
from .foreach_sign_ import foreach_sign_
from .foreach_sin import foreach_sin
from .foreach_sin_ import foreach_sin_
from .foreach_sinh import foreach_sinh
from .foreach_sinh_ import foreach_sinh_
from .foreach_sqrt_ import foreach_sqrt_
from .foreach_sub_list import (  # noqa: F401
    _foreach_sub__List,
    _foreach_sub_List,
    foreach_sub_list,
    foreach_sub_list_,
)
from .foreach_sub_scalar import foreach_sub_scalar
from .foreach_sub_scalar_ import foreach_sub_scalar_
from .foreach_sub_scalar_list import foreach_sub_scalar_list
from .foreach_sub_scalar_list_ import foreach_sub_scalar_list_
from .foreach_tan import foreach_tan
from .foreach_tan_ import foreach_tan_
from .foreach_tanh import foreach_tanh
from .foreach_tanh_ import foreach_tanh_
from .foreach_trunc_ import foreach_trunc_
from .frac import frac
from .frac_ import frac_
from .fractional_max_pool3d import fractional_max_pool3d
from .full import full
from .full_like import full_like
from .fused_adam_ import fused_adam_
from .gather import gather, gather_backward
from .ge_scalar import ge_scalar
from .gelu import gelu, gelu_, gelu_backward
from .geometric import geometric, geometric_
from .greater_ import greater_
from .greater_equal import greater_equal
from .greater_equal_ import greater_equal_
from .greater_out import greater_out
from .greater_scalar import greater_scalar
from .greater_scalar_out import greater_scalar_out
from .grid_sampler_2d import grid_sampler_2d
from .grid_sampler_3d_backward import grid_sampler_3d_backward
from .grouped_gemm_w8a8 import grouped_gemm_w8a8
from .grouped_matmul import grouped_matmul
from .groupnorm import group_norm, group_norm_backward
from .gru import gru, gru_data
from .gt_scalar import gt_scalar
from .gt_scalar_ import gt_scalar_
from .hadamard_transform import hadamard_transform  # noqa: F401
from .hamming_window import (
    hamming_window,
    hamming_window_periodic,
    hamming_window_periodic_alpha,
    hamming_window_periodic_alpha_beta,
)
from .hardshrink import hardshrink
from .hardshrink_out import hardshrink_out
from .hardsigmoid import hardsigmoid
from .hardsigmoid_ import hardsigmoid_
from .hardsigmoid_backward import hardsigmoid_backward
from .hardsigmoid_out import hardsigmoid_out
from .hardswish import hardswish
from .hardswish_ import hardswish_
from .hardswish_backward import hardswish_backward
from .hardswish_out import hardswish_out
from .hardtanh import hardtanh
from .hardtanh_ import hardtanh_
from .hardtanh_backward import hardtanh_backward
from .hardtanh_out import hardtanh_out
from .hinge_embedding_loss import hinge_embedding_loss
from .histc import histc
from .hstack import hstack
from .igammac import igammac, igammac_out
from .im2col import im2col, im2col_backward
from .index import index
from .index_add import index_add, index_add_
from .index_copy_ import index_copy, index_copy_
from .index_fill import index_fill, index_fill_
from .index_put import _index_put_impl_, index_put, index_put_
from .index_reduce import index_reduce, index_reduce_, index_reduce_out
from .index_select import index_select
from .index_select_backward import index_select_backward
from .infinitely_differentiable_gelu_backward import (
    infinitely_differentiable_gelu_backward,
)
from .inner import inner
from .int_mm import int_mm, int_mm_out
from .inverse import inverse
from .isfinite import isfinite
from .isin import isin
from .isneginf_out import isneginf_out
from .isposinf import isposinf
from .isreal import isreal
from .kl_div import kl_div
from .kthvalue import kthvalue
from .l1_loss import l1_loss
from .layernorm import layer_norm, native_layer_norm
from .le_ import le_
from .le_scalar import le_scalar
from .le_scalar_ import le_scalar_
from .leaky_relu import leaky_relu
from .leaky_relu_out import leaky_relu_out
from .lerp_tensor import lerp_tensor
from .less_ import less_
from .less_equal import less_equal
from .less_equal_ import less_equal_
from .less_equal_scalar import less_equal_scalar
from .less_equal_scalar_ import less_equal_scalar_
from .less_scalar_ import less_scalar_
from .lgamma_ import lgamma, lgamma_, lgamma_backward
from .linalg_cholesky import linalg_cholesky
from .linalg_cond import linalg_cond, linalg_cond_p_str
from .linalg_cross import linalg_cross, linalg_cross_out
from .linalg_det import linalg_det, linalg_det_out
from .linalg_eig import linalg_eig
from .linalg_lstsq import linalg_lstsq
from .linalg_lu import linalg_lu, linalg_lu_out
from .linalg_lu_factor import linalg_lu_factor, linalg_lu_factor_out
from .linalg_lu_factor_ex import (
    linalg_lu_factor_ex,
    linalg_lu_factor_ex_backward,
    linalg_lu_factor_ex_out,
)
from .linalg_matrix_exp import linalg_matrix_exp, linalg_matrix_exp_out
from .linalg_matrix_norm import linalg_matrix_norm, linalg_matrix_norm_out
from .linalg_matrix_power import linalg_matrix_power, linalg_matrix_power_out
from .linalg_matrix_rank import (
    linalg_matrix_rank,
    linalg_matrix_rank_out,
    linalg_matrix_rank_tol,
    linalg_matrix_rank_tol_out,
)
from .linalg_multi_dot import linalg_multi_dot
from .linalg_multi_dot_out import linalg_multi_dot_out
from .linalg_norm import linalg_norm
from .linalg_qr import linalg_qr, linalg_qr_out
from .linalg_slogdet import linalg_slogdet
from .linalg_solve_triangular import (
    linalg_solve_triangular,
    linalg_solve_triangular_out,
)
from .linalg_svd import _linalg_svd, linalg_svd
from .linalg_tensorinv import linalg_tensorinv
from .linear import linear
from .linspace import linspace
from .log1p import log1p
from .log1p_ import log1p_
from .log2 import log2
from .log2_ import log2_
from .log2_backward import log2_backward
from .log10_out import log10_out
from .log_ import log_
from .log_normal import log_normal
from .log_normal_ import log_normal_
from .log_sigmoid_backward import log_sigmoid_backward, log_sigmoid_backward_out
from .log_sigmoid_forward import log_sigmoid_forward
from .log_softmax import log_softmax, log_softmax_backward, log_softmax_out
from .log_softmax_backward_data import log_softmax_backward_data
from .logaddexp2 import logaddexp2
from .logaddexp2_out import logaddexp2_out
from .logaddexp_out import logaddexp_out
from .logdet import logdet
from .logical_not import logical_not, logical_not_
from .logical_xor_ import logical_xor_
from .logit import logit
from .logit_ import logit_
from .logit_out import logit_out
from .lt_ import lt_
from .lt_scalar import lt_scalar
from .lt_scalar_ import lt_scalar_
from .masked_fill import masked_fill, masked_fill_
from .masked_scatter import masked_scatter, masked_scatter_
from .masked_scatter_backward import masked_scatter_backward
from .masked_select import masked_select
from .matmul_bf16 import matmul_bf16  # noqa: F401
from .matmul_bias_activation import matmul_bias_activation
from .matmuladd import matmuladd
from .max import max, max_dim
from .max_backward import max_backward
from .max_pool3d_with_indices_backward import max_pool3d_with_indices_backward
from .mean import mean, mean_dim
from .min import min, min_dim
from .mish import mish
from .mish_ import mish_
from .mish_backward import mish_backward
from .mixed_dtypes_linear import mixed_dtypes_linear
from .mm import mm, mm_out
from .mm_w8a8_int8 import mm_w8a8_int8, mm_w8a8_int8_out  # noqa: F401
from .mode import mode
from .mse_loss_backward import mse_loss_backward
from .mul import mul, mul_
from .multi_margin_loss import (
    multi_margin_loss_backward,
    multi_margin_loss_backward_out,
)
from .multinomial import multinomial
from .multiply import multiply
from .mv import mv
from .nan_to_num_ import nan_to_num_
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .nansum import nansum, nansum_out
from .narrow_copy import narrow_copy
from .native_group_norm import native_group_norm
from .native_norm import native_norm
from .ne_ import ne_
from .ne_scalar import ne_scalar
from .negative import negative
from .negative_ import negative_
from .nested_sum_backward import _nested_sum_backward, nested_sum_backward
from .nested_view_from_jagged_copy import nested_view_from_jagged_copy
from .new_full import new_full
from .new_ones import new_ones
from .new_zeros import new_zeros
from .nll_loss2d import nll_loss2d
from .nonzero import nonzero
from .nonzero_numpy import nonzero_numpy
from .nonzero_static import nonzero_static, nonzero_static_out
from .norm_except_dim import norm_except_dim
from .norm_scalaropt_dim import norm_scalaropt_dim
from .normal_functional import normal_functional
from .not_equal import not_equal
from .not_equal_scalar import not_equal_scalar
from .ones import ones
from .ones_like import ones_like
from .or_scalar import or_scalar
from .outer import outer
from .pad import pad
from .pad_sequence import pad_sequence
from .pairwise_distance import pairwise_distance
from .permute_copy import permute_copy
from .pixel_unshuffle_out import pixel_unshuffle_out
from .polar import polar
from .polygamma import polygamma, polygamma_, polygamma_out
from .pow import (
    pow_scalar,
    pow_tensor_scalar,
    pow_tensor_scalar_,
    pow_tensor_tensor,
    pow_tensor_tensor_,
)
from .prod import prod, prod_dim
from .rad2deg import rad2deg
from .rad2deg_ import rad2deg_
from .randint_like import randint_like
from .randperm import randperm
from .range import range
from .reflection_pad1d_out import reflection_pad1d_out
from .reflection_pad2d import reflection_pad2d
from .reflection_pad2d_backward import reflection_pad2d_backward
from .reflection_pad2d_out import reflection_pad2d_out
from .reflection_pad3d import reflection_pad3d, reflection_pad3d_out  # noqa: F401
from .reflection_pad3d_backward import reflection_pad3d_backward
from .relu6 import relu6
from .relu6_ import relu6_
from .renorm import renorm
from .renorm_ import renorm_
from .repeat_interleave import repeat_interleave_self_int
from .repeat_interleave_self_tensor import repeat_interleave_self_tensor
from .replication_pad1d_out import replication_pad1d_out
from .replication_pad2d_backward import (
    replication_pad2d_backward,
    replication_pad2d_backward_grad_input,
)
from .resize import resize
from .resolve_neg import resolve_neg
from .rms_norm import rms_norm, rms_norm_backward, rms_norm_forward  # noqa: F401
from .rms_norm_w8a16_int8 import rms_norm_w8a16_int8  # noqa: F401
from .rnn_relu_cell import rnn_relu_cell  # noqa: F401
from .rnn_tanh import rnn_tanh, rnn_tanh_data
from .rnn_tanh_cell import rnn_tanh_cell  # noqa: F401
from .roll import roll, roll_backward
from .round import round, round_, round_backward
from .round_out import round_out
from .router_gemm import router_gemm
from .row_indices_copy import row_indices_copy
from .row_indices_copy_out import row_indices_copy_out
from .rrelu import rrelu
from .rrelu_with_noise_backward import rrelu_with_noise_backward
from .rsub_scalar import rsub_scalar
from .rsub_tensor import rsub_tensor
from .scatter import scatter, scatter_
from .scatter_add import scatter_add, scatter_add_
from .scatter_reduce import scatter_reduce, scatter_reduce_, scatter_reduce_out
from .segment_reduce import _segment_reduce_backward, _segment_reduce_backward_out
from .select_backward import select_backward
from .select_copy import select_copy
from .select_scatter import select_scatter
from .selu import selu
from .selu_ import selu_
from .sgn import sgn
from .sgn_ import sgn_
from .sgn_out import sgn_out
from .sign_ import sign_
from .sign_out import sign_out
from .signbit_out import signbit_out
from .silu import silu, silu_
from .silu_backward import silu_backward
from .slice_backward import slice_backward
from .slice_scatter import slice_scatter
from .smm import smm
from .smooth_l1_loss import smooth_l1_loss, smooth_l1_loss_out
from .smooth_l1_loss_backward import smooth_l1_loss_backward
from .soft_margin_loss_backward import soft_margin_loss_backward
from .softmax import softmax, softmax_backward, softmax_backward_out, softmax_out
from .softmax_backward_data import softmax_backward_data
from .softplus_backward import softplus_backward
from .softshrink_backward import softshrink_backward
from .softshrink_out import softshrink_out
from .sort import sort, sort_stable
from .sparse_addmm_backward import _sparse_addmm, sparse_addmm_backward
from .sparse_sampled_addmm import sparse_sampled_addmm, sparse_sampled_addmm_out
from .special_erf import special_erf
from .special_erfc import special_erfc
from .special_erfinv import special_erfinv
from .special_erfinv_out import special_erfinv_out
from .special_expit import special_expit
from .special_expm1 import special_expm1
from .special_log1p_out import special_log1p_out
from .special_logit import special_logit
from .special_logit_out import special_logit_out
from .special_round_out import special_round_out
from .special_softmax import special_softmax
from .special_xlogy import special_xlogy
from .special_xlogy_ import special_xlogy_
from .square_ import square_
from .squeeze_copy import squeeze_copy
from .stack import stack
from .standard_gamma_grad import standard_gamma_grad
from .subtract import subtract
from .subtract_ import subtract_
from .sum import sum, sum_dim, sum_dim_out, sum_out
from .swiglu import swiglu
from .take import take, take_out
from .take_along_dim import take_along_dim, take_along_dim_out
from .tensordot import tensordot
from .tensordot_out import tensordot_out
from .thnn_fused_lstm_cell import thnn_fused_lstm_cell
from .threshold import threshold, threshold_backward, threshold_backward_
from .threshold_ import threshold_
from .topk import topk
from .topk_w8a16_fp8 import topk_w8a16_fp8  # noqa: F401
from .transform_bias_rescale_qkv import transform_bias_rescale_qkv
from .trapezoid_x import trapezoid_x
from .trapezoid_x import trapezoid_x as trapezoid
from .triangular_solve import triangular_solve, triangular_solve_out
from .trilinear import _trilinear, _trilinear_out
from .triplet_margin_loss import triplet_margin_loss
from .triu import triu
from .true_divide import (
    true_divide,
    true_divide_,
    true_divide_out,
    true_divide_tensor,
    true_divide_tensor_,
)
from .trunc import trunc
from .trunc_ import trunc_
from .trunc_backward import trunc_backward
from .unbind_copy import unbind_copy
from .uniform import uniform
from .unique import _unique2
from .unique_dim import unique_dim
from .unsafe_index import unsafe_index
from .unsafe_index_put import unsafe_index_put
from .unsafe_masked_index import unsafe_masked_index
from .upsample_bicubic2d_aa import _upsample_bicubic2d_aa
from .upsample_bicubic2d_aa_backward import _upsample_bicubic2d_aa_backward
from .upsample_bilinear2d import upsample_bilinear2d
from .upsample_linear1d_backward import upsample_linear1d_backward
from .upsample_nearest1d_backward import (
    _upsample_nearest_exact1d_backward,
    _upsample_nearest_exact1d_backward_grad_input,
    upsample_nearest1d_backward,
    upsample_nearest1d_backward_grad_input,
)
from .upsample_nearest2d import upsample_nearest2d
from .upsample_nearest3d_backward import upsample_nearest3d_backward
from .upsample_nearest3d_backward_grad_input import (
    upsample_nearest3d_backward_grad_input,
)
from .upsample_nearest_exact3d_backward_grad_input import (
    upsample_nearest_exact3d_backward_grad_input,
)
from .value_selecting_reduction_backward import value_selecting_reduction_backward
from .var import var
from .var_dim import var_dim
from .var_mean import var_mean
from .vector_norm import vector_norm
from .view_copy import view_copy
from .vstack import vstack
from .where import (  # noqa: F401
    where_scalar_other,
    where_scalar_self,
    where_self,
    where_self_out,
)
from .xlogy import xlogy, xlogy_out, xlogy_tensor_scalar, xlogy_tensor_scalar_out
from .xlogy_ import xlogy_
from .xlogy_scalar_tensor import xlogy_scalar_tensor
from .zero import zero, zero_out
from .zeros import zero_, zeros
from .zeros_like import zeros_like

__all__ = [
    "__iand___scalar",
    "__ilshift__",
    "_adaptive_avg_pool3d",
    "_adaptive_avg_pool3d_backward",
    "_add_relu",
    "_aminmax",
    "_aminmax_out",
    "_conj_copy",
    "_conj_copy_out",
    "_convolution_double_backward",
    "_cummin_helper",
    "_dyn_quant_matmul_4bit",
    "_embedding_bag",
    "_embedding_bag_backward",
    "_embedding_bag_forward_only",
    "_embedding_bag_per_sample_weights_backward",
    "_euclidean_dist",
    "_flash_attention_forward",
    "_foreach_clamp_max__ScalarList",
    "_foreach_copy_",
    "_foreach_round",
    "_foreach_round_",
    "_foreach_sub__List",
    "_foreach_sub_List",
    "_functional_sym_constrain_range",
    "_functional_sym_constrain_range_for_size",
    "_index_put_impl_",
    "_is_all_true",
    "_linalg_svd",
    "_nested_sum_backward",
    "_pad_enum",
    "_prelu_kernel",
    "_prelu_kernel_backward",
    "_safe_softmax",
    "_scaled_dot_product_flash_attention",
    "_segment_reduce_backward",
    "_segment_reduce_backward_out",
    "_sparse_addmm",
    "_transform_bias_rescale_qkv",
    "_trilinear",
    "_trilinear_out",
    "_unique2",
    "_upsample_bicubic2d_aa",
    "_upsample_bicubic2d_aa_backward",
    "_upsample_nearest_exact1d_backward",
    "_upsample_nearest_exact1d_backward_grad_input",
    "_upsample_nearest_exact3d_backward",
    "absolute",
    "absolute_",
    "acos_",
    "acosh",
    "acosh_",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool3d",
    "adaptive_avg_pool3d_backward_grad_input",
    "adaptive_avg_pool3d_out",
    "adaptive_max_pool2d",
    "adaptive_max_pool3d",
    "add",
    "add_relu_",
    "addbmm",
    "addcdiv_",
    "addmm",
    "addmm_dtype",
    "addmm_dtype_out",
    "addmm_out",
    "addr",
    "affine_grid_generator",
    "alias_copy",
    "alias_copy_out",
    "all",
    "all_dim",
    "all_dims",
    "alpha_dropout",
    "alpha_dropout_",
    "amax",
    "amin",
    "amin_",
    "aminmax",
    "and_scalar",
    "and_tensor",
    "angle",
    "any",
    "any_dim",
    "any_dims",
    "arange",
    "arange_start",
    "arccos",
    "arccos_",
    "arccosh_",
    "arccosh_out",
    "arcsin",
    "arcsin_",
    "arcsinh",
    "arcsinh_",
    "arcsinh_out",
    "arctan",
    "arctan2_",
    "arctan_",
    "arctanh",
    "arctanh_out",
    "argmax",
    "argmin",
    "argsort",
    "as_strided_scatter",
    "asin",
    "asin_",
    "asinh_",
    "atan2",
    "atan2_",
    "atanh_",
    "avg_pool3d",
    "avg_pool3d_backward",
    "baddbmm",
    "batch_norm_backward_elemt",
    "beam_search_score_",
    "bernoulli",
    "bernoulli_",
    "bilinear",
    "binary_cross_entropy_with_logits",
    "bitwise_and_scalar",
    "bitwise_and_scalar_",
    "bitwise_and_scalar_tensor",
    "bitwise_and_tensor",
    "bitwise_and_tensor_",
    "bitwise_or_scalar",
    "bitwise_or_scalar_",
    "bitwise_or_scalar_tensor",
    "bitwise_or_tensor",
    "bitwise_or_tensor_",
    "bitwise_xor_scalar",
    "bitwise_xor_scalar_",
    "bitwise_xor_scalar_tensor",
    "bitwise_xor_tensor",
    "bitwise_xor_tensor_",
    "block_diag",
    "bmm",
    "bmm_out",
    "bmm_w8a8",
    "bucketize",
    "cast_Long",
    "cat",
    "cat_out",
    "ceil_out",
    "chalf",
    "cholesky_solve",
    "cholesky_solve_out",
    "choose_qparams_optimized",
    "chunk_backward",
    "chunk_cat",
    "clamp_max",
    "clamp_max_",
    "clamp_tensor",
    "clamp_tensor_",
    "clip_",
    "clone",
    "col2im",
    "column_stack_out",
    "concat",
    "concatenate",
    "constant_pad_nd_backward",
    "conv2d",
    "conv_depthwise3d",
    "conv_tbc",
    "conv_tbc_out",
    "conv_transpose3d",
    "convolution",
    "convolution_backward",
    "convolution_backward_out",
    "convolution_backward_overrideable",
    "convolution_backward_overrideable_out",
    "convolution_overrideable",
    "convolution_overrideable_out",
    "copy",
    "copy_",
    "corrcoef",
    "cosh_",
    "cosh_out",
    "cosine_embedding_loss",
    "count_nonzero",
    "cov",
    "cross",
    "cross_out",
    "cudnn_convolution",
    "cummax",
    "cummaxmin_backward",
    "cummin",
    "cummin_helper",
    "cumsum",
    "cumsum_",
    "cumulative_trapezoid",
    "deg2rad",
    "deg2rad_",
    "deg2rad_out",
    "diag",
    "diag_embed",
    "diagflat",
    "diagonal_backward",
    "diagonal_copy",
    "diagonal_scatter",
    "diff",
    "dim_arange",
    "dist",
    "div_backward",
    "div_mode",
    "div_mode_",
    "div_tensor_mode",
    "div_tensor_mode_",
    "divide",
    "dot",
    "dropout_",
    "embedding",
    "embedding_spmdm",
    "eq_",
    "eq_scalar_",
    "erfc",
    "erfc_",
    "erfinv",
    "erfinv_",
    "euclidean_dist",
    "exp_out",
    "expand_copy",
    "expm1_",
    "expm1_out",
    "exponential",
    "exponential_",
    "fake_quantize_per_channel_affine_cachemask_out",
    "fake_quantize_per_tensor_affine_cachemask",
    "fake_quantize_per_tensor_affine_cachemask_out",
    "feature_dropout",
    "feature_dropout_",
    "fft_ifftshift",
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
    "floor_out",
    "fmod_scalar_",
    "foreach_abs",
    "foreach_abs_",
    "foreach_acos_",
    "foreach_add_scalar_list_",
    "foreach_addcdiv_scalar",
    "foreach_addcdiv_scalar_",
    "foreach_addcdiv_scalar_list",
    "foreach_addcdiv_scalar_list_",
    "foreach_addcmul_scalar",
    "foreach_addcmul_scalar_",
    "foreach_addcmul_scalar_list",
    "foreach_addcmul_scalar_list_",
    "foreach_asin_",
    "foreach_atan_",
    "foreach_ceil",
    "foreach_clamp_max_scalar_list_",
    "foreach_copy",
    "foreach_copy_",
    "foreach_cos_",
    "foreach_cosh",
    "foreach_cosh_",
    "foreach_div_list",
    "foreach_div_scalar",
    "foreach_div_scalar_",
    "foreach_div_scalar_list",
    "foreach_div_scalar_list_",
    "foreach_div_tensor",
    "foreach_div_tensor_",
    "foreach_erf_",
    "foreach_exp",
    "foreach_exp_",
    "foreach_expm1",
    "foreach_expm1_",
    "foreach_floor_",
    "foreach_lerp_list",
    "foreach_lerp_list_",
    "foreach_lerp_scalar",
    "foreach_lerp_scalar_",
    "foreach_lerp_scalar_list",
    "foreach_lerp_scalar_list_",
    "foreach_log10_",
    "foreach_log1p_",
    "foreach_log2_",
    "foreach_maximum_scalar_list_",
    "foreach_minimum_list_",
    "foreach_mul_scalar_list_",
    "foreach_mul_tensor",
    "foreach_mul_tensor_",
    "foreach_neg_",
    "foreach_pow_list",
    "foreach_pow_list_",
    "foreach_pow_scalar",
    "foreach_pow_scalar_",
    "foreach_pow_scalar_and_tensor",
    "foreach_pow_scalar_list",
    "foreach_pow_scalar_list_",
    "foreach_reciprocal_",
    "foreach_round",
    "foreach_round_",
    "foreach_rsqrt",
    "foreach_rsqrt_",
    "foreach_sigmoid_",
    "foreach_sign_",
    "foreach_sin",
    "foreach_sin_",
    "foreach_sinh",
    "foreach_sinh_",
    "foreach_sqrt_",
    "foreach_sub_list",
    "foreach_sub_list_",
    "foreach_sub_scalar",
    "foreach_sub_scalar_",
    "foreach_sub_scalar_list",
    "foreach_sub_scalar_list_",
    "foreach_tan",
    "foreach_tan_",
    "foreach_tanh",
    "foreach_tanh_",
    "foreach_trunc_",
    "frac",
    "frac_",
    "fractional_max_pool3d",
    "full",
    "full_like",
    "fused_adam_",
    "gather",
    "gather_backward",
    "ge_scalar",
    "gelu",
    "gelu_",
    "gelu_backward",
    "geometric",
    "geometric_",
    "greater_",
    "greater_equal",
    "greater_equal_",
    "greater_out",
    "greater_scalar",
    "greater_scalar_out",
    "grid_sampler_2d",
    "grid_sampler_3d_backward",
    "group_norm",
    "group_norm_backward",
    "grouped_gemm_w8a8",
    "grouped_matmul",
    "gru",
    "gru_data",
    "gt_scalar",
    "gt_scalar_",
    "hadamard_transform",
    "hamming_window",
    "hamming_window_periodic",
    "hamming_window_periodic_alpha",
    "hamming_window_periodic_alpha_beta",
    "hardshrink",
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
    "hinge_embedding_loss",
    "histc",
    "hstack",
    "igammac",
    "igammac_out",
    "im2col",
    "im2col_backward",
    "index",
    "index_add",
    "index_add_",
    "index_copy",
    "index_copy_",
    "index_fill",
    "index_fill_",
    "index_put",
    "index_put_",
    "index_reduce",
    "index_reduce_",
    "index_reduce_out",
    "index_select",
    "index_select_backward",
    "infinitely_differentiable_gelu_backward",
    "inner",
    "int_mm",
    "int_mm_out",
    "inverse",
    "isfinite",
    "isin",
    "isneginf_out",
    "isposinf",
    "isreal",
    "kl_div",
    "kthvalue",
    "l1_loss",
    "layer_norm",
    "le_",
    "le_scalar",
    "le_scalar_",
    "leaky_relu",
    "leaky_relu_out",
    "lerp_tensor",
    "less_",
    "less_equal",
    "less_equal_",
    "less_equal_scalar",
    "less_equal_scalar_",
    "less_scalar_",
    "lgamma",
    "lgamma_",
    "lgamma_backward",
    "linalg_cholesky",
    "linalg_cond",
    "linalg_cond_p_str",
    "linalg_cross",
    "linalg_cross_out",
    "linalg_det",
    "linalg_det_out",
    "linalg_eig",
    "linalg_lstsq",
    "linalg_lu",
    "linalg_lu_factor",
    "linalg_lu_factor_ex",
    "linalg_lu_factor_ex_backward",
    "linalg_lu_factor_ex_out",
    "linalg_lu_factor_out",
    "linalg_lu_out",
    "linalg_matrix_exp",
    "linalg_matrix_exp_out",
    "linalg_matrix_norm",
    "linalg_matrix_norm_out",
    "linalg_matrix_power",
    "linalg_matrix_power_out",
    "linalg_matrix_rank",
    "linalg_matrix_rank_out",
    "linalg_matrix_rank_tol",
    "linalg_matrix_rank_tol_out",
    "linalg_multi_dot",
    "linalg_multi_dot_out",
    "linalg_norm",
    "linalg_qr",
    "linalg_qr_out",
    "linalg_slogdet",
    "linalg_solve_triangular",
    "linalg_solve_triangular_out",
    "linalg_svd",
    "linalg_tensorinv",
    "linear",
    "linspace",
    "log10_out",
    "log1p",
    "log1p_",
    "log2",
    "log2_",
    "log2_backward",
    "log_",
    "log_normal",
    "log_normal_",
    "log_sigmoid_backward",
    "log_sigmoid_backward_out",
    "log_sigmoid_forward",
    "log_softmax",
    "log_softmax_backward",
    "log_softmax_backward_data",
    "log_softmax_out",
    "logaddexp2",
    "logaddexp2_out",
    "logaddexp_out",
    "logdet",
    "logical_not",
    "logical_not_",
    "logical_xor_",
    "logit",
    "logit_",
    "logit_out",
    "lt_",
    "lt_scalar",
    "lt_scalar_",
    "masked_fill",
    "masked_fill_",
    "masked_scatter",
    "masked_scatter_",
    "masked_scatter_backward",
    "masked_select",
    "matmul_bias_activation",
    "matmuladd",
    "max",
    "max_backward",
    "max_dim",
    "max_pool3d_with_indices_backward",
    "mean",
    "mean_dim",
    "min",
    "min_dim",
    "mish",
    "mish_",
    "mish_backward",
    "mixed_dtypes_linear",
    "mm",
    "mm_out",
    "mm_w8a8_int8",
    "mm_w8a8_int8_out",
    "mode",
    "mse_loss_backward",
    "mul",
    "mul_",
    "multi_margin_loss_backward",
    "multi_margin_loss_backward_out",
    "multinomial",
    "multiply",
    "mv",
    "nan_to_num_",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "nansum",
    "nansum_out",
    "narrow_copy",
    "native_group_norm",
    "native_layer_norm",
    "native_norm",
    "ne_",
    "ne_scalar",
    "negative",
    "negative_",
    "nested_sum_backward",
    "nested_view_from_jagged_copy",
    "new_full",
    "new_ones",
    "new_zeros",
    "nll_loss2d",
    "nonzero",
    "nonzero_numpy",
    "nonzero_static",
    "nonzero_static_out",
    "norm_except_dim",
    "norm_scalaropt_dim",
    "normal_functional",
    "normed_cumsum",
    "not_equal",
    "not_equal_scalar",
    "ones",
    "ones_like",
    "or_scalar",
    "outer",
    "pad",
    "pad_sequence",
    "pairwise_distance",
    "permute_copy",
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
    "prelu_kernel_backward",
    "prod",
    "prod_dim",
    "rad2deg",
    "rad2deg_",
    "randint_like",
    "randperm",
    "range",
    "reflection_pad1d_out",
    "reflection_pad2d",
    "reflection_pad2d_backward",
    "reflection_pad2d_out",
    "reflection_pad3d",
    "reflection_pad3d_backward",
    "reflection_pad3d_out",
    "relu6",
    "relu6_",
    "renorm",
    "renorm_",
    "repeat_interleave_self_int",
    "repeat_interleave_self_tensor",
    "replication_pad1d_out",
    "replication_pad2d_backward",
    "replication_pad2d_backward_grad_input",
    "resize",
    "resolve_neg",
    "rms_norm",
    "rms_norm_w8a16_int8",
    "rnn_tanh",
    "rnn_tanh_data",
    "roll",
    "roll_backward",
    "round",
    "round_",
    "round_backward",
    "round_out",
    "router_gemm",
    "row_indices_copy",
    "row_indices_copy_out",
    "rrelu",
    "rrelu_with_noise",
    "rrelu_with_noise_",
    "rrelu_with_noise_backward",
    "rsub_scalar",
    "rsub_tensor",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "scatter",
    "scatter_",
    "scatter_add",
    "scatter_add_",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_reduce_out",
    "select_backward",
    "select_copy",
    "select_scatter",
    "selu",
    "selu_",
    "sgn",
    "sgn_",
    "sgn_out",
    "sign_",
    "sign_out",
    "signbit_out",
    "silu",
    "silu_",
    "silu_backward",
    "slice_backward",
    "slice_scatter",
    "smm",
    "smooth_l1_loss",
    "smooth_l1_loss_backward",
    "smooth_l1_loss_out",
    "soft_margin_loss_backward",
    "softmax",
    "softmax_backward",
    "softmax_backward_data",
    "softmax_backward_out",
    "softmax_out",
    "softplus_backward",
    "softshrink_backward",
    "softshrink_out",
    "sort",
    "sort_stable",
    "sparse_addmm_backward",
    "sparse_sampled_addmm",
    "sparse_sampled_addmm_out",
    "special_erf",
    "special_erfc",
    "special_erfinv",
    "special_erfinv_out",
    "special_expit",
    "special_expm1",
    "special_log1p_out",
    "special_logit",
    "special_logit_out",
    "special_round_out",
    "special_softmax",
    "special_xlogy",
    "special_xlogy_",
    "square_",
    "squeeze_copy",
    "stack",
    "standard_gamma_grad",
    "subtract",
    "subtract_",
    "sum",
    "sum_dim",
    "sum_dim_out",
    "sum_out",
    "swiglu",
    "take",
    "take_along_dim",
    "take_along_dim_out",
    "take_out",
    "tensordot",
    "tensordot_out",
    "thnn_fused_lstm_cell",
    "threshold",
    "threshold_",
    "threshold_backward",
    "threshold_backward_",
    "topk",
    "topk_w8a16_fp8",
    "transform_bias_rescale_qkv",
    "trapezoid",
    "trapezoid_x",
    "triangular_solve",
    "triangular_solve_out",
    "triplet_margin_loss",
    "triu",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "true_divide_tensor",
    "true_divide_tensor_",
    "trunc",
    "trunc_",
    "trunc_backward",
    "unbind_copy",
    "uniform",
    "unique_dim",
    "unsafe_index",
    "unsafe_index_put",
    "unsafe_masked_index",
    "upsample_bilinear2d",
    "upsample_linear1d_backward",
    "upsample_nearest1d_backward",
    "upsample_nearest1d_backward_grad_input",
    "upsample_nearest2d",
    "upsample_nearest3d_backward",
    "upsample_nearest3d_backward_grad_input",
    "upsample_nearest_exact3d_backward_grad_input",
    "value_selecting_reduction_backward",
    "var",
    "var_dim",
    "var_mean",
    "vector_norm",
    "view_copy",
    "vstack",
    "where_scalar_other",
    "where_scalar_self",
    "where_self",
    "where_self_out",
    "xlogy",
    "xlogy_",
    "xlogy_out",
    "xlogy_scalar_tensor",
    "xlogy_tensor_scalar",
    "xlogy_tensor_scalar_out",
    "xor_",
    "zero",
    "zero_",
    "zero_out",
    "zeros",
    "zeros_like",
]

if native_runtime.get_torch_npu() is not None:
    from .matmul_int8 import matmul_int8  # noqa: F401
    from .rrelu_with_noise import rrelu_with_noise, rrelu_with_noise_
else:
    for _name in ("rrelu_with_noise", "rrelu_with_noise_"):
        __all__.remove(_name)

# Give the light-weight streaming pointwise kernels a wider tile than the
# shared Ascend default (512); heavy kernels keep the conservative default.
from ._wide_pointwise import apply as _apply_wide_pointwise  # noqa: E402

# Simulated registry imports may expose placeholders for imported symbols;
# only invoke the widening hook when a real callable was loaded.
if callable(_apply_wide_pointwise):
    _apply_wide_pointwise()
