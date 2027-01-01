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

import importlib.util

from torch_musa import current_device, get_device_capability

from ._adaptive_avg_pool3d_backward import _adaptive_avg_pool3d_backward
from ._conj import _conj
from ._fake_quantize_learnable_per_tensor_affine import (
    _fake_quantize_learnable_per_tensor_affine,
)
from ._foreach_abs import _foreach_abs
from ._foreach_abs_ import _foreach_abs_
from ._foreach_acos_ import _foreach_acos_
from ._foreach_add__List import _foreach_add__List
from ._foreach_add__Scalar import _foreach_add__Scalar
from ._foreach_add__ScalarList import _foreach_add__ScalarList
from ._foreach_add_Scalar import _foreach_add_Scalar
from ._foreach_add_ScalarList import _foreach_add_ScalarList
from ._foreach_addcdiv__Scalar import _foreach_addcdiv__Scalar
from ._foreach_addcdiv__ScalarList import _foreach_addcdiv__ScalarList
from ._foreach_addcdiv__Tensor import _foreach_addcdiv__Tensor
from ._foreach_addcmul__Scalar import _foreach_addcmul__Scalar
from ._foreach_addcmul__ScalarList import _foreach_addcmul__ScalarList
from ._foreach_addcmul__Tensor import _foreach_addcmul__Tensor
from ._foreach_asin_ import _foreach_asin_
from ._foreach_atan import _foreach_atan
from ._foreach_atan_ import _foreach_atan_
from ._foreach_ceil import _foreach_ceil
from ._foreach_clamp_max__List import _foreach_clamp_max__List
from ._foreach_clamp_max__Scalar import _foreach_clamp_max__Scalar
from ._foreach_clamp_max__ScalarList import _foreach_clamp_max__ScalarList
from ._foreach_clamp_max_List import _foreach_clamp_max_List
from ._foreach_clamp_max_Scalar import _foreach_clamp_max_Scalar
from ._foreach_clamp_max_ScalarList import _foreach_clamp_max_ScalarList
from ._foreach_clamp_min__List import _foreach_clamp_min__List
from ._foreach_clamp_min__Scalar import _foreach_clamp_min__Scalar
from ._foreach_clamp_min__ScalarList import _foreach_clamp_min__ScalarList
from ._foreach_clamp_min_List import _foreach_clamp_min_List
from ._foreach_clamp_min_Scalar import _foreach_clamp_min_Scalar
from ._foreach_clamp_min_ScalarList import _foreach_clamp_min_ScalarList
from ._foreach_copy_ import _foreach_copy_
from ._foreach_cos import _foreach_cos
from ._foreach_cosh_ import _foreach_cosh_
from ._foreach_div__List import _foreach_div__List
from ._foreach_div__Scalar import _foreach_div__Scalar
from ._foreach_div__ScalarList import _foreach_div__ScalarList
from ._foreach_div__Tensor import _foreach_div__Tensor
from ._foreach_div_List import _foreach_div_List
from ._foreach_div_Scalar import _foreach_div_Scalar
from ._foreach_div_ScalarList import _foreach_div_ScalarList
from ._foreach_div_Tensor import _foreach_div_Tensor
from ._foreach_erf import _foreach_erf
from ._foreach_erf_ import _foreach_erf_
from ._foreach_erfc_ import _foreach_erfc_
from ._foreach_exp import _foreach_exp
from ._foreach_exp_ import _foreach_exp_
from ._foreach_floor import _foreach_floor
from ._foreach_floor_ import _foreach_floor_
from ._foreach_frac import _foreach_frac
from ._foreach_frac_ import _foreach_frac_
from ._foreach_log import _foreach_log
from ._foreach_log1p_ import _foreach_log1p_
from ._foreach_log2 import _foreach_log2
from ._foreach_log2_ import _foreach_log2_
from ._foreach_log10 import _foreach_log10
from ._foreach_log10_ import _foreach_log10_
from ._foreach_max import _foreach_max
from ._foreach_maximum__List import _foreach_maximum__List
from ._foreach_maximum__Scalar import _foreach_maximum__Scalar
from ._foreach_maximum__ScalarList import _foreach_maximum__ScalarList
from ._foreach_maximum_List import _foreach_maximum_List
from ._foreach_maximum_Scalar import _foreach_maximum_Scalar
from ._foreach_maximum_ScalarList import _foreach_maximum_ScalarList
from ._foreach_minimum__List import _foreach_minimum__List
from ._foreach_minimum__Scalar import _foreach_minimum__Scalar
from ._foreach_minimum__ScalarList import _foreach_minimum__ScalarList
from ._foreach_minimum_List import _foreach_minimum_List
from ._foreach_minimum_Scalar import _foreach_minimum_Scalar
from ._foreach_minimum_ScalarList import _foreach_minimum_ScalarList
from ._foreach_mul__List import _foreach_mul__List
from ._foreach_mul__Scalar import _foreach_mul__Scalar
from ._foreach_mul__ScalarList import _foreach_mul__ScalarList
from ._foreach_mul__Tensor import _foreach_mul__Tensor
from ._foreach_mul_List import _foreach_mul_List
from ._foreach_mul_Scalar import _foreach_mul_Scalar
from ._foreach_mul_ScalarList import _foreach_mul_ScalarList
from ._foreach_mul_Tensor import _foreach_mul_Tensor
from ._foreach_neg import _foreach_neg
from ._foreach_neg_ import _foreach_neg_
from ._foreach_norm import _foreach_norm
from ._foreach_pow__List import _foreach_pow__List
from ._foreach_pow__Scalar import _foreach_pow__Scalar
from ._foreach_pow__ScalarList import _foreach_pow__ScalarList
from ._foreach_pow_ScalarAndTensor import _foreach_pow_ScalarAndTensor
from ._foreach_reciprocal import _foreach_reciprocal
from ._foreach_reciprocal_ import _foreach_reciprocal_
from ._foreach_rsqrt import _foreach_rsqrt
from ._foreach_rsqrt_ import _foreach_rsqrt_
from ._foreach_sigmoid import _foreach_sigmoid
from ._foreach_sigmoid_ import _foreach_sigmoid_
from ._foreach_sign_ import _foreach_sign_
from ._foreach_sin import _foreach_sin
from ._foreach_sin_ import _foreach_sin_
from ._foreach_sqrt import _foreach_sqrt
from ._foreach_sqrt_ import _foreach_sqrt_
from ._foreach_sub__List import _foreach_sub__List
from ._foreach_sub__Scalar import _foreach_sub__Scalar
from ._foreach_sub__ScalarList import _foreach_sub__ScalarList
from ._foreach_sub_List import _foreach_sub_List
from ._foreach_sub_Scalar import _foreach_sub_Scalar
from ._foreach_sub_ScalarList import _foreach_sub_ScalarList
from ._foreach_tanh import _foreach_tanh
from ._foreach_tanh_ import _foreach_tanh_
from ._foreach_trunc_ import _foreach_trunc_
from ._fused_moving_avg_obs_fq_helper import _fused_moving_avg_obs_fq_helper
from ._fused_rms_norm_backward import _fused_rms_norm_backward
from ._masked_scale import _masked_scale
from ._thnn_fused_lstm_cell_backward_impl import _thnn_fused_lstm_cell_backward_impl
from ._upsample_bilinear2d_aa import _upsample_bilinear2d_aa
from ._upsample_nearest_exact2d_backward import _upsample_nearest_exact2d_backward
from ._weight_norm import _weight_norm
from .adaptive_avg_pool2d_backward import _adaptive_avg_pool2d_backward
from .adaptive_max_pool3d_backward import adaptive_max_pool3d_backward
from .add import add, add_
from .addmv_ import addmv_
from .all import all, all_dim, all_dims
from .amax import amax
from .amp_foreach_non_finite_check_and_unscale_ import (
    _amp_foreach_non_finite_check_and_unscale_,
    amp_foreach_non_finite_check_and_unscale_,
)
from .any import any, any_dim, any_dims
from .arange import arange, arange_start
from .arccosh_ import arccosh_
from .arctan2 import arctan2
from .arctan2_ import arctan2_
from .arctan_ import arctan_
from .arctanh import arctanh
from .arctanh_out import arctanh_out
from .argmax import argmax
from .argmin import argmin
from .argsort import argsort
from .atan2 import atan2
from .atan2_ import atan2_
from .avg_pool2d import avg_pool2d_backward
from .batch_norm import batch_norm, batch_norm_backward
from .bf16_sort import sort_stable
from .bucketize import bucketize
from .celu import celu
from .channel_shuffle import channel_shuffle
from .cholesky_inverse import cholesky_inverse
from .choose_qparams_optimized import choose_qparams_optimized
from .clip_ import clip_
from .column_stack import column_stack
from .column_stack_out import column_stack_out
from .compute_linear_combination import (
    _compute_linear_combination,
    compute_linear_combination,
)
from .conv1d import conv1d
from .conv2d import conv2d
from .conv_tbc import conv_tbc
from .conv_tbc_backward import conv_tbc_backward
from .conv_transpose1d import (  # noqa: F401
    conv_transpose1d,
    conv_transpose1d_output_size,
)
from .conv_transpose2d import conv_transpose2d
from .convolution_backward import convolution_backward, convolution_backward_out
from .convolution_double_backward import (
    _convolution_double_backward,
    convolution_double_backward,
)
from .convolution_mode import _convolution_mode, convolution_mode
from .convolution_overrideable import (
    convolution_overrideable,
    convolution_overrideable_out,
)
from .copy import copy_
from .cudnn_convolution import cudnn_convolution
from .cummaxmin_backward import cummaxmin_backward
from .deg2rad_ import deg2rad_
from .diagonal_scatter import diagonal_scatter
from .div import div_mode, div_mode_, floor_divide, floor_divide_, true_divide_out
from .dropout import dropout, dropout_backward  # noqa: F401
from .einsum import einsum
from .embedding_bag import _embedding_bag, _embedding_bag_forward_only
from .embedding_bag_backward import _embedding_bag_backward
from .embedding_renorm_ import embedding_renorm_
from .erfinv import erfinv
from .erfinv_ import erfinv_
from .expand_copy import expand_copy
from .fake_quantize_per_tensor_affine import fake_quantize_per_tensor_affine
from .fake_quantize_per_tensor_affine_cachemask import (
    fake_quantize_per_tensor_affine_cachemask,
)
from .fake_quantize_per_tensor_affine_cachemask_tensor_qparams import (
    _fake_quantize_per_tensor_affine_cachemask_tensor_qparams,
    fake_quantize_per_tensor_affine_cachemask_tensor_qparams,
)
from .feature_dropout import feature_dropout, feature_dropout_
from .fix import fix
from .flash_attention_backward import flash_attention_backward
from .flip import flip
from .fmod_ import fmod_, fmod_scalar_, fmod_tensor_
from .fractional_max_pool2d_backward import fractional_max_pool2d_backward
from .functional_sym_constrain_range_for_size import (
    _functional_sym_constrain_range_for_size,
    functional_sym_constrain_range_for_size,
)
from .gather import gather, gather_backward
from .gcd_ import gcd_
from .gelu_backward import gelu_backward
from .geometric import geometric, geometric_
from .greater_ import greater_
from .grid_sampler_3d import grid_sampler_3d
from .grid_sampler_3d_backward import grid_sampler_3d_backward
from .hardsigmoid_backward import hardsigmoid_backward
from .hardtanh_backward import hardtanh_backward
from .hash_tensor import hash_tensor
from .histc import histc
from .hspmm import hspmm
from .igamma import igamma
from .im2col import im2col
from .index_add import index_add, index_add_
from .index_copy import index_copy
from .index_copy_ import index_copy_
from .index_put import _index_put_impl_, index_put, index_put_
from .index_select import index_select
from .index_select_backward import index_select_backward
from .int_mm import int_mm, int_mm_out
from .inverse import inverse
from .isin import isin
from .kaiser_window import kaiser_window, kaiser_window_beta, kaiser_window_periodic
from .kl_div import kl_div
from .kthvalue import kthvalue
from .layernorm import layer_norm, layer_norm_backward, native_layer_norm
from .lcm import lcm
from .lcm_ import lcm_
from .ldexp_ import ldexp_
from .linalg_cholesky import linalg_cholesky
from .linalg_householder_product import linalg_householder_product
from .linalg_inv_ex import linalg_inv_ex
from .linalg_ldl_factor_ex import ldl_factor_ex
from .linalg_ldl_solve import linalg_ldl_solve
from .linalg_multi_dot import linalg_multi_dot
from .linalg_multi_dot_out import linalg_multi_dot_out
from .linalg_tensorinv import linalg_tensorinv
from .log import log
from .log2_ import log2_
from .log10 import log10, log10_, log10_out
from .log_normal_ import log_normal_
from .log_softmax import (
    log_softmax,
    log_softmax_backward,
    log_softmax_backward_out,
    log_softmax_out,
)
from .logdet import logdet
from .lstm import lstm
from .masked_scatter import masked_scatter, masked_scatter_
from .max import max, max_dim
from .max_pool2d_backward import max_pool2d_backward
from .max_pool2d_with_indices_backward import max_pool2d_with_indices_backward
from .median import median, median_dim, median_dim_values, median_out
from .min import min, min_dim
from .mish import mish
from .mish_ import mish_
from .mixed_dtypes_linear import mixed_dtypes_linear
from .mode import mode
from .msort_out import msort_out
from .mul import mul, mul_
from .multiply_ import multiply_
from .mvlgamma import mvlgamma
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .native_multi_head_attention import _native_multi_head_attention
from .new_zeros import new_zeros, new_zeros_out
from .nll_loss2d import nll_loss2d
from .nll_loss_nd_backward import nll_loss_forward, nll_loss_nd_backward
from .nonzero import nonzero
from .nonzero_numpy import nonzero_numpy
from .norm import norm, norm_scalar, norm_scalaropt_dim
from .normal import normal_
from .one_hot import one_hot
from .ones import ones
from .ones_like import ones_like
from .orgqr import orgqr
from .ormqr import ormqr
from .pad import constant_pad_nd, pad
from .permute_copy import permute_copy
from .polar import polar
from .prod import prod, prod_dim
from .quantile import quantile
from .quantized_max_pool1d import quantized_max_pool1d
from .quantized_max_pool1d_out import quantized_max_pool1d_out
from .rad2deg_ import rad2deg_
from .rand import rand
from .rand_like import rand_like
from .randn import randn
from .randn_like import randn_like
from .randperm import randperm
from .reflection_pad3d_backward import reflection_pad3d_backward
from .renorm_ import renorm_
from .repeat import repeat
from .repeat_interleave import (
    repeat_interleave_self_int,
    repeat_interleave_self_tensor,
    repeat_interleave_tensor,
)
from .replication_pad2d import replication_pad2d
from .replication_pad2d_out import replication_pad2d_out
from .replication_pad3d_backward import replication_pad3d_backward
from .resolve_conj import resolve_conj
from .rms_norm_w8a16_fp8 import rms_norm_w8a16_fp8  # noqa: F401
from .round_ import round_
from .router_gemm import router_gemm
from .scaled_grouped_mm import scaled_grouped_mm
from .scatter_reduce import scatter_reduce, scatter_reduce_, scatter_reduce_out
from .silu_backward import silu_backward
from .softmax_backward_out import softmax_backward_out
from .softplus_backward import softplus_backward
from .sort import sort
from .special_bessel_j0 import special_bessel_j0
from .special_bessel_j1 import special_bessel_j1
from .special_bessel_y0 import special_bessel_y0
from .special_bessel_y1 import special_bessel_y1
from .special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from .special_chebyshev_polynomial_w import special_chebyshev_polynomial_w
from .special_erfcx import special_erfcx
from .special_gammainc import special_gammainc
from .special_hermite_polynomial_h import special_hermite_polynomial_h
from .special_i1e_out import special_i1e_out
from .special_legendre_polynomial_p import special_legendre_polynomial_p
from .special_modified_bessel_k0 import special_modified_bessel_k0
from .special_modified_bessel_k0_out import special_modified_bessel_k0_out
from .special_multigammaln import special_multigammaln
from .special_ndtri import special_ndtri
from .special_round import special_round
from .special_round_out import special_round_out
from .square_ import square_
from .sub import sub, sub_
from .tile import tile
from .topk import topk
from .topk_w8a16_fp8 import topk_w8a16_fp8  # noqa: F401
from .triangular_solve import triangular_solve, triangular_solve_out
from .true_divide import true_divide
from .true_divide_ import true_divide_, true_divide_tensor_
from .trunc import trunc, trunc_
from .uniform import uniform
from .unique import _unique2
from .unsafe_index_put import unsafe_index_put, unsafe_index_put_backward
from .upsample_bilinear2d import upsample_bilinear2d
from .upsample_linear1d_backward import upsample_linear1d_backward
from .upsample_nearest3d_backward import upsample_nearest3d_backward
from .upsample_nearest3d_backward_grad_input import (
    upsample_nearest3d_backward_grad_input,
)
from .upsample_trilinear3d_backward import upsample_trilinear3d_backward
from .vander import vander
from .var import var, var_correction, var_dim
from .view_as_real_copy import view_as_real_copy
from .weight_int8pack_mm import weight_int8pack_mm
from .weight_norm_interface_backward import weight_norm_interface_backward
from .zeros import zero_, zeros
from .zeros_like import zeros_like

# Older MUSA Triton releases do not provide tensor descriptor support.
_HAS_TENSOR_DESCRIPTOR = (
    importlib.util.find_spec("triton.tools.tensor_descriptor") is not None
)

native_multi_head_attention = _native_multi_head_attention

__all__ = [
    "_adaptive_avg_pool2d_backward",
    "_adaptive_avg_pool3d_backward",
    "_amp_foreach_non_finite_check_and_unscale_",
    "_compute_linear_combination",
    "_conj",
    "_convolution_double_backward",
    "_convolution_mode",
    "_embedding_bag",
    "_embedding_bag_backward",
    "_embedding_bag_forward_only",
    "_fake_quantize_learnable_per_tensor_affine",
    "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
    "_foreach_abs",
    "_foreach_abs_",
    "_foreach_acos_",
    "_foreach_add__List",
    "_foreach_add__Scalar",
    "_foreach_add__ScalarList",
    "_foreach_add_Scalar",
    "_foreach_add_ScalarList",
    "_foreach_addcdiv__Scalar",
    "_foreach_addcdiv__ScalarList",
    "_foreach_addcdiv__Tensor",
    "_foreach_addcmul__Scalar",
    "_foreach_addcmul__ScalarList",
    "_foreach_addcmul__Tensor",
    "_foreach_asin_",
    "_foreach_atan",
    "_foreach_atan_",
    "_foreach_ceil",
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
    "_foreach_copy_",
    "_foreach_cos",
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
    "_foreach_erfc_",
    "_foreach_exp",
    "_foreach_exp_",
    "_foreach_floor",
    "_foreach_floor_",
    "_foreach_frac",
    "_foreach_frac_",
    "_foreach_log",
    "_foreach_log10",
    "_foreach_log10_",
    "_foreach_log1p_",
    "_foreach_log2",
    "_foreach_log2_",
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
    "_foreach_pow_ScalarAndTensor",
    "_foreach_reciprocal",
    "_foreach_reciprocal_",
    "_foreach_rsqrt",
    "_foreach_rsqrt_",
    "_foreach_sigmoid",
    "_foreach_sigmoid_",
    "_foreach_sign_",
    "_foreach_sin",
    "_foreach_sin_",
    "_foreach_sqrt",
    "_foreach_sqrt_",
    "_foreach_sub__List",
    "_foreach_sub__Scalar",
    "_foreach_sub__ScalarList",
    "_foreach_sub_List",
    "_foreach_sub_Scalar",
    "_foreach_sub_ScalarList",
    "_foreach_tanh",
    "_foreach_tanh_",
    "_foreach_trunc_",
    "_functional_sym_constrain_range_for_size",
    "_fused_moving_avg_obs_fq_helper",
    "_fused_rms_norm_backward",
    "_index_put_impl_",
    "_masked_scale",
    "_native_multi_head_attention",
    "_thnn_fused_lstm_cell_backward_impl",
    "_unique2",
    "_upsample_bilinear2d_aa",
    "_upsample_nearest_exact2d_backward",
    "_weight_norm",
    "adaptive_max_pool3d_backward",
    "add",
    "add_",
    "addmv_",
    "all",
    "all_dim",
    "all_dims",
    "amax",
    "amp_foreach_non_finite_check_and_unscale_",
    "any",
    "any_dim",
    "any_dims",
    "arange",
    "arange_start",
    "arccosh_",
    "arctan2",
    "arctan2_",
    "arctan_",
    "arctanh",
    "arctanh_out",
    "argmax",
    "argmin",
    "argsort",
    "atan2",
    "atan2_",
    "avg_pool2d_backward",
    "batch_norm",
    "batch_norm_backward",
    "bucketize",
    "celu",
    "channel_shuffle",
    "cholesky_inverse",
    "choose_qparams_optimized",
    "clip_",
    "column_stack",
    "column_stack_out",
    "compute_linear_combination",
    "constant_pad_nd",
    "conv1d",
    "conv2d",
    "conv_tbc",
    "conv_tbc_backward",
    "conv_transpose1d",
    "conv_transpose2d",
    "convolution_backward",
    "convolution_backward_out",
    "convolution_double_backward",
    "convolution_mode",
    "convolution_overrideable",
    "convolution_overrideable_out",
    "copy_",
    "cudnn_convolution",
    "cummaxmin_backward",
    "deg2rad_",
    "diagonal_scatter",
    "div_mode",
    "div_mode_",
    "dropout",
    "einsum",
    "embedding_renorm_",
    "erfinv",
    "erfinv_",
    "expand_copy",
    "fake_quantize_per_tensor_affine",
    "fake_quantize_per_tensor_affine_cachemask",
    "fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
    "feature_dropout",
    "feature_dropout_",
    "fix",
    "flash_attention_backward",
    "flip",
    "floor_divide",
    "floor_divide_",
    "fmod_",
    "fmod_scalar_",
    "fmod_tensor_",
    "fractional_max_pool2d_backward",
    "functional_sym_constrain_range_for_size",
    "gather",
    "gather_backward",
    "gcd_",
    "gelu_backward",
    "geometric",
    "geometric_",
    "greater_",
    "grid_sampler_3d",
    "grid_sampler_3d_backward",
    "hardsigmoid_backward",
    "hardtanh_backward",
    "hash_tensor",
    "histc",
    "hspmm",
    "igamma",
    "im2col",
    "index_add",
    "index_add_",
    "index_copy",
    "index_copy_",
    "index_put",
    "index_put_",
    "index_select",
    "index_select_backward",
    "int_mm",
    "int_mm_out",
    "inverse",
    "isin",
    "kaiser_window",
    "kaiser_window_beta",
    "kaiser_window_periodic",
    "kl_div",
    "kthvalue",
    "layer_norm",
    "layer_norm_backward",
    "lcm",
    "lcm_",
    "ldexp_",
    "ldl_factor_ex",
    "linalg_cholesky",
    "linalg_householder_product",
    "linalg_inv_ex",
    "linalg_ldl_solve",
    "linalg_multi_dot",
    "linalg_multi_dot_out",
    "linalg_tensorinv",
    "log",
    "log10",
    "log10_",
    "log10_out",
    "log2_",
    "log_normal_",
    "log_softmax",
    "log_softmax_backward",
    "log_softmax_backward_out",
    "log_softmax_out",
    "logdet",
    "lstm",
    "masked_scatter",
    "masked_scatter_",
    "max",
    "max_dim",
    "max_pool2d_backward",
    "max_pool2d_with_indices_backward",
    "median",
    "median_dim",
    "median_dim_values",
    "median_out",
    "min",
    "min_dim",
    "mish",
    "mish_",
    "mixed_dtypes_linear",
    "mode",
    "msort_out",
    "mul",
    "mul_",
    "multiply_",
    "mvlgamma",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "native_layer_norm",
    "native_multi_head_attention",
    "new_zeros",
    "new_zeros_out",
    "nll_loss2d",
    "nll_loss_forward",
    "nll_loss_nd_backward",
    "nonzero",
    "nonzero_numpy",
    "norm",
    "norm_scalar",
    "norm_scalaropt_dim",
    "normal_",
    "one_hot",
    "ones",
    "ones_like",
    "orgqr",
    "ormqr",
    "pad",
    "permute_copy",
    "polar",
    "prod",
    "prod_dim",
    "quantile",
    "quantized_max_pool1d",
    "quantized_max_pool1d_out",
    "rad2deg_",
    "rand",
    "rand_like",
    "randn",
    "randn_like",
    "randperm",
    "reflection_pad3d_backward",
    "renorm_",
    "repeat",
    "repeat_interleave_self_int",
    "repeat_interleave_self_tensor",
    "repeat_interleave_tensor",
    "replication_pad2d",
    "replication_pad2d_out",
    "replication_pad3d_backward",
    "resolve_conj",
    "rms_norm_w8a16_fp8",
    "round_",
    "router_gemm",
    "scaled_grouped_mm",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_reduce_out",
    "silu_backward",
    "softmax_backward_out",
    "softplus_backward",
    "sort",
    "sort_stable",
    "special_bessel_j0",
    "special_bessel_j1",
    "special_bessel_y0",
    "special_bessel_y1",
    "special_chebyshev_polynomial_u",
    "special_chebyshev_polynomial_w",
    "special_erfcx",
    "special_gammainc",
    "special_hermite_polynomial_h",
    "special_i1e_out",
    "special_legendre_polynomial_p",
    "special_modified_bessel_k0",
    "special_modified_bessel_k0_out",
    "special_multigammaln",
    "special_ndtri",
    "special_round",
    "special_round_out",
    "square_",
    "sub",
    "sub_",
    "tile",
    "topk",
    "topk_w8a16_fp8",
    "triangular_solve",
    "triangular_solve_out",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "true_divide_tensor_",
    "trunc",
    "trunc_",
    "uniform",
    "unsafe_index_put",
    "unsafe_index_put_backward",
    "upsample_bilinear2d",
    "upsample_linear1d_backward",
    "upsample_nearest3d_backward",
    "upsample_nearest3d_backward_grad_input",
    "upsample_trilinear3d_backward",
    "vander",
    "var",
    "var_correction",
    "var_dim",
    "view_as_real_copy",
    "weight_int8pack_mm",
    "weight_norm_interface_backward",
    "zero_",
    "zeros",
    "zeros_like",
]

if _HAS_TENSOR_DESCRIPTOR:
    from .linear import linear  # noqa: F401

    __all__.extend(["linear"])


if get_device_capability(current_device())[0] >= 3:
    from .gelu import gelu  # noqa: F401
    from .mv import mv  # noqa: F401
    from .tanh import tanh  # noqa: F401

    __all__.extend(
        [
            "gelu",
            "mv",
            "tanh",
            "atan2",
            "kthvalue",
            "mvlgamma",
            "atan2_",
            "_upsample_nearest_exact2d_backward",
            "_upsample_bilinear2d_aa",
            "ldl_factor_ex",
            "_thnn_fused_lstm_cell_backward_impl",
            "lcm_",
            "addmv_",
            "ormqr",
            "cholesky_inverse",
            "square_",
            "deg2rad_",
            "clip_",
            "silu_backward",
            "log2_",
            "fix",
            "lcm",
            "rad2deg_",
            "arctan_",
            "_masked_scale",
            "_functional_sym_constrain_range_for_size",
            "functional_sym_constrain_range_for_size",
            "diagonal_scatter",
            "_amp_foreach_non_finite_check_and_unscale_",
            "amp_foreach_non_finite_check_and_unscale_",
            "adaptive_max_pool3d_backward",
            "_amp_foreach_non_finite_check_and_unscale_",
            "amp_foreach_non_finite_check_and_unscale_",
            "_functional_sym_constrain_range_for_size",
            "functional_sym_constrain_range_for_size",
            "_masked_scale",
            "_thnn_fused_lstm_cell_backward_impl",
            "_upsample_bilinear2d_aa",
            "_upsample_nearest_exact2d_backward",
            "adaptive_max_pool3d_backward",
            "addmv_",
            "arctan_",
            "atan2",
            "atan2_",
            "cholesky_inverse",
            "clip_",
            "deg2rad_",
            "diagonal_scatter",
            "fix",
            "kthvalue",
            "lcm",
            "lcm_",
            "ldl_factor_ex",
            "log2_",
            "mvlgamma",
            "ormqr",
            "rad2deg_",
            "silu_backward",
            "square_",
        ]
    )

    if _HAS_TENSOR_DESCRIPTOR:
        from .addbmm_ import addbmm_  # noqa: F401
        from .addmm import addmm, addmm_dtype, addmm_dtype_out, addmm_out  # noqa: F401
        from .baddbmm import baddbmm  # noqa: F401
        from .baddbmm_out import baddbmm_out  # noqa: F401
        from .bmm import bmm, bmm_out  # noqa: F401
        from .group_mm import group_mm  # noqa: F401
        from .mm import mm, mm_out  # noqa: F401

        __all__.extend(
            [
                "addbmm_",
                "addmm",
                "addmm_dtype",
                "addmm_dtype_out",
                "addmm_out",
                "baddbmm",
                "baddbmm_out",
                "bmm",
                "bmm_out",
                "group_mm",
                "mm",
                "mm_out",
            ]
        )

if _HAS_TENSOR_DESCRIPTOR and get_device_capability(current_device()) >= (3, 1):
    from .bmm_w8a8 import bmm_w8a8  # noqa: F401
    from .bmm_w8a8_fp8 import bmm_w8a8_fp8  # noqa: F401
    from .mm_w8a8_fp8 import _HAS_WS, mm_w8a8_fp8, mm_w8a8_fp8_out  # noqa: F401

    __all__.extend(["bmm_w8a8", "bmm_w8a8_fp8", "mm_w8a8_fp8", "mm_w8a8_fp8_out"])
    if _HAS_WS:
        from .grouped_gemm_w8a8_fp8 import grouped_gemm_w8a8_fp8  # noqa: F401

        __all__.append("grouped_gemm_w8a8_fp8")


if _HAS_TENSOR_DESCRIPTOR:
    from .scaled_mm import scaled_mm, scaled_mm_out  # noqa: F401

    __all__.extend(["scaled_mm", "scaled_mm_out"])
