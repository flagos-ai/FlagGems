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

from .. import _NATIVE_COPY_OVERRIDE_AVAILABLE
from ..utils.pointwise_dynamic import install_dim_coalesce as _install_dim_coalesce
from ._upsample_nearest_exact1d import _upsample_nearest_exact1d
from .add import add, add_
from .addmm import addmm, addmm_, addmm_dtype, addmm_dtype_out, addmm_out
from .all import all, all_dim, all_dims
from .amax import amax
from .angle import angle
from .arange import arange, arange_start
from .arccosh_ import arccosh_
from .arctanh import arctanh, arctanh_out
from .argmax import argmax
from .argmin import argmin
from .attention import (
    _flash_attention_forward,
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
    scaled_dot_product_attention,
    scaled_dot_product_attention_forward,
)
from .baddbmm import baddbmm, baddbmm_out
from .batch_norm import batch_norm, batch_norm_backward, native_batch_norm
from .bincount import bincount
from .bmm import bmm, bmm_out
from .clone import clone
from .concatenation import (  # noqa: F401
    cat,
    cat_out,
    concat,
    concatenate,
    concatenate_out,
    hstack,
    hstack_out,
    stack,
    stack_backward,
    stack_out,
    vstack,
    vstack_out,
)
from .conv2d import conv2d
from .conv3d import conv3d
from .conv_transpose1d import conv_transpose1d
from .conv_transpose2d import conv_transpose2d
from .count_nonzero import count_nonzero
from .cudnn_convolution import cudnn_convolution
from .cum_extrema import cummax, cummax_out, cummin, cummin_out  # noqa: F401
from .cumprod import cumprod, cumprod_
from .cumsum import cumsum, cumsum_out, normed_cumsum
from .deg2rad import deg2rad, deg2rad_out
from .diag import diag
from .diagonal import diag_embed, diagonal_backward
from .div import (  # noqa: F401
    div_mode,
    div_mode_,
    divide,
    floor_divide,
    floor_divide_,
    true_divide,
    true_divide_,
    true_divide_alias,
    true_divide_alias_,
    true_divide_alias_out,
    true_divide_out,
    true_divide_tensor,
    true_divide_tensor_,
)
from .embedding import embedding, embedding_backward, embedding_dense_backward
from .exponential_ import exponential_
from .fill import (
    fill_scalar,
    fill_scalar_,
    fill_scalar_out,
    fill_tensor,
    fill_tensor_,
    fill_tensor_out,
)
from .fix import fix
from .flip import flip
from .full import full
from .gather import gather, gather_backward
from .gcd import gcd, gcd_out
from .gelu import gelu, gelu_
from .glu import glu
from .grid_sample import grid_sample  # noqa: F401
from .group_mm import group_mm
from .groupnorm import group_norm, group_norm_backward, native_group_norm
from .histc import histc
from .index import index
from .index_add import index_add, index_add_
from .index_copy import index_copy, index_copy_
from .index_put import _index_put_impl_, index_put, index_put_
from .index_reduce import index_reduce_
from .index_select import index_select
from .inplace_shifts import bitwise_left_shift_, bitwise_right_shift_
from .isin import isin
from .kron import kron
from .layernorm import layer_norm, layer_norm_backward, native_layer_norm
from .linear import linear
from .log_softmax import (
    log_softmax,
    log_softmax_backward,
    log_softmax_backward_out,
    log_softmax_out,
)
from .logsumexp import logsumexp
from .margin_ranking_loss import margin_ranking_loss
from .masked_scatter import masked_scatter, masked_scatter_
from .masked_select import masked_select
from .max import max, max_dim
from .mean import mean_dim
from .median import median, median_dim, median_dim_values, median_out
from .min import min, min_dim
from .mm import mm, mm_out, router_gemm
from .mode import mode
from .mul import mul, mul_
from .multinomial import multinomial
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .nonzero import nonzero, nonzero_numpy
from .normal import (
    normal_,
    normal_float_tensor,
    normal_tensor_float,
    normal_tensor_tensor,
)
from .one_hot import one_hot
from .or_tensor import or_tensor
from .polar import polar
from .pooling import adaptive_avg_pool2d, avg_pool2d, avg_pool3d
from .pow import (
    pow_scalar,
    pow_tensor_scalar,
    pow_tensor_scalar_,
    pow_tensor_tensor,
    pow_tensor_tensor_,
)
from .quantile import quantile, quantile_out  # noqa: F401
from .randint import randint
from .randn import randn
from .randn_like import randn_like
from .randperm import randperm
from .reflection_pad import (
    reflection_pad1d,
    reflection_pad1d_out,
    reflection_pad2d,
    reflection_pad2d_out,
)
from .relu import relu, relu_
from .remainder import remainder, remainder_
from .renorm import renorm, renorm_
from .repeat import repeat
from .repeat_interleave import repeat_interleave_self_tensor, repeat_interleave_tensor
from .replication_pad1d import replication_pad1d, replication_pad1d_out
from .resolve_neg import resolve_neg
from .rms_norm import rms_norm, rms_norm_backward, rms_norm_forward  # noqa: F401
from .roll import roll
from .rsqrt import rsqrt, rsqrt_
from .rsub import rsub_scalar, rsub_tensor
from .scaled_grouped_mm import scaled_grouped_mm
from .scatter import (
    scatter,
    scatter_,
    scatter_add_,
    scatter_reduce,
    scatter_reduce_,
    scatter_reduce_out,
)
from .searchsorted import (
    searchsorted,
    searchsorted_out,
    searchsorted_scalar,
    searchsorted_scalar_out,
)
from .segment_reduce import segment_reduce, segment_reduce_out
from .select_backward import select_backward
from .sigmoid import sigmoid, sigmoid_
from .softmax import softmax, softmax_out, special_softmax
from .sort import sort, sort_stable
from .split_with_sizes_copy import split_with_sizes_copy
from .sub import sub, sub_, subtract, subtract_
from .sum import sum, sum_dim, sum_dim_out, sum_out
from .svd import svd
from .t_copy import t_copy, t_copy_out
from .topk import topk
from .trace import trace
from .trigonometric import cos, cos_, sin, sin_
from .tril import tril, tril_, tril_out
from .unique import _unique2
from .unique_consecutive import unique_consecutive
from .unique_dim import unique_dim
from .unsafe_masked_index import _unsafe_masked_index
from .upsample_bicubic2d_aa import _upsample_bicubic2d_aa
from .upsample_linear1d import upsample_linear1d
from .upsample_nearest_flat import (
    upsample_nearest1d,
    upsample_nearest2d,
    upsample_nearest3d,
)
from .variance import (  # noqa: F401
    std,
    std_default,
    std_dim,
    var,
    var_correction,
    var_dim,
    var_mean,
    var_mean_default,
    var_mean_dim,
)
from .vdot import vdot
from .vector_norm import vector_norm
from .weightnorm import weight_norm_interface, weight_norm_interface_backward
from .where import (  # noqa: F401
    where_scalar_other,
    where_scalar_self,
    where_self,
    where_self_out,
)
from .wide_compare import (
    eq,
    eq_scalar,
    equal,
    ge,
    ge_scalar,
    greater_,
    greater_equal,
    greater_equal_scalar,
    gt,
    gt_scalar,
    le,
    le_scalar,
    lt,
    lt_scalar,
    ne,
    ne_scalar,
    not_equal,
    not_equal_scalar,
)
from .wide_unary import abs, abs_, absolute, neg, neg_, negative, negative_
from .zeros import zero_, zeros, zeros_like

_install_dim_coalesce()
del _install_dim_coalesce

if _NATIVE_COPY_OVERRIDE_AVAILABLE:
    from .copy_e8m0 import copy, copy_
    from .to_copy import to_copy

# Also expose the operator IDs without changing the ATen dispatch names.
scatter_reduce_two_ = scatter_reduce_
unique2 = _unique2

__all__ = [
    "_flash_attention_forward",
    "_index_put_impl_",
    "_unique2",
    "_unsafe_masked_index",
    "_upsample_bicubic2d_aa",
    "_upsample_nearest_exact1d",
    "abs",
    "abs_",
    "absolute",
    "adaptive_avg_pool2d",
    "add",
    "add_",
    "addmm",
    "addmm_",
    "addmm_dtype",
    "addmm_dtype_out",
    "addmm_out",
    "all",
    "all_dim",
    "all_dims",
    "amax",
    "angle",
    "arange",
    "arange_start",
    "arccosh_",
    "arctanh",
    "arctanh_out",
    "argmax",
    "argmin",
    "avg_pool2d",
    "avg_pool3d",
    "baddbmm",
    "baddbmm_out",
    "batch_norm",
    "batch_norm_backward",
    "bincount",
    "bitwise_left_shift_",
    "bitwise_right_shift_",
    "bmm",
    "bmm_out",
    "cat",
    "cat_out",
    "clone",
    "concat",
    "concatenate",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "cos",
    "cos_",
    "count_nonzero",
    "cudnn_convolution",
    "cummax",
    "cummin",
    "cumprod",
    "cumprod_",
    "cumsum",
    "cumsum_out",
    "deg2rad",
    "deg2rad_out",
    "diag",
    "diag_embed",
    "diagonal_backward",
    "div_mode",
    "div_mode_",
    "divide",
    "embedding",
    "embedding_backward",
    "embedding_dense_backward",
    "eq",
    "eq_scalar",
    "equal",
    "exponential_",
    "fill_scalar",
    "fill_scalar_",
    "fill_scalar_out",
    "fill_tensor",
    "fill_tensor_",
    "fill_tensor_out",
    "fix",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flash_attn_varlen_opt_func",
    "flip",
    "floor_divide",
    "floor_divide_",
    "full",
    "gather",
    "gather_backward",
    "gcd",
    "gcd_out",
    "ge",
    "ge_scalar",
    "gelu",
    "gelu_",
    "glu",
    "greater_",
    "greater_equal",
    "greater_equal_scalar",
    "grid_sample",
    "group_mm",
    "group_norm",
    "group_norm_backward",
    "gt",
    "gt_scalar",
    "histc",
    "hstack",
    "index",
    "index_add",
    "index_add_",
    "index_copy",
    "index_copy_",
    "index_put",
    "index_put_",
    "index_reduce_",
    "index_select",
    "isin",
    "kron",
    "layer_norm",
    "layer_norm_backward",
    "le",
    "le_scalar",
    "linear",
    "log_softmax",
    "log_softmax_backward",
    "log_softmax_backward_out",
    "log_softmax_out",
    "logsumexp",
    "lt",
    "lt_scalar",
    "margin_ranking_loss",
    "masked_scatter",
    "masked_scatter_",
    "masked_select",
    "max",
    "max_dim",
    "mean_dim",
    "median",
    "median_dim",
    "median_dim_values",
    "median_out",
    "min",
    "min_dim",
    "mm",
    "mm_out",
    "mode",
    "mul",
    "mul_",
    "multinomial",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "native_batch_norm",
    "native_group_norm",
    "native_layer_norm",
    "ne",
    "ne_scalar",
    "neg",
    "neg_",
    "negative",
    "negative_",
    "nonzero",
    "nonzero_numpy",
    "normal_",
    "normal_float_tensor",
    "normal_tensor_float",
    "normal_tensor_tensor",
    "normed_cumsum",
    "not_equal",
    "not_equal_scalar",
    "one_hot",
    "or_tensor",
    "polar",
    "pow_scalar",
    "pow_tensor_scalar",
    "pow_tensor_scalar_",
    "pow_tensor_tensor",
    "pow_tensor_tensor_",
    "quantile",
    "randint",
    "randn",
    "randn_like",
    "randperm",
    "reflection_pad1d",
    "reflection_pad1d_out",
    "reflection_pad2d",
    "reflection_pad2d_out",
    "relu",
    "relu_",
    "remainder",
    "remainder_",
    "renorm",
    "renorm_",
    "repeat",
    "repeat_interleave_self_tensor",
    "repeat_interleave_tensor",
    "replication_pad1d",
    "replication_pad1d_out",
    "resolve_neg",
    "rms_norm",
    "roll",
    "router_gemm",
    "rsqrt",
    "rsqrt_",
    "rsub_scalar",
    "rsub_tensor",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_forward",
    "scaled_grouped_mm",
    "scatter",
    "scatter_",
    "scatter_add_",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_reduce_out",
    "scatter_reduce_two_",
    "searchsorted",
    "searchsorted_out",
    "searchsorted_scalar",
    "searchsorted_scalar_out",
    "segment_reduce",
    "segment_reduce_out",
    "select_backward",
    "sigmoid",
    "sigmoid_",
    "sin",
    "sin_",
    "softmax",
    "softmax_out",
    "sort",
    "sort_stable",
    "special_softmax",
    "split_with_sizes_copy",
    "stack",
    "stack_backward",
    "std",
    "sub",
    "sub_",
    "subtract",
    "subtract_",
    "sum",
    "sum_dim",
    "sum_dim_out",
    "sum_out",
    "svd",
    "t_copy",
    "t_copy_out",
    "topk",
    "trace",
    "tril",
    "tril_",
    "tril_out",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "true_divide_tensor",
    "true_divide_tensor_",
    "unique2",
    "unique_consecutive",
    "unique_dim",
    "upsample_linear1d",
    "upsample_nearest1d",
    "upsample_nearest2d",
    "upsample_nearest3d",
    "var",
    "var_correction",
    "var_dim",
    "var_mean",
    "vdot",
    "vector_norm",
    "vstack",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "where_scalar_other",
    "where_scalar_self",
    "where_self",
    "where_self_out",
    "zero_",
    "zeros",
    "zeros_like",
]

if _NATIVE_COPY_OVERRIDE_AVAILABLE:
    __all__ += ["copy", "copy_", "to_copy"]
