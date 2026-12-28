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

from ._amp_update_scale_ import _amp_update_scale_
from ._resize_output import _resize_output
from ._weight_norm import _weight_norm
from .acos import acos
from .acosh import acosh, acosh_
from .add import add, add_
from .addcdiv import addcdiv
from .addcmul import addcmul, addcmul_backward
from .all import all, all_dim, all_dims
from .aminmax import aminmax, aminmax_backward
from .angle import angle
from .any import any, any_dim, any_dims
from .arange import arange, arange_start
from .arccos import arccos_
from .arctan_ import arctan, arctan_
from .argmax import argmax
from .argmin import argmin
from .as_strided_copy import as_strided_copy, as_strided_copy_out

# asin_backward is specialised as well: the shared implementation's
# tl_extra_shim.mul_rn extern cannot be bufferized by the txda compiler.
from .asin import asin, asin_backward
from .asinh import asinh, asinh_out
from .atan import atan
from .atan2 import atan2
from .atanh import atanh, atanh_
from .attention import ScaleDotProductAttention  # noqa: F401
from .attention import (
    flash_attention_forward,
    flash_attn_varlen_func,
    scaled_dot_product_attention,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from .baddbmm import baddbmm, baddbmm_out
from .bitwise_right_shift import bitwise_right_shift, bitwise_right_shift_
from .cat import cat
from .ceil import ceil, ceil_, ceil_out
from .celu import celu, celu_
from .clamp import clamp, clamp_, clamp_min, clamp_min_, clamp_tensor, clamp_tensor_
from .clamp_max import clamp_max, clamp_max_
from .clamp_max_backward import clamp_max_backward
from .clamp_min_backward import clamp_min_backward
from .clip import clip, clip_
from .contiguous import contiguous
from .copy import copy, copy_
from .copysign import copysign, copysign_out
from .cos import cos
from .cosh import cosh
from .count_nonzero import count_nonzero
from .cumsum import cumsum, cumsum_out, normed_cumsum
from .diag_embed import diag_embed
from .div import (
    div_mode,
    div_mode_,
    floor_divide,
    floor_divide_,
    true_divide,
    true_divide_,
    true_divide_out,
)
from .embedding import embedding, embedding_backward
from .eq import eq, eq_scalar, equal
from .erf import erf
from .erfinv_ import erfinv, erfinv_
from .exp import exp, exp_, exp_out
from .expand_copy import expand_copy
from .expm1 import expm1
from .exponential_ import exponential_
from .fill import (
    fill_scalar,
    fill_scalar_,
    fill_scalar_out,
    fill_tensor,
    fill_tensor_,
    fill_tensor_out,
)
from .flash_api import mha_fwd, mha_varlan_fwd  # noqa: F401
from .flip import flip
from .floor import floor
from .fmod import fmod_scalar, fmod_scalar_, fmod_tensor, fmod_tensor_
from .fmod_ import fmod_
from .frac_ import frac
from .full import full
from .ge import ge, ge_scalar
from .gelu import gelu, gelu_, gelu_backward
from .glu import glu
from .gt import gt, gt_scalar, gt_scalar_, gt_tensor_
from .hstack import hstack
from .index import index
from .index_add import index_add, index_add_
from .index_put import _index_put_impl_, index_put, index_put_
from .index_select import index_select
from .isin import isin
from .kron import kron
from .le import le, le_scalar
from .lerp import lerp_scalar, lerp_tensor
from .less_equal import less_equal, less_equal_scalar
from .lgamma_ import lgamma, lgamma_
from .linear import linear
from .log import log
from .log1p import log1p, log1p_out
from .log2 import log2, log2_
from .log10 import log10
from .log_normal_ import log_normal_
from .logaddexp import logaddexp, logaddexp_backward, logaddexp_out
from .logaddexp2 import logaddexp2, logaddexp2_backward
from .logical_not import logical_not, logical_not_
from .logical_xor import logical_xor
from .logical_xor_ import logical_xor_
from .lt import lt, lt_scalar
from .lt_ import lt_, lt_scalar_
from .masked_fill import masked_fill, masked_fill_
from .masked_select import masked_select
from .matmul_bf16 import matmul_bf16  # noqa: F401
from .matmul_int8 import matmul_int8  # noqa: F401
from .max import max, max_dim
from .maximum import maximum, maximum_backward
from .mean import mean, mean_dim
from .minimum import minimum, minimum_backward
from .mm import mm, mm_out
from .mode import mode
from .mse_loss import mse_loss
from .mul import mul, mul_
from .nan_to_num import nan_to_num
from .ne import ne, ne_scalar
from .neg import neg, neg_
from .nextafter_ import nextafter_
from .normal import normal_distribution  # noqa: F401
from .normal import (
    normal_,
    normal_float_tensor,
    normal_tensor_float,
    normal_tensor_tensor,
)
from .not_equal import not_equal, not_equal_scalar
from .polar import polar
from .pow import (
    pow_scalar,
    pow_tensor_scalar,
    pow_tensor_scalar_,
    pow_tensor_tensor,
    pow_tensor_tensor_,
)
from .rad2deg import rad2deg, rad2deg_, rad2deg_backward
from .randn import randn
from .randn_like import randn_like
from .reciprocal import reciprocal, reciprocal_
from .relu import relu
from .remainder import remainder, remainder_

# repeat_backward is specialised as well: the shared implementation's constexpr
# grad-stride tuple and tl.constexpr branch are kept in the backend kernel.
from .repeat import repeat, repeat_backward
from .repeat_interleave import (
    repeat_interleave_self_int,
    repeat_interleave_self_tensor,
    repeat_interleave_tensor,
)
from .rms_norm import rms_norm, rms_norm_backward, rms_norm_forward  # noqa: F401
from .rsqrt import rsqrt, rsqrt_, rsqrt_backward
from .rsub import rsub_scalar, rsub_tensor
from .select_scatter import select_scatter
from .sgn import sgn, sgn_out
from .sigmoid import sigmoid, sigmoid_, sigmoid_backward
from .silu import silu, silu_, silu_backward
from .sin import sin, sin_
from .sinc import sinc, sinc_
from .sinh import sinh, sinh_
from .slice_backward import slice_backward
from .softmax import softmax, softmax_out
from .softplus import softplus, softplus_backward
from .sort import sort, sort_stable
from .special_airy_ai import special_airy_ai, special_airy_ai_out
from .special_chebyshev_polynomial_v import special_chebyshev_polynomial_v
from .special_chebyshev_polynomial_w import (
    special_chebyshev_polynomial_w,
    special_chebyshev_polynomial_w_out,
)
from .special_hermite_polynomial_h import special_hermite_polynomial_h
from .special_shifted_chebyshev_polynomial_u import (
    special_shifted_chebyshev_polynomial_u,
    special_shifted_chebyshev_polynomial_u_,
)
from .sqrt import sqrt, sqrt_
from .square import square, square_, square_out
from .stack import stack
from .sub import sub, sub_
from .tan import tan, tan_
from .tanh import tanh
from .tile import tile
from .to import to_copy
from .trunc_ import trunc
from .unique import _unique2
from .upsample_bicubic2d import upsample_bicubic2d
from .upsample_bicubic2d_aa import _upsample_bicubic2d_aa
from .upsample_bicubic2d_aa_backward import _upsample_bicubic2d_aa_backward
from .vdot import vdot
from .vector_norm import vector_norm
from .weightnorm import weight_norm_interface, weight_norm_interface_backward
from .where import where_scalar_self  # noqa: F401
from .where import where_scalar_other, where_self, where_self_out
from .xlogy import xlogy
from .zeros import zero_, zeros
from .zeros_like import zeros_like

__all__ = [
    "_amp_update_scale_",
    "_index_put_impl_",
    "_resize_output",
    "_unique2",
    "_upsample_bicubic2d_aa",
    "_upsample_bicubic2d_aa_backward",
    "_weight_norm",
    "acos",
    "acosh",
    "acosh_",
    "add",
    "add_",
    "addcdiv",
    "addcmul",
    "addcmul_backward",
    "all",
    "all_dim",
    "all_dims",
    "aminmax",
    "aminmax_backward",
    "angle",
    "any",
    "any_dim",
    "any_dims",
    "arange",
    "arange_start",
    "arccos_",
    "arctan",
    "arctan_",
    "argmax",
    "argmin",
    "as_strided_copy",
    "as_strided_copy_out",
    "asin",
    "asin_backward",
    "asinh",
    "asinh_out",
    "atan",
    "atan2",
    "atanh",
    "atanh_",
    "baddbmm",
    "baddbmm_out",
    "bitwise_right_shift",
    "bitwise_right_shift_",
    "cat",
    "ceil",
    "ceil_",
    "ceil_out",
    "celu",
    "celu_",
    "clamp",
    "clamp_",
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
    "contiguous",
    "copy",
    "copy_",
    "copysign",
    "copysign_out",
    "cos",
    "cosh",
    "count_nonzero",
    "cumsum",
    "cumsum_out",
    "diag_embed",
    "div_mode",
    "div_mode_",
    "embedding",
    "embedding_backward",
    "eq",
    "eq_scalar",
    "equal",
    "erf",
    "erfinv",
    "erfinv_",
    "exp",
    "exp_",
    "exp_out",
    "expand_copy",
    "expm1",
    "exponential_",
    "fill_scalar",
    "fill_scalar_",
    "fill_scalar_out",
    "fill_tensor",
    "fill_tensor_",
    "fill_tensor_out",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flip",
    "floor",
    "floor_divide",
    "floor_divide_",
    "fmod_",
    "fmod_scalar",
    "fmod_scalar_",
    "fmod_tensor",
    "fmod_tensor_",
    "frac",
    "full",
    "ge",
    "ge_scalar",
    "gelu",
    "gelu_",
    "gelu_backward",
    "glu",
    "gt",
    "gt_scalar",
    "gt_scalar_",
    "gt_tensor_",
    "hstack",
    "index",
    "index_add",
    "index_add_",
    "index_put",
    "index_put_",
    "index_select",
    "isin",
    "kron",
    "le",
    "le_scalar",
    "lerp_scalar",
    "lerp_tensor",
    "less_equal",
    "less_equal_scalar",
    "lgamma",
    "lgamma_",
    "linear",
    "log",
    "log10",
    "log1p",
    "log1p_out",
    "log2",
    "log2_",
    "log_normal_",
    "logaddexp",
    "logaddexp2",
    "logaddexp2_backward",
    "logaddexp_backward",
    "logaddexp_out",
    "logical_not",
    "logical_not_",
    "logical_xor",
    "logical_xor_",
    "lt",
    "lt_",
    "lt_scalar",
    "lt_scalar_",
    "masked_fill",
    "masked_fill_",
    "masked_select",
    "max",
    "max_dim",
    "maximum",
    "maximum_backward",
    "mean",
    "mean_dim",
    "minimum",
    "minimum_backward",
    "mm",
    "mm_out",
    "mode",
    "mse_loss",
    "mul",
    "mul_",
    "nan_to_num",
    "ne",
    "ne_scalar",
    "neg",
    "neg_",
    "nextafter_",
    "normal_",
    "normal_float_tensor",
    "normal_tensor_float",
    "normal_tensor_tensor",
    "normed_cumsum",
    "not_equal",
    "not_equal_scalar",
    "polar",
    "pow_scalar",
    "pow_tensor_scalar",
    "pow_tensor_scalar_",
    "pow_tensor_tensor",
    "pow_tensor_tensor_",
    "rad2deg",
    "rad2deg_",
    "rad2deg_backward",
    "randn",
    "randn_like",
    "reciprocal",
    "reciprocal_",
    "relu",
    "remainder",
    "remainder_",
    "repeat",
    "repeat_backward",
    "repeat_interleave_self_int",
    "repeat_interleave_self_tensor",
    "repeat_interleave_tensor",
    "rms_norm",
    "rsqrt",
    "rsqrt_",
    "rsqrt_backward",
    "rsub_scalar",
    "rsub_tensor",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "select_scatter",
    "sgn",
    "sgn_out",
    "sigmoid",
    "sigmoid_",
    "sigmoid_backward",
    "silu",
    "silu_",
    "silu_backward",
    "sin",
    "sin_",
    "sinc",
    "sinc_",
    "sinh",
    "sinh_",
    "slice_backward",
    "softmax",
    "softmax_out",
    "softplus",
    "softplus_backward",
    "sort",
    "sort_stable",
    "special_airy_ai",
    "special_airy_ai_out",
    "special_chebyshev_polynomial_v",
    "special_chebyshev_polynomial_w",
    "special_chebyshev_polynomial_w_out",
    "special_hermite_polynomial_h",
    "special_shifted_chebyshev_polynomial_u",
    "special_shifted_chebyshev_polynomial_u_",
    "sqrt",
    "sqrt_",
    "square",
    "square_",
    "square_out",
    "stack",
    "sub",
    "sub_",
    "tan",
    "tan_",
    "tanh",
    "tile",
    "to_copy",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "trunc",
    "upsample_bicubic2d",
    "vdot",
    "vector_norm",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "where_scalar_other",
    "where_scalar_self",
    "where_self",
    "where_self_out",
    "xlogy",
    "zero_",
    "zeros",
    "zeros_like",
]
