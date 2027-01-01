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

import importlib

from ..utils.pointwise_dynamic import ModuleGenerator
from ._conj import _conj
from ._ctc_loss import _ctc_loss, _ctc_loss_out
from ._dyn_quant_matmul_4bit import _dyn_quant_matmul_4bit
from ._flash_attention_forward import _flash_attention_forward
from ._fused_adamw_ import _fused_adamw_, _fused_adamw__tensor_lr
from ._native_batch_norm_legit_functional import _native_batch_norm_legit_functional
from .acos_ import acos_
from .adaptive_avg_pool2d_backward import _adaptive_avg_pool2d_backward
from .adaptive_max_pool2d_backward import adaptive_max_pool2d_backward
from .adaptive_max_pool3d_backward import run as adaptive_max_pool3d_backward
from .addmm import addmm, addmm_dtype, addmm_dtype_out, addmm_out
from .addmm_ import addmm_
from .arccos_ import arccos_
from .arccosh_ import arccosh_
from .as_strided_scatter import as_strided_scatter
from .attention import scaled_dot_product_attention
from .avg_pool1d import avg_pool1d
from .avg_pool3d_backward import avg_pool3d_backward
from .batch_norm_no_update import run as _batch_norm_no_update
from .batch_norm_with_update_functional import _batch_norm_with_update_functional
from .cholesky_inverse import cholesky_inverse
from .cholesky_solve import cholesky_solve, cholesky_solve_out
from .cholesky_solve_helper import run as _cholesky_solve_helper
from .column_stack import column_stack
from .column_stack_out import column_stack_out
from .compute_linear_combination import _compute_linear_combination
from .concatenate import run as concatenate
from .constant_pad_nd import constant_pad_nd
from .conv1d import conv1d
from .conv2d import conv2d
from .conv_depthwise2d import _conv_depthwise2d
from .conv_tbc_backward import conv_tbc_backward
from .conv_transpose1d import conv_transpose1d
from .conv_transpose2d import conv_transpose2d
from .conv_transpose3d import conv_transpose3d
from .cudnn_convolution import cudnn_convolution
from .det import det
from .diagonal_scatter import diagonal_scatter
from .div import div_mode, div_mode_
from .einsum import einsum
from .embedding_bag import _embedding_bag, _embedding_bag_forward_only
from .embedding_bag_backward import _embedding_bag_backward
from .expand_copy import expand_copy
from .fake_quantize_per_tensor_affine import fake_quantize_per_tensor_affine
from .feature_dropout import feature_dropout, feature_dropout_
from .fft_ifftshift import fft_ifftshift
from .float_power_scalar_tensor import (
    float_power_scalar_tensor,
    float_power_scalar_tensor_out,
)
from .float_power_tensor_scalar import (
    float_power_tensor_scalar,
    float_power_tensor_scalar_out,
)
from .float_power_tensor_tensor import (
    float_power_tensor_tensor,
    float_power_tensor_tensor_out,
)
from .fractional_max_pool2d_backward import fractional_max_pool2d_backward
from .gcd_ import gcd_
from .glu import glu
from .greater_ import greater_
from .grid_sampler_3d import grid_sampler_3d
from .gru import gru, gru_data
from .hadamard_transform import hadamard_transform  # noqa: F401
from .hardsigmoid_backward import hardsigmoid_backward
from .histc import histc
from .igamma import igamma
from .igamma_ import igamma_
from .index_copy_ import index_copy_
from .index_reduce import index_reduce, index_reduce_
from .index_reduce_out import index_reduce_out
from .index_select_backward import index_select_backward
from .int_repr import int_repr
from .isreal import isreal
from .kthvalue import kthvalue
from .less_equal import less_equal
from .linalg_cholesky import linalg_cholesky
from .linalg_det import linalg_det
from .linalg_householder_product import run as linalg_householder_product
from .linalg_ldl_factor_ex import ldl_factor_ex
from .linalg_lstsq import linalg_lstsq
from .linalg_matrix_norm import linalg_matrix_norm, linalg_matrix_norm_out
from .linalg_matrix_power import linalg_matrix_power, linalg_matrix_power_out
from .linalg_norm import linalg_norm
from .linalg_polar import linalg_polar
from .linalg_polar_out import linalg_polar_out
from .linalg_qr import linalg_qr, linalg_qr_out
from .linalg_solve_triangular import (
    linalg_solve_triangular,
    linalg_solve_triangular_out,
)
from .linalg_svdvals import linalg_svdvals
from .linalg_tensorinv import linalg_tensorinv
from .linalg_vander import linalg_vander
from .linear import linear
from .log10_ import log10_
from .log_normal import log_normal
from .log_normal_ import log_normal_
from .matmul_bf16 import matmul_bf16  # noqa: F401
from .matmul_int8 import matmul_int8  # noqa: F401
from .max_pool2d_backward import max_pool2d_backward
from .max_pool2d_with_indices_backward import max_pool2d_with_indices_backward
from .max_pool3d_with_indices_backward import max_pool3d_with_indices_backward
from .median import median
from .median_dim_values import median_dim_values
from .mixed_dtypes_linear import mixed_dtypes_linear
from .mm import mm, mm_out
from .multi_margin_loss import (
    multi_margin_loss,
    multi_margin_loss_backward,
    multi_margin_loss_backward_out,
    multi_margin_loss_out,
)
from .mvlgamma import run as mvlgamma
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .narrow_copy import narrow_copy
from .nested_view_from_jagged_copy import _nested_view_from_jagged_copy
from .nonzero_numpy import nonzero_numpy
from .not_equal import not_equal
from .pad_sequence import pad_sequence
from .permute_copy import permute_copy
from .pinverse import pinverse
from .randperm import randperm
from .renorm_ import renorm_
from .repeat import repeat
from .repeat_interleave import repeat_interleave_self_int
from .replication_pad1d_backward import replication_pad1d_backward
from .resolve_neg import resolve_neg
from .row_stack import row_stack
from .row_stack_out import row_stack_out
from .scatter_add import scatter_add_
from .smm import smm
from .softplus import softplus_backward
from .sort import sort, sort_stable
from .sparse_sampled_addmm import sparse_sampled_addmm, sparse_sampled_addmm_out
from .special_bessel_j0 import run as special_bessel_j0
from .special_bessel_y1 import special_bessel_y1
from .special_chebyshev_polynomial_t_out import special_chebyshev_polynomial_t_out
from .special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from .special_chebyshev_polynomial_w import (
    special_chebyshev_polynomial_w,
    special_chebyshev_polynomial_w_out,
)
from .special_gammainc import special_gammainc
from .special_hermite_polynomial_h import special_hermite_polynomial_h
from .special_hermite_polynomial_he import special_hermite_polynomial_he
from .special_i1e import special_i1e
from .special_i1e_out import special_i1e_out
from .special_legendre_polynomial_p import special_legendre_polynomial_p
from .special_modified_bessel_k0 import special_modified_bessel_k0
from .special_modified_bessel_k0_out import special_modified_bessel_k0_out
from .special_modified_bessel_k1 import (
    special_modified_bessel_k1,
    special_modified_bessel_k1_out,
)
from .special_multigammaln import run as special_multigammaln
from .special_ndtri import special_ndtri
from .special_round import special_round
from .special_round_out import special_round_out
from .special_shifted_chebyshev_polynomial_t import (
    special_shifted_chebyshev_polynomial_t,
)
from .special_shifted_chebyshev_polynomial_w import (
    special_shifted_chebyshev_polynomial_w,
)
from .thnn_fused_lstm_cell_backward_impl import _thnn_fused_lstm_cell_backward_impl
from .tile import tile
from .triangular_solve import triangular_solve, triangular_solve_out
from .triplet_margin_loss import triplet_margin_loss
from .unsafe_masked_index_put_accumulate import _unsafe_masked_index_put_accumulate
from .upsample_trilinear3d_backward import upsample_trilinear3d_backward
from .var import var, var_correction, var_dim
from .xlogy_tensor_scalar import xlogy_tensor_scalar

_pointwise_dynamic = importlib.import_module("flag_gems.utils.pointwise_dynamic")
_pointwise_dynamic.ModuleGenerator = ModuleGenerator

__all__ = [
    "_adaptive_avg_pool2d_backward",
    "_batch_norm_no_update",
    "_batch_norm_with_update_functional",
    "_cholesky_solve_helper",
    "_compute_linear_combination",
    "_conj",
    "_conv_depthwise2d",
    "_ctc_loss",
    "_ctc_loss_out",
    "_dyn_quant_matmul_4bit",
    "_embedding_bag",
    "_embedding_bag_backward",
    "_embedding_bag_forward_only",
    "_flash_attention_forward",
    "_fused_adamw_",
    "_fused_adamw__tensor_lr",
    "_native_batch_norm_legit_functional",
    "_nested_view_from_jagged_copy",
    "_thnn_fused_lstm_cell_backward_impl",
    "_unsafe_masked_index_put_accumulate",
    "acos_",
    "adaptive_max_pool2d_backward",
    "adaptive_max_pool3d_backward",
    "addmm",
    "addmm_",
    "addmm_dtype",
    "addmm_dtype_out",
    "addmm_out",
    "arccos_",
    "arccosh_",
    "as_strided_scatter",
    "avg_pool1d",
    "avg_pool3d_backward",
    "cholesky_inverse",
    "cholesky_solve",
    "cholesky_solve_out",
    "column_stack",
    "column_stack_out",
    "concatenate",
    "constant_pad_nd",
    "conv1d",
    "conv2d",
    "conv_tbc_backward",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "cudnn_convolution",
    "det",
    "diagonal_scatter",
    "div_mode",
    "div_mode_",
    "einsum",
    "expand_copy",
    "fake_quantize_per_tensor_affine",
    "feature_dropout",
    "feature_dropout_",
    "fft_ifftshift",
    "float_power_scalar_tensor",
    "float_power_scalar_tensor_out",
    "float_power_tensor_scalar",
    "float_power_tensor_scalar_out",
    "float_power_tensor_tensor",
    "float_power_tensor_tensor_out",
    "fractional_max_pool2d_backward",
    "gcd_",
    "glu",
    "greater_",
    "grid_sampler_3d",
    "gru",
    "gru_data",
    "hadamard_transform",
    "hardsigmoid_backward",
    "histc",
    "igamma",
    "igamma_",
    "index_copy_",
    "index_reduce",
    "index_reduce_",
    "index_reduce_out",
    "index_select_backward",
    "int_repr",
    "isreal",
    "kthvalue",
    "ldl_factor_ex",
    "less_equal",
    "linalg_cholesky",
    "linalg_det",
    "linalg_householder_product",
    "linalg_lstsq",
    "linalg_matrix_norm",
    "linalg_matrix_norm_out",
    "linalg_matrix_power",
    "linalg_matrix_power_out",
    "linalg_norm",
    "linalg_polar",
    "linalg_polar_out",
    "linalg_qr",
    "linalg_qr_out",
    "linalg_solve_triangular",
    "linalg_solve_triangular_out",
    "linalg_svdvals",
    "linalg_tensorinv",
    "linalg_vander",
    "linear",
    "log10_",
    "log_normal",
    "log_normal_",
    "max_pool2d_backward",
    "max_pool2d_with_indices_backward",
    "max_pool3d_with_indices_backward",
    "median",
    "median_dim_values",
    "mixed_dtypes_linear",
    "mm",
    "mm_out",
    "multi_margin_loss",
    "multi_margin_loss_backward",
    "multi_margin_loss_backward_out",
    "multi_margin_loss_out",
    "mvlgamma",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "narrow_copy",
    "nonzero_numpy",
    "not_equal",
    "pad_sequence",
    "permute_copy",
    "pinverse",
    "randperm",
    "renorm_",
    "repeat",
    "repeat_interleave_self_int",
    "replication_pad1d_backward",
    "resolve_neg",
    "row_stack",
    "row_stack_out",
    "scaled_dot_product_attention",
    "scatter_add_",
    "smm",
    "softplus_backward",
    "sort",
    "sort_stable",
    "sparse_sampled_addmm",
    "sparse_sampled_addmm_out",
    "special_bessel_j0",
    "special_bessel_y1",
    "special_chebyshev_polynomial_t_out",
    "special_chebyshev_polynomial_u",
    "special_chebyshev_polynomial_w",
    "special_chebyshev_polynomial_w_out",
    "special_gammainc",
    "special_hermite_polynomial_h",
    "special_hermite_polynomial_he",
    "special_i1e",
    "special_i1e_out",
    "special_legendre_polynomial_p",
    "special_modified_bessel_k0",
    "special_modified_bessel_k0_out",
    "special_modified_bessel_k1",
    "special_modified_bessel_k1_out",
    "special_multigammaln",
    "special_ndtri",
    "special_round",
    "special_round_out",
    "special_shifted_chebyshev_polynomial_t",
    "special_shifted_chebyshev_polynomial_w",
    "tile",
    "triangular_solve",
    "triangular_solve_out",
    "triplet_margin_loss",
    "upsample_trilinear3d_backward",
    "var",
    "var_correction",
    "var_dim",
    "xlogy_tensor_scalar",
]
