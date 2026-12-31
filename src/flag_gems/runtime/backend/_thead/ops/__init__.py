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


from ._adaptive_avg_pool3d_backward import _adaptive_avg_pool3d_backward
from ._conv_depthwise2d import _conv_depthwise2d
from ._flash_attention_forward import _flash_attention_forward
from ._unsafe_masked_index_put_accumulate import (
    _unsafe_masked_index_put_accumulate,
    unsafe_masked_index_put_accumulate,
)
from ._upsample_nearest_exact2d_backward import _upsample_nearest_exact2d_backward
from .adaptive_max_pool2d_backward import adaptive_max_pool2d_backward
from .adaptive_max_pool3d_backward import adaptive_max_pool3d_backward
from .addmm import addmm, addmm_out
from .addmm_ import addmm_
from .addmv_ import addmv_
from .argmax import argmax
from .as_strided_scatter import as_strided_scatter
from .baddbmm import baddbmm, baddbmm_out
from .baddbmm_ import baddbmm_
from .bmm import bmm, bmm_out
from .bmm_w8a8_int8 import bmm_w8a8_int8 as bmm_w8a8
from .cat import cat, cat_out
from .cauchy import cauchy_
from .cholesky_inverse import cholesky_inverse
from .compute_linear_combination import _compute_linear_combination
from .conj import _conj
from .conv2d import conv2d
from .conv_tbc_backward import conv_tbc_backward
from .conv_transpose1d import (  # noqa: F401
    conv_transpose1d,
    conv_transpose1d_output_size,
)
from .conv_transpose3d import conv_transpose3d
from .cross_attention import cross_attention
from .cudnn_batch_norm_backward import (  # noqa: F401
    cudnn_batch_norm_backward,
    make_3d_for_bn,
)
from .cudnn_convolution import cudnn_convolution
from .diagonal_scatter import diagonal_scatter
from .embedding_bag import _embedding_bag, _embedding_bag_forward_only
from .embedding_dense_backward import embedding_dense_backward
from .erfc import erfc
from .flash_attention_backward import flash_attention_backward
from .fractional_max_pool2d_backward import fractional_max_pool2d_backward
from .fused_rms_norm_backward import _fused_rms_norm_backward
from .gcd_ import gcd, gcd_
from .geometric import geometric_
from .greater_ import greater_
from .grid_sampler_3d_backward import grid_sampler_3d_backward
from .resize_output_ import _resize_output_, resize_output_
from .scaled_dot_product_fused_attention_overrideable import (
    _scaled_dot_product_fused_attention_overrideable,
    scaled_dot_product_fused_attention_overrideable,
)

try:
    from .grouped_gemm_w8a8 import grouped_gemm_w8a8
except ImportError as _grouped_gemm_w8a8_err:
    # triton.experimental.tle is an optional PPU extension.  Letting the
    # import escape would make ``_import_module_safe`` treat the whole
    # ``_thead.ops`` package as missing and disable every thead override.
    grouped_gemm_w8a8 = None
    print(
        "[Warning] _thead.ops.grouped_gemm_w8a8 unavailable: "
        f"{_grouped_gemm_w8a8_err}"
    )

from .gru import gru
from .igamma import igamma
from .index_copy_ import index_copy, index_copy_
from .index_select_backward import index_select_backward
from .layernorm import layer_norm, native_layer_norm
from .lcm import lcm, lcm_
from .linalg_cholesky import linalg_cholesky
from .linalg_matrix_power import linalg_matrix_power, linalg_matrix_power_out
from .linalg_svdvals import linalg_svdvals
from .linear import linear
from .linear_backward import linear_backward
from .log_normal_ import (  # noqa: F401
    log_normal_,
    log_normal_heur_block,
    log_normal_heur_num_warps,
)
from .log_sigmoid_backward import log_sigmoid_backward, log_sigmoid_backward_out
from .matmul_bias_activation import matmul_bias_activation
from .max_pool3d_with_indices_backward import max_pool3d_with_indices_backward
from .mm import mm, mm_out
from .mm_w8a8_int8 import mm_w8a8_int8, mm_w8a8_int8_out  # noqa: F401
from .mul import mul, mul_
from .mv import mv
from .mvlgamma import mvlgamma
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .nll_loss_backward import nll_loss_backward
from .nonzero_numpy import nonzero_numpy
from .nuclear_norm import nuclear_norm
from .poisson_nll_loss import poisson_nll_loss
from .quantized_lstm import quantized_lstm
from .reflection_pad3d_backward import reflection_pad3d_backward
from .renorm import renorm, renorm_
from .repeat import repeat
from .replication_pad2d import replication_pad2d
from .replication_pad3d_backward import replication_pad3d_backward
from .rms_norm_w8a16_fp8 import rms_norm_w8a16_fp8  # noqa: F401
from .router_gemm import router_gemm
from .scatter_reduce_ import scatter_reduce, scatter_reduce_, scatter_reduce_out
from .searchsorted import searchsorted
from .softplus_backward import softplus_backward
from .sort import sort, sort_stable
from .special_chebyshev_polynomial_t import special_chebyshev_polynomial_t
from .special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from .special_chebyshev_polynomial_w import (
    special_chebyshev_polynomial_w,
    special_chebyshev_polynomial_w_out,
)
from .special_erfc import special_erfc
from .special_erfinv import special_erfinv, special_erfinv_, special_erfinv_out
from .special_gammainc import special_gammainc
from .special_gammaln import special_gammaln
from .special_gammaln_out import special_gammaln_out
from .special_hermite_polynomial_h import (  # noqa: F401
    special_hermite_polynomial_h,
    special_hermite_polynomial_h_tensor_tensor,
)
from .special_legendre_polynomial_p import special_legendre_polynomial_p
from .special_multigammaln import special_multigammaln
from .special_round import special_round
from .special_round_out import special_round_out
from .special_shifted_chebyshev_polynomial_w import (
    special_shifted_chebyshev_polynomial_w,
)
from .tile import tile
from .topk_w8a16_fp8 import topk_w8a16_fp8  # noqa: F401
from .triangular_solve import triangular_solve, triangular_solve_out
from .unbind_copy import unbind_copy
from .upsample_lanczos2d_aa_vec import _upsample_lanczos2d_aa_vec

__all__ = [
    "_adaptive_avg_pool3d_backward",
    "_compute_linear_combination",
    "_conj",
    "_conv_depthwise2d",
    "_embedding_bag",
    "_embedding_bag_forward_only",
    "_flash_attention_forward",
    "_fused_rms_norm_backward",
    "_resize_output_",
    "_scaled_dot_product_fused_attention_overrideable",
    "_unsafe_masked_index_put_accumulate",
    "_upsample_lanczos2d_aa_vec",
    "_upsample_nearest_exact2d_backward",
    "adaptive_max_pool2d_backward",
    "adaptive_max_pool3d_backward",
    "addmm",
    "addmm_",
    "addmm_out",
    "addmv_",
    "argmax",
    "as_strided_scatter",
    "baddbmm",
    "baddbmm_",
    "baddbmm_out",
    "bmm",
    "bmm_out",
    "bmm_w8a8",
    "cat",
    "cat_out",
    "cauchy_",
    "cholesky_inverse",
    "conv2d",
    "conv_tbc_backward",
    "conv_transpose1d",
    "conv_transpose3d",
    "cross_attention",
    "cudnn_batch_norm_backward",
    "cudnn_convolution",
    "diagonal_scatter",
    "embedding_dense_backward",
    "erfc",
    "flash_attention_backward",
    "fractional_max_pool2d_backward",
    "gcd",
    "gcd_",
    "geometric_",
    "greater_",
    "grid_sampler_3d_backward",
    "grouped_gemm_w8a8",
    "gru",
    "igamma",
    "index_copy",
    "index_copy_",
    "index_select_backward",
    "layer_norm",
    "lcm",
    "lcm_",
    "linalg_cholesky",
    "linalg_matrix_power",
    "linalg_matrix_power_out",
    "linalg_svdvals",
    "linear",
    "linear_backward",
    "log_normal_",
    "log_sigmoid_backward",
    "log_sigmoid_backward_out",
    "matmul_bias_activation",
    "max_pool3d_with_indices_backward",
    "mm",
    "mm_out",
    "mm_w8a8_int8",
    "mm_w8a8_int8_out",
    "mul",
    "mul_",
    "mv",
    "mvlgamma",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "native_layer_norm",
    "nll_loss_backward",
    "nonzero_numpy",
    "nuclear_norm",
    "poisson_nll_loss",
    "quantized_lstm",
    "reflection_pad3d_backward",
    "renorm",
    "renorm_",
    "repeat",
    "replication_pad2d",
    "replication_pad3d_backward",
    "resize_output_",
    "rms_norm_w8a16_fp8",
    "router_gemm",
    "scaled_dot_product_fused_attention_overrideable",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_reduce_out",
    "searchsorted",
    "softplus_backward",
    "sort",
    "sort_stable",
    "special_chebyshev_polynomial_t",
    "special_chebyshev_polynomial_u",
    "special_chebyshev_polynomial_w",
    "special_chebyshev_polynomial_w_out",
    "special_erfc",
    "special_erfinv",
    "special_erfinv_",
    "special_erfinv_out",
    "special_gammainc",
    "special_gammaln",
    "special_gammaln_out",
    "special_hermite_polynomial_h",
    "special_legendre_polynomial_p",
    "special_multigammaln",
    "special_round",
    "special_round_out",
    "special_shifted_chebyshev_polynomial_w",
    "tile",
    "topk_w8a16_fp8",
    "triangular_solve",
    "triangular_solve_out",
    "unbind_copy",
    "unsafe_masked_index_put_accumulate",
]
