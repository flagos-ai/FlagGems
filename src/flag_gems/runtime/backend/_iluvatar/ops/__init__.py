# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# fmt: off
from . import quant_gemm as _quant_gemm  # noqa: F401
from ._native_batch_norm_legit_functional import _native_batch_norm_legit_functional
from .adaptive_max_pool3d_backward import run
from .addmm import addmm, addmm_out
from .addmm_ import addmm_
from .arccosh_ import arccosh_
from .avg_pool3d import avg_pool3d_backward
from .broadcast_tensors import broadcast_tensors
from .broadcast_to import broadcast_to
from .cholesky_solve import cholesky_solve, cholesky_solve_out
from .conv_depthwise2d import _conv_depthwise2d
from .conv_transpose1d import conv_transpose1d
from .diagonal_scatter import diagonal_scatter
from .div import div_mode, div_mode_
from .gcd_ import gcd_
from .hadamard_transform import hadamard_transform
from .histc import histc
from .index_select_backward import index_select_backward
from .linalg_cholesky import linalg_cholesky
from .linalg_matrix_norm import linalg_matrix_norm
from .log_normal_ import log_normal_
from .matmul_bf16 import matmul_bf16
from .matmul_int8 import matmul_int8
from .mm import mm, mm_out
from .narrow_copy import narrow_copy
from .nonzero_numpy import nonzero_numpy
from .permute_copy import permute_copy
from .renorm_ import renorm_
from .repeat import repeat
from .resolve_neg import resolve_neg
from .scatter_add import scatter_add_
from .softplus import softplus_backward
from .sparse_sampled_addmm import sparse_sampled_addmm, sparse_sampled_addmm_out
from .special_chebyshev_polynomial_w import special_chebyshev_polynomial_w, special_chebyshev_polynomial_w_out
from .special_gammainc import special_gammainc
from .special_hermite_polynomial_h import special_hermite_polynomial_h, special_hermite_polynomial_h_tensor_tensor
from .special_modified_bessel_k1 import special_modified_bessel_k1, special_modified_bessel_k1_out
from .special_shifted_chebyshev_polynomial_w import special_shifted_chebyshev_polynomial_w
from .tile import tile
from .var import var, var_correction, var_dim
from .weight_int8pack_mm import weight_int8pack_mm

__all__ = [
    "_conv_depthwise2d", "_native_batch_norm_legit_functional",
    "addmm", "addmm_", "addmm_out", "arccosh_", "avg_pool3d_backward",
    "broadcast_tensors", "broadcast_to", "cholesky_solve", "cholesky_solve_out",
    "conv_transpose1d", "diagonal_scatter", "div_mode", "div_mode_", "gcd_",
    "hadamard_transform", "histc", "index_select_backward",
    "linalg_cholesky", "linalg_matrix_norm", "log_normal_",
    "matmul_bf16", "matmul_int8", "mm", "mm_out", "narrow_copy", "nonzero_numpy",
    "permute_copy",
    "renorm_", "repeat", "resolve_neg", "run",
    "scatter_add_", "softplus_backward", "sparse_sampled_addmm", "sparse_sampled_addmm_out",
    "special_chebyshev_polynomial_w", "special_chebyshev_polynomial_w_out", "special_gammainc",
    "special_hermite_polynomial_h", "special_hermite_polynomial_h_tensor_tensor",
    "special_modified_bessel_k1", "special_modified_bessel_k1_out",
    "special_shifted_chebyshev_polynomial_w", "tile", "var", "var_correction", "var_dim",
    "weight_int8pack_mm",
]
import sys as _sys

# Alias `_iluvatar.*` <-> `flag_gems.runtime.backend._iluvatar.*` in `sys.modules`:
# FlagGems' dynamic `SpecOpRegistrar` imports backend modules via `sys.path` as `_iluvatar.*`,
# whereas explicit package imports use `flag_gems.runtime.backend._iluvatar.*`. Sharing the
# module object under both keys prevents duplicate module execution and double registration
# of `torch.library.custom_op`s or singleton caches.
for _k, _m in list(_sys.modules.items()):
    if _k == "_iluvatar" or _k.startswith("_iluvatar."):
        _sys.modules.setdefault(f"flag_gems.runtime.backend.{_k}", _m)
    elif _k.startswith("flag_gems.runtime.backend._iluvatar"):
        _sys.modules.setdefault(_k.removeprefix("flag_gems.runtime.backend."), _m)
# fmt: on
