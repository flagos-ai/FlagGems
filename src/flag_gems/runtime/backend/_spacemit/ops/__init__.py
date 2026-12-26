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

from flag_gems import ops, runtime

from .abs import abs, abs_  # noqa: F401
from .add import add, add_  # noqa: F401
from .addmm import addmm  # noqa: F401
from .all import all, all_dim, all_dims  # noqa: F401
from .amax import amax  # noqa: F401
from .bitwise_and import (  # noqa: F401
    bitwise_and_scalar,
    bitwise_and_scalar_,
    bitwise_and_scalar_tensor,
    bitwise_and_tensor,
    bitwise_and_tensor_,
)
from .bitwise_not import bitwise_not, bitwise_not_  # noqa: F401
from .bitwise_or import (  # noqa: F401
    bitwise_or_scalar,
    bitwise_or_scalar_,
    bitwise_or_scalar_tensor,
    bitwise_or_tensor,
    bitwise_or_tensor_,
)
from .bmm import bmm, bmm_out  # noqa: F401
from .clamp import clamp, clamp_, clamp_tensor, clamp_tensor_  # noqa: F401
from .conv2d import conv2d  # noqa: F401
from .cos import cos, cos_  # noqa: F401
from .div import true_divide, true_divide_  # noqa: F401
from .eq import eq, eq_scalar  # noqa: F401
from .erf import erf, erf_  # noqa: F401
from .exp import exp, exp_  # noqa: F401

# flash_attention (and its attn_vfwmacc dependency) and mm require the
# smt_rvisa eDSL, which only exists on newer spine-triton builds; keep this
# backend importable on the older stack, where those ops fall back to the
# general implementations instead of breaking the whole vendor registration
try:
    from .flash_attention import (  # noqa: F401
        flash_attention,
        scaled_dot_product_attention,
        scaled_dot_product_flash_attention_for_cpu,
    )
except ImportError:
    pass
from .ge import ge, ge_scalar  # noqa: F401
from .gelu import gelu  # noqa: F401
from .gt import gt, gt_scalar  # noqa: F401
from .im2col import col2im, im2col, im2col_backward  # noqa: F401
from .isinf import isinf  # noqa: F401
from .isnan import isnan  # noqa: F401
from .le import le, le_scalar  # noqa: F401
from .log_softmax import log_softmax  # noqa: F401
from .lt import lt, lt_scalar  # noqa: F401
from .max import max, max_dim  # noqa: F401
from .mean import global_avg_pool, mean, mean_dim  # noqa: F401
from .min import min, min_dim  # noqa: F401

try:
    from .mm import mm, mm_out  # noqa: F401
except ImportError:
    pass
from .mul import mul, mul_  # noqa: F401
from .mv import mv  # noqa: F401
from .relu import relu, relu_  # noqa: F401
from .rsqrt import rsqrt  # noqa: F401
from .sigmoid import sigmoid  # noqa: F401
from .silu import silu  # noqa: F401
from .sin import sin, sin_  # noqa: F401
from .softmax import softmax, softmax_out  # noqa: F401
from .sub import sub, sub_  # noqa: F401
from .sum import sum as sum  # noqa: F401
from .sum import sum_dim, sum_dim_out  # noqa: F401
from .tanh import tanh, tanh_  # noqa: F401
from .triu import triu  # noqa: F401

# SpecOpRegistrar only replaces top-level names. Direct calls through the ops
# package or its submodules must not launch the unbounded generic grids.
if runtime.device.vendor_name == "spacemit":
    _unfold = importlib.import_module("flag_gems.ops.im2col")
    _fold = importlib.import_module("flag_gems.ops.col2im")
    ops.im2col = _unfold.im2col = im2col
    ops.im2col_backward = _unfold.im2col_backward = im2col_backward
    ops.col2im = _fold.col2im = col2im

__all__ = [
    "abs",
    "abs_",
    "add",
    "add_",
    "addmm",
    "all",
    "all_dim",
    "all_dims",
    "amax",
    "bitwise_and_scalar",
    "bitwise_and_scalar_",
    "bitwise_and_scalar_tensor",
    "bitwise_and_tensor",
    "bitwise_and_tensor_",
    "bitwise_not",
    "bitwise_not_",
    "bitwise_or_scalar",
    "bitwise_or_scalar_",
    "bitwise_or_scalar_tensor",
    "bitwise_or_tensor",
    "bitwise_or_tensor_",
    "bmm",
    "bmm_out",
    "clamp",
    "clamp_",
    "clamp_tensor",
    "clamp_tensor_",
    "col2im",
    "conv2d",
    "cos",
    "cos_",
    "eq",
    "eq_scalar",
    "erf",
    "erf_",
    "exp",
    "exp_",
    "ge",
    "ge_scalar",
    "gelu",
    "gt",
    "gt_scalar",
    "im2col",
    "im2col_backward",
    "isinf",
    "isnan",
    "le",
    "le_scalar",
    "log_softmax",
    "lt",
    "lt_scalar",
    "max",
    "max_dim",
    "mean",
    "mean_dim",
    "min",
    "min_dim",
    "mm",
    "mm_out",
    "mul",
    "mul_",
    "mv",
    "relu",
    "relu_",
    "rsqrt",
    "scaled_dot_product_attention",
    "sigmoid",
    "silu",
    "sin",
    "sin_",
    "softmax",
    "softmax_out",
    "sub",
    "sub_",
    "sum",
    "sum_dim",
    "sum_dim_out",
    "tanh",
    "tanh_",
    "triu",
    "true_divide",
    "true_divide_",
]

# drop entries whose module was unavailable on this stack (see the
# try/except guards above) so __all__ never names an undefined symbol
__all__ = [name for name in __all__ if name in globals()]
