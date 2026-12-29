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

# ruff: noqa: F405
import warnings

import torch
from packaging.version import parse as _parse_version

from flag_gems import deprecated as _deprecated
from flag_gems import ops as _ops
from flag_gems import testing  # noqa: F401
from flag_gems import runtime
from flag_gems.config import aten_patch_list, resolve_user_setting
from flag_gems.deprecated import *  # noqa: F403
from flag_gems.experimental_ops import *  # noqa: F403
from flag_gems.fused import *  # noqa: F403
from flag_gems.logging_utils import setup_flaggems_logging, teardown_flaggems_logging
from flag_gems.modules import *  # noqa: F403
from flag_gems.ops import *  # noqa: F403
from flag_gems.ops._dirichlet_grad import _HAS_MAP_ELEMENTWISE
from flag_gems.ops._upsample_nearest_exact2d import _upsample_nearest_exact2d_out
from flag_gems.ops.conv_depthwise3d import conv_depthwise3d as _generic_conv_depthwise3d
from flag_gems.ops.real import real_conjugate, real_device
from flag_gems.ops.relu6 import relu6_backward as _relu6_backward
from flag_gems.ops.selu import selu_backward as _selu_backward
from flag_gems.ops.selu_ import selu_backward_from_result as _selu_backward_from_result
from flag_gems.ops.sgn import _sgn_view_keys
from flag_gems.ops.sigmoid import sigmoid_backward as _sigmoid_backward
from flag_gems.ops.sparse_coo_tensor_with_dims_and_tensors import (
    HAS_NATIVE_SPARSE_COO_CONSTRUCTOR as _HAS_NATIVE_SPARSE_COO_CONSTRUCTOR,
)
from flag_gems.patches import *  # noqa: F403
from flag_gems.patches import patch_empty_vllm  # noqa: F401
from flag_gems.runtime import flagtune
from flag_gems.runtime.backend import SpecOpRegistrar
from flag_gems.runtime.functionalization import foreach_copy_functionalize
from flag_gems.runtime.is_same_size_compile import _scope_is_same_size_rule
from flag_gems.runtime.op_registrar import GeneralOpRegistrar
from flag_gems.utils import unary_autograd

try:
    from flag_gems._version import commit_id as _commit_id
    from flag_gems._version import version as __version__

    # Daily builds are versioned by date (e.g. 5.3.4.dev20260809) so the wheel
    # filename and package metadata stay short and readable. That date alone
    # can't be traced back to a commit, so for dev builds we append the commit
    # to the *runtime* __version__ only (the string a bug report pastes):
    #
    #   >>> flag_gems.__version__
    #   '5.3.4.dev20260809+g90eed79f3'
    #
    # Release builds (no ".dev") are left untouched. This does not change the
    # filename or metadata version, which stay bound to `version` above.
    #
    # setuptools-scm dev builds since v9 embed the commit in the local version
    # segment already (e.g. '5.6.0.dev0+g6d39eecbd'), so only append the commit
    # id when it is not already present, avoiding a doubled '+g<hash>+g<hash>'.
    if ".dev" in __version__ and _commit_id and _commit_id not in __version__:
        __version__ = f"{__version__}+{_commit_id}"
except ImportError:
    try:
        from importlib.metadata import version as _meta_version

        __version__ = _meta_version("flag-gems")
    except Exception:
        __version__ = "unknown"
device = runtime.device.name
vendor_name = runtime.device.vendor_name
backend_info = runtime.device
aten_lib = torch.library.Library("aten", "IMPL")

# The generic ``cos``, captured before ``SpecOpRegistrar`` below replaces the
# module global with a vendor override. ``_FULL_CONFIG`` needs a stable
# reference to it: the ``cos`` entry carries an Autograd fallthrough that is
# only valid for this implementation (see ``_cos_config``).
_cos_generic = cos

# Keep the implementation that owns CholeskySolveFunction before backend
# registration can replace it with a forward-only kernel.
_generic_cholesky_solve = cholesky_solve

# Register all ops in the current backend with SpecOpRegistrar to support architecture-specialized implementations
SpecOpRegistrar(registry=globals(), vendor=vendor_name).apply()

# Generic and NVIDIA Hopper sqrt already handle autograd. Only wrap the
# forward-only implementations supplied by other backends.
if sqrt is not _ops.sqrt and vendor_name != "nvidia":
    from flag_gems.ops.sqrt import _sqrt as _sqrt_autograd

    _specialized_sqrt = sqrt

    def sqrt(A):
        return _sqrt_autograd(A, _specialized_sqrt)


# negative, relu6, selu and special_expit are CompositeImplicitAutograd in ATen: their
# input gradient comes from the decomposition that the registered kernel replaces. The
# entry points record it themselves, after the backend registration has chosen the
# implementation, so the generic kernels and the backend copies both get it.


def _negative_grad(grad_output, saved):
    return negative(grad_output)


negative = unary_autograd.out_of_place(negative, _negative_grad, None)
negative_ = unary_autograd.in_place(negative_, _negative_grad, None)
relu6 = unary_autograd.out_of_place(relu6, _relu6_backward, unary_autograd.INPUT)
relu6_ = unary_autograd.in_place(relu6_, _relu6_backward)
selu = unary_autograd.out_of_place(selu, _selu_backward, unary_autograd.INPUT)
selu_ = unary_autograd.in_place(selu_, _selu_backward_from_result)
special_expit = unary_autograd.out_of_place(
    special_expit, _sigmoid_backward, unary_autograd.OUTPUT
)


# Forward-only gt_ overrides still need the generic autograd and version checks.
# Ascend's tensor overload already delegates to the generic implementation.
if vendor_name in ("ascend", "metax"):
    from flag_gems.ops.gt import _with_gt_autograd

    if gt_scalar_ is not _ops.gt_scalar_:
        gt_scalar_ = _with_gt_autograd(gt_scalar_, scalar=True)
    if vendor_name == "metax" and gt_tensor_ is not _ops.gt_tensor_:
        gt_tensor_ = _with_gt_autograd(gt_tensor_, scalar=False)

# Preserve the shared Scalar contract for a lone NaN while retaining backend
# overrides for ordinary clamp and the separate Tensor/min/max overloads.
if clamp is not _ops.clamp or clamp_ is not _ops.clamp_:
    from flag_gems.ops.clamp import _with_clamp_scalar_nan

    if clamp is not _ops.clamp:
        clamp = _with_clamp_scalar_nan(clamp, _ops.clamp)
    if clamp_ is not _ops.clamp_:
        clamp_ = _with_clamp_scalar_nan(clamp_, _ops.clamp_)

registrar = GeneralOpRegistrar
current_work_registrar = None
AUTOGRAD_DISPATCH_KEY = torch._C.DispatchKey.Autograd.name
# The backend-specific Autograd key (AutogradCUDA on NVIDIA, AutogradNPU on
# Ascend, ...). A *generic* `Autograd` kernel is a catch-all that every
# backend hits, so a fallthrough there also replaces AutogradCPU's formula and
# CPU tensors silently lose their autograd node -- e.g. `torch.sin(cpu_leaf)`
# returns `grad_fn is None`. An op that only overrides one backend's device
# key must register its Autograd fallthrough on this key instead.
AUTOGRAD_BACKEND_DISPATCH_KEY = "Autograd" + backend_info.dispatch_key
CONJUGATE_DISPATCH_KEY = torch._C.DispatchKey.Conjugate.name
QUANTIZED_CUDA_DISPATCH_KEY = torch._C.DispatchKey.QuantizedCUDA.name
SPARSE_CSR_DISPATCH_KEY = "SparseCsr" + backend_info.dispatch_key
SPARSE_CUDA_DISPATCH_KEY = torch._C.DispatchKey.SparseCUDA.name
SPARSE_DISPATCH_KEY = "Sparse" + backend_info.dispatch_key
QUANTIZED_DISPATCH_KEY = "Quantized" + backend_info.dispatch_key
# ``QuantizedCUDA`` is the fixed NVIDIA key; vendor builds that rename the
# PrivateUse1 backend (musa) dispatch quantized tensors through their own
# ``Quantized<backend>`` key instead, so cover both (deduplicated: they are the
# same string on NVIDIA).
QUANTIZED_KEYS = tuple(
    dict.fromkeys((QUANTIZED_DISPATCH_KEY, QUANTIZED_CUDA_DISPATCH_KEY))
)


def _sgn_dispatch(op, fn):
    if vendor_name != "ascend":
        return ()
    extra = ((AUTOGRAD_BACKEND_DISPATCH_KEY, fn),) if op == "sgn_" else ()
    if hasattr(torch.library, "get_kernel"):
        extra += _sgn_view_keys(op, fn)
    return extra


def torch_ge(v):
    return _parse_version(torch.__version__) >= _parse_version(v)


def torch_has_aten_overload(operator, overload):
    """Return whether this backend's PyTorch build exposes an ATen overload."""
    try:
        packet = getattr(torch.ops.aten, operator)
        getattr(packet, overload)
    except (AttributeError, RuntimeError):
        return False
    return True


if vendor_name in ("nvidia", "mthreads"):
    from flag_gems.ops.quantile_pt2 import quantile_autograd as _quantile_autograd

    _quantile_dispatch = ((f"Autograd{backend_info.dispatch_key}", _quantile_autograd),)
    _quantile_config = (
        ("quantile", quantile, None, _quantile_dispatch),
        (
            "quantile.scalar",
            quantile,
            lambda: torch_has_aten_overload("quantile", "scalar"),
            _quantile_dispatch,
        ),
    )
else:
    _quantile_config = (("quantile", quantile),)


def _can_register_values_coo():
    # The Autograd key is shared with compressed layouts. Keep native values()
    # for every layout unless we can delegate those calls to the original kernel.
    from flag_gems.ops.values_coo import capture_native_values_kernel

    return capture_native_values_kernel(AUTOGRAD_BACKEND_DISPATCH_KEY)


# Autograd fallthrough: the CosFunction wrapper owns the differentiable path.
# Without it the device-key override drops ATen's autograd formula and
# torch.cos() takes the native backward. Only an implementation that builds
# that node marks itself ``attaches_autograd``: the generic
# ``flag_gems.ops.cos`` does, while a backend override that publishes just a
# forward (``_kunlunxin``, ``_cambricon``, ``_spacemit``, ...) does not. Bind
# the generic callable here so the entry always declares the marked one; the
# registrar drops the fallthrough when a backend override (or a later
# DynamicOpOverride) replaced it with an unmarked forward-only function, which
# would otherwise leave ``torch.cos`` with no ``grad_fn`` at all.
_cos_config = (
    (
        "cos",
        _cos_generic,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
)


def _enable_cudnn_ctc_loss():
    if vendor_name != "kunlunxin":
        return vendor_name == "nvidia"
    import triton

    return triton.runtime.driver.active.get_current_target().arch == 3


_FULL_CONFIG = (
    ("__and__.Scalar", and_scalar),
    ("__and__.Tensor", and_tensor),
    ("__iand__.Scalar", __iand___scalar),
    ("__iand__.Tensor", __iand___tensor),
    ("__ilshift__.Tensor", __ilshift__),
    ("__ior__.Scalar", ior_scalar),
    ("__ior__.Tensor", ior_tensor),
    ("__irshift__.Tensor", __irshift__),
    ("__ixor__.Scalar", xor_scalar_),
    ("__ixor__.Tensor", xor_),
    ("__lshift__.Scalar", __lshift__),
    ("__lshift__.Scalar_out", __lshift__),
    ("__lshift__.Tensor", __lshift__),
    ("__lshift__.Tensor_out", __lshift__),
    ("__or__.Scalar", or_scalar),
    ("__or__.Tensor", or_tensor),
    ("__rshift__.Scalar", __rshift__),
    ("__rshift__.Scalar_out", __rshift__),
    ("__rshift__.Tensor", __rshift__),
    ("__rshift__.Tensor_out", __rshift__),
    ("__xor__.Scalar", xor_scalar),
    ("__xor__.Tensor", xor),
    ("_adaptive_avg_pool2d", adaptive_avg_pool2d),
    ("_adaptive_avg_pool2d.out", adaptive_avg_pool2d_out),
    ("_adaptive_avg_pool2d_backward", _adaptive_avg_pool2d_backward),
    ("_adaptive_avg_pool3d", _adaptive_avg_pool3d),
    ("_adaptive_avg_pool3d.out", adaptive_avg_pool3d_out),
    ("_adaptive_avg_pool3d_backward", _adaptive_avg_pool3d_backward),
    ("_add_relu.Tensor", _add_relu),
    ("_add_relu_.Tensor", _add_relu_),
    ("_addmm_activation", _addmm_activation),
    ("_addmm_activation.out", _addmm_activation_out),
    ("_aminmax", _aminmax),
    ("_aminmax.out", _aminmax_out),
    (
        "_amp_foreach_non_finite_check_and_unscale_",
        _amp_foreach_non_finite_check_and_unscale_,
    ),
    ("_assert_async", _assert_async),
    ("_batch_norm_impl_index", _batch_norm_impl_index),
    ("_batch_norm_impl_index_backward", _batch_norm_impl_index_backward),
    ("_batch_norm_no_update", _batch_norm_no_update),
    ("_batch_norm_with_update", _batch_norm_with_update),
    ("_batch_norm_with_update_functional", _batch_norm_with_update_functional),
    (
        "_cast_Byte",
        cast_Byte,
        lambda: torch_has_aten_overload("_cast_Byte", "default"),
    ),
    (
        "_cast_Char",
        cast_Char,
        lambda: torch_has_aten_overload("_cast_Char", "default"),
    ),
    (
        "_cast_Double",
        cast_Double,
        lambda: torch_has_aten_overload("_cast_Double", "default"),
    ),
    (
        "_cast_Float",
        cast_Float,
        lambda: torch_has_aten_overload("_cast_Float", "default"),
    ),
    (
        "_cast_Half",
        cast_Half,
        lambda: torch_has_aten_overload("_cast_Half", "default"),
    ),
    (
        "_cast_Int",
        cast_Int,
        lambda: torch_has_aten_overload("_cast_Int", "default"),
    ),
    (
        "_cast_Long",
        cast_Long,
        lambda: torch_has_aten_overload("_cast_Long", "default"),
    ),
    (
        "_cast_Short",
        cast_Short,
        lambda: torch_has_aten_overload("_cast_Short", "default"),
    ),
    ("_cdist_backward", _cdist_backward),
    ("_cdist_forward", _cdist_forward),
    ("_cholesky_solve_helper", _cholesky_solve_helper),
    ("_choose_qparams_per_tensor", choose_qparams_per_tensor),
    ("_chunk_cat", _chunk_cat),
    ("_coalesce", _coalesce, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_coalesce.out", _coalesce_out, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_coalesced_", _coalesced_, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_compute_linear_combination", _compute_linear_combination),
    ("_compute_linear_combination.out", _compute_linear_combination_out),
    ("_conj", _conj),
    ("_conj_copy", _conj_copy),
    ("_conj_copy.out", _conj_copy_out),
    ("_conj_physical", _conj_physical),
    ("_conj_physical.out", _conj_physical_out),
    ("_conv_depthwise2d", _conv_depthwise2d),
    ("_convert_indices_from_coo_to_csr", _convert_indices_from_coo_to_csr),
    ("_convert_indices_from_coo_to_csr.out", _convert_indices_from_coo_to_csr_out),
    ("_convert_indices_from_csr_to_coo", _convert_indices_from_csr_to_coo),
    ("_convert_indices_from_csr_to_coo.out", _convert_indices_from_csr_to_coo_out),
    ("_convert_weight_to_int4pack", _convert_weight_to_int4pack),
    ("_convolution_double_backward", _convolution_double_backward),
    ("_convolution_mode", _convolution_mode),
    ("_copy_from_and_resize", _copy_from_and_resize),
    ("_copy_from_and_resize.out", _copy_from_and_resize_out),
    ("_cslt_sparse_mm", _cslt_sparse_mm),
    ("_ctc_loss", _ctc_loss),
    ("_ctc_loss.out", _ctc_loss_out),
    ("_ctc_loss.Tensor", _ctc_loss),
    ("_ctc_loss.Tensor_out", _ctc_loss_out),
    ("_ctc_loss_backward", _ctc_loss_backward),
    ("_ctc_loss_backward.out", _ctc_loss_backward_out),
    ("_ctc_loss_backward.Tensor", _ctc_loss_backward),
    ("_cudnn_attention_backward", cudnn_attention_backward),
    ("_cudnn_attention_forward", cudnn_attention_forward),
    # Only the CUDA kernel is registered: PyTorch's own autograd rule for
    # `_cudnn_ctc_loss` scales the raw gradient by the per-batch upstream
    # gradient and applies the `zero_infinity` mask, which is exactly what the
    # forward already returns. `.out` needs no entry either -- the autogenerated
    # composite calls `.default` and resizes/copies the results itself.
    ("_cudnn_ctc_loss", cudnn_ctc_loss, _enable_cudnn_ctc_loss),
    ("_cudnn_ctc_loss.Tensor", cudnn_ctc_loss, _enable_cudnn_ctc_loss),
    ("_cudnn_rnn", cudnn_rnn),
    ("_cudnn_rnn_backward", cudnn_rnn_backward),
    ("_cudnn_rnn_flatten_weight", cudnn_rnn_flatten_weight),
    ("_cudnn_rnn_flatten_weight.out", cudnn_rnn_flatten_weight_out),
    ("_cummax_helper", _cummax_helper),
    ("_cummin_helper", _cummin_helper),
    ("_dim_arange", dim_arange),
    ("_dimI", _dimI, None, (SPARSE_DISPATCH_KEY,)),
    ("_dimV", dimV, None, (SPARSE_DISPATCH_KEY,)),
    ("_dirichlet_grad", _dirichlet_grad, lambda: _HAS_MAP_ELEMENTWISE),
    ("_dyn_quant_matmul_4bit", _dyn_quant_matmul_4bit),
    ("_dyn_quant_pack_4bit_weight", _dyn_quant_pack_4bit_weight),
    ("_efficient_attention_backward", efficient_attention_backward),
    ("_efficientzerotensor", _efficientzerotensor),
    (
        "_efficientzerotensor.out",
        _efficientzerotensor_out,
        lambda: torch_has_aten_overload("_efficientzerotensor", "out"),
    ),
    ("_embedding_bag", _embedding_bag),
    ("_embedding_bag_backward", _embedding_bag_backward),
    ("_embedding_bag_dense_backward", _embedding_bag_dense_backward),
    ("_embedding_bag_forward_only", _embedding_bag_forward_only),
    (
        "_embedding_bag_per_sample_weights_backward",
        _embedding_bag_per_sample_weights_backward,
    ),
    ("_embedding_bag_sparse_backward", _embedding_bag_sparse_backward),
    (
        "_empty_affine_quantized",
        _empty_affine_quantized,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "_empty_affine_quantized.out",
        _empty_affine_quantized_out,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "_empty_per_channel_affine_quantized",
        _empty_per_channel_affine_quantized,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    ("_euclidean_dist", _euclidean_dist),
    (
        "_fake_quantize_learnable_per_channel_affine",
        _fake_quantize_learnable_per_channel_affine,
    ),
    (
        "_fake_quantize_learnable_per_channel_affine_backward",
        _fake_quantize_learnable_per_channel_affine_backward,
    ),
    (
        "_fake_quantize_learnable_per_tensor_affine",
        _fake_quantize_learnable_per_tensor_affine,
    ),
    (
        "_fake_quantize_learnable_per_tensor_affine_backward",
        _fake_quantize_learnable_per_tensor_affine_backward,
    ),
    (
        "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
        _fake_quantize_per_tensor_affine_cachemask_tensor_qparams,
    ),
    ("_fill_mem_eff_dropout_mask_", _fill_mem_eff_dropout_mask_),
    ("_flash_attention_backward", flash_attention_backward),
    ("_flash_attention_forward", _flash_attention_forward),
    ("_foreach_abs", _foreach_abs),
    ("_foreach_abs_", _foreach_abs_),
    ("_foreach_acos", _foreach_acos),
    ("_foreach_acos_", _foreach_acos_),
    ("_foreach_add.List", _foreach_add_List),
    ("_foreach_add.Scalar", _foreach_add_Scalar),
    ("_foreach_add.ScalarList", _foreach_add_ScalarList),
    ("_foreach_add.Tensor", _foreach_add_Tensor),
    ("_foreach_add_.List", _foreach_add__List),
    ("_foreach_add_.Scalar", _foreach_add__Scalar),
    ("_foreach_add_.ScalarList", _foreach_add__ScalarList),
    ("_foreach_add_.Tensor", _foreach_add__Tensor),
    ("_foreach_addcdiv.Scalar", _foreach_addcdiv_Scalar),
    ("_foreach_addcdiv.ScalarList", _foreach_addcdiv_ScalarList),
    ("_foreach_addcdiv.Tensor", _foreach_addcdiv_Tensor),
    ("_foreach_addcdiv_.Scalar", _foreach_addcdiv__Scalar),
    ("_foreach_addcdiv_.ScalarList", _foreach_addcdiv__ScalarList),
    ("_foreach_addcdiv_.Tensor", _foreach_addcdiv__Tensor),
    ("_foreach_addcmul.Scalar", _foreach_addcmul_Scalar),
    ("_foreach_addcmul.ScalarList", _foreach_addcmul_ScalarList),
    ("_foreach_addcmul.Tensor", _foreach_addcmul_Tensor),
    ("_foreach_addcmul_.Scalar", _foreach_addcmul__Scalar),
    ("_foreach_addcmul_.ScalarList", _foreach_addcmul__ScalarList),
    ("_foreach_addcmul_.Tensor", _foreach_addcmul__Tensor),
    ("_foreach_asin", _foreach_asin),
    ("_foreach_asin_", _foreach_asin_),
    ("_foreach_atan", _foreach_atan),
    ("_foreach_atan_", _foreach_atan_),
    ("_foreach_ceil", _foreach_ceil),
    ("_foreach_ceil_", _foreach_ceil_),
    ("_foreach_clamp_max.List", _foreach_clamp_max_List),
    ("_foreach_clamp_max.Scalar", _foreach_clamp_max_Scalar),
    ("_foreach_clamp_max.ScalarList", _foreach_clamp_max_ScalarList),
    ("_foreach_clamp_max_.List", _foreach_clamp_max__List),
    ("_foreach_clamp_max_.Scalar", _foreach_clamp_max__Scalar),
    ("_foreach_clamp_max_.ScalarList", _foreach_clamp_max__ScalarList),
    ("_foreach_clamp_min.List", _foreach_clamp_min_List),
    ("_foreach_clamp_min.Scalar", _foreach_clamp_min_Scalar),
    ("_foreach_clamp_min.ScalarList", _foreach_clamp_min_ScalarList),
    ("_foreach_clamp_min_.List", _foreach_clamp_min__List),
    ("_foreach_clamp_min_.Scalar", _foreach_clamp_min__Scalar),
    ("_foreach_clamp_min_.ScalarList", _foreach_clamp_min__ScalarList),
    ("_foreach_copy", _foreach_copy),
    (
        "_foreach_copy_",
        _foreach_copy_,
        None,
        [("Functionalize", foreach_copy_functionalize)],
    ),
    ("_foreach_cos", _foreach_cos),
    ("_foreach_cos_", _foreach_cos_),
    ("_foreach_cosh", _foreach_cosh),
    ("_foreach_cosh_", _foreach_cosh_),
    ("_foreach_div.List", _foreach_div_List),
    ("_foreach_div.Scalar", _foreach_div_Scalar),
    ("_foreach_div.ScalarList", _foreach_div_ScalarList),
    ("_foreach_div.Tensor", _foreach_div_Tensor),
    ("_foreach_div_.List", _foreach_div__List),
    ("_foreach_div_.Scalar", _foreach_div__Scalar),
    ("_foreach_div_.ScalarList", _foreach_div__ScalarList),
    ("_foreach_div_.Tensor", _foreach_div__Tensor),
    ("_foreach_erf", _foreach_erf),
    ("_foreach_erf_", _foreach_erf_),
    ("_foreach_erfc", _foreach_erfc),
    ("_foreach_erfc_", _foreach_erfc_),
    ("_foreach_exp", _foreach_exp),
    ("_foreach_exp_", _foreach_exp_),
    ("_foreach_expm1", _foreach_expm1),
    ("_foreach_expm1_", _foreach_expm1_),
    ("_foreach_floor", _foreach_floor),
    ("_foreach_floor_", _foreach_floor_),
    ("_foreach_frac", _foreach_frac),
    ("_foreach_frac_", _foreach_frac_),
    ("_foreach_lerp.List", _foreach_lerp_List),
    ("_foreach_lerp.Scalar", _foreach_lerp_Scalar),
    ("_foreach_lerp.ScalarList", _foreach_lerp_ScalarList),
    ("_foreach_lerp_.List", _foreach_lerp__List),
    ("_foreach_lerp_.Scalar", _foreach_lerp__Scalar),
    ("_foreach_lerp_.ScalarList", _foreach_lerp__ScalarList),
    ("_foreach_lgamma", _foreach_lgamma),
    ("_foreach_lgamma_", _foreach_lgamma_),
    ("_foreach_log", _foreach_log),
    ("_foreach_log10", _foreach_log10),
    ("_foreach_log10_", _foreach_log10_),
    ("_foreach_log1p", _foreach_log1p),
    ("_foreach_log1p_", _foreach_log1p_),
    ("_foreach_log2", _foreach_log2),
    ("_foreach_log2_", _foreach_log2_),
    ("_foreach_log_", _foreach_log_),
    ("_foreach_max", _foreach_max),
    ("_foreach_maximum.List", _foreach_maximum_List),
    ("_foreach_maximum.Scalar", _foreach_maximum_Scalar),
    ("_foreach_maximum.ScalarList", _foreach_maximum_ScalarList),
    ("_foreach_maximum_.List", _foreach_maximum__List),
    ("_foreach_maximum_.Scalar", _foreach_maximum__Scalar),
    ("_foreach_maximum_.ScalarList", _foreach_maximum__ScalarList),
    ("_foreach_minimum.List", _foreach_minimum_List),
    ("_foreach_minimum.Scalar", _foreach_minimum_Scalar),
    ("_foreach_minimum.ScalarList", _foreach_minimum_ScalarList),
    ("_foreach_minimum_.List", _foreach_minimum__List),
    ("_foreach_minimum_.Scalar", _foreach_minimum__Scalar),
    ("_foreach_minimum_.ScalarList", _foreach_minimum__ScalarList),
    ("_foreach_mul.List", _foreach_mul_List),
    ("_foreach_mul.Scalar", _foreach_mul_Scalar),
    ("_foreach_mul.ScalarList", _foreach_mul_ScalarList),
    ("_foreach_mul.Tensor", _foreach_mul_Tensor),
    ("_foreach_mul_.List", _foreach_mul__List),
    ("_foreach_mul_.Scalar", _foreach_mul__Scalar),
    ("_foreach_mul_.ScalarList", _foreach_mul__ScalarList),
    ("_foreach_mul_.Tensor", _foreach_mul__Tensor),
    ("_foreach_neg", _foreach_neg),
    ("_foreach_neg_", _foreach_neg_),
    ("_foreach_norm.Scalar", _foreach_norm),
    ("_foreach_pow.List", _foreach_pow_List),
    ("_foreach_pow.Scalar", _foreach_pow_Scalar),
    ("_foreach_pow.ScalarAndTensor", _foreach_pow_ScalarAndTensor),
    ("_foreach_pow.ScalarList", _foreach_pow_ScalarList),
    ("_foreach_pow_.List", _foreach_pow__List),
    ("_foreach_pow_.Scalar", _foreach_pow__Scalar),
    ("_foreach_pow_.ScalarList", _foreach_pow__ScalarList),
    ("_foreach_reciprocal", _foreach_reciprocal),
    ("_foreach_reciprocal_", _foreach_reciprocal_),
    ("_foreach_round", _foreach_round),
    ("_foreach_round_", _foreach_round_),
    ("_foreach_rsqrt", _foreach_rsqrt),
    ("_foreach_rsqrt_", _foreach_rsqrt_),
    ("_foreach_sigmoid", _foreach_sigmoid),
    ("_foreach_sigmoid_", _foreach_sigmoid_),
    ("_foreach_sign", _foreach_sign),
    ("_foreach_sign_", _foreach_sign_),
    ("_foreach_sin", _foreach_sin),
    ("_foreach_sin_", _foreach_sin_),
    ("_foreach_sinh", _foreach_sinh),
    ("_foreach_sinh_", _foreach_sinh_),
    ("_foreach_sqrt", _foreach_sqrt),
    ("_foreach_sqrt_", _foreach_sqrt_),
    ("_foreach_sub.List", _foreach_sub_List),
    ("_foreach_sub.Scalar", _foreach_sub_Scalar),
    ("_foreach_sub.ScalarList", _foreach_sub_ScalarList),
    ("_foreach_sub_.List", _foreach_sub__List),
    ("_foreach_sub_.Scalar", _foreach_sub__Scalar),
    ("_foreach_sub_.ScalarList", _foreach_sub__ScalarList),
    ("_foreach_tan", _foreach_tan),
    ("_foreach_tan_", _foreach_tan_),
    ("_foreach_tanh", _foreach_tanh),
    ("_foreach_tanh_", _foreach_tanh_),
    ("_foreach_trunc", _foreach_trunc),
    ("_foreach_trunc_", _foreach_trunc_),
    ("_foreach_zero", _foreach_zero),
    ("_foreach_zero_", _foreach_zero_),
    (
        "_functional_sym_constrain_range",
        _functional_sym_constrain_range,
    ),
    (
        "_functional_sym_constrain_range_for_size",
        _functional_sym_constrain_range_for_size,
    ),
    ("_fused_adagrad_", _fused_adagrad_),
    ("_fused_adam", _fused_adam),
    ("_fused_adam_", _fused_adam_),
    ("_fused_adamw_", _fused_adamw_),
    ("_fused_adamw_.tensor_lr", _fused_adamw__tensor_lr),
    ("_fused_dropout", _fused_dropout),
    ("_fused_moving_avg_obs_fq_helper", _fused_moving_avg_obs_fq_helper),
    ("_fused_rms_norm", _fused_rms_norm),
    ("_fused_rms_norm_backward", _fused_rms_norm_backward),
    ("_fused_sgd_", _fused_sgd_),
    ("_fused_sgd_.tensor_lr", _fused_sgd__tensor_lr),
    ("_fw_primal", _fw_primal),
    ("_fw_primal_copy", _fw_primal_copy),
    ("_fw_primal_copy.out", _fw_primal_copy_out),
    ("_gather_sparse_backward", _gather_sparse_backward),
    ("_grouped_mm", group_mm),
    (
        "_has_compatible_shallow_copy_type",
        _has_compatible_shallow_copy_type,
        None,
        (AUTOGRAD_DISPATCH_KEY,),
    ),
    ("_has_same_storage_numel", has_same_storage_numel),
    ("_histogramdd_from_bin_cts", _histogramdd_from_bin_cts),
    ("_histogramdd_from_bin_cts.out", _histogramdd_from_bin_cts_out),
    ("_histogramdd_from_bin_tensors", _histogramdd_from_bin_tensors),
    ("_histogramdd_from_bin_tensors.out", _histogramdd_from_bin_tensors_out),
    ("_index_put_impl_", _index_put_impl_),
    ("_indices", _indices, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_indices_copy", _indices_copy, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_indices_copy.out", _indices_copy_out, None, (AUTOGRAD_DISPATCH_KEY,)),
    (
        "_int_mm",
        int_mm,
        lambda: vendor_name
        in {"ascend", "hygon", "iluvatar", "metax", "mthreads", "nvidia", "thead"}
        and hasattr(torch, "_int_mm"),
    ),
    (
        "_int_mm.out",
        int_mm_out,
        lambda: vendor_name
        in {"ascend", "hygon", "iluvatar", "metax", "mthreads", "nvidia", "thead"}
        and hasattr(torch, "_int_mm")
        and hasattr(torch.ops.aten._int_mm, "out"),
    ),
    ("_is_all_true", _is_all_true),
    ("_is_any_true", _is_any_true),
    ("_jagged_to_padded_dense_forward", _jagged_to_padded_dense_forward),
    ("_linalg_det", _linalg_det),
    ("_linalg_eigh", _linalg_eigh),
    ("_linalg_eigvals", _linalg_eigvals),
    ("_linalg_slogdet", _linalg_slogdet),
    ("_linalg_solve_ex", _linalg_solve_ex),
    (
        "_linalg_svd",
        _linalg_svd,
        None,
        ("Autograd" + backend_info.dispatch_key,) if vendor_name == "ascend" else (),
    ),
    ("_list_to_tensor", _list_to_tensor),
    ("_log_softmax", log_softmax),
    ("_log_softmax.out", log_softmax_out),
    ("_log_softmax_backward_data", log_softmax_backward),
    ("_log_softmax_backward_data.out", log_softmax_backward_out),
    ("_logcumsumexp", _logcumsumexp),
    ("_logcumsumexp.out", _logcumsumexp_out),
    ("_lu_with_info", _lu_with_info),
    ("_make_dual", _make_dual),
    ("_make_dual_copy", _make_dual_copy),
    ("_make_dual_copy.out", _make_dual_copy_out),
    ("_make_per_channel_quantized_tensor", _make_per_channel_quantized_tensor),
    ("_make_per_tensor_quantized_tensor", _make_per_tensor_quantized_tensor),
    ("_make_per_tensor_quantized_tensor.out", _make_per_tensor_quantized_tensor_out),
    ("_masked_scale", _masked_scale),
    ("_masked_softmax", _masked_softmax),
    ("_masked_softmax_backward", _masked_softmax_backward),
    ("_mixed_dtypes_linear", mixed_dtypes_linear),
    ("_native_batch_norm_legit", _native_batch_norm_legit),
    ("_native_batch_norm_legit.no_stats", _native_batch_norm_legit_no_stats),
    (
        "_native_batch_norm_legit.no_stats_out",
        _native_batch_norm_legit_no_stats_out,
    ),
    ("_native_batch_norm_legit.out", _native_batch_norm_legit_out),
    (
        "_native_batch_norm_legit_functional",
        _native_batch_norm_legit_functional,
    ),
    # ``_native_batch_norm_legit_no_training`` is CompositeImplicitAutograd in
    # ATen: it has no dedicated Autograd kernel, so overriding only the device
    # key would drop the engine-generated backward formula.  The autograd.Function
    # wrapper supplies the backward and the Autograd fallthrough lets the wrapper
    # own the differentiable path (cf. the ``adaptive_avg_pool3d`` entry).
    (
        "_native_batch_norm_legit_no_training",
        _native_batch_norm_legit_no_training,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("_native_multi_head_attention", _native_multi_head_attention),
    ("_neg_view_copy", _neg_view_copy),
    ("_neg_view_copy.out", _neg_view_copy_out),
    (
        "_nested_compute_contiguous_strides_offsets",
        nested_compute_contiguous_strides_offsets,
    ),
    ("_nested_from_padded", _nested_from_padded),
    ("_nested_from_padded_and_nested_example", _nested_from_padded_and_nested_example),
    ("_nested_from_padded_tensor", _nested_from_padded_tensor),
    ("_nested_select_backward", _nested_select_backward),
    ("_nested_sum_backward", _nested_sum_backward),
    ("_nested_tensor_from_mask", _nested_tensor_from_mask),
    ("_nested_tensor_from_mask_left_aligned", _nested_tensor_from_mask_left_aligned),
    ("_nested_tensor_from_tensor_list", _nested_tensor_from_tensor_list),
    ("_nested_tensor_size", _nested_tensor_size, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_nested_tensor_softmax_with_shape", _nested_tensor_softmax_with_shape),
    (
        "_nested_tensor_storage_offsets",
        nested_tensor_storage_offsets,
        None,
        (AUTOGRAD_DISPATCH_KEY,),
    ),
    ("_nested_tensor_strides", _nested_tensor_strides, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_nested_view_from_buffer", _nested_view_from_buffer),
    ("_nested_view_from_buffer_copy", _nested_view_from_buffer_copy),
    ("_nested_view_from_jagged", _nested_view_from_jagged),
    ("_nested_view_from_jagged_copy", _nested_view_from_jagged_copy),
    ("_new_zeros_with_same_feature_meta", _new_zeros_with_same_feature_meta),
    ("_nnpack_spatial_convolution", nnpack_spatial_convolution),
    ("_nnpack_spatial_convolution.out", nnpack_spatial_convolution),
    (
        "_nnz",
        _nnz,
        None,
        (SPARSE_DISPATCH_KEY, SPARSE_CSR_DISPATCH_KEY),
    ),
    ("_pack_padded_sequence", _pack_padded_sequence),
    ("_pad_circular", _pad_circular, None, ["CompositeImplicitAutograd"]),
    ("_pad_enum", _pad_enum),
    ("_pad_packed_sequence", _pad_packed_sequence),
    ("_padded_dense_to_jagged_forward", _padded_dense_to_jagged_forward),
    ("_pdist_backward", _pdist_backward),
    ("_pdist_forward", _pdist_forward),
    ("_philox_uniform_", _philox_uniform_),
    ("_pin_memory", _pin_memory, None, ["CPU"]),
    ("_prelu_kernel", _prelu_kernel),
    ("_prelu_kernel_backward", _prelu_kernel_backward),
    ("_remove_batch_dim", _remove_batch_dim),
    ("_reshape_alias_copy", _reshape_alias_copy),
    ("_reshape_copy", _reshape_copy),
    ("_reshape_from_tensor", _reshape_from_tensor),
    ("_resize_output", _resize_output),
    ("_resize_output_", _resize_output_),
    ("_rowwise_prune", _rowwise_prune),
    ("_safe_softmax", _safe_softmax),
    ("_sample_dirichlet", _sample_dirichlet),
    ("_saturate_weight_to_fp16", _saturate_weight_to_fp16),
    (
        "_scaled_dot_product_attention_math",
        _scaled_dot_product_attention_math,
    ),
    (
        "_scaled_dot_product_attention_math_for_mps",
        _scaled_dot_product_attention_math_for_mps,
    ),
    ("_scaled_dot_product_cudnn_attention", _scaled_dot_product_cudnn_attention),
    (
        "_scaled_dot_product_cudnn_attention_backward",
        scaled_dot_product_cudnn_attention_backward,
    ),
    (
        "_scaled_dot_product_efficient_attention",
        _scaled_dot_product_efficient_attention,
    ),
    (
        "_scaled_dot_product_efficient_attention_backward",
        scaled_dot_product_efficient_attention_backward,
    ),
    (
        "_scaled_dot_product_flash_attention",
        _scaled_dot_product_flash_attention,
    ),
    (
        "_scaled_dot_product_flash_attention_backward",
        scaled_dot_product_flash_attention_backward,
    ),
    (
        "_scaled_dot_product_fused_attention_overrideable",
        _scaled_dot_product_fused_attention_overrideable,
    ),
    (
        "_scaled_dot_product_fused_attention_overrideable_backward",
        scaled_dot_product_fused_attention_overrideable_backward,
    ),
    ("_scaled_grouped_mm", scaled_grouped_mm, lambda: torch_ge("2.8")),
    ("_scaled_grouped_mm_v2", _scaled_grouped_mm_v2),
    ("_scaled_mm", scaled_mm, lambda: torch_ge("2.5")),
    ("_scaled_mm.out", scaled_mm_out, lambda: torch_ge("2.5")),
    ("_scaled_mm_v2", _scaled_mm_v2),
    ("_segment_reduce_backward", _segment_reduce_backward),
    ("_segment_reduce_backward.out", _segment_reduce_backward_out),
    (
        "_shape_as_tensor",
        shape_as_tensor,
        None,
        (SPARSE_DISPATCH_KEY, SPARSE_CSR_DISPATCH_KEY),
    ),
    ("_slow_conv2d_backward.output_mask", _slow_conv2d_backward),
    ("_slow_conv2d_forward", _slow_conv2d_forward),
    ("_sobol_engine_draw", underscore_sobol_engine_draw),
    ("_sobol_engine_ff_", _sobol_engine_ff_),
    (
        "_sobol_engine_initialize_state_",
        _sobol_engine_initialize_state_,
    ),
    ("_sobol_engine_scramble_", _sobol_engine_scramble_),
    ("_softmax", softmax),
    ("_softmax.out", softmax_out),
    ("_softmax_backward_data", softmax_backward),
    ("_softmax_backward_data.out", softmax_backward_out),
    # _sparse_addmm has no dedicated Autograd kernel in ATen, so the device
    # override alone would leave the native SparseAddmmBackward0 in charge.  The
    # autograd.Function wrapper inside _sparse_addmm supplies the backward and
    # the Autograd fallthrough lets that wrapper own the differentiable path
    # (cf. the log1p / adaptive_avg_pool3d precedent).  The fallthrough is a
    # per-key implementation, so it has to ride in the same entry as the sparse
    # device keys: a second entry under "_sparse_addmm" re-registers (and
    # overwrites) the device implementation, and a synthetic key such as
    # "_sparse_addmm.autograd" does not name a real operator.
    (
        "_sparse_addmm",
        _sparse_addmm,
        None,
        (
            (AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),
            SPARSE_DISPATCH_KEY,
            SPARSE_CSR_DISPATCH_KEY,
        ),
    ),
    (
        "_sparse_addmm.out",
        _sparse_addmm_out,
        None,
        (SPARSE_DISPATCH_KEY, SPARSE_CSR_DISPATCH_KEY),
    ),
    ("_sparse_broadcast_to", sparse_broadcast_to, None, (SPARSE_DISPATCH_KEY,)),
    (
        "_sparse_broadcast_to_copy",
        sparse_broadcast_to_copy,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    ("_sparse_bsc_tensor_unsafe", sparse_bsc_tensor_unsafe),
    ("_sparse_bsr_tensor_unsafe", sparse_bsr_tensor_unsafe),
    ("_sparse_compressed_tensor_unsafe", sparse_compressed_tensor_unsafe),
    ("_sparse_compressed_tensor_with_dims", sparse_compressed_tensor_with_dims),
    ("_sparse_coo_tensor_unsafe", sparse_coo_tensor_unsafe),
    (
        "_sparse_coo_tensor_with_dims",
        sparse_coo_tensor_with_dims,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_coo_tensor_with_dims.out",
        sparse_coo_tensor_with_dims_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_coo_tensor_with_dims_and_tensors",
        sparse_coo_tensor_with_dims_and_tensors,
        lambda: _HAS_NATIVE_SPARSE_COO_CONSTRUCTOR,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_coo_tensor_with_dims_and_tensors.out",
        sparse_coo_tensor_with_dims_and_tensors_out,
        lambda: _HAS_NATIVE_SPARSE_COO_CONSTRUCTOR,
        (SPARSE_DISPATCH_KEY,),
    ),
    ("_sparse_csc_tensor_unsafe", sparse_csc_tensor_unsafe),
    (
        "_sparse_csr_prod",
        sparse_csr_prod,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "_sparse_csr_prod.dim_dtype",
        sparse_csr_prod,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "_sparse_csr_prod.dim_dtype_out",
        sparse_csr_prod_out,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "_sparse_csr_sum",
        sparse_csr_sum,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "_sparse_csr_sum.dim_dtype",
        sparse_csr_sum,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "_sparse_csr_sum.dim_dtype_out",
        sparse_csr_sum_out,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    ("_sparse_csr_tensor_unsafe", sparse_csr_tensor_unsafe),
    (
        "_sparse_log_softmax",
        _sparse_log_softmax,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_log_softmax.int",
        _sparse_log_softmax_int,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_log_softmax.out",
        _sparse_log_softmax_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_log_softmax_backward_data",
        _sparse_log_softmax_backward_data,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_log_softmax_backward_data.out",
        _sparse_log_softmax_backward_data_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_mask_projection",
        _sparse_mask_projection,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_mask_projection.out",
        _sparse_mask_projection_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    # Both overloads are CompositeImplicitAutograd in ATen (no per-backend
    # dispatch block in native_functions.yaml): the Autograd composite key is
    # checked *before* the sparse backend keys, so a SparseCsrCUDA/SparseCUDA
    # registration alone is shadowed in normal grad mode and the aten
    # decomposition runs instead (same pitfall as nested_to_padded_tensor).
    # Register the composite key as well so use_gems()/only_enable() actually
    # intercept the operator.
    (
        "_sparse_mm",
        _sparse_mm,
        None,
        (
            SPARSE_DISPATCH_KEY,
            SPARSE_CSR_DISPATCH_KEY,
            "CompositeImplicitAutograd",
        ),
    ),
    (
        "_sparse_mm.reduce",
        _sparse_mm,
        None,
        (SPARSE_CSR_DISPATCH_KEY, "CompositeImplicitAutograd"),
    ),
    (
        "_sparse_mm_reduce_impl",
        _sparse_mm_reduce_impl,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "_sparse_mm_reduce_impl_backward",
        _sparse_mm_reduce_impl_backward,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    ("_sparse_semi_structured_addmm", _sparse_semi_structured_addmm),
    (
        "_sparse_semi_structured_apply",
        _sparse_semi_structured_apply,
    ),
    (
        "_sparse_semi_structured_apply_dense",
        _sparse_semi_structured_apply_dense,
    ),
    ("_sparse_semi_structured_linear", _sparse_semi_structured_linear),
    ("_sparse_semi_structured_mm", _sparse_semi_structured_mm),
    ("_sparse_semi_structured_tile", _sparse_semi_structured_tile),
    (
        "_sparse_softmax",
        _sparse_softmax,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_softmax.int",
        _sparse_softmax_int,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_softmax.out",
        _sparse_softmax_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_softmax_backward_data",
        _sparse_softmax_backward_data,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_softmax_backward_data.out",
        _sparse_softmax_backward_data_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sparse_matmul",
        _sparse_sparse_matmul,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sparse_matmul.out",
        _sparse_sparse_matmul_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum",
        _sparse_sum,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum.dim",
        _sparse_sum_dim,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum.dim_dtype",
        _sparse_sum_dim_dtype,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum.dim_out",
        _sparse_sum_dim_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum.dtype",
        _sparse_sum_dtype,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum_backward",
        _sparse_sum_backward,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    (
        "_sparse_sum_backward.out",
        _sparse_sum_backward_out,
        None,
        (SPARSE_DISPATCH_KEY,),
    ),
    ("_spdiags", spdiags),
    ("_spsolve", spsolve, None, (SPARSE_CSR_DISPATCH_KEY,)),
    ("_stack", _stack),
    ("_standard_gamma", standard_gamma),
    ("_standard_gamma_grad", standard_gamma_grad),
    (
        "_thnn_differentiable_gru_cell_backward",
        _thnn_differentiable_gru_cell_backward,
    ),
    (
        "_thnn_differentiable_lstm_cell_backward",
        _thnn_differentiable_lstm_cell_backward,
    ),
    ("_thnn_fused_gru_cell", _thnn_fused_gru_cell),
    ("_thnn_fused_gru_cell.out", _thnn_fused_gru_cell_out),
    ("_thnn_fused_gru_cell_backward", _thnn_fused_gru_cell_backward),
    ("_thnn_fused_gru_cell_backward.out", _thnn_fused_gru_cell_backward_out),
    ("_thnn_fused_lstm_cell", _thnn_fused_lstm_cell),
    ("_thnn_fused_lstm_cell_backward", _thnn_fused_lstm_cell_backward),
    ("_thnn_fused_lstm_cell_backward_impl", _thnn_fused_lstm_cell_backward_impl),
    (
        "_to_copy",
        to_copy,
        lambda: _parse_version(torch.__version__) >= _parse_version("2.4"),
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if vendor_name == "nvidia"
            else ()
        ),
    ),
    ("_to_sparse_semi_structured", to_sparse_semi_structured),
    ("_transform_bias_rescale_qkv", _transform_bias_rescale_qkv),
    ("_transformer_encoder_layer_fwd", _transformer_encoder_layer_fwd),
    (
        "_trilinear",
        _trilinear,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if vendor_name == "nvidia"
            else ()
        ),
    ),
    ("_trilinear.out", _trilinear_out),
    ("_unique2", _unique2),
    ("_unpack_dual", _unpack_dual, None, (AUTOGRAD_DISPATCH_KEY,)),
    (
        "_unsafe_index.Tensor",
        unsafe_index,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if unsafe_index.__module__ == "flag_gems.ops.unsafe_index"
            else ()
        ),
    ),
    (
        "_unsafe_index_put",
        unsafe_index_put,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if unsafe_index_put is _ops.unsafe_index_put
            else ()
        ),
    ),
    (
        "_unsafe_masked_index",
        _unsafe_masked_index,
        None,
        (f"Autograd{backend_info.dispatch_key}",),
    ),
    (
        "_unsafe_masked_index_put_accumulate",
        _unsafe_masked_index_put_accumulate,
        None,
        (f"Autograd{backend_info.dispatch_key}",),
    ),
    ("_unsafe_view", unsafe_view, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("_upsample_bicubic2d_aa", _upsample_bicubic2d_aa),
    ("_upsample_bicubic2d_aa_backward", _upsample_bicubic2d_aa_backward),
    ("_upsample_bilinear2d_aa", _upsample_bilinear2d_aa),
    ("_upsample_bilinear2d_aa_backward", _upsample_bilinear2d_aa_backward),
    ("_upsample_lanczos2d_aa", _upsample_lanczos2d_aa),
    ("_upsample_lanczos2d_aa.out", _upsample_lanczos2d_aa_out),
    ("_upsample_lanczos2d_aa.vec", _upsample_lanczos2d_aa_vec),
    (
        "_upsample_lanczos2d_aa_backward",
        upsample_lanczos2d_aa_backward,
    ),
    (
        "_upsample_lanczos2d_aa_backward.grad_input",
        upsample_lanczos2d_aa_backward_grad_input,
    ),
    ("_upsample_nearest_exact1d", _upsample_nearest_exact1d),
    ("_upsample_nearest_exact1d_backward", _upsample_nearest_exact1d_backward),
    (
        "_upsample_nearest_exact1d_backward.grad_input",
        _upsample_nearest_exact1d_backward_grad_input,
    ),
    ("_upsample_nearest_exact2d", _upsample_nearest_exact2d),
    ("_upsample_nearest_exact2d.out", _upsample_nearest_exact2d_out),
    ("_upsample_nearest_exact2d_backward", _upsample_nearest_exact2d_backward),
    ("_upsample_nearest_exact3d", _upsample_nearest_exact3d),
    (
        "_upsample_nearest_exact3d_backward",
        _upsample_nearest_exact3d_backward,
    ),
    (
        "_upsample_nearest_exact3d_backward.grad_input",
        _upsample_nearest_exact3d_backward_grad_input,
    ),
    ("_validate_compressed_sparse_indices", _validate_compressed_sparse_indices),
    ("_validate_sparse_bsc_tensor_args", _validate_sparse_bsc_tensor_args),
    ("_validate_sparse_bsr_tensor_args", _validate_sparse_bsr_tensor_args),
    (
        "_validate_sparse_compressed_tensor_args",
        _validate_sparse_compressed_tensor_args,
    ),
    ("_validate_sparse_coo_tensor_args", _validate_sparse_coo_tensor_args),
    ("_validate_sparse_csc_tensor_args", _validate_sparse_csc_tensor_args),
    ("_validate_sparse_csr_tensor_args", _validate_sparse_csr_tensor_args),
    (
        "_values",
        values,
        None,
        (AUTOGRAD_DISPATCH_KEY,),
    ),
    ("_values_copy", _values_copy, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_values_copy.out", _values_copy_out, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("_version", version, None, ["CompositeImplicitAutograd"]),
    ("_weight_int4pack_mm", weight_int4pack_mm),
    (
        "_weight_int4pack_mm_with_scales_and_zeros",
        _weight_int4pack_mm_with_scales_and_zeros,
    ),
    ("_weight_int8pack_mm", weight_int8pack_mm),
    ("_weight_norm", _weight_norm),
    (
        "_weight_norm_differentiable_backward",
        weight_norm_differentiable_backward,
    ),
    ("_weight_norm_interface", weight_norm_interface),
    ("_weight_norm_interface_backward", weight_norm_interface_backward),
    ("_wrapped_linear_prepack", _wrapped_linear_prepack),
    (
        "_wrapped_quantized_linear_prepacked",
        _wrapped_quantized_linear_prepacked,
    ),
    (
        "abs",
        abs,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("abs_", abs_),
    ("absolute", absolute),
    ("absolute_", absolute_),
    (
        "acos",
        acos,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("acos_", acos_),
    (
        "acosh",
        acosh,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "acosh_",
        acosh_,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if acosh_ is _ops.acosh_
            else ()
        ),
    ),
    ("adaptive_avg_pool1d", adaptive_avg_pool1d),
    # adaptive_avg_pool3d is CompositeImplicitAutograd in ATen with no dedicated
    # Autograd kernel, so the device-key override below would drop its autograd
    # formula. The autograd.Function wrapper supplies the backward and the
    # Autograd fallthrough lets that wrapper own the whole differentiable path
    # (cf. the ``clone`` entry).
    (
        "adaptive_avg_pool3d",
        adaptive_avg_pool3d,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("adaptive_avg_pool3d.out", adaptive_avg_pool3d_out),
    (
        "adaptive_avg_pool3d_backward.grad_input",
        adaptive_avg_pool3d_backward_grad_input,
    ),
    ("adaptive_max_pool1d", adaptive_max_pool1d),
    ("adaptive_max_pool2d", adaptive_max_pool2d),
    ("adaptive_max_pool2d_backward", adaptive_max_pool2d_backward),
    ("adaptive_max_pool3d", adaptive_max_pool3d),
    ("adaptive_max_pool3d_backward", adaptive_max_pool3d_backward),
    (
        "add.Tensor",
        add,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("add_.Tensor", add_),
    (
        "addbmm",
        addbmm,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("addbmm_", addbmm_),
    (
        "addcdiv",
        addcdiv,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if addcdiv is _ops.addcdiv
            else ()
        ),
    ),
    ("addcdiv.out", addcdiv_out),
    ("addcdiv_", addcdiv_),
    (
        "addcmul",
        addcmul,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("addcmul.out", addcmul_out),
    ("addcmul_", addcmul_),
    (
        "addmm",
        addmm,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if addmm is _ops.addmm
            else ()
        ),
    ),
    ("addmm.dtype", addmm_dtype),
    ("addmm.dtype_out", addmm_dtype_out),
    ("addmm.out", addmm_out),
    ("addmm_", addmm_),
    (
        "addmv",
        addmv,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if addmv is _ops.addmv
            else ()
        ),
    ),
    ("addmv.out", addmv_out),
    ("addmv_", addmv_),
    (
        "addr",
        addr,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("addr_", addr_),
    ("adjoint", adjoint),
    ("affine_grid_generator", affine_grid_generator),
    ("affine_grid_generator_backward", affine_grid_generator_backward),
    (
        "alias",
        alias,
        None,
        ((AUTOGRAD_DISPATCH_KEY, alias),),
    ),
    ("alias_copy", alias_copy),
    ("alias_copy.out", alias_copy_out),
    ("all", all),
    ("all.dim", all_dim),
    ("all.dims", all_dims),
    ("allclose", allclose),
    ("alpha_dropout", alpha_dropout),
    ("alpha_dropout_", alpha_dropout_),
    (
        "amax",
        amax,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "amin",
        amin,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "aminmax",
        aminmax,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "angle",
        angle,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("any", any),
    ("any.dim", any_dim),
    ("any.dims", any_dims),
    ("arange", arange),
    ("arange.start", arange_start),
    ("arange.start_step", arange_start),
    ("arccos", arccos),
    ("arccos_", arccos_),
    ("arccosh", arccosh),
    ("arccosh.out", arccosh_out),
    ("arccosh_", arccosh_),
    ("arcsin", arcsin),
    ("arcsin.out", arcsin),
    ("arcsin_", arcsin_),
    ("arcsinh", arcsinh),
    ("arcsinh.out", arcsinh_out),
    ("arcsinh_", arcsinh_),
    ("arctan", arctan),
    ("arctan2", arctan2),
    # The Ascend implementation owns the composite alias's autograd node.
    (
        "arctan2_",
        arctan2_,
        None,
        (f"Autograd{backend_info.dispatch_key}",) if vendor_name == "ascend" else (),
    ),
    ("arctan_", arctan_),
    ("arctanh", arctanh),
    ("arctanh.out", arctanh_out),
    ("arctanh_", arctanh_),
    ("argmax", argmax),
    ("argmin", argmin),
    ("argsort", argsort),
    ("argwhere", argwhere),
    ("as_strided_copy", as_strided_copy),
    ("as_strided_copy.out", as_strided_copy_out),
    (
        "as_strided_scatter",
        as_strided_scatter,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "asin",
        asin,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("asin_", asin_),
    (
        ("asinh", asinh, None, (f"Autograd{backend_info.dispatch_key}",))
        if vendor_name == "nvidia"
        else ("asinh", asinh)
    ),
    ("asinh.out", asinh_out),
    (
        ("asinh_", asinh_, None, (f"Autograd{backend_info.dispatch_key}",))
        if vendor_name == "nvidia"
        else ("asinh_", asinh_)
    ),
    ("atan", atan, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("atan2", atan2, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("atan2.out", atan2_out),
    ("atan2_", atan2_),
    ("atan_", atan_),
    ("atanh", atanh, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("atanh_", atanh_, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("atleast_1d", atleast_1d),
    ("atleast_1d.Sequence", atleast_1d),
    ("atleast_2d", atleast_2d),
    ("atleast_3d", atleast_3d),
    ("atleast_3d.Sequence", atleast_3d),
    ("avg_pool1d", avg_pool1d),
    ("avg_pool2d", avg_pool2d),
    ("avg_pool2d_backward", avg_pool2d_backward),
    ("avg_pool3d", avg_pool3d),
    ("avg_pool3d_backward", avg_pool3d_backward),
    ("baddbmm", baddbmm, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("baddbmm.out", baddbmm_out),
    ("baddbmm_", baddbmm_),
    ("bartlett_window", bartlett_window),
    ("batch_norm_backward_elemt", batch_norm_backward_elemt),
    ("batch_norm_backward_reduce", batch_norm_backward_reduce),
    ("batch_norm_elemt", batch_norm_elemt),
    ("batch_norm_gather_stats", batch_norm_gather_stats),
    ("batch_norm_gather_stats_with_counts", batch_norm_gather_stats_with_counts),
    ("batch_norm_stats", batch_norm_stats),
    ("batch_norm_update_stats", batch_norm_update_stats),
    (
        "bernoulli",
        bernoulli,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if bernoulli.__module__ == "flag_gems.ops.bernoulli"
            else ()
        ),
    ),
    *(
        (
            (
                "bernoulli_.float",
                bernoulli_,
                None,
                (f"Autograd{backend_info.dispatch_key}",),
            ),
            (
                "bernoulli_.Tensor",
                bernoulli_,
                None,
                (f"Autograd{backend_info.dispatch_key}",),
            ),
        )
        if bernoulli_.__module__ == "flag_gems.ops.bernoulli_"
        else (("bernoulli_.float", bernoulli_),)
    ),
    ("bilinear", bilinear),
    ("binary_cross_entropy", binary_cross_entropy),
    ("binary_cross_entropy.out", binary_cross_entropy_out),
    ("binary_cross_entropy_backward", binary_cross_entropy_backward),
    (
        "binary_cross_entropy_with_logits",
        binary_cross_entropy_with_logits,
        None,
        (f"Autograd{backend_info.dispatch_key}",),
    ),
    ("bincount", bincount),
    ("binomial", binomial),
    ("binomial.out", binomial_out),
    ("bitwise_and.Scalar", bitwise_and_scalar),
    ("bitwise_and.Scalar_Tensor", bitwise_and_scalar_tensor),
    ("bitwise_and.Tensor", bitwise_and_tensor),
    ("bitwise_and_.Scalar", bitwise_and_scalar_),
    ("bitwise_and_.Tensor", bitwise_and_tensor_),
    ("bitwise_left_shift.Scalar_Tensor", bitwise_left_shift),
    ("bitwise_left_shift.Scalar_Tensor_out", bitwise_left_shift),
    ("bitwise_left_shift.Tensor", bitwise_left_shift),
    ("bitwise_left_shift.Tensor_out", bitwise_left_shift),
    ("bitwise_left_shift.Tensor_Scalar", bitwise_left_shift),
    ("bitwise_left_shift.Tensor_Scalar_out", bitwise_left_shift),
    ("bitwise_left_shift_.Tensor", bitwise_left_shift_),
    ("bitwise_left_shift_.Tensor_Scalar", bitwise_left_shift_),
    ("bitwise_not", bitwise_not),
    ("bitwise_not_", bitwise_not_),
    ("bitwise_or.Scalar", bitwise_or_scalar),
    ("bitwise_or.Scalar_Tensor", bitwise_or_scalar_tensor),
    ("bitwise_or.Tensor", bitwise_or_tensor),
    ("bitwise_or_.Scalar", bitwise_or_scalar_),
    ("bitwise_or_.Tensor", bitwise_or_tensor_),
    ("bitwise_right_shift.Scalar_Tensor", bitwise_right_shift),
    ("bitwise_right_shift.Scalar_Tensor_out", bitwise_right_shift),
    ("bitwise_right_shift.Tensor", bitwise_right_shift),
    ("bitwise_right_shift.Tensor_out", bitwise_right_shift),
    ("bitwise_right_shift.Tensor_Scalar", bitwise_right_shift),
    ("bitwise_right_shift.Tensor_Scalar_out", bitwise_right_shift),
    ("bitwise_right_shift_.Tensor", bitwise_right_shift_),
    ("bitwise_right_shift_.Tensor_Scalar", bitwise_right_shift_),
    ("bitwise_xor.Scalar", bitwise_xor_scalar),
    ("bitwise_xor.Scalar_Tensor", bitwise_xor_scalar_tensor),
    ("bitwise_xor.Tensor", bitwise_xor_tensor),
    ("bitwise_xor_.Scalar", bitwise_xor_scalar_),
    ("bitwise_xor_.Tensor", bitwise_xor_tensor_),
    ("blackman_window", blackman_window),
    ("blackman_window.periodic", blackman_window_periodic),
    (
        "block_diag",
        block_diag,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if block_diag.__module__ == "flag_gems.ops.block_diag"
            else ()
        ),
    ),
    ("bmm", bmm, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("bmm.out", bmm_out),
    ("bucketize.Tensor", bucketize),
    ("can_cast", can_cast, None, ["CompositeImplicitAutograd"]),
    ("cartesian_prod", cartesian_prod),
    ("cat", cat, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("cat.out", cat_out),
    ("cauchy", cauchy),
    (
        "cauchy_",
        cauchy_,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if (
                cauchy_.__module__ == "flag_gems.ops.cauchy"
                or cauchy_.__module__
                in (
                    "hopper.ops.cauchy",
                    "flag_gems.runtime.backend._nvidia.hopper.ops.cauchy",
                )
            )
            else ()
        ),
    ),
    ("ccol_indices", ccol_indices, None, (AUTOGRAD_DISPATCH_KEY,)),
    (
        "ccol_indices_copy",
        ccol_indices_copy,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    (
        "ccol_indices_copy.out",
        ccol_indices_copy_out,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    ("cdist", cdist),
    ("ceil", ceil, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("ceil.out", ceil_out),
    ("ceil_", ceil_),
    ("celu", celu, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("celu_", celu_, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("chain_matmul", chain_matmul),
    ("chain_matmul.out", chain_matmul_out),
    ("chalf", chalf),
    (
        "channel_shuffle",
        channel_shuffle,
        None,
        (f"Autograd{backend_info.dispatch_key}",),
    ),
    ("cholesky", cholesky, lambda: torch_has_aten_overload("cholesky", "default")),
    (
        "cholesky_inverse",
        cholesky_inverse,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if cholesky_inverse.__module__ == "flag_gems.ops.cholesky_inverse"
            else ()
        ),
    ),
    # Only the generic implementation supplies its own backward. The registrar
    # keeps ATen autograd when a forward-only backend replaces it.
    (
        "cholesky_solve",
        _generic_cholesky_solve,
        None,
        (
            CONJUGATE_DISPATCH_KEY,
            (AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),
        ),
    ),
    ("cholesky_solve.out", cholesky_solve_out, None, (CONJUGATE_DISPATCH_KEY,)),
    ("choose_qparams_optimized", choose_qparams_optimized),
    # chunk_backward has no aten schema of its own: chunk's VJP is ATen's
    # SplitBackward node, which simply concatenates the per-chunk gradients.
    # The Triton chunk_backward kernel is therefore reached from
    # ChunkFunction.backward rather than from an entry of its own.
    #
    # Both the device key and the Autograd key get ``chunk`` itself. The
    # Autograd slot cannot be a fallthrough here: falling through hands the call
    # back to ATen's chunk formula, which rebuilds the outputs as views of the
    # *differentiable* input and then trips PyTorch's "Attempted to make a
    # tensor into a differentiable view" check. Registering the wrapper on both
    # keys keeps the eager path (a plain narrow view) and the differentiating
    # path (ChunkFunction) on the same entry point.
    (
        "chunk",
        chunk,
        None,
        ((AUTOGRAD_DISPATCH_KEY, chunk),),
    ),
    # Autograd fallthrough: the ClampFunction wrapper owns
    # the differentiable path. Without it the device-key override drops ATen's
    # autograd formula and the backward falls back to the native kernel.
    (
        "clamp",
        clamp,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("clamp.Tensor", clamp_tensor),
    ("clamp_", clamp_),
    ("clamp_.Tensor", clamp_tensor_),
    # Autograd fallthrough: the ClampMaxFunction wrapper owns the
    # differentiable path. Without it the device-key override drops ATen's
    # autograd formula and torch.clamp_max() takes the native backward.
    # There is deliberately no "clamp_max_backward" entry: ATen has no
    # aten::clamp_max_backward schema, so there is nothing to register -- the
    # backward kernel is reached only through ClampMaxFunction.
    (
        "clamp_max",
        clamp_max,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("clamp_max_", clamp_max_),
    # Autograd fallthrough: the ClampMinFunction wrapper owns the
    # differentiable path. Without it the device-key override drops ATen's
    # autograd formula and torch.clamp_min() takes the native backward.
    (
        "clamp_min",
        clamp_min,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("clamp_min_", clamp_min_),
    ("clip", clip),
    ("clip_", clip_),
    (
        "clone",
        clone,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("coalesce", coalesce, None, (AUTOGRAD_DISPATCH_KEY,)),
    # Autograd fallthrough: the Col2ImFunction wrapper owns the differentiable
    # path. Without it the device-key override drops ATen's autograd formula
    # and torch.col2im() takes the native backward.
    (
        "col2im",
        col2im,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("col_indices", col_indices, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("col_indices_copy", col_indices_copy, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("col_indices_copy.out", col_indices_copy_out, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("column_stack", column_stack),
    ("column_stack.out", column_stack_out),
    ("combinations", combinations),
    ("concat", concat),
    ("concatenate", concatenate),
    ("conj", conj),
    # Autograd fallthrough: the ConjPhysicalFunction wrapper owns the
    # differentiable path. Without it the device-key override drops ATen's
    # autograd formula and torch.conj_physical() takes the native backward.
    (
        "conj_physical",
        conj_physical,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("conj_physical_", conj_physical_),
    # Autograd fallthrough: the _ConstantPadNdFunction wrapper owns the
    # differentiable path. Without it the device-key override drops ATen's
    # autograd formula and torch.constant_pad_nd() takes the native backward.
    (
        "constant_pad_nd",
        constant_pad_nd,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("conv1d", conv1d),
    ("conv1d.padding", conv1d),
    ("conv2d", conv2d),
    ("conv2d.padding", conv2d),
    ("conv3d", conv3d),
    ("conv3d.padding", conv3d),
    # Only the generic implementation installs ConvDepthwise3DFunction.
    # Forward-only overrides (e.g. GCU400) need ATen's autograd formula.
    (
        "conv_depthwise3d",
        conv_depthwise3d,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if conv_depthwise3d is _generic_conv_depthwise3d
            else ()
        ),
    ),
    ("conv_tbc", conv_tbc),
    ("conv_tbc.out", conv_tbc_out),
    ("conv_tbc_backward", conv_tbc_backward),
    ("conv_transpose1d", conv_transpose1d),
    ("conv_transpose2d.input", conv_transpose2d),
    ("conv_transpose3d.input", conv_transpose3d),
    ("convolution", convolution),
    ("convolution_backward", convolution_backward),
    ("convolution_backward.out", convolution_backward_out),
    ("convolution_backward_overrideable", convolution_backward_overrideable),
    ("convolution_backward_overrideable.out", convolution_backward_overrideable_out),
    ("convolution_overrideable", convolution_overrideable),
    ("convolution_overrideable.out", convolution_overrideable_out),
    ("convolution_overrideable_backward", convolution_overrideable_backward),
    (
        "copy_",
        copy_,
        lambda: _parse_version(torch.__version__) >= _parse_version("2.4"),
    ),
    ("copy_sparse_to_sparse_", copy_sparse_to_sparse_, None, [SPARSE_DISPATCH_KEY]),
    ("copysign.out", copysign_out),
    # Autograd fallthrough: the CopysignFunction wrapper owns the
    # differentiable path. Without it the device-key override drops ATen's
    # autograd formula and torch.copysign() takes the native backward.
    (
        "copysign.Scalar",
        copysign,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "copysign.Tensor",
        copysign,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("copysign_.Tensor", copysign_),
    ("corrcoef", corrcoef),
    *_cos_config,
    ("cos_", cos_),
    # Autograd fallthrough: the CoshFunction wrapper owns the differentiable
    # path. Without it the device-key override drops ATen's autograd formula
    # and the backward falls back to the native kernel instead of ours.
    (
        "cosh",
        cosh,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("cosh.out", cosh_out),
    ("cosh_", cosh_),
    ("cosine_embedding_loss", cosine_embedding_loss),
    ("cosine_similarity", cosine_similarity),
    ("count_nonzero", count_nonzero),
    ("cov", cov),
    ("cross", cross),
    ("cross.out", cross_out),
    ("crow_indices", crow_indices, None, (AUTOGRAD_DISPATCH_KEY,)),
    (
        "crow_indices_copy",
        crow_indices_copy,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    ("ctc_loss.IntList", ctc_loss, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("ctc_loss.Tensor", ctc_loss, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("cudnn_affine_grid_generator", cudnn_affine_grid_generator),
    ("cudnn_affine_grid_generator.out", cudnn_affine_grid_generator_out),
    ("cudnn_affine_grid_generator_backward", cudnn_affine_grid_generator_backward),
    (
        "cudnn_affine_grid_generator_backward.out",
        cudnn_affine_grid_generator_backward_out,
    ),
    ("cudnn_batch_norm", cudnn_batch_norm, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("cudnn_batch_norm.out", cudnn_batch_norm_out),
    ("cudnn_batch_norm_backward", cudnn_batch_norm_backward),
    ("cudnn_convolution", cudnn_convolution),
    ("cudnn_convolution_add_relu", cudnn_convolution_add_relu),
    ("cudnn_convolution_add_relu.out", cudnn_convolution_add_relu_out),
    ("cudnn_convolution_backward", cudnn_convolution_backward),
    ("cudnn_convolution_relu", cudnn_convolution_relu),
    ("cudnn_convolution_relu.out", cudnn_convolution_relu_out),
    # Autograd fallthrough: CudnnConvolutionTranspose owns the differentiable
    # path, so ``backward`` runs the Triton input-gradient kernel instead of
    # ATen's ``CudnnConvolutionTransposeBackward0`` (which routes to cuDNN's
    # convolution_backward). Without this the kernel is reachable only by a
    # direct Python call.
    (
        "cudnn_convolution_transpose",
        cudnn_convolution_transpose,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("cudnn_grid_sampler", cudnn_grid_sampler),
    ("cudnn_grid_sampler.out", cudnn_grid_sampler_out),
    ("cudnn_grid_sampler_backward", cudnn_grid_sampler_backward),
    ("cudnn_grid_sampler_backward.out", cudnn_grid_sampler_backward_out),
    ("cummax", cummax),
    ("cummaxmin_backward", cummaxmin_backward),
    ("cummin", cummin),
    ("cumprod", cumprod),
    ("cumprod_", cumprod_),
    ("cumprod_backward", cumprod_backward),
    ("cumsum", cumsum),
    ("cumsum.out", cumsum_out),
    ("cumsum_", cumsum_),
    ("cumulative_trapezoid.dx", cumulative_trapezoid),
    ("deg2rad", deg2rad),
    ("deg2rad.out", deg2rad_out),
    ("deg2rad_", deg2rad_),
    (
        "dense_dim",
        dense_dim,
        None,
        (SPARSE_DISPATCH_KEY, SPARSE_CSR_DISPATCH_KEY),
    ),
    ("dequantize.self", dequantize, None, (QUANTIZED_DISPATCH_KEY,)),
    ("det", det),
    ("detach_copy", detach_copy),
    ("diag", diag),
    ("diag_embed", diag_embed),
    ("diagflat", diagflat),
    ("diagonal_backward", diagonal_backward),
    ("diagonal_copy", diagonal_copy),
    ("diagonal_scatter", diagonal_scatter),
    ("diff", diff),
    ("digamma", digamma),
    ("digamma_", digamma_),
    ("dim", dim),
    ("dist", dist),
    ("div.out", true_divide_out),
    ("div.Scalar", true_divide),
    ("div.Scalar_mode", div_mode),
    ("div.Tensor", true_divide),
    ("div.Tensor_mode", div_mode),
    ("div_.Scalar", true_divide_),
    ("div_.Scalar_mode", div_mode_),
    ("div_.Tensor", true_divide_),
    ("div_.Tensor_mode", div_mode_),
    ("divide.Scalar", true_divide),
    ("divide.Scalar_mode", div_mode),
    ("divide.Tensor", divide),
    ("divide.Tensor_mode", div_mode),
    ("divide_.Scalar", true_divide_),
    ("divide_.Scalar_mode", div_mode_),
    ("divide_.Tensor", true_divide_),
    ("divide_.Tensor_mode", div_mode_),
    ("dot", dot),
    ("dropout_", dropout_),
    ("dstack", dstack),
    ("elu", elu),
    ("elu_", elu_),
    ("elu_backward", elu_backward),
    ("elu_backward.grad_input", elu_backward_out),
    ("embedding", embedding),
    ("embedding_backward", embedding_backward),
    ("embedding_bag", embedding_bag),
    ("embedding_dense_backward", embedding_dense_backward),
    ("embedding_renorm_", embedding_renorm_),
    ("embedding_sparse_backward", embedding_sparse_backward),
    ("empty_permuted", empty_permuted),
    ("eq.Scalar", eq_scalar),
    ("eq.Tensor", eq),
    ("eq_.Scalar", eq_scalar_),
    ("eq_.Tensor", eq_),
    ("equal", equal),
    ("erf", erf),
    ("erf_", erf_),
    ("erfc", erfc),
    ("erfc_", erfc_),
    ("erfinv", erfinv),
    ("erfinv_", erfinv_),
    ("exp", exp),
    ("exp.out", exp_out),
    ("exp2", exp2),
    ("exp2_", exp2_),
    ("exp_", exp_),
    ("expand_copy", expand_copy),
    ("expm1", expm1),
    ("expm1.out", expm1_out),
    ("expm1_", expm1_),
    ("exponential", exponential),
    ("exponential_", exponential_),
    ("eye", eye),
    ("eye.m", eye_m),
    ("fake_quantize_per_channel_affine", fake_quantize_per_channel_affine),
    (
        "fake_quantize_per_channel_affine_cachemask",
        fake_quantize_per_channel_affine_cachemask,
    ),
    (
        "fake_quantize_per_channel_affine_cachemask.out",
        fake_quantize_per_channel_affine_cachemask_out,
    ),
    (
        "fake_quantize_per_channel_affine_cachemask_backward",
        fake_quantize_per_channel_affine_cachemask_backward,
    ),
    ("fake_quantize_per_tensor_affine", fake_quantize_per_tensor_affine),
    (
        "fake_quantize_per_tensor_affine.tensor_qparams",
        fake_quantize_per_tensor_affine,
    ),
    (
        "fake_quantize_per_tensor_affine_cachemask",
        fake_quantize_per_tensor_affine_cachemask,
    ),
    (
        "fake_quantize_per_tensor_affine_cachemask.out",
        fake_quantize_per_tensor_affine_cachemask_out,
    ),
    (
        "fake_quantize_per_tensor_affine_cachemask_backward",
        fake_quantize_per_tensor_affine_cachemask_backward,
    ),
    ("feature_alpha_dropout", feature_alpha_dropout),
    ("feature_alpha_dropout_", feature_alpha_dropout_),
    ("feature_dropout", feature_dropout),
    ("feature_dropout_", feature_dropout_),
    ("fft_ifftshift", fft_ifftshift),
    ("fft_irfftn", fft_irfftn),
    ("fft_rfft", fft_rfft),
    ("fill.Scalar", fill_scalar),
    ("fill.Scalar_out", fill_scalar_out),
    ("fill.Tensor", fill_tensor),
    ("fill.Tensor_out", fill_tensor_out),
    ("fill_.Scalar", fill_scalar_),
    ("fill_.Tensor", fill_tensor_),
    ("fill_diagonal_", fill_diagonal_),
    ("fix", fix),
    (
        "fix_",
        fix_,
        None,
        (
            # Truncation commutes with negation. Preserve the lazy view
            # instead of materializing it with Neg, unavailable for NPU FP8.
            (
                (torch._C.DispatchKey.Negative.name, torch.library.fallthrough_kernel),
                (AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),
            )
            if vendor_name == "ascend"
            else ()
        ),
    ),
    ("flatten_dense_tensors", flatten_dense_tensors),
    ("flip", flip),
    ("fliplr", fliplr),
    ("flipud", flipud),
    (
        "float_power.Scalar",
        float_power_scalar_tensor,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if vendor_name == "ascend" else (),
    ),
    ("float_power.Scalar_out", float_power_scalar_tensor_out),
    (
        "float_power.Tensor_Scalar",
        float_power_tensor_scalar,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if vendor_name == "ascend" else (),
    ),
    (
        "float_power.Tensor_Scalar_out",
        float_power_tensor_scalar_out,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if vendor_name == "ascend" else (),
    ),
    (
        "float_power.Tensor_Tensor",
        float_power_tensor_tensor,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if vendor_name == "ascend" else (),
    ),
    (
        "float_power.Tensor_Tensor_out",
        float_power_tensor_tensor_out,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if vendor_name == "ascend" else (),
    ),
    ("float_power_.Scalar", float_power_tensor_scalar_),
    ("float_power_.Tensor", float_power_tensor_tensor_),
    ("floor", floor),
    ("floor.out", floor_out),
    ("floor_", floor_),
    ("floor_divide", floor_divide),
    ("floor_divide.Scalar", floor_divide),
    ("floor_divide_.Scalar", floor_divide_),
    ("floor_divide_.Tensor", floor_divide_),
    (
        "fmax",
        fmax,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("fmax.out", fmax_out),
    (
        "fmin",
        fmin,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("fmin.out", fmin_out),
    (
        "fmod.Scalar",
        fmod_scalar,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "fmod.Tensor",
        fmod_tensor,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("fmod_.Scalar", fmod_scalar_),
    ("fmod_.Tensor", fmod_tensor_),
    (
        "frac",
        frac,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("frac_", frac_),
    ("fractional_max_pool2d", fractional_max_pool2d),
    ("fractional_max_pool2d_backward", fractional_max_pool2d_backward),
    ("fractional_max_pool3d", fractional_max_pool3d),
    ("fractional_max_pool3d_backward", fractional_max_pool3d_backward),
    (
        "frexp.Tensor",
        frexp,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("frobenius_norm.dim", frobenius_norm),
    ("full", full),
    ("full_like", full_like),
    ("fused_moving_avg_obs_fake_quant", fused_moving_avg_obs_fake_quant),
    ("gather", gather),
    ("gather_backward", gather_backward),
    ("gcd", gcd),
    ("gcd.out", gcd_out),
    ("gcd_", gcd_),
    ("ge.Scalar", ge_scalar),
    ("ge.Tensor", ge),
    ("ge_.Scalar", ge_scalar_, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("ge_.Tensor", ge_tensor_, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("gelu", gelu),
    ("gelu_", gelu_),
    ("gelu_backward", gelu_backward),
    ("geometric", geometric),
    ("geometric_", geometric_),
    (
        "geqrf",
        geqrf,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("ger", ger),
    ("glu", glu),
    ("glu_backward", glu_backward),
    ("glu_backward_jvp", glu_backward_jvp),
    ("glu_jvp", glu_jvp),
    ("gradient.array", gradient),
    ("gradient.scalararray", gradient),
    ("gradient.scalarint", gradient),
    ("gradient.scalarrayarray", gradient),
    ("gradient.scalarrayint", gradient),
    ("gradient.tensorarray", gradient),
    ("gradient.tensorarrayint", gradient),
    ("greater.Scalar", greater_scalar),
    ("greater.Scalar_out", greater_scalar_out),
    ("greater.Tensor", greater),
    ("greater.Tensor_out", greater_out),
    ("greater_.Scalar", greater_),
    ("greater_.Tensor", greater_),
    ("greater_equal.Scalar", greater_equal_scalar),
    ("greater_equal.Tensor", greater_equal),
    ("greater_equal_.Scalar", greater_equal_scalar_),
    ("greater_equal_.Tensor", greater_equal_tensor_),
    ("grid_sampler", grid_sampler),
    ("grid_sampler_2d", grid_sampler_2d),
    ("grid_sampler_2d_backward", grid_sampler_2d_backward),
    ("grid_sampler_3d", grid_sampler_3d),
    ("grid_sampler_3d_backward", grid_sampler_3d_backward),
    ("gru.data", gru_data),
    ("gru.input", gru),
    ("gru_cell", gru_cell),
    ("gt.Scalar", gt_scalar),
    ("gt.Tensor", gt),
    # Route grad-requiring in-place comparisons through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    ("gt_.Scalar", gt_scalar_, None, (AUTOGRAD_BACKEND_DISPATCH_KEY,)),
    ("gt_.Tensor", gt_tensor_, None, (AUTOGRAD_BACKEND_DISPATCH_KEY,)),
    ("hamming_window", hamming_window),
    ("hamming_window.periodic", hamming_window_periodic),
    ("hamming_window.periodic_alpha", hamming_window_periodic_alpha),
    ("hamming_window.periodic_alpha_beta", hamming_window_periodic_alpha_beta),
    ("hardshrink", hardshrink),
    ("hardshrink.out", hardshrink_out),
    ("hardshrink_backward", hardshrink_backward),
    ("hardshrink_backward.grad_input", hardshrink_backward_grad_input),
    ("hardsigmoid", hardsigmoid),
    ("hardsigmoid.out", hardsigmoid_out),
    ("hardsigmoid_", hardsigmoid_),
    ("hardsigmoid_backward", hardsigmoid_backward),
    ("hardswish", hardswish),
    ("hardswish.out", hardswish_out),
    ("hardswish_", hardswish_),
    ("hardswish_backward", hardswish_backward),
    ("hardtanh", hardtanh),
    ("hardtanh.out", hardtanh_out),
    ("hardtanh_", hardtanh_),
    ("hardtanh_backward", hardtanh_backward),
    ("hash_tensor", hash_tensor),
    ("heaviside", heaviside),
    ("heaviside_", heaviside_),
    ("hinge_embedding_loss", hinge_embedding_loss),
    ("histc", histc),
    ("histogram.bin_ct", histogram_bin_ct),
    ("histogram.bins_tensor", histogram_bins_tensor),
    ("histogramdd", histogramdd, None, ["CompositeImplicitAutograd"]),
    ("hspmm", hspmm, None, ["SparseCUDA"]),
    ("hstack", hstack),
    ("huber_loss", huber_loss),
    ("huber_loss.out", huber_loss_out),
    (
        "hypot",
        hypot,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("hypot.out", hypot_out),
    ("hypot_", hypot_),
    (
        "i0",
        i0,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("i0.out", i0_out),
    ("i0_", i0_),
    (
        "igamma",
        igamma,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("igamma_", igamma_),
    (
        "igammac",
        igammac,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("igammac.out", igammac_out),
    ("igammac_", igammac_),
    (
        "im2col",
        im2col,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("index.Tensor", index),
    (
        "index_add",
        index_add,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("index_add_", index_add_),
    (
        "index_backward",
        index_backward,
        None,
        (AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),
    ),
    (
        "index_copy",
        index_copy,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("index_copy_", index_copy_),
    ("index_fill.int_Scalar", index_fill),
    ("index_fill.int_Tensor", index_fill),
    ("index_fill_.int_Scalar", index_fill_),
    ("index_fill_.int_Tensor", index_fill_),
    ("index_put", index_put),
    ("index_put_", index_put_),
    ("index_reduce", index_reduce),
    ("index_reduce.out", index_reduce_out),
    ("index_reduce_", index_reduce_),
    ("index_select", index_select),
    ("index_select_backward", index_select_backward),
    ("indices", indices, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("indices_copy", indices_copy, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("indices_copy.out", indices_copy_out, None, (AUTOGRAD_DISPATCH_KEY,)),
    (
        "infinitely_differentiable_gelu_backward",
        infinitely_differentiable_gelu_backward,
    ),
    ("inner", inner),
    ("int_repr", int_repr),
    ("int_repr.out", int_repr),
    ("inverse", inverse),
    ("is_nonzero", is_nonzero),
    ("is_same_size", is_same_size),
    ("isclose", isclose),
    ("isfinite", isfinite),
    ("isin.Scalar_Tensor", isin),
    ("isin.Tensor_Scalar", isin),
    ("isin.Tensor_Tensor", isin),
    ("isinf", isinf),
    ("isnan", isnan),
    ("isneginf", isneginf),
    ("isneginf.out", isneginf_out),
    ("isposinf", isposinf),
    ("isreal", isreal),
    ("istft", istft),
    ("kaiser_window", kaiser_window),
    ("kaiser_window.beta", kaiser_window_beta),
    ("kaiser_window.periodic", kaiser_window_periodic),
    ("kl_div", kl_div),
    ("kron", kron),
    (
        "kthvalue",
        kthvalue,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("l1_loss", l1_loss),
    ("lcm", lcm),
    ("lcm_", lcm_),
    ("ldexp.out", ldexp_out),
    (
        "ldexp.Tensor",
        ldexp,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("ldexp_", ldexp_),
    ("le.Scalar", le_scalar),
    ("le.Tensor", le),
    ("le_.Scalar", le_scalar_),
    ("le_.Tensor", le_),
    ("leaky_relu", leaky_relu),
    ("leaky_relu.out", leaky_relu_out),
    ("leaky_relu_", leaky_relu_),
    ("leaky_relu_backward", leaky_relu_backward),
    ("leaky_relu_backward_", leaky_relu_backward_),
    (
        "lerp.Scalar",
        lerp_scalar,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "lerp.Tensor",
        lerp_tensor,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("lerp_.Scalar", lerp_scalar_),
    ("lerp_.Tensor", lerp_tensor_),
    ("less.Scalar", lt_scalar),
    ("less.Tensor", lt),
    ("less_.Scalar", less_scalar_),
    ("less_.Tensor", less_),
    ("less_equal.Scalar", less_equal_scalar),
    ("less_equal.Tensor", less_equal),
    ("less_equal_.Scalar", less_equal_scalar_),
    ("less_equal_.Tensor", less_equal_),
    (
        "lgamma",
        lgamma,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("lgamma_", lgamma_),
    ("lift_fresh_copy", lift_fresh_copy),
    ("linalg__powsum", linalg__powsum),
    ("linalg_cholesky", linalg_cholesky),
    (
        "linalg_cholesky_ex",
        linalg_cholesky_ex,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_cond", linalg_cond),
    ("linalg_cond.p_str", linalg_cond_p_str),
    (
        "linalg_cross",
        linalg_cross,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_cross.out", linalg_cross_out),
    ("linalg_det", linalg_det),
    ("linalg_det.out", linalg_det_out),
    (
        "linalg_eig",
        linalg_eig,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_eigh", linalg_eigh),
    ("linalg_eigvals", linalg_eigvals),
    ("linalg_eigvals.out", linalg_eigvals_out),
    ("linalg_eigvalsh", linalg_eigvalsh),
    ("linalg_eigvalsh.out", linalg_eigvalsh_out),
    (
        "linalg_householder_product",
        linalg_householder_product,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_inv", linalg_inv),
    (
        "linalg_inv_ex",
        linalg_inv_ex,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_ldl_factor", ldl_factor),
    ("linalg_ldl_factor_ex", ldl_factor_ex),
    ("linalg_ldl_solve", linalg_ldl_solve),
    (
        "linalg_lstsq",
        linalg_lstsq,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "linalg_lu",
        linalg_lu,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_lu.out", linalg_lu_out),
    ("linalg_lu_factor", linalg_lu_factor),
    ("linalg_lu_factor.out", linalg_lu_factor_out),
    (
        "linalg_lu_factor_ex",
        linalg_lu_factor_ex,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_lu_factor_ex.out", linalg_lu_factor_ex_out),
    (
        "linalg_lu_solve",
        linalg_lu_solve,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_matmul", linalg_matmul),
    (
        "linalg_matrix_exp",
        linalg_matrix_exp,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_matrix_exp.out", linalg_matrix_exp_out),
    ("linalg_matrix_norm", linalg_matrix_norm),
    ("linalg_matrix_norm.out", linalg_matrix_norm_out),
    ("linalg_matrix_norm.str_ord", linalg_matrix_norm),
    ("linalg_matrix_norm.str_ord_out", linalg_matrix_norm_out),
    ("linalg_matrix_power", linalg_matrix_power),
    ("linalg_matrix_power.out", linalg_matrix_power_out),
    ("linalg_matrix_rank", linalg_matrix_rank_tol),
    ("linalg_matrix_rank.atol_rtol_float", linalg_matrix_rank),
    ("linalg_matrix_rank.atol_rtol_float_out", linalg_matrix_rank_out),
    ("linalg_matrix_rank.atol_rtol_tensor", linalg_matrix_rank),
    ("linalg_matrix_rank.atol_rtol_tensor_out", linalg_matrix_rank_out),
    ("linalg_matrix_rank.out", linalg_matrix_rank_tol_out),
    ("linalg_matrix_rank.out_tol_tensor", linalg_matrix_rank_tol_out),
    ("linalg_matrix_rank.tol_tensor", linalg_matrix_rank_tol),
    (
        "linalg_matrix_sqrth",
        linalg_matrix_sqrth,
        lambda: torch_ge("2.15.0.dev20260627"),
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "linalg_matrix_sqrth.out",
        linalg_matrix_sqrth_out,
        lambda: torch_ge("2.15.0.dev20260627"),
    ),
    ("linalg_multi_dot", linalg_multi_dot),
    ("linalg_multi_dot.out", linalg_multi_dot_out),
    ("linalg_norm", linalg_norm),
    ("linalg_norm.ord_str", linalg_norm),
    (
        "linalg_pinv",
        linalg_pinv,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "linalg_pinv.atol_rtol_float",
        linalg_pinv,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_pinv.atol_rtol_float_out", linalg_pinv_out),
    (
        "linalg_pinv.atol_rtol_tensor",
        linalg_pinv,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_pinv.atol_rtol_tensor_out", linalg_pinv_out),
    (
        "linalg_polar",
        linalg_polar,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_polar.out", linalg_polar_out),
    (
        "linalg_qr",
        linalg_qr,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_qr.out", linalg_qr_out),
    ("linalg_slogdet", linalg_slogdet),
    ("linalg_solve", linalg_solve),
    ("linalg_solve_ex", linalg_solve_ex),
    (
        "linalg_solve_triangular",
        linalg_solve_triangular,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linalg_solve_triangular.out", linalg_solve_triangular_out),
    (
        "linalg_svd",
        linalg_svd,
        None,
        ("Autograd" + backend_info.dispatch_key,) if vendor_name == "ascend" else (),
    ),
    ("linalg_svdvals", linalg_svdvals),
    ("linalg_tensorinv", linalg_tensorinv),
    ("linalg_tensorinv.out", linalg_tensorinv_out),
    ("linalg_tensorsolve", linalg_tensorsolve),
    ("linalg_vander", linalg_vander),
    ("linalg_vecdot", linalg_vecdot),
    ("linalg_vecdot.out", linalg_vecdot_out),
    (
        "linalg_vector_norm",
        linalg_vector_norm,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("linear", linear),
    ("linear_backward", linear_backward),
    ("linspace", linspace),
    (
        "log",
        log,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("log10", log10),
    ("log10.out", log10_out),
    ("log10_", log10_),
    ("log1p", log1p),
    ("log1p.out", log1p_out),
    ("log1p_", log1p_),
    ("log2", log2),
    ("log2_", log2_),
    ("log_", log_),
    (
        "log_normal",
        log_normal,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("log_normal_", log_normal_),
    ("log_sigmoid", log_sigmoid),
    ("log_sigmoid_backward", log_sigmoid_backward),
    ("log_sigmoid_backward.grad_input", log_sigmoid_backward_out),
    (
        "log_sigmoid_forward",
        log_sigmoid_forward,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("logaddexp", logaddexp),
    ("logaddexp.out", logaddexp_out),
    ("logaddexp2", logaddexp2),
    ("logaddexp2.out", logaddexp2_out),
    (
        "logcumsumexp",
        logcumsumexp,
        None,
        ("AutogradCUDA",) if vendor_name == "metax" else (),
    ),
    ("logcumsumexp.out", logcumsumexp_out),
    ("logdet", logdet),
    ("logical_and", logical_and),
    ("logical_and_", logical_and_),
    ("logical_not", logical_not),
    ("logical_not_", logical_not_),
    ("logical_or", logical_or),
    ("logical_or_", logical_or_),
    ("logical_xor", logical_xor),
    ("logical_xor_", logical_xor_),
    ("logit", logit),
    ("logit.out", logit_out),
    ("logit_", logit_),
    ("logit_backward", logit_backward),
    ("logspace", logspace),
    ("logsumexp", logsumexp),
    ("lstm.input", lstm),
    ("lstm_cell", lstm_cell),
    ("lt.Scalar", lt_scalar),
    ("lt.Tensor", lt),
    ("lt_.Scalar", lt_scalar_),
    ("lt_.Tensor", lt_),
    ("lu_solve", lu_solve),
    ("lu_solve.out", lu_solve_out),
    ("lu_unpack", lu_unpack),
    ("lu_unpack.out", lu_unpack_out),
    ("margin_ranking_loss", margin_ranking_loss),
    ("masked_fill.Scalar", masked_fill),
    ("masked_fill.Tensor", masked_fill),
    ("masked_fill_.Scalar", masked_fill_),
    ("masked_fill_.Tensor", masked_fill_),
    ("masked_scatter", masked_scatter),
    ("masked_scatter_", masked_scatter_),
    ("masked_scatter_backward", masked_scatter_backward),
    ("masked_select", masked_select),
    ("masked_select_backward", masked_select_backward),
    ("matmul", matmul),
    ("matmul.out", matmul_out),
    ("matmul_backward", matmul_backward),
    ("matrix_exp", matrix_exp),
    ("matrix_exp_backward", matrix_exp_backward),
    ("matrix_H", matrix_H),
    ("matrix_power", matrix_power),
    ("matrix_power.out", matrix_power_out),
    ("max", max),
    ("max.dim", max_dim),
    ("max_pool1d", max_pool1d),
    ("max_pool1d_with_indices", max_pool1d_with_indices),
    ("max_pool2d_backward", max_pool2d_backward),
    ("max_pool2d_with_indices", max_pool2d_with_indices),
    ("max_pool2d_with_indices_backward", max_pool2d_with_indices_backward),
    (
        "max_pool3d",
        max_pool3d,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("max_pool3d_with_indices", max_pool3d_with_indices),
    ("max_pool3d_with_indices_backward", max_pool3d_with_indices_backward),
    ("max_unpool2d", max_unpool2d),
    ("max_unpool3d", max_unpool3d),
    ("maximum", maximum),
    ("mean", mean),
    ("mean.dim", mean_dim),
    ("median", median),
    ("median.dim", median_dim),
    ("median.dim_values", median_dim_values),
    ("median.out", median_out),
    ("mH", mH),
    ("min", min),
    ("min.dim", min_dim),
    ("minimum", minimum),
    ("miopen_batch_norm", miopen_batch_norm),
    ("miopen_batch_norm_backward", miopen_batch_norm_backward),
    ("mish", mish),
    ("mish_", mish_),
    ("mish_backward", mish_backward),
    ("mkldnn_reorder_conv2d_weight", mkldnn_reorder_conv2d_weight),
    ("mkldnn_reorder_conv2d_weight.out", mkldnn_reorder_conv2d_weight_out),
    ("mkldnn_rnn_layer", mkldnn_rnn_layer),
    ("mm", mm),
    ("mm.out", mm_out),
    ("mode", mode),
    ("moveaxis.int", moveaxis),
    ("moveaxis.intlist", moveaxis),
    ("movedim.int", movedim),
    ("movedim.intlist", movedim),
    ("mse_loss", mse_loss),
    ("mse_loss_backward", mse_loss_backward),
    ("msort", msort),
    ("msort.out", msort_out),
    ("mT", mT),
    ("mul.Scalar", mul),
    (
        "mul.Tensor",
        mul,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if vendor_name == "nvidia"
            else ()
        ),
    ),
    ("mul_.Scalar", mul_),
    ("mul_.Tensor", mul_),
    ("multi_margin_loss", multi_margin_loss),
    ("multi_margin_loss.out", multi_margin_loss_out),
    ("multi_margin_loss_backward", multi_margin_loss_backward),
    (
        "multi_margin_loss_backward.grad_input",
        multi_margin_loss_backward_out,
    ),
    ("multilabel_margin_loss", multilabel_margin_loss),
    ("multilabel_margin_loss.out", multilabel_margin_loss),
    ("multilabel_margin_loss_backward", multilabel_margin_loss_backward),
    (
        "multilabel_margin_loss_forward",
        multilabel_margin_loss_forward,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if vendor_name == "nvidia"
            else ()
        ),
    ),
    ("multinomial", multinomial),
    ("multiply.Scalar", multiply),
    ("multiply.Tensor", multiply),
    ("multiply_.Scalar", multiply_),
    ("multiply_.Tensor", multiply_),
    (
        "mv",
        mv,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if mv is _ops.mv
            else ()
        ),
    ),
    ("mvlgamma", mvlgamma),
    ("mvlgamma_", mvlgamma_),
    (
        "nan_to_num",
        nan_to_num,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if nan_to_num.__module__ == "flag_gems.ops.nan_to_num"
            else ()
        ),
    ),
    ("nan_to_num_", nan_to_num_),
    ("nanmean", nanmean),
    ("nanmean.out", nanmean_out),
    ("nanmedian", nanmedian, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("nanmedian.dim", nanmedian_dim, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("nanmedian.dim_values", nanmedian_dim_values),
    ("nanmedian.out", nanmedian_out),
    ("nanquantile", nanquantile),
    ("nanquantile.out", nanquantile_out),
    ("nanquantile.scalar", nanquantile_scalar),
    ("nanquantile.scalar_out", nanquantile_scalar_out),
    ("nansum", nansum, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("nansum.out", nansum_out),
    ("narrow_copy", narrow_copy, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("native_batch_norm", native_batch_norm),
    ("native_batch_norm_backward", batch_norm_backward),
    ("native_channel_shuffle", native_channel_shuffle),
    ("native_dropout", dropout),
    ("native_dropout_backward", native_dropout_backward),
    ("native_group_norm", native_group_norm),
    ("native_group_norm_backward", group_norm_backward),
    ("native_layer_norm", native_layer_norm),
    ("native_layer_norm_backward", layer_norm_backward),
    ("native_norm", native_norm),
    ("ne.Scalar", ne_scalar),
    ("ne.Tensor", ne),
    (
        "ne_.Scalar",
        ne_scalar_,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if ne_scalar_.__module__ == "flag_gems.ops.ne_"
            else ()
        ),
    ),
    (
        "ne_.Tensor",
        ne_,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if ne_.__module__ == "flag_gems.ops.ne_"
            else ()
        ),
    ),
    ("neg", neg, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("neg_", neg_),
    # Autograd fallthrough: the entry points of unary_autograd record the node
    # themselves. Without it the Autograd key takes the fallback PyTorch keeps for
    # operators without an autograd kernel, which warns in the backward pass. It is
    # on the key of this backend, the only one that has a FlagGems kernel: the
    # generic Autograd key is hit by the tensors of every backend.
    (
        "negative",
        negative,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "negative_",
        negative_,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "nested_to_padded_tensor",
        nested_to_padded_tensor,
        None,
        ["CompositeImplicitAutograd"],
    ),
    ("new_full", new_full),
    ("new_ones", new_ones),
    ("new_zeros", new_zeros),
    ("new_zeros.out", new_zeros_out),
    ("nextafter", nextafter),
    ("nextafter.out", nextafter),
    ("nextafter_", nextafter_),
    ("nll_loss2d", nll_loss2d, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("nll_loss2d_backward", nll_loss2d_backward),
    ("nll_loss2d_forward", nll_loss2d_forward, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("nll_loss_backward", nll_loss_backward),
    ("nll_loss_forward", nll_loss_forward, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("nonzero", nonzero),
    ("nonzero_numpy", nonzero_numpy),
    (
        "nonzero_static",
        nonzero_static,
        lambda: torch_ge("2.1"),
    ),
    ("nonzero_static.out", nonzero_static_out, lambda: torch_ge("2.1")),
    ("norm.Scalar", norm_scalar, None, (f"Autograd{backend_info.dispatch_key}",)),
    (
        "norm.ScalarOpt_dim",
        norm_scalaropt_dim,
        None,
        (f"Autograd{backend_info.dispatch_key}",),
    ),
    ("norm_except_dim", norm_except_dim),
    (
        "normal.float_Tensor",
        normal_float_tensor,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if normal_float_tensor is _ops.normal_float_tensor
            else ()
        ),
    ),
    (
        "normal.Tensor_float",
        normal_tensor_float,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if normal_tensor_float is _ops.normal_tensor_float
            else ()
        ),
    ),
    (
        "normal.Tensor_Tensor",
        normal_tensor_tensor,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if normal_tensor_tensor is _ops.normal_tensor_tensor
            else ()
        ),
    ),
    ("normal_", normal_, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("normal_functional", normal_functional),
    ("not_equal.Scalar", not_equal_scalar),
    ("not_equal.Tensor", not_equal),
    ("nuclear_norm", nuclear_norm),
    ("numpy_T", numpy_T),
    ("one_hot", one_hot),
    ("ones", ones),
    ("ones_like", ones_like),
    ("orgqr", orgqr),
    ("orgqr.out", orgqr_out),
    ("ormqr", ormqr, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("outer", outer),
    ("pad", pad),
    ("pad_sequence", pad_sequence),
    ("pairwise_distance", pairwise_distance),
    ("pdist", pdist),
    ("permute_copy", permute_copy),
    ("pin_memory", pin_memory, None, ["CompositeImplicitAutograd"]),
    ("pinverse", pinverse, None, (AUTOGRAD_DISPATCH_KEY,)),
    (
        "pixel_shuffle",
        pixel_shuffle,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if pixel_shuffle is _ops.pixel_shuffle else (),
    ),
    (
        "pixel_unshuffle",
        pixel_unshuffle,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if pixel_unshuffle is _ops.pixel_unshuffle
            else ()
        ),
    ),
    ("pixel_unshuffle.out", pixel_unshuffle_out),
    ("poisson", poisson, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("poisson_nll_loss", poisson_nll_loss),
    ("polar", polar, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("polygamma", polygamma, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("polygamma.out", polygamma_out),
    (
        "polygamma_",
        polygamma_,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if polygamma_ is _ops.polygamma_ else (),
    ),
    (
        "pow.Scalar",
        pow_scalar,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if pow_scalar is _ops.pow_scalar else (),
    ),
    (
        "pow.Tensor_Scalar",
        pow_tensor_scalar,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if pow_tensor_scalar is _ops.pow_tensor_scalar
            else ()
        ),
    ),
    (
        "pow.Tensor_Tensor",
        pow_tensor_tensor,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if pow_tensor_tensor is _ops.pow_tensor_tensor
            else ()
        ),
    ),
    ("pow_.Scalar", pow_tensor_scalar_),
    ("pow_.Tensor", pow_tensor_tensor_),
    ("prelu", prelu),
    ("prod", prod, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("prod.dim_int", prod_dim, None, (f"Autograd{backend_info.dispatch_key}",)),
    (
        "put",
        put,
        None,
        (
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if put is _ops.put
            else ()
        ),
    ),
    ("put.out", put_out),
    ("put_", put_),
    *_quantile_config,
    ("quantize_per_channel", quantize_per_channel),
    ("quantize_per_channel.out", quantize_per_channel_out),
    ("quantize_per_tensor", quantize_per_tensor),
    ("quantize_per_tensor.out", quantize_per_tensor_out),
    (
        "quantized_batch_norm",
        quantized_batch_norm,
        None,
        QUANTIZED_KEYS,
    ),
    (
        "quantized_batch_norm.out",
        quantized_batch_norm_out,
        None,
        QUANTIZED_KEYS,
    ),
    ("quantized_gru.data", quantized_gru_data),
    ("quantized_gru.input", quantized_gru_input),
    ("quantized_lstm.input", quantized_lstm),
    (
        "quantized_max_pool1d",
        quantized_max_pool1d,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "quantized_max_pool1d.out",
        quantized_max_pool1d_out,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "quantized_max_pool2d",
        quantized_max_pool2d,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "quantized_max_pool2d.out",
        quantized_max_pool2d_out,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "quantized_max_pool3d",
        quantized_max_pool3d,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "quantized_max_pool3d.out",
        quantized_max_pool3d_out,
        None,
        (QUANTIZED_CUDA_DISPATCH_KEY,),
    ),
    (
        "rad2deg",
        rad2deg,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("rad2deg_", rad2deg_),
    ("rand", rand),
    ("rand_like", rand_like),
    ("randint", randint),
    ("randint_like", randint_like),
    ("randn", randn),
    ("randn_like", randn_like),
    (
        "random_",
        random_,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "random_.from",
        random_from_,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "random_.to",
        random_to_,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("randperm", randperm),
    ("range", range),
    ("ravel", ravel),
    (
        "real",
        real,
        None,
        (
            (backend_info.dispatch_key, real_device),
            (CONJUGATE_DISPATCH_KEY, real_conjugate),
            (AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),
        ),
    ),
    (
        "reciprocal",
        reciprocal,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("reciprocal_", reciprocal_),
    ("reflection_pad1d", reflection_pad1d),
    ("reflection_pad1d.out", reflection_pad1d_out),
    ("reflection_pad1d_backward", reflection_pad1d_backward),
    ("reflection_pad2d", reflection_pad2d),
    ("reflection_pad2d.out", reflection_pad2d_out),
    ("reflection_pad2d_backward", reflection_pad2d_backward),
    ("reflection_pad3d", reflection_pad3d),
    ("reflection_pad3d.out", reflection_pad3d),
    ("reflection_pad3d_backward", reflection_pad3d_backward),
    (
        "relu",
        relu,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if relu is _ops.relu
            else ()
        ),
    ),
    # Autograd fallthrough: see negative.
    (
        "relu6",
        relu6,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "relu6_",
        relu6_,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("relu_", relu_),
    (
        "remainder.Scalar",
        remainder,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if remainder is _ops.remainder
            else ()
        ),
    ),
    ("remainder.Scalar_Tensor", remainder),
    (
        "remainder.Tensor",
        remainder,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if remainder is _ops.remainder
            else ()
        ),
    ),
    ("remainder_.Scalar", remainder_),
    ("remainder_.Tensor", remainder_),
    (
        "renorm",
        renorm,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("renorm_", renorm_),
    (
        "repeat",
        repeat,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("repeat_interleave.self_int", repeat_interleave_self_int),
    (
        "repeat_interleave.self_Tensor",
        repeat_interleave_self_tensor,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("repeat_interleave.Tensor", repeat_interleave_tensor),
    ("replication_pad1d", replication_pad1d),
    ("replication_pad1d.out", replication_pad1d_out),
    ("replication_pad1d_backward", replication_pad1d_backward),
    ("replication_pad2d", replication_pad2d),
    ("replication_pad2d.out", replication_pad2d_out),
    ("replication_pad2d_backward", replication_pad2d_backward),
    ("replication_pad2d_backward.grad_input", replication_pad2d_backward_grad_input),
    ("replication_pad3d", replication_pad3d),
    ("replication_pad3d_backward", replication_pad3d_backward),
    # reshape_as is CompositeImplicitAutograd and differentiable. Registering
    # only the backend key drops the AutogradCUDA math kernel and leaves the
    # VariableFallbackKernel in its place, which warns on every backward. A
    # fallthrough hands the node back to torch's own view/autograd logic, so
    # the view branch records ViewBackward and the copy branch records the
    # autograd.Function it already calls.
    (
        "reshape_as",
        reshape_as,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("resize", resize),
    ("resize_", resize_),
    ("resize_as", resize_as),
    ("resize_as_", resize_as_),
    ("resize_as_sparse_", resize_as_sparse_, None, (SPARSE_DISPATCH_KEY,)),
    ("resolve_conj", resolve_conj),
    ("resolve_neg", resolve_neg),
    ("rms_norm", rms_norm),
    ("rnn_relu.input", rnn_relu),
    ("rnn_relu_cell", rnn_relu_cell),
    ("rnn_tanh.data", rnn_tanh_data),
    ("rnn_tanh.input", rnn_tanh),
    ("rnn_tanh_cell", rnn_tanh_cell),
    (
        "roll",
        roll,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "rot90",
        rot90,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if rot90 is _ops.rot90
            else ()
        ),
    ),
    (
        "round",
        round,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("round.out", round_out),
    ("round_", round_),
    ("row_indices_copy", row_indices_copy, None, (SPARSE_CSR_DISPATCH_KEY,)),
    (
        "row_indices_copy.out",
        row_indices_copy_out,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    ("row_stack", row_stack),
    ("row_stack.out", row_stack_out),
    ("rrelu", rrelu),
    ("rrelu_with_noise", rrelu_with_noise),
    ("rrelu_with_noise_", rrelu_with_noise_),
    ("rrelu_with_noise_backward", rrelu_with_noise_backward),
    ("rrelu_with_noise_functional", rrelu_with_noise_functional),
    (
        "rsqrt",
        rsqrt,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("rsqrt_", rsqrt_),
    (
        "rsub.Scalar",
        rsub_scalar,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if rsub_scalar is _ops.rsub_scalar
            else ()
        ),
    ),
    (
        "rsub.Tensor",
        rsub_tensor,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if rsub_tensor is _ops.rsub_tensor
            else ()
        ),
    ),
    ("scalar_tensor", scalar_tensor),
    ("scatter.reduce", scatter),
    (
        "scatter.src",
        scatter,
        None,
        (
            (AUTOGRAD_BACKEND_DISPATCH_KEY,)
            if scatter is _ops.scatter
            or vendor_name == "ascend"
            or scatter.__module__.endswith("gcu300.ops.scatter")
            else ()
        ),
    ),
    ("scatter_.reduce", scatter_),
    ("scatter_.src", scatter_),
    (
        "scatter_add",
        scatter_add,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if scatter_add.__module__ == "flag_gems.ops.scatter_add"
            or scatter_add.__module__.endswith("gcu300.ops.scatter_add")
            else ()
        ),
    ),
    ("scatter_add_", scatter_add_),
    (
        "scatter_reduce.two",
        scatter_reduce,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if scatter_reduce.__module__ == "flag_gems.ops.scatter_reduce"
            or vendor_name == "ascend"
            else ()
        ),
    ),
    ("scatter_reduce.two_out", scatter_reduce_out),
    ("scatter_reduce_.two", scatter_reduce_),
    ("searchsorted.Scalar", searchsorted_scalar),
    ("searchsorted.Scalar_out", searchsorted_scalar_out),
    ("searchsorted.Tensor", searchsorted),
    ("searchsorted.Tensor_out", searchsorted_out),
    ("segment_reduce", segment_reduce),
    ("segment_reduce.out", segment_reduce_out),
    ("select_backward", select_backward),
    ("select_copy.int", select_copy),
    ("select_scatter", select_scatter, None, (f"Autograd{backend_info.dispatch_key}",)),
    # Autograd fallthrough: see negative.
    (
        "selu",
        selu,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    (
        "selu_",
        selu_,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("set_", set_default),
    ("set_.source_Tensor", set_source_tensor),
    ("set_.source_Tensor_storage_offset", set_source_tensor_storage_offset),
    (
        "sgn",
        sgn,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
        + _sgn_dispatch("sgn", sgn),
    ),
    ("sgn.out", sgn_out, None, _sgn_dispatch("sgn.out", sgn_out)),
    ("sgn_", sgn_, None, _sgn_dispatch("sgn_", sgn_)),
    ("sigmoid", sigmoid),
    ("sigmoid_", sigmoid_),
    ("sigmoid_backward", sigmoid_backward),
    ("sign", sign, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("sign.out", sign_out),
    ("sign_", sign_),
    ("signbit", signbit),
    ("signbit.out", signbit_out),
    ("silu", silu, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("silu_", silu_),
    ("silu_backward", silu_backward),
    ("silu_backward.grad_input", silu_backward_out),
    ("sin", sin, None, (AUTOGRAD_BACKEND_DISPATCH_KEY,) if sin is _ops.sin else ()),
    ("sin_", sin_),
    ("sinc", sinc, None, (AUTOGRAD_BACKEND_DISPATCH_KEY,) if sinc is _ops.sinc else ()),
    ("sinc_", sinc_),
    (
        "sinh",
        sinh,
        None,
        (
            (f"Autograd{backend_info.dispatch_key}",)
            if sinh.__module__ == "flag_gems.ops.sinh"
            else ()
        ),
    ),
    ("sinh_", sinh_),
    ("slice_backward", slice_backward),
    ("slice_copy.Tensor", slice_copy),
    ("slice_copy.Tensor_out", slice_copy_out),
    ("slice_scatter", slice_scatter, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("slogdet", slogdet),
    ("slow_conv_dilated2d", slow_conv_dilated2d),
    ("slow_conv_dilated2d.out", slow_conv_dilated2d_out),
    ("slow_conv_dilated3d", slow_conv_dilated3d),
    ("slow_conv_dilated3d.out", slow_conv_dilated3d_out),
    ("slow_conv_transpose2d", slow_conv_transpose2d),
    ("slow_conv_transpose3d", slow_conv_transpose3d),
    ("smm", smm, None, (SPARSE_CUDA_DISPATCH_KEY,)),
    ("smooth_l1_loss", smooth_l1_loss),
    ("smooth_l1_loss.out", smooth_l1_loss_out),
    ("smooth_l1_loss_backward", smooth_l1_loss_backward),
    ("soft_margin_loss", soft_margin_loss),
    ("soft_margin_loss_backward", soft_margin_loss_backward),
    ("softplus", softplus, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("softplus_backward", softplus_backward),
    ("softplus_backward.grad_input", softplus_backward_out),
    ("softshrink", softshrink, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("softshrink.out", softshrink_out),
    ("softshrink_backward", softshrink_backward),
    ("softshrink_backward.grad_input", softshrink_backward_out),
    ("sort", sort, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("sort.stable", sort_stable, None, (f"Autograd{backend_info.dispatch_key}",)),
    ("sparse_bsc_tensor.ccol_row_value", sparse_bsc_tensor),
    ("sparse_bsc_tensor.ccol_row_value_size", sparse_bsc_tensor),
    ("sparse_bsr_tensor.crow_col_value", sparse_bsr_tensor),
    ("sparse_bsr_tensor.crow_col_value_size", sparse_bsr_tensor),
    # Route grad-requiring sparse_compressed_tensor calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "sparse_compressed_tensor.comp_plain_value_size",
        sparse_compressed_tensor,
        None,
        ((f"Autograd{backend_info.dispatch_key}", sparse_compressed_tensor),),
    ),
    ("sparse_coo_tensor.indices", sparse_coo_tensor),
    ("sparse_coo_tensor.indices_size", sparse_coo_tensor),
    ("sparse_csc_tensor.ccol_row_value", sparse_csc_tensor),
    ("sparse_csc_tensor.ccol_row_value_size", sparse_csc_tensor),
    ("sparse_csr_tensor.crow_col_value", sparse_csr_tensor),
    ("sparse_csr_tensor.crow_col_value_size", sparse_csr_tensor),
    (
        "sparse_dim",
        sparse_dim,
        None,
        (SPARSE_DISPATCH_KEY, SPARSE_CSR_DISPATCH_KEY),
    ),
    (
        "sparse_mask",
        sparse_mask,
        None,
        (
            SPARSE_DISPATCH_KEY,
            ("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),
        ),
    ),
    ("sparse_mask.out", sparse_mask_out, None, (SPARSE_DISPATCH_KEY,)),
    ("sparse_resize_", sparse_resize_, None, (SPARSE_DISPATCH_KEY,)),
    ("sparse_resize_and_clear_", sparse_resize_and_clear_, None, [SPARSE_DISPATCH_KEY]),
    (
        "sparse_sampled_addmm",
        sparse_sampled_addmm,
        None,
        (
            SPARSE_CSR_DISPATCH_KEY,
            ("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),
        ),
    ),
    (
        "sparse_sampled_addmm.out",
        sparse_sampled_addmm_out,
        None,
        (SPARSE_CSR_DISPATCH_KEY,),
    ),
    # Route grad-requiring special_airy_ai calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    ("special_airy_ai", special_airy_ai),
    ("special_airy_ai.out", special_airy_ai_out),
    ("special_bessel_j0", special_bessel_j0),
    ("special_bessel_j1", special_bessel_j1),
    ("special_bessel_y0", special_bessel_y0),
    ("special_bessel_y1", special_bessel_y1),
    ("special_chebyshev_polynomial_t", special_chebyshev_polynomial_t),
    ("special_chebyshev_polynomial_t.out", special_chebyshev_polynomial_t_out),
    ("special_chebyshev_polynomial_u", special_chebyshev_polynomial_u),
    ("special_chebyshev_polynomial_u.n_scalar", special_chebyshev_polynomial_u),
    ("special_chebyshev_polynomial_v", special_chebyshev_polynomial_v),
    ("special_chebyshev_polynomial_w", special_chebyshev_polynomial_w),
    ("special_chebyshev_polynomial_w.out", special_chebyshev_polynomial_w_out),
    ("special_digamma", special_digamma),
    (
        "special_entr",
        _ops.special_entr,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_erf", special_erf),
    ("special_erfc", special_erfc),
    (
        "special_erfcx",
        _ops.special_erfcx,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_erfinv", special_erfinv),
    ("special_erfinv.out", special_erfinv_out),
    ("special_erfinv_", special_erfinv_),
    ("special_exp2", special_exp2),
    # Autograd fallthrough: see negative.
    (
        "special_expit",
        special_expit,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_expm1", special_expm1),
    ("special_gammainc", special_gammainc),
    ("special_gammaincc", special_gammaincc),
    ("special_gammaincc.out", igammac_out),
    ("special_gammaln", special_gammaln),
    ("special_gammaln.out", special_gammaln_out),
    ("special_hermite_polynomial_h", special_hermite_polynomial_h),
    ("special_hermite_polynomial_h.n_scalar", special_hermite_polynomial_h),
    ("special_hermite_polynomial_he", special_hermite_polynomial_he),
    ("special_i0", special_i0),
    ("special_i0.out", special_i0_out),
    (
        "special_i0e",
        _ops.special_i0e,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_i0e.out", special_i0e_out),
    (
        "special_i1",
        _ops.special_i1,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_i1.out", special_i1_out),
    ("special_i1e", special_i1e),
    ("special_i1e.out", special_i1e_out),
    ("special_laguerre_polynomial_l", special_laguerre_polynomial_l),
    ("special_laguerre_polynomial_l.n_scalar", special_laguerre_polynomial_l),
    (
        "special_laguerre_polynomial_l.n_scalar_out",
        special_laguerre_polynomial_l_out,
    ),
    ("special_laguerre_polynomial_l.out", special_laguerre_polynomial_l_out),
    ("special_laguerre_polynomial_l.x_scalar", special_laguerre_polynomial_l),
    (
        "special_laguerre_polynomial_l.x_scalar_out",
        special_laguerre_polynomial_l_out,
    ),
    ("special_legendre_polynomial_p", special_legendre_polynomial_p),
    ("special_log1p", special_log1p),
    ("special_log1p.out", special_log1p_out),
    (
        "special_log_ndtr",
        _ops.special_log_ndtr,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_log_softmax", special_log_softmax),
    ("special_logit", special_logit),
    ("special_logit.out", special_logit_out),
    ("special_logsumexp", special_logsumexp),
    ("special_modified_bessel_i0", special_modified_bessel_i0),
    ("special_modified_bessel_i0.out", special_modified_bessel_i0_out),
    ("special_modified_bessel_i1", special_modified_bessel_i1),
    ("special_modified_bessel_i1.out", special_modified_bessel_i1_out),
    ("special_modified_bessel_k0", special_modified_bessel_k0),
    ("special_modified_bessel_k0.out", special_modified_bessel_k0_out),
    ("special_modified_bessel_k1", special_modified_bessel_k1),
    ("special_modified_bessel_k1.out", special_modified_bessel_k1_out),
    ("special_multigammaln", special_multigammaln),
    ("special_ndtr", special_ndtr),
    (
        "special_ndtri",
        _ops.special_ndtri,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("special_psi", special_psi),
    ("special_psi.out", special_psi_out),
    ("special_round", special_round),
    ("special_round.out", special_round_out),
    ("special_scaled_modified_bessel_k0", special_scaled_modified_bessel_k0),
    ("special_scaled_modified_bessel_k0.out", special_scaled_modified_bessel_k0_out),
    ("special_scaled_modified_bessel_k1", special_scaled_modified_bessel_k1),
    ("special_scaled_modified_bessel_k1.out", special_scaled_modified_bessel_k1_out),
    ("special_shifted_chebyshev_polynomial_t", special_shifted_chebyshev_polynomial_t),
    ("special_shifted_chebyshev_polynomial_u", special_shifted_chebyshev_polynomial_u),
    ("special_shifted_chebyshev_polynomial_v", special_shifted_chebyshev_polynomial_v),
    ("special_shifted_chebyshev_polynomial_w", special_shifted_chebyshev_polynomial_w),
    ("special_sinc", special_sinc),
    ("special_softmax", special_softmax),
    ("special_spherical_bessel_j0", special_spherical_bessel_j0),
    # Route grad-requiring special_xlog1py calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "special_xlog1py",
        special_xlog1py,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("special_xlogy", special_xlogy),
    # Route grad-requiring special_zeta calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "special_zeta",
        special_zeta,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("special_zeta.other_scalar", special_zeta_tensor_scalar),
    ("special_zeta.other_scalar_out", special_zeta_tensor_scalar_out),
    ("special_zeta.out", special_zeta_out),
    ("special_zeta.self_scalar", special_zeta_scalar_tensor),
    ("special_zeta.self_scalar_out", special_zeta_scalar_tensor_out),
    ("split_copy.Tensor", split_copy),
    ("split_with_sizes_copy", split_with_sizes_copy),
    # Route grad-requiring sqrt calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "sqrt",
        sqrt,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("sqrt_", sqrt_),
    ("square", square),
    ("square.out", square_out),
    ("square_", square_),
    ("squeeze", squeeze),
    ("squeeze.dim", squeeze),
    ("squeeze.dims", squeeze),
    ("squeeze_", squeeze_),
    ("squeeze_.dim", squeeze__dim),
    ("squeeze_.dims", squeeze__dims),
    ("squeeze_copy", squeeze_copy),
    ("sspaddmm", sspaddmm, None, (SPARSE_DISPATCH_KEY,)),
    ("sspaddmm.out", sspaddmm_out, None, (SPARSE_DISPATCH_KEY,)),
    (
        "stack",
        stack,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    # Route grad-requiring std/std_mean calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "std.correction",
        std,
        None,
        (("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),),
    ),
    (
        "std_mean",
        std_mean,
        lambda: torch_has_aten_overload("std_mean", "default"),
        (("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),),
    ),
    (
        "std_mean.correction",
        std_mean_correction,
        lambda: torch_has_aten_overload("std_mean", "correction"),
        (("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),),
    ),
    (
        "std_mean.correction_names",
        std_mean_correction_names,
        lambda: torch_has_aten_overload("std_mean", "correction_names"),
    ),
    (
        "std_mean.correction_out",
        std_mean_correction_out,
        lambda: torch_has_aten_overload("std_mean", "correction_out"),
    ),
    (
        "std_mean.dim",
        std_mean_dim,
        lambda: torch_has_aten_overload("std_mean", "dim"),
        (("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),),
    ),
    (
        "std_mean.names_dim",
        std_mean_names_dim,
        lambda: torch_has_aten_overload("std_mean", "names_dim"),
    ),
    ("stft", stft, None, ("Autograd" + backend_info.dispatch_key,)),
    (
        "stft.center",
        stft_center,
        None,
        ("Autograd" + backend_info.dispatch_key,),
    ),
    # The backend-scoped Autograd fallthrough lets _Sub own differentiation
    # instead of dispatching to ATen's generated native SubBackward node.
    (
        "sub.Tensor",
        sub,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("sub_.Tensor", sub_),
    ("subtract.Tensor", subtract),
    ("subtract_.Tensor", subtract_),
    # Route grad-requiring sum calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "sum",
        sum,
        None,
        (("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),),
    ),
    (
        "sum.dim_IntList",
        sum_dim,
        None,
        (("Autograd" + backend_info.dispatch_key, torch.library.fallthrough_kernel),),
    ),
    ("sum.IntList_out", sum_dim_out),
    ("sum.out", sum_out),
    ("sum_to_size", sum_to_size),
    ("svd", svd),
    ("swapaxes", swapaxes),
    ("swapaxes_", swapaxes_),
    ("swapdims", swapdims),
    ("swapdims_", swapdims_),
    ("sym_size.int", sym_size_int),
    ("t_copy", t_copy),
    ("t_copy.out", t_copy_out),
    # Route grad-requiring take calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "take",
        take,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("take.out", take_out),
    ("take_along_dim", take_along_dim),
    ("take_along_dim.out", take_along_dim_out),
    # Route grad-requiring tan calls through the FlagGems wrappers:
    # ATen's native Autograd kernel would otherwise bypass their custom Function.
    (
        "tan",
        tan,
        None,
        ((f"Autograd{backend_info.dispatch_key}", torch.library.fallthrough_kernel),),
    ),
    ("tan_", tan_),
    # Route grad-requiring tanh calls through the FlagGems wrapper; ATen's
    # native Autograd kernel would otherwise bypass the custom Function.
    (
        "tanh",
        tanh,
        None,
        ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("tanh_", tanh_),
    ("tanh_backward", tanh_backward),
    ("tensordot", tensordot),
    ("tensordot.out", tensordot_out),
    ("thnn_conv2d", thnn_conv2d),
    ("threshold", threshold),
    ("threshold_", threshold_),
    ("threshold_backward", threshold_backward),
    ("threshold_backward_", threshold_backward_),
    ("tile", tile),
    ("to_dense_backward", to_dense_backward, None, ["CompositeImplicitAutograd"]),
    ("topk", topk),
    ("trace", trace),
    ("trace_backward", trace_backward),
    ("transpose_", transpose_),
    ("transpose_copy.int", transpose_copy),
    ("trapezoid.dx", trapz),
    ("trapezoid.x", trapezoid_x),
    ("trapz.dx", trapz),
    # Autograd fallthrough: ``TriangularSolveFunction`` owns the differentiable
    # path and runs the Triton backward kernels. ``aten::triangular_solve`` is
    # CompositeExplicitAutograd, so overriding only the device key would leave
    # the composite decomposition's ``TriangularSolveBackward0`` node in charge
    # (or, worse, drop the derivative entirely).
    (
        "triangular_solve",
        triangular_solve,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("triangular_solve.X", triangular_solve_out),
    # Bind the implementation that owns TrilFunction so the registrar can
    # drop its fallthrough when a forward-only backend replaces it.
    (
        "tril",
        _ops.tril,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("tril.out", tril_out),
    ("tril_", tril_),
    ("tril_indices", tril_indices),
    ("triplet_margin_loss", triplet_margin_loss),
    # Only the generic triu uses TriuFunction. Forward-only backend
    # overrides need ATen's native autograd formula.
    (
        "triu",
        triu,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if triu is _ops.triu
            else ()
        ),
    ),
    ("triu_", triu_),
    ("triu_indices", triu_indices),
    ("true_divide.out", true_divide_out),
    ("true_divide.Scalar", true_divide),
    ("true_divide.Tensor", true_divide_tensor),
    ("true_divide_.Scalar", true_divide_),
    ("true_divide_.Tensor", true_divide_tensor_),
    # Autograd fallthrough: the _TruncFunction wrapper in
    # ``flag_gems.ops.trunc_`` owns the differentiable path and calls
    # ``flag_gems.trunc_backward``. There is deliberately no "trunc_backward"
    # entry: ATen has no ``aten::trunc_backward`` schema, so the backward
    # kernel is reached only through _TruncFunction.backward.
    (
        "trunc",
        trunc,
        None,
        ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),),
    ),
    ("trunc_", trunc_),
    ("unbind_copy.int", unbind_copy),
    ("unflatten_dense_tensors", unflatten_dense_tensors),
    ("unfold_backward", unfold_backward),
    ("unfold_copy", unfold_copy),
    ("uniform", uniform),
    # Only the generic uniform_ owns the in-place checks, version bump and
    # _UniformInplace.backward. Forward-only overrides need ATen's autograd.
    (
        "uniform_",
        uniform_,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if uniform_ is _ops.uniform_ else (),
    ),
    ("unique_consecutive", unique_consecutive),
    ("unique_dim", unique_dim),
    ("unique_dim_consecutive", unique_dim_consecutive),
    ("upsample_bicubic2d", upsample_bicubic2d),
    ("upsample_bicubic2d_backward", upsample_bicubic2d_backward),
    ("upsample_bicubic2d_backward.grad_input", upsample_bicubic2d_backward_grad_input),
    ("upsample_bilinear2d", upsample_bilinear2d),
    ("upsample_bilinear2d_backward", upsample_bilinear2d_backward),
    (
        "upsample_bilinear2d_backward.grad_input",
        upsample_bilinear2d_backward_grad_input,
    ),
    ("upsample_linear1d", upsample_linear1d),
    ("upsample_linear1d_backward", upsample_linear1d_backward),
    ("upsample_nearest1d", upsample_nearest1d),
    ("upsample_nearest1d_backward", upsample_nearest1d_backward),
    (
        "upsample_nearest1d_backward.grad_input",
        upsample_nearest1d_backward_grad_input,
    ),
    ("upsample_nearest2d", upsample_nearest2d),
    ("upsample_nearest2d_backward", upsample_nearest2d_backward),
    ("upsample_nearest2d_backward.grad_input", upsample_nearest2d_backward_grad_input),
    ("upsample_nearest3d", upsample_nearest3d),
    ("upsample_nearest3d_backward", upsample_nearest3d_backward),
    (
        "upsample_nearest3d_backward.grad_input",
        upsample_nearest3d_backward_grad_input,
    ),
    ("upsample_trilinear3d", upsample_trilinear3d),
    ("upsample_trilinear3d_backward", upsample_trilinear3d_backward),
    ("value_selecting_reduction_backward", value_selecting_reduction_backward),
    # Autograd-key override: ``aten::values`` on a sparse COO tensor is a
    # differentiable view whose ATen backward is the C++ ``ValuesBackward0``.
    # ``values_coo`` replaces it and routes the VJP to
    # ``flag_gems.values_backward``. The key must be Autograd (not the device
    # key): ``ADInplaceOrView`` runs first and would reject an output that
    # already carries autograd metadata. There is deliberately no
    # "values_backward" entry: ATen has no ``aten::values_backward`` schema, so
    # the backward kernel is reached only through ``_ValuesFunction.backward``.
    ("values", values_coo, _can_register_values_coo, (AUTOGRAD_BACKEND_DISPATCH_KEY,)),
    ("values_copy", values_copy, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("values_copy.out", values_copy_out, None, (AUTOGRAD_DISPATCH_KEY,)),
    ("vander", vander),
    ("var", var),
    ("var.correction", var_correction),
    ("var.dim", var_dim),
    # Providers that attach VarMeanFunction own the precision-preserving
    # backward. Forward-only overrides retain ATen's autograd formula.
    (
        "var_mean.correction",
        var_mean,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if getattr(var_mean, "attaches_autograd", False)
            else ()
        ),
    ),
    # Only the generic vdot builds VdotFunction. Forward-only backend
    # overrides need ATen's autograd formula.
    (
        "vdot",
        vdot,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if vdot is _ops.vdot
            else ()
        ),
    ),
    ("view_as_complex_copy", view_as_complex_copy),
    ("view_as_real_copy", view_as_real_copy),
    ("view_copy", view_copy),
    ("vstack", vstack),
    # Only the generic implementation supplies WhereFunction.backward.
    # Forward-only backend overrides need ATen's native autograd formula.
    (
        "where.self",
        where_self,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if where_self is _ops.where_self
            else ()
        ),
    ),
    ("where.self_out", where_self_out),
    ("xlogy.OutScalar_Other", xlogy_tensor_scalar_out),
    ("xlogy.OutScalar_Self", xlogy_scalar_tensor_out),
    ("xlogy.OutTensor", xlogy_out),
    ("xlogy.Scalar_Other", xlogy_tensor_scalar),
    ("xlogy.Scalar_Self", xlogy_scalar_tensor),
    # Only the generic forward installs XlogyFunction. Forward-only backend
    # overrides still need ATen's autograd kernel.
    (
        "xlogy.Tensor",
        xlogy,
        None,
        (
            ((AUTOGRAD_BACKEND_DISPATCH_KEY, torch.library.fallthrough_kernel),)
            if xlogy is _ops.xlogy
            else ()
        ),
    ),
    ("xlogy_.Scalar_Other", xlogy_tensor_scalar_),
    ("xlogy_.Tensor", xlogy_),
    ("zero", zero),
    ("zero.out", zero_out),
    # Only the generic zero_ handles leaf checks, versioning and backward.
    # Forward-only backend overrides need ATen's native autograd wrapper.
    # The backend-specific Autograd key must hold a real implementation rather
    # than a fallthrough: with a fallthrough, ``ADInplaceOrView`` runs first and
    # (a) zeroes the tensor before the leaf guard can reject the call and
    # (b) bumps the version counter a second time on top of
    # ``ZeroFunction.mark_dirty``. ``zero_`` performs the guard before writing
    # and owns the single bump itself. Same wiring as ``gt_``/``ge_``.
    # There is deliberately no "zero_backward" entry: ATen has no
    # ``aten::zero_backward`` schema, so the backward kernel is reached only
    # through ZeroFunction.backward.
    (
        "zero_",
        zero_,
        None,
        (AUTOGRAD_BACKEND_DISPATCH_KEY,) if zero_ is _ops.zero_ else (),
    ),
    ("zeros", zeros),
    ("zeros_like", zeros_like),
)

# aten's torch.empty returns uninitialized memory, whereas FlagGems' empty
# zero-fills. Registering it is only needed on AMD, where the uninitialized
# path made test_empty flaky; gate it to the AMD backend so other vendors do
# not pay an extra zero-fill kernel on every torch.empty under use_gems.
if vendor_name == "amd":
    _FULL_CONFIG = _FULL_CONFIG + (("empty.memory_format", empty),)

# aten::round.decimals, aten::round.decimals_out, and aten::round_.decimals
# default to ATen's composite scaling in the input dtype, which overflows
# float16 and saturates XPU's native round for large magnitudes (Issue #8305).
# Kunlunxin's round / round_out / round_ already scale in float32.
if vendor_name == "kunlunxin":
    _FULL_CONFIG = _FULL_CONFIG + (
        (
            "round.decimals",
            round,
            None,
            ((AUTOGRAD_DISPATCH_KEY, torch.library.fallthrough_kernel),),
        ),
        ("round.decimals_out", round_out),
        ("round_.decimals", round_),
    )

# Cache mapping from function name -> list of _FULL_CONFIG entries for quick lookup
FULL_CONFIG_BY_FUNC = {}
for _item in _FULL_CONFIG:
    if not _item or len(_item) < 2:
        continue
    fn = _item[1]
    func_name = fn.__name__ if hasattr(fn, "__name__") else str(fn)
    FULL_CONFIG_BY_FUNC.setdefault(func_name, []).append(_item)

# Friendly names for only_enable(include=[...]) when the registered impl is *.out
for _alias, _target in (
    ("_philox_normal_", _philox_normal_),
    ("softmax", "softmax_out"),
    ("softmax_backward", "softmax_backward_out"),
    ("log_softmax", "log_softmax_out"),
    ("log_softmax_backward", "log_softmax_backward_out"),
    ("rrelu_", rrelu_),
):
    if _target in FULL_CONFIG_BY_FUNC:
        FULL_CONFIG_BY_FUNC.setdefault(_alias, []).extend(FULL_CONFIG_BY_FUNC[_target])


def enable(
    lib=aten_lib,
    unused=None,
    registrar=registrar,
    record=False,
    once=False,
    path=None,
):
    """Register all FlagGems ops except those explicitly excluded.

    Args:
        lib: torch.library.Library instance to register into. Defaults to the
            global `aten_lib` (IMPL mode).
        unused: Which ops to skip. Supported forms:
            - list/tuple/set of function names (e.g., ["masked_fill", "mul"]).
            - str path to a YAML file ending with .yml/.yaml containing an
              `exclude:` list.
            - "default" or None: auto-load vendor/arch-specific
              runtime/backend/_<vendor>/[<arch>/]enable_configs.yaml if present.
        registrar: Registrar class; defaults to `Register`.
        record: Whether to enable FlagGems logging.
        once: When True, log only once.
        path: Optional log output path when recording.

    Notes:
        - If the exclude list/YAML resolves to empty, all ops are registered.
    """
    global current_work_registrar
    exclude_ops = resolve_user_setting(unused, "exclude")
    current_work_registrar = registrar(
        _FULL_CONFIG,
        user_include_ops=[],
        user_exclude_ops=exclude_ops,
        cpp_patched_ops=list(set(aten_patch_list)),
        lib=lib,
    )
    setup_flaggems_logging(path=path, record=record, once=once)


def only_enable(
    lib=aten_lib,
    include=None,
    registrar=registrar,
    record=False,
    once=False,
    path=None,
):
    """Register only the specified FlagGems ops and skip the rest.

    Args:
        lib: torch.library.Library instance to register into. Defaults to the
            global `aten_lib` (IMPL mode).
        include: Which ops to register. Supported forms:
            - list/tuple/set of function names (e.g., ["rms_norm", "softmax"]).
            - str path to a YAML file ending with .yml/.yaml (expects a list or
              an `include:` key).
            - "default" or None: auto-load vendor/arch-specific
                runtime/backend/_<vendor>/[<arch>/]only_enable_configs.yaml if present.
        registrar: Registrar class; defaults to `Register`.
        record: Whether to enable FlagGems logging.
        once: When True, log only once.
        path: Optional log output path when recording.

    Classic usage:
        - Only register a few ops:
            only_enable(include=["rms_norm", "softmax"])
        - Use vendor default YAML:
            only_enable(include="default")  # or include=None
        - Use a custom YAML:
            only_enable(include="/path/to/only_enable.yaml")

    Notes:
        - If the include list/YAML resolves to empty or none of the names match
          known ops, the function warns and returns without registering.
    """
    include_ops = resolve_user_setting(include, "include")
    # ATen builds gt_backward_ through the two gt_ forward overloads.
    if "gt_backward_" in include_ops:
        forwards = ("gt_scalar_", "gt_tensor_")
        include_ops = [name for name in include_ops if name != "gt_backward_"]
        include_ops.extend(name for name in forwards if name not in include_ops)
    if not include_ops:
        warnings.warn(
            "only_enable failed: No include entries resolved from list or yaml."
        )
        return

    global current_work_registrar
    current_work_registrar = registrar(
        _FULL_CONFIG,
        user_include_ops=include_ops,
        user_exclude_ops=[],
        cpp_patched_ops=list(set(aten_patch_list)),
        full_config_by_func=FULL_CONFIG_BY_FUNC,
        lib=lib,
    )
    setup_flaggems_logging(path=path, record=record, once=once)


class use_gems:
    """
    The 'include' parameter has higher priority than 'exclude'.
    When 'include' is not None, use_gems will not process 'exclude'.

    ATen registration and the is_same_size Dynamo handler are process-wide.
    Do not overlap use_gems scopes in different threads. Same-thread nesting
    can temporarily exclude is_same_size and restores the outer trace rule.
    """

    def __init__(self, exclude=None, include=None, record=False, once=False, path=None):
        self.lib = torch.library.Library("aten", "IMPL")
        self.exclude = exclude if isinstance(exclude, (list, tuple, set, str)) else []
        self.include = include if isinstance(include, (list, tuple, set, str)) else []
        self.registrar = GeneralOpRegistrar
        self.record = record
        self.once = once
        self.path = path

    def __enter__(self):
        if self.include:
            only_enable(
                lib=self.lib,
                include=self.include,
                registrar=self.registrar,
                record=self.record,
                once=self.once,
                path=self.path,
            )
        else:
            enable(
                lib=self.lib,
                unused=self.exclude,
                registrar=self.registrar,
                record=self.record,
                once=self.once,
                path=self.path,
            )
        registrar = current_work_registrar
        enabled = (
            registrar is not None
            and registrar.lib is self.lib
            and "is_same_size" in registrar.get_all_keys()
        )
        self._is_same_size_scope = _scope_is_same_size_rule(enabled)
        self._is_same_size_scope.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        global current_work_registrar
        self._is_same_size_scope.__exit__(exc_type, exc_val, exc_tb)
        if torch.__version__ >= "2.5":
            self.lib._destroy()
        del self.lib
        del self.exclude
        del self.include
        del self.registrar
        # Reset to None instead of `del`: the module-level name must keep
        # existing, otherwise `flag_gems.current_work_registrar` raises
        # AttributeError after the first use_gems() exit. Callers and backends
        # only check `is not None`, and tests save/restore this attribute
        # around only_enable(), which requires it to stay readable.
        current_work_registrar = None
        if self.record:
            teardown_flaggems_logging()

    @property
    def experimental_ops(self):
        import flag_gems.experimental_ops

        return flag_gems.experimental_ops


def __getattr__(name):
    # Deprecated operators that are imported lazily (see flag_gems.deprecated).
    if name in _deprecated._LAZY_EXPORTS:
        value = _deprecated._resolve_lazy(name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def all_registered_ops():
    return current_work_registrar.get_all_ops()


def all_registered_keys():
    return current_work_registrar.get_all_keys()


__all__ = [
    "all_registered_keys",
    "all_registered_ops",
    "enable",
    "flagtune",
    "geqrf_backward",
    "linalg_det_backward",
    "linalg_eigh_backward",
    "linalg_solve_ex_backward",
    "linalg_svd_backward",
    "log10_backward",
    "log1p_backward",
    "log2_backward",
    "log_softmax_backward",
    "logaddexp2_backward",
    "logaddexp_backward",
    "logcumsumexp_backward",
    "logsumexp_backward",
    "lu_unpack_backward",
    "max_backward",
    "max_pool3d_backward",
    "max_unpool2d_backward",
    "max_unpool3d_backward",
    "maximum_backward",
    "mean_backward",
    "median_backward",
    "min_backward",
    "minimum_backward",
    "mm_backward",
    "mode_backward",
    "native_batch_norm_legit_backward",
    "native_batch_norm_legit_no_training_backward",
    "nested_from_padded_backward",
    "nested_from_padded_tensor_backward",
    "nested_tensor_from_mask_backward",
    "only_enable",
    "pdist_backward",
    "slow_conv2d_forward_backward",
    "softmax_backward",
    "sparse_addmm_backward",
    "sparse_coo_tensor_with_dims_and_tensors_backward",
    "sparse_log_softmax_backward",
    "sparse_log_softmax_backward_data",
    "sparse_sparse_matmul_backward",
    "standard_gamma_backward",
    "use_gems",
]
