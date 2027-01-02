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

import torch
import torch_lpu  # noqa: F401
import triton
import triton.language as tl

from flag_gems.runtime.backend.backend_utils import VendorDescriptor


@triton.jit
def _evas_fallback_sinh(x):
    return 0.5 * (tl.exp(x) - tl.exp(-x))


@triton.jit
def _evas_fallback_cosh(x):
    return 0.5 * (tl.exp(x) + tl.exp(-x))


@triton.jit
def _evas_fallback_hypot(x, y):
    ax = tl.abs(x)
    ay = tl.abs(y)
    mx = tl.maximum(ax, ay)
    mn = tl.minimum(ax, ay)
    r = tl.where(mx > 0.0, mn / mx, 0.0)
    return mx * tl.sqrt(1.0 + r * r)


@triton.jit
def _evas_fallback_fast_dividef(x, y):
    return x / y


@triton.jit
def _evas_fallback_fast_expf(x):
    return tl.exp(x)


@triton.jit
def _evas_fallback_log1p(x):
    u = 1.0 + x
    return tl.where(u == 1.0, x, tl.log(u) * (x / (u - 1.0)))


@triton.jit
def _evas_fallback_mul_rn(x, y):
    return x * y


@triton.jit
def _evas_fallback_signbit(x):
    return (tl.cast(x, tl.float32).to(tl.uint32, bitcast=True) >> 31) != 0


@triton.jit
def _evas_fallback_atanh(x):
    xf = tl.cast(x, tl.float32)
    ax = tl.abs(xf)
    mag = 0.5 * _evas_fallback_log1p((2.0 * ax) / (1.0 - ax))
    signed = tl.where(xf < 0.0, -mag, mag)
    inf_val = tl.where(xf < 0.0, float("-inf"), float("inf"))
    res = tl.where(ax < 1.0, signed, tl.where(ax == 1.0, inf_val, float("nan")))
    return tl.where(ax == 0.0, xf, res)


def _ensure_evas_libdevice_compat():
    try:
        from triton.language.extra.evas import libdevice as _evas_libdevice
    except ImportError:
        return
    fallbacks = {
        "atanh": _evas_fallback_atanh,
        "sinh": _evas_fallback_sinh,
        "cosh": _evas_fallback_cosh,
        "hypot": _evas_fallback_hypot,
        "fast_dividef": _evas_fallback_fast_dividef,
        "fast_expf": _evas_fallback_fast_expf,
        "log1p": _evas_fallback_log1p,
        "mul_rn": _evas_fallback_mul_rn,
        "signbit": _evas_fallback_signbit,
    }
    for name, fn in fallbacks.items():
        if not hasattr(_evas_libdevice, name):
            setattr(_evas_libdevice, name, fn)


_ensure_evas_libdevice_compat()

vendor_info = VendorDescriptor(
    vendor_name="evas",
    device_name="lpu",
    device_query_cmd="ev-smi",
    dispatch_key="PrivateUse1",
    triton_extra_name="evas",
    fp64_enabled=False,
    int64_enabled=False,
    complex_enabled=False,
)

_NATIVE_COPY_OVERRIDE_AVAILABLE = hasattr(torch.library, "get_kernel") and hasattr(
    torch, "float8_e8m0fnu"
)

CUSTOMIZED_UNUSED_OPS = (
    *(() if _NATIVE_COPY_OVERRIDE_AVAILABLE else ("to_copy",)),
    "view_copy",
    *(() if _NATIVE_COPY_OVERRIDE_AVAILABLE else ("copy_",)),
    "lift_fresh",
    "lift_fresh_copy",
)

# Match native high-priority overrides and preserve gradients for composite
# aliases whose PrivateUse1 implementations call device kernels directly.
_DIVISION_ALIAS_KEYS = (
    "true_divide.Scalar",
    "true_divide.Tensor",
    "true_divide.out",
    "true_divide_.Scalar",
    "true_divide_.Tensor",
)

CUSTOMIZED_AUTOGRAD_OPS = (
    *_DIVISION_ALIAS_KEYS,
    "one_hot",
    "argsort",
    "quantile.scalar",
    "quantile.out",
    "quantile.scalar_out",
    "scaled_dot_product_attention",
    "isclose",
    "concatenate",
    "hstack",
    "vstack",
    "concatenate.out",
    "hstack.out",
    "vstack.out",
    "var",
    "var.dim",
    "std",
    "std.dim",
    "var_mean",
    "var_mean.dim",
)

CUSTOMIZED_EXTRA_OPS = (
    "scaled_dot_product_attention",
    *(("copy",) if _NATIVE_COPY_OVERRIDE_AVAILABLE else ()),
)


def _evas_extra_config_entries():
    from . import ops

    return tuple((name, getattr(ops, name)) for name in CUSTOMIZED_EXTRA_OPS) + (
        ("concatenate.out", ops.concatenate_out),
        ("stack.out", ops.stack_out),
        ("hstack.out", ops.hstack_out),
        ("vstack.out", ops.vstack_out),
        ("std", ops.std_default),
        ("std.dim", ops.std_dim),
        ("var_mean", ops.var_mean_default),
        ("var_mean.dim", ops.var_mean_dim),
        ("cummax.out", ops.cummax_out),
        ("cummin.out", ops.cummin_out),
        ("quantile.scalar", ops.quantile),
        ("quantile.out", ops.quantile_out),
        ("quantile.scalar_out", ops.quantile_out),
        ("true_divide.Scalar", ops.true_divide_alias),
        ("true_divide.Tensor", ops.true_divide_alias),
        ("true_divide.out", ops.true_divide_alias_out),
        ("true_divide_.Scalar", ops.true_divide_alias_),
        ("true_divide_.Tensor", ops.true_divide_alias_),
    )


def _install_autograd_dispatch_patch():
    from flag_gems.runtime.op_registrar import GeneralOpRegistrar

    if getattr(GeneralOpRegistrar, "_evas_autograd_dispatch_patched", False):
        return

    original_register_impl = GeneralOpRegistrar.register_impl
    autograd_key = torch._C.DispatchKey.AutogradPrivateUse1.name
    autograd_ops = frozenset(CUSTOMIZED_AUTOGRAD_OPS)

    def register_impl(self, key, fn, extra_dispatch_keys=()):
        if self.device.vendor_name != vendor_info.vendor_name:
            return original_register_impl(self, key, fn, extra_dispatch_keys)
        if key in autograd_ops and autograd_key not in extra_dispatch_keys:
            extra_dispatch_keys = (*extra_dispatch_keys, autograd_key)
        if self.lib is None:
            raise ValueError("Library instance is not provided.")
        device_key = self.reg_key
        device_fn, dispatch_impls = self._resolve_dispatch_impls(
            fn, extra_dispatch_keys
        )
        self.all_ops.append(fn.__name__)
        self.all_keys.append(key)
        try:
            self.torch_ops_map["aten::" + key] = torch.library.get_kernel(
                "aten::" + key, device_key
            )
        except Exception:
            pass
        try:
            self.lib.impl(key, device_fn, device_key, allow_override=True)
        except TypeError:
            self.lib.impl(key, device_fn, device_key)
        for dispatch_key, dispatch_fn in dispatch_impls:
            try:
                self.lib.impl(key, dispatch_fn, dispatch_key, allow_override=True)
            except TypeError:
                self.lib.impl(key, dispatch_fn, dispatch_key)

    GeneralOpRegistrar.register_impl = register_impl
    GeneralOpRegistrar._evas_autograd_dispatch_patched = True
    GeneralOpRegistrar._evas_original_register_impl = original_register_impl


def _install_register_config_patch():
    from flag_gems.runtime.op_registrar import GeneralOpRegistrar

    if getattr(GeneralOpRegistrar, "_evas_config_patched", False):
        return

    original_init = GeneralOpRegistrar.__init__
    original_resolve = GeneralOpRegistrar._resolve_live_override

    def _resolve_live_override(self, key, fn):
        if self.device.vendor_name == vendor_info.vendor_name:
            evas_extra_keys = getattr(self, "_evas_extra_keys", None)
            if evas_extra_keys is not None and key in evas_extra_keys:
                return fn
        return original_resolve(self, key, fn)

    def __init__(
        self,
        config,
        user_include_ops=None,
        user_exclude_ops=None,
        cpp_patched_ops=None,
        lib=None,
        full_config_by_func=None,
    ):
        from flag_gems.runtime.backend.device_finder import DeviceDetector

        if DeviceDetector().vendor_name == vendor_info.vendor_name:
            extra_entries = _evas_extra_config_entries()
            self._evas_extra_keys = frozenset(item[0] for item in extra_entries)
            aliases = {
                item[0]: item
                for item in extra_entries
                if item[0] in _DIVISION_ALIAS_KEYS
            }
            config = tuple(aliases.get(item[0], item) for item in config)
            existing_keys = {item[0] for item in config}
            config = tuple(config) + tuple(
                item for item in extra_entries if item[0] not in existing_keys
            )

            if full_config_by_func is not None:
                full_config_by_func = {
                    name: [aliases.get(item[0], item) for item in items]
                    for name, items in full_config_by_func.items()
                }
                for item in extra_entries:
                    fn = item[1]
                    func_name = getattr(fn, "__name__", str(fn))
                    entries = full_config_by_func.setdefault(func_name, [])
                    if item not in entries:
                        entries.append(item)

        return original_init(
            self,
            config,
            user_include_ops=user_include_ops,
            user_exclude_ops=user_exclude_ops,
            cpp_patched_ops=cpp_patched_ops,
            lib=lib,
            full_config_by_func=full_config_by_func,
        )

    GeneralOpRegistrar.__init__ = __init__
    GeneralOpRegistrar._resolve_live_override = _resolve_live_override
    GeneralOpRegistrar._evas_config_patched = True
    GeneralOpRegistrar._evas_original_init = original_init


def _install_configs_loader_copy_patch():
    from flag_gems.runtime.configs_loader import TunedConfigLoader

    if getattr(TunedConfigLoader, "_evas_copy_patched", False):
        return

    original_get_tuned_config = TunedConfigLoader.get_tuned_config

    def get_tuned_config(self, op_name):
        configs = original_get_tuned_config(self, op_name)
        return list(configs) if isinstance(configs, list) else configs

    TunedConfigLoader.get_tuned_config = get_tuned_config
    TunedConfigLoader._evas_copy_patched = True


from .utils.readonly_data import (  # noqa: E402
    ReadonlyDataCache,
    prepare_for_kernel,
    prepared_replicas,
    recover_pending_copies,
)

_install_autograd_dispatch_patch()
_install_register_config_patch()
_install_configs_loader_copy_patch()

__all__ = [
    "vendor_info",
    "CUSTOMIZED_UNUSED_OPS",
    "ReadonlyDataCache",
    "prepare_for_kernel",
    "prepared_replicas",
    "recover_pending_copies",
]
