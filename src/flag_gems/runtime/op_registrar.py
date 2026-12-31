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

import warnings

import torch

from . import backend, common, error
from .backend.device_finder import DeviceDetector

# Preserve include/exclude selections made before overloads had their own names.
OVERLOAD_PARENTS = {
    "_softmax": "softmax",
    "mul.Scalar": "mul",
    "div.Scalar_mode": "div_mode",
    "div.Tensor_mode": "div_mode",
    "div_.Scalar_mode": "div_mode_",
    "div_.Tensor_mode": "div_mode_",
}


class GeneralOpRegistrar:
    def __init__(
        self,
        config,
        user_include_ops=None,
        user_exclude_ops=None,
        cpp_patched_ops=None,
        lib=None,
        full_config_by_func=None,
    ):
        self.device = DeviceDetector()

        # lib is a instance of torch.library.Library
        # Some inference chips may not support the backward implementation of operators
        self.lib = lib

        # reg_key like 'CUDA'
        self.reg_key = self.device.dispatch_key
        self.all_ops = []
        self.all_keys = []
        if self.device.vendor == common.vendors.CAMBRICON:
            # TODO: Cambricon specific, to avoid op deadlock question in libtuner.
            # Should remove this in the future.
            self.torch_ops_map = {}

        # optional mapping func_name -> list of config entries
        self.full_config_by_func = full_config_by_func
        self.cpp_patched_ops = set(cpp_patched_ops or [])

        if user_include_ops:
            self.include_ops = list(user_include_ops or [])
            self.exclude_ops = []
            self.config = config
            self.extract_include_config()
            # Use the filtered include config to avoid registering all ops.
            self.config = self.include_config
            self.for_each()
        else:
            self.vendor_unused_ops_list = self.get_vendor_unused_op()
            self.exclude_ops = (
                list(user_exclude_ops or []) + self.vendor_unused_ops_list
            )
            self.config = config
            self.config_filter()
            self.for_each()

    def extract_include_config(self):
        # Simple fast path: if we have a full_config_by_func mapping, iterate
        # over the requested function names and collect matching config items.
        self.include_config = []

        if self.full_config_by_func:
            seen = set()
            for name in self.include_ops:
                for config_item in self.full_config_by_func.get(name, []):
                    op_name, func = config_item[0], config_item[1]
                    # respect optional condition functions
                    if not self._config_enabled(config_item):
                        continue
                    if op_name in self.cpp_patched_ops or op_name in seen:
                        continue
                    seen.add(op_name)
                    self.include_config.append(self._normalized_config(config_item))
        else:
            # fallback: scan provided config and match by func name or op name
            for config_item in self.config:
                op_name, func = config_item[0], config_item[1]
                func_name = func.__name__ if hasattr(func, "__name__") else str(func)
                if (
                    func_name not in self.include_ops
                    and op_name not in self.include_ops
                    and OVERLOAD_PARENTS.get(op_name) not in self.include_ops
                ):
                    continue
                if not self._config_enabled(config_item):
                    continue
                if op_name in self.cpp_patched_ops:
                    continue
                self.include_config.append(self._normalized_config(config_item))

        if not self.include_config:
            warnings.warn(
                "only_enable failed: No op to register. Check if include is correct."
            )
            return

    @staticmethod
    def _config_enabled(item):
        condition_func = item[2] if len(item) > 2 else None
        return condition_func is None or bool(condition_func())

    @staticmethod
    def _extra_dispatch_keys(item):
        return tuple(item[3]) if len(item) > 3 else ()

    @staticmethod
    def _is_generic_autograd_fallthrough(dispatch_spec):
        # ``(dispatch_key, fallthrough_kernel)`` on an Autograd key replaces
        # ATen's own backward formula for that operator.
        return (
            isinstance(dispatch_spec, tuple)
            and len(dispatch_spec) == 2
            and dispatch_spec[1] is torch.library.fallthrough_kernel
            and str(dispatch_spec[0]).startswith(torch._C.DispatchKey.Autograd.name)
        )

    def _normalized_config(self, item):
        key, fn = item[0], item[1]
        resolved = self._resolve_live_override(key, fn)
        extra = self._extra_dispatch_keys(item)
        # An Autograd fallthrough belongs to the implementation that declared
        # it (an ``autograd.Function`` wrapper builds the node itself). When a
        # backend override replaces that implementation with a forward-only
        # one, the formula is gone and the call returns a tensor with no
        # ``grad_fn`` -- gradients silently disappear. A plain backend Autograd
        # key would also register the replacement in place of ATen's formula.
        # Drop both while keeping any explicit per-key implementations.
        if (
            getattr(fn, "attaches_autograd", False)
            and not getattr(resolved, "attaches_autograd", False)
            and resolved is not fn
        ):
            extra = tuple(
                spec
                for spec in extra
                if spec != f"Autograd{self.reg_key}"
                and not self._is_generic_autograd_fallthrough(spec)
            )
        return (key, resolved, extra)

    def _resolve_live_override(self, key, fn):
        # Config entries capture a function reference at import time. If that
        # op has since been overridden on the flag_gems module (e.g. via
        # DynamicOpOverride), prefer the live attribute so registration picks
        # up the override instead of the stale reference.
        #
        # The dispatch key alone is ambiguous for naming purposes: several
        # overloads of one op (e.g. "_softmax" and "_softmax.out") share a
        # dispatch-key prefix but are bound to distinct functions (_softmax
        # vs. softmax_out). To avoid colliding those onto the same module
        # attribute, look the key up in the authoritative _FULL_CONFIG to
        # find its originally-bound function, and resolve by *that*
        # function's own __name__.
        import sys

        module = sys.modules.get("flag_gems")
        if module is None:
            return fn

        has_full_config = self._module_has_full_config(module)
        original_func = self._original_func_for_key(module, key)

        if original_func is None and has_full_config:
            # _FULL_CONFIG is the authoritative source of registrable ops. If
            # it exists on the module but doesn't contain this key, the key
            # was never a real registration to begin with -- registering (or
            # overriding) it is not permitted.
            raise ValueError(
                f"Key '{key}' was not found in flag_gems._FULL_CONFIG; "
                "refusing to register/override an op that doesn't exist."
            )

        func_name = getattr(original_func, "__name__", None) if original_func else None

        if not func_name or func_name == "<lambda>":
            # No _FULL_CONFIG on the module at all (e.g. a synthetic config
            # passed directly, as in unit tests), so there's nothing
            # authoritative to check the key against. Fall back to deriving
            # a name from the key itself; this is only reached when there is
            # no _FULL_CONFIG to disambiguate against in the first place, so
            # the overload-collision risk above doesn't apply here.
            original_func = fn
            func_name = key.split(".", 1)[0]
            if func_name.startswith("_") and not func_name.startswith("__"):
                func_name = func_name[1:]

        current = getattr(module, func_name, None)
        if current is not None and current is not original_func:
            return current
        return fn

    @staticmethod
    def _module_has_full_config(module):
        return getattr(module, "_FULL_CONFIG", None) is not None

    def _original_func_for_key(self, module, key):
        key_to_func = getattr(self, "_full_config_key_to_func", None)
        if key_to_func is None:
            key_to_func = {}
            for entry in getattr(module, "_FULL_CONFIG", None) or ():
                if len(entry) >= 2:
                    key_to_func.setdefault(entry[0], entry[1])
            self._full_config_key_to_func = key_to_func
        return key_to_func.get(key)

    def config_filter(self):
        self.config = [
            self._normalized_config(item)
            for item in self.config
            if self._config_enabled(item)
            and not {
                item[0],
                item[0].split(".", 1)[0],
                item[1].__name__,
                OVERLOAD_PARENTS.get(item[0]),
            }.intersection(self.exclude_ops)
            and item[0] not in self.cpp_patched_ops
        ]

    def get_vendor_unused_op(self):
        return backend.get_unused_ops(self.device.vendor_name)

    def _resolve_dispatch_impls(self, fn, extra_dispatch_keys):
        """Resolve legacy dispatch keys and per-key implementation pairs.

        A plain dispatch key keeps the existing behavior and reuses ``fn``.
        A ``(dispatch_key, impl)`` pair selects a dedicated implementation for
        that key.  A pair targeting the current device key replaces the
        default device implementation instead of registering it twice.
        """
        device_fn = fn
        device_overridden = False
        dispatch_impls = []

        for dispatch_spec in extra_dispatch_keys:
            if isinstance(dispatch_spec, tuple):
                if len(dispatch_spec) != 2:
                    raise ValueError(
                        "Dispatch implementation must be a "
                        "(dispatch_key, implementation) pair."
                    )
                dispatch_key, dispatch_fn = dispatch_spec
            else:
                dispatch_key, dispatch_fn = dispatch_spec, fn

            if dispatch_key == self.reg_key:
                if device_overridden:
                    raise ValueError(
                        f"Duplicate device implementation for {self.reg_key}."
                    )
                device_fn = dispatch_fn
                device_overridden = True
            else:
                dispatch_impls.append((dispatch_key, dispatch_fn))

        return device_fn, dispatch_impls

    def register_impl(self, key, fn, extra_dispatch_keys=()):
        if self.lib is None:
            raise ValueError("Library instance is not provided.")
        device_key = self.reg_key
        device_fn, dispatch_impls = self._resolve_dispatch_impls(
            fn, extra_dispatch_keys
        )
        self.all_ops.append(fn.__name__)
        self.all_keys.append(key)
        if self.device.vendor == common.vendors.CAMBRICON:
            import torch

            try:
                self.torch_ops_map["aten::" + key] = torch.library.get_kernel(
                    "aten::" + key, device_key
                )
            except Exception:
                pass

        if self.device.vendor in (
            common.vendors.ASCEND,
            common.vendors.CAMBRICON,
        ):
            # A native installer must use this Library so that scoped
            # registrations are removed together on context exit.
            install = None
            if self.device.vendor == common.vendors.ASCEND:
                install = getattr(device_fn, "_register_ascend_impl", None)
            if install is None or not install(self.lib, key, device_key):
                try:
                    self.lib.impl(key, device_fn, device_key, allow_override=True)
                except TypeError:
                    # Older torch versions don't support allow_override
                    self.lib.impl(key, device_fn, device_key)
        else:
            try:
                self.lib.impl(key, device_fn, device_key)
            except RuntimeError as err:
                # The Kunlunxin vendor torch ships a persistent Python shim
                # only for aten::cudnn_batch_norm (which its torch lacks);
                # use_gems()/only_enable() must still be able to take it over
                # while the context is active.  Other registrations keep the
                # normal duplicate-kernel error.
                if (
                    key == "cudnn_batch_norm"
                    and self.device.vendor == common.vendors.KUNLUNXIN
                    and "already a kernel registered from python" in str(err)
                ):
                    self.lib.impl(key, device_fn, device_key, allow_override=True)
                else:
                    raise

        for dispatch_key, dispatch_fn in dispatch_impls:
            self.lib.impl(key, dispatch_fn, dispatch_key)
            if key == "_foreach_copy_" and dispatch_key == "Functionalize":
                from ._foreach_copy_compile import install_foreach_copy_compile_rule

                install_foreach_copy_compile_rule()

        if key == "new_zeros.out":
            from flag_gems.runtime.new_zeros_fake import register_new_zeros_out_fake

            register_new_zeros_out_fake(self.lib)

        if (
            key
            in (
                "scatter.src",
                "scatter.reduce",
                "scatter_.src",
                "scatter_.reduce",
                "scatter_add",
                "scatter_add_",
            )
            and self.device.vendor == common.vendors.KUNLUNXIN
        ):
            self._register_kunlun_scatter_views(key, dispatch_impls)

        if (
            key in self._COMPLEX_REDUCTIONS
            and self.device.vendor == common.vendors.KUNLUNXIN
        ):
            self._register_kunlun_reduction_views(key)
        if (
            key in ("masked_scatter", "masked_scatter_")
            and self.device.vendor == common.vendors.KUNLUNXIN
        ):
            self._register_kunlun_masked_scatter_views(key)

    def _register_kunlun_masked_scatter_views(self, key):
        get_kernel = getattr(torch.library, "get_kernel", None)
        if get_kernel is None:
            warnings.warn(
                "KunlunXin masked_scatter view routing requires torch.library.get_kernel; "
                "using native Negative dispatch."
            )
            return

        op = getattr(torch.ops.aten, key).default
        native = get_kernel(op, "Negative")
        negative = torch._C.DispatchKey.Negative
        device = self.device.name

        def dispatch(keys, inp, mask, source):
            # XPU's native Negative fallback can copy physical bytes and
            # drop the sign before dispatch. Our kernels consume these bits.
            # The registration is global, so preserve all other boxed calls.
            if (
                inp.device.type == device
                and mask.device == source.device == inp.device
                and inp.layout == mask.layout == source.layout == torch.strided
                and not inp.is_complex()
                and not source.is_complex()
            ):
                return op.redispatch(keys.remove(negative), inp, mask, source)
            return native.call_boxed(keys, inp, mask, source)

        self.lib.impl(key, dispatch, "Negative", with_keyset=True)

    _COMPLEX_REDUCTIONS = {
        "sum",
        "sum.dim_IntList",
        "sum.out",
        "sum.IntList_out",
        "mean",
        "mean.dim",
        "prod",
        "prod.dim_int",
    }

    def _register_kunlun_reduction_views(self, key):
        get_kernel = getattr(torch.library, "get_kernel", None)
        if get_kernel is None:
            warnings.warn(
                "KunlunXin complex view routing requires torch.library.get_kernel; "
                "using the native math-bit fallback."
            )
            return

        name, _, overload = key.partition(".")
        op = getattr(getattr(torch.ops.aten, name), overload or "default")
        device = self.device.name
        negative = torch._C.DispatchKey.Negative
        conjugate = torch._C.DispatchKey.Conjugate

        def handler(native):
            def dispatch(keys, inp, *args, **kwargs):
                # Math-bit registrations are global, including other devices
                # and real reductions. Keep their original boxed paths.
                out = kwargs.get("out")
                dtype = kwargs.get("dtype")
                if (
                    inp.device.type == device
                    and inp.layout == torch.strided
                    and (
                        out is None
                        or (out.device == inp.device and out.layout == torch.strided)
                    )
                    and (
                        inp.is_complex()
                        or (out is not None and out.is_complex())
                        or (dtype is not None and dtype.is_complex)
                    )
                ):
                    # complex_reduction consumes lazy input/output flags itself.
                    # The native fallbacks can first clone/copy the view.
                    return op.redispatch(
                        keys.remove(negative).remove(conjugate), inp, *args, **kwargs
                    )
                return native.call_boxed(keys, inp, *args, **kwargs)

            return dispatch

        # Capture both original handlers before installing either override.
        # Own the overrides in the same Library as the device entry.
        bits = ("Negative", "Conjugate")
        native_handlers = [(bit, get_kernel(op, bit)) for bit in bits]
        for bit, native in native_handlers:
            self.lib.impl(key, handler(native), bit, with_keyset=True)

    def _register_kunlun_scatter_views(self, key, dispatch_impls):
        get_kernel = getattr(torch.library, "get_kernel", None)
        if get_kernel is None:
            warnings.warn(
                "KunlunXin scatter view routing requires torch.library.get_kernel; "
                "using native Negative dispatch."
            )
            return
        name, _, overload = key.partition(".")
        op = getattr(getattr(torch.ops.aten, name), overload or "default")
        native = get_kernel(op, "Negative")
        negative = torch._C.DispatchKey.Negative
        device = self.device.name

        def dispatch(keys, inp, dim, index, src, **kwargs):
            # XPU's native Negative fallback can strip the sign while copying
            # storage. The scatter kernels already consume the logical values.
            # Negative is global, so keep native dispatch for all other inputs.
            if (
                inp.device.type == device
                and index.device == src.device == inp.device
                and inp.layout == index.layout == src.layout == torch.strided
                and not inp.is_complex()
                and not src.is_complex()
            ):
                return op.redispatch(
                    keys.remove(negative), inp, dim, index, src, **kwargs
                )
            return native.call_boxed(keys, inp, dim, index, src, **kwargs)

        self.lib.impl(key, dispatch, "Negative", with_keyset=True)

        if key not in ("scatter.src", "scatter_add"):
            return
        grad_key = f"Autograd{self.reg_key}"
        if any(k == grad_key for k, _ in dispatch_impls):
            return
        autograd = get_kernel(op, grad_key)

        class LogicalGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, grad):
                from flag_gems.ops.resolve_neg import resolve_neg

                return resolve_neg(grad)

            @staticmethod
            def backward(ctx, grad):
                # Materializing the logical values is an identity on gradients.
                return grad

        def materialize(grad):
            if grad.is_neg() and not grad.is_complex():
                return LogicalGradient.apply(grad)

        def with_grad(keys, inp, dim, index, src):
            # Native scatter backward passes the incoming gradient to gather
            # and scatter.value. XPU drops its negative bit in those calls.
            # Keep both the native graph and the selected forward kernel.
            out = autograd.call_boxed(keys, inp, dim, index, src)
            if out.requires_grad and not out.is_complex():
                out.register_hook(materialize)
            return out

        self.lib.impl(key, with_grad, grad_key, with_keyset=True)

    def for_each(self):
        for key, func, extra_dispatch_keys in self.config:
            try:
                self.register_impl(key, func, extra_dispatch_keys)
            except Exception as e:
                error.register_error(e)

    def get_all_ops(self):
        return self.all_ops

    def get_all_keys(self):
        return self.all_keys

    def get_unused_ops(self):
        return self.exclude_ops

    def get_vendor_name(self):
        return self.device.vendor_name

    def get_current_device(self):
        return self.device.name
