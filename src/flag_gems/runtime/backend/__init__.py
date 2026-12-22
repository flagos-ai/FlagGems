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

import ast
import functools
import importlib
import inspect
import os
import sys
from pathlib import Path

from ..common import vendors
from . import backend_utils
from .backend_utils import BackendEventBase


class BackendState:
    """Singleton class to manage backend state variables."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.vendor_module = None
        self.device_name = None
        self.torch_device_object = None
        self.torch_device_fn_device = None
        self.tl_extra_backend_module = None
        self.ops_module = None
        self.fused_module = None
        self.heuristic_config_module = None
        self.vendor_extra_lib_imported = False
        self.device_fn_cache = {}
        self.customized_ops = None

    def is_available(self):
        return True

    def get_ops(self, vendor=None):
        """Provide a unified interface for the upper layer"""
        return get_customized_ops(vendor)

    def get_declared_names(self):
        return backend_utils.declared_exports(self.ops_module, self.fused_module)


# Global singleton instance
_state = BackendState()


class TritonVersionEvent(BackendEventBase):
    _instance = None
    has_version_spec = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, version=None):
        self.has_version_spec = False
        self.version = version if version is not None else self.get_version()
        self.dir = self.get_version_spec_dir()
        if self.dir and Path(self.dir).exists():
            self.module = self.get_version_spec_module()
            self.has_version_spec = True

    def is_available(self):
        return self.has_version_spec

    def get_version_spec_dir(self, path=None):
        dir_name = f"triton_{self.version}"
        backend_path = Path(path or _state.vendor_module.__path__[0])
        backend_path = backend_path.parent if backend_path.is_file() else backend_path
        excluded = ("ops", "deprecated")
        return {
            p.name: str(p)
            for p in backend_path.iterdir()
            if p.is_dir() and p.name not in excluded and not p.name.startswith("_")
        }.get(dir_name, None)

    def get_functions_from_module(self, module):
        return inspect.getmembers(module, inspect.isfunction) if module else []

    def get_version_spec_module(self):
        module_name = f"triton_{self.version}"
        path_dir = os.path.dirname(self.dir)
        sys.path.insert(0, str(path_dir))
        version_module = importlib.import_module(module_name)
        sys.path.remove(str(path_dir))
        return version_module

    def get_ops(self, *args, **kwargs):
        return self.get_version_ops()

    def get_version_ops(self):
        pass

    def get_version(self):
        try:
            import triton
        except ImportError:
            return None
        return triton.__version__


class BackendArchEvent(BackendEventBase):
    has_arch: bool = False
    _instance = None
    _initialized: bool = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, backend=None):
        if BackendArchEvent._initialized:
            return
        BackendArchEvent._initialized = True
        self.backend = backend
        self.error_msgs = []
        self._declared_names = set()
        self.arch = self.get_arch()
        if self.has_arch:
            self.supported_archs = self._get_supported_archs()
            # current_arch_path is like FlagGems/src/flag_gems/runtime/backend/_nvidia/hopper
            self.current_arch_path = self.supported_archs.get(self.arch)
            self.arch_module = self.get_arch_module()
            self.autotune_configs = self.get_autotune_configs()
            self.heuristics_configs = self.get_heuristics_configs()

    def is_available(self):
        return self.has_arch

    def get_functions_from_module(self, module):
        return inspect.getmembers(module, inspect.isfunction) if module else []

    def get_heuristics_configs(self):
        try:
            heuristic_module = self.arch_module
        except Exception:  # noqa E722
            sys.path.insert(0, str(self.current_arch_path))
            heuristic_module = importlib.import_module("heuristics_config_utils")
            sys.path.remove(str(self.current_arch_path))
        return getattr(heuristic_module, "HEURISTICS_CONFIGS", None)

    def get_autotune_configs(self):
        path = self.current_arch_path
        return backend_utils.get_tune_config(file_path=path)

    def get_arch(self, device=0):
        if not hasattr(_state.vendor_module, "ARCH_MAP"):
            return
        arch_map = _state.vendor_module.ARCH_MAP
        # A vendor whose devices cannot be told apart by the generic rules
        # below may own the lookup by exposing ``get_arch_key``: it returns the
        # ``ARCH_MAP`` key for the current device, or None when the device is
        # not one it specializes.
        arch_detector = getattr(_state.vendor_module, "get_arch_key", None)
        if arch_detector is not None:
            arch_key = arch_detector(_state.torch_device_object, device)
            if arch_key in arch_map:
                self.has_arch = True
                return arch_map[arch_key]
            return
        arch_string = os.environ.get("ARCH", "")
        # Candidate keys ordered from the most to the least specific. The last
        # one is the major version alone, so a map that lists whole families
        # keeps matching the same devices it did before.
        keys = []
        if arch_string:
            keys.append(arch_string.split("_")[-1][0])
        else:
            try:
                if not _state.torch_device_object.is_available():
                    return False
                props = _state.torch_device_object.get_device_properties(device)
                # AMD reports the exact target here, sometimes with feature
                # suffixes such as "gfx942:sramecc+:xnack-". Other vendors do
                # not expose this attribute at all.
                gcn_arch = (getattr(props, "gcnArchName", "") or "").strip()
                if gcn_arch:
                    keys.append(gcn_arch.split(":")[0])
                keys.append(f"{props.major}.{props.minor}")
                keys.append(str(props.major))
            except Exception:
                self.has_arch = False

        for key in keys:
            if key in arch_map:
                self.has_arch = True
                return arch_map[key]
        print(
            "[INFO] : FlagGems Unsupported GPU arch "
            f"{arch_string or (keys[0] if keys else 'unknown')} specialization"
        )

    def _get_supported_archs(self, path=None):
        path = Path(path or _state.vendor_module.__path__[0])
        path = path.parent if path.is_file() else path
        excluded = ("ops", "deprecated")
        return {
            p.name: str(p)
            for p in path.iterdir()
            if p.is_dir() and p.name not in excluded and not p.name.startswith("_")
        }

    def get_supported_archs(self):
        return list(self.supported_archs.keys())

    def get_arch_module(self):
        """Load backend.<arch>"""
        path_dir = os.path.dirname(self.current_arch_path)
        sys.path.insert(0, str(path_dir))
        current_arch_module = importlib.import_module(self.arch)
        sys.path.remove(str(path_dir))
        return current_arch_module

    def get_ops(self, *args, **kwargs):
        """Provide a unified interface for the upper layer"""
        return self.get_arch_ops()

    def get_arch_ops(self):
        arch_specialized_ops = []
        sys.path.append(self.current_arch_path)
        ops_module = getattr(self.arch_module, "ops", None)
        try:
            if ops_module is None:
                ops_module = importlib.import_module(f"{self.arch}.ops")
        except Exception:
            try:
                sys.path.append(self.current_arch_path)
                ops_module = importlib.import_module(f"{self.arch}.ops")
                arch_specialized_ops.extend(self.get_functions_from_module(ops_module))
            except Exception as err_msg:
                self.error_msgs.append(err_msg)

        if ops_module is not None:
            arch_specialized_ops.extend(self.get_functions_from_module(ops_module))

        # Operators migrated to flag_gems.deprecated keep their arch-specific
        # overrides in <arch>/deprecated (optional).
        deprecated_module = self._import_arch_deprecated_module()
        if deprecated_module is not None:
            arch_specialized_ops.extend(
                self.get_functions_from_module(deprecated_module)
            )

        self._declared_names = backend_utils.declared_exports(
            ops_module, deprecated_module
        )
        return arch_specialized_ops

    def get_declared_names(self):
        return self._declared_names

    def _import_arch_deprecated_module(self):
        module_name = f"{self.arch}.deprecated"
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as err:
            if err.name in (module_name, self.arch):
                return None
            self.error_msgs.append(err)
        except Exception as err:
            self.error_msgs.append(err)
        return None


class SpecOpRegistrar:
    def __init__(self, registry, vendor=None):
        self._globals = registry
        self.vendor = vendor

    def apply(self, vendor=None):
        vendor = vendor or self.vendor
        spec_events = self._get_specific_events()
        for event in spec_events:
            if not event.is_available():
                continue
            operators = event.get_ops(vendor)
            declared = event.get_declared_names()
            for fn_name, fn in operators:
                # A backend may override what flag_gems already exports, or add
                # the names it declares in __all__. Any other function it
                # imports is internal and must not become flag_gems.<name>.
                if fn_name in self._globals or fn_name in declared:
                    self._globals[fn_name] = fn

    def _get_specific_events(self):
        return (_state, BackendArchEvent(), TritonVersionEvent())


def _import_module_safe(module_name, vendor_name, module_type):
    """Helper to import a module with proper error handling."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        print(
            f"[Note] No specialized {module_type} operators were found for "
            f"the {vendor_name}, generic {module_type} operators will be used by default."
        )
    except Exception as e:
        raise RuntimeError(f"Failed to import vendor extra lib: {e}")


def import_vendor_extra_lib(vendor_name=None):
    if _state.vendor_extra_lib_imported:
        return
    _state.ops_module = _import_module_safe(
        f"_{vendor_name}.ops", vendor_name, "common"
    )
    _state.fused_module = _import_module_safe(
        f"_{vendor_name}.deprecated", vendor_name, "deprecated"
    )
    _state.vendor_extra_lib_imported = True


def get_codegen_result(code, result_key):
    parsed_ast = ast.parse(code)
    compiled_code = compile(parsed_ast, filename="<ast>", mode="exec")
    try:
        exec(compiled_code, globals())
    except Exception as e:
        raise e
    return globals()[result_key]


@functools.lru_cache(maxsize=32)
def gen_torch_tensor_attr_res(tensor, attr_name):
    _state.device_name = _state.device_name or get_vendor_info().device_name
    code = f"""
import torch
res = {tensor}.{attr_name}
    """
    return get_codegen_result(code, "res")


def set_tl_extra_backend_module(vendor_name=None):
    vendor_info = get_vendor_info(vendor_name)
    _state.device_name = _state.device_name or vendor_info.device_name
    extra_name = vendor_info.triton_extra_name or _state.device_name
    module_str = f"triton.language.extra.{extra_name}.libdevice"
    _state.tl_extra_backend_module = importlib.import_module(module_str)


def get_tl_extra_backend_module():
    return _state.tl_extra_backend_module


def set_torch_backend_device_fn(vendor_name=None):
    _state.device_name = _state.device_name or get_vendor_info(vendor_name).device_name
    module_str = f"torch.backends.{_state.device_name}"
    if _state.device_name in (
        "musa",
        "aipu",
        "npu",
        "txda",
        "raisa",
        "ptpu",
        "gcu",
        "ifwa",
        "lpu",
    ):
        _state.torch_device_fn_device = None
    else:
        _state.torch_device_fn_device = importlib.import_module(module_str)


def get_torch_backend_device_fn():
    return _state.torch_device_fn_device


def gen_torch_device_object(vendor_name=None):
    if _state.torch_device_object is not None:
        return _state.torch_device_object
    _state.device_name = _state.device_name or get_vendor_info(vendor_name).device_name
    if _state.device_name == "npu":
        from .device_finder import get_torch_fl_ascend_device

        torch_device_object = get_torch_fl_ascend_device()
        if torch_device_object is not None:
            _state.torch_device_object = torch_device_object
            return torch_device_object

    code = f"""
import torch
fn = torch.{_state.device_name}
"""
    _state.torch_device_object = get_codegen_result(code, "fn")

    # SPACEMIT CPU backend needs special device guard handling
    if vendor_name == "spacemit":
        backends_module = importlib.import_module("flag_gems.runtime.backend._spacemit")
        setattr(
            _state.torch_device_object,
            "_DeviceGuard",
            getattr(backends_module, "_DeviceGuard"),
        )
        setattr(
            _state.torch_device_object,
            "device",
            getattr(backends_module, "_DeviceWrapper"),
        )
        # Override current_device to return integer 0 for kernel cache indexing
        setattr(_state.torch_device_object, "current_device", lambda: 0)

    return _state.torch_device_object


def get_vendor_module(vendor_name, query=False):
    def get_module(vendor_name):
        current_file_path = os.path.abspath(__file__)
        current_dir_path = os.path.dirname(current_file_path)
        sys.path.append(current_dir_path)
        return importlib.import_module(vendor_name)

    if (
        query
    ):  # The purpose of a query is to provide the user with the instance that he wants to import
        return get_module(vendor_name)

    if _state.vendor_module is None:
        _state.vendor_module = get_module("_" + vendor_name)
    return _state.vendor_module


def get_vendor_info(vendor_name=None, query=False):
    if query:
        return get_vendor_module(vendor_name, query).vendor_info
    get_vendor_module(vendor_name)
    return _state.vendor_module.vendor_info


def get_vendor_infos():
    infos = []
    for vendor_name in vendors.get_all_vendors():
        try:
            infos.append(get_vendor_info(f"_{vendor_name}", query=True))
        except Exception:
            continue

    return infos


def get_customized_ops(vendor_name=None):
    import_vendor_extra_lib(vendor_name)
    if _state.customized_ops is not None:
        return _state.customized_ops
    _state.customized_ops = []
    if _state.ops_module is not None:
        ops = inspect.getmembers(_state.ops_module, inspect.isfunction)
        _state.customized_ops += ops
    if _state.fused_module is not None:
        fused_ops = inspect.getmembers(_state.fused_module, inspect.isfunction)
        _state.customized_ops += fused_ops
    return _state.customized_ops


def get_ops(vendor_name=None):
    """Provide a unified interface for the upper layer"""
    return get_customized_ops(vendor_name)


def get_unused_ops(vendor_name=None):
    global vendor_module  # noqa: F824
    get_vendor_module(vendor_name)
    return list(_state.vendor_module.CUSTOMIZED_UNUSED_OPS)


def get_heuristic_config(vendor_name=None):
    config_name = "heuristics_config_utils"
    vendor_name = vendor_name or "nvidia"
    mod_name = f"_{vendor_name}.{config_name}"
    _state.heuristic_config_module = importlib.import_module(mod_name)
    return getattr(_state.heuristic_config_module, "HEURISTICS_CONFIGS", None)


def get_tune_config(vendor_name=None):
    global vendor_module  # noqa: F824
    get_vendor_module(vendor_name)
    return backend_utils.get_tune_config(vendor_name)


def get_expand_config(op_name=None, file_path=None):
    return backend_utils.get_expand_config(op_name=op_name, file_path=file_path)


def get_backend_state() -> BackendState:
    """Get the global BackendState singleton instance."""
    return _state


__all__ = ["*"]
