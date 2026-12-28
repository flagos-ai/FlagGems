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

import functools
import os
from dataclasses import dataclass

import yaml


# Metadata template,  Each vendor needs to specialize instances of this template
@dataclass
class VendorDescriptor:
    """
    A dataclass to describe the vendor-specific information for a hardware backend.
    """

    vendor_name: str
    device_name: str
    device_query_cmd: str
    dispatch_key: str = None
    triton_extra_name: str = None
    trademark: str = None
    fp64_enabled: bool = True
    bf16_enabled: bool = True
    int64_enabled: bool = True
    fp8_enabled: bool = True
    complex_enabled: bool = True
    tle_enabled: bool = False
    # Native lazy ZeroTensor factories keep an unspecified device index
    # verbatim instead of resolving it to the active device.
    preserve_zerotensor_device_index: bool = False


def get_tune_config(vendor_name=None, file_mode="r", file_path=None):
    BACKEND_EVENT = file_path is not None
    config = None
    try:
        if not file_path:
            vendor_name = "_" + vendor_name
            script_path = os.path.abspath(__file__)
            base_dir = os.path.dirname(script_path)
            file_path = os.path.join(base_dir, vendor_name, "tune_configs.yaml")
        else:
            file_path = os.path.join(file_path, "tune_configs.yaml")
        with open(file_path, file_mode) as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        if not BACKEND_EVENT:
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse YAML file: {e}")
    except Exception as e:
        raise RuntimeError(f"An unexpected error occurred: {e}")

    return config


def declared_exports(*modules):
    """Names a backend package declares as its API through ``__all__``.

    ``__all__ = ["*"]`` declares nothing. ``conf/operators.yaml`` and
    ``conf/deprecated_operators.yaml`` list the allowed names and CI
    (tools/ci_checks/check_exported_symbols.py) enforces it.
    """
    names = set()
    for module in modules:
        for name in getattr(module, "__all__", None) or ():
            if isinstance(name, str) and name != "*":
                names.add(name)
    return names


class BackendEventBase:
    def __init__(self): ...

    def get_ops(self): ...

    def get_declared_names(self):
        """Names this event may add to flag_gems that flag_gems does not export."""
        return set()

    def is_available(self): ...


@functools.lru_cache(maxsize=None)
def _load_expand_config(file_path, file_mode="r"):
    with open(file_path, file_mode) as file:
        return yaml.safe_load(file) or {}


def get_expand_config(op_name=None, file_mode="r", file_path=None):
    if not file_path:
        raise ValueError("expand config file path is required")
    try:
        config = _load_expand_config(file_path, file_mode)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse YAML file: {e}")
    except Exception as e:
        raise RuntimeError(f"An unexpected error occurred: {e}")
    if op_name is None:
        return config
    return config.get(op_name)
