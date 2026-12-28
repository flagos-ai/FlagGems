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

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from typing import Optional

from flag_gems.runtime import device
from flag_gems.runtime.backend import BackendArchEvent, get_vendor_module


@dataclass(frozen=True)
class PointwiseOverride:
    """Backend implementation and configuration for a shared scalar function."""

    implementation: Optional[type] = None
    config: object = None


@lru_cache(maxsize=1)
def _active_overrides():
    vendor = get_vendor_module(device.vendor_name)
    arch = BackendArchEvent()
    packages = [vendor]
    if arch.is_available():
        packages.append(arch.arch_module)

    overrides = {}
    for package in packages:
        name = f"{package.__name__}.pointwise_overrides"
        if find_spec(name) is not None:
            overrides.update(import_module(name).POINTWISE_OVERRIDES)
    return overrides


def get_pointwise_override(module_name: str, function_name: str):
    # Backend-local functions already selected their own decorator and config.
    package, _, module = module_name.partition(".")
    if package != "flag_gems" or not module.startswith(
        ("ops.", "deprecated.", "fused.", "experimental_ops.")
    ):
        return None
    return _active_overrides().get(f"{module}.{function_name}")
