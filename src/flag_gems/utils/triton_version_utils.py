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

import inspect
import re
import threading
import warnings

import triton
from packaging.version import InvalidVersion, Version

from flag_gems.runtime import backend
from flag_gems.runtime.backend.device_finder import DeviceDetector

_BLOCK_PTR_PROBE_LOCK = threading.Lock()
_BLOCK_PTR_PROBE_CACHE = None


def _coerce_triton_version(version: str) -> Version:
    try:
        return Version(version)
    except InvalidVersion:
        release = []
        for part in version.split("+", 1)[0].split(".")[:3]:
            match = re.match(r"\d+", part)
            release.append(match.group(0) if match else "0")
        while len(release) < 3:
            release.append("0")
        return Version(".".join(release))


def _triton_version_at_least(major: int, minor: int, patch: int = 0) -> bool:
    version = str(getattr(triton, "__version__", "0.0.0"))
    return _coerce_triton_version(version) >= Version(f"{major}.{minor}.{patch}")


def _make_block_ptr_probe_call_args(make_block_ptr):
    default_args = (None, (), (), (), (), ())
    sig = getattr(make_block_ptr, "signature", None)
    if sig is None:
        try:
            sig = inspect.signature(make_block_ptr)
        except (TypeError, ValueError):
            return default_args, {"_semantic": object()}

    params = sig.parameters
    kwargs = {}
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if "_semantic" in params or has_var_keyword:
        kwargs["_semantic"] = object()
    elif "_builder" in params:
        kwargs["_builder"] = object()

    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()):
        return default_args, kwargs

    positional_count = sum(
        1
        for name, p in params.items()
        if name not in kwargs
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    )
    args = default_args[:positional_count] + (None,) * max(
        0, positional_count - len(default_args)
    )
    return args, kwargs


def has_triton_block_ptr() -> bool:
    """Return whether the active Triton build supports ``tl.make_block_ptr``.

    Newer Triton builds removed block pointers in favor of the tensor
    descriptor API while keeping ``tl.make_block_ptr`` exported as a stub that
    raises ``NotImplementedError`` (including pre-3.9 snapshots built from
    Triton main). Probe the builtin directly without initializing a GPU or
    compiling a kernel.
    """
    global _BLOCK_PTR_PROBE_CACHE

    if _triton_version_at_least(3, 9):
        return False

    try:
        import triton.language as tl
    except ImportError:
        return False

    make_block_ptr = getattr(tl, "make_block_ptr", None)
    if not callable(make_block_ptr):
        return False

    cached = _BLOCK_PTR_PROBE_CACHE
    if cached is not None and cached[0] is make_block_ptr:
        return cached[1]

    args, kwargs = _make_block_ptr_probe_call_args(make_block_ptr)
    with _BLOCK_PTR_PROBE_LOCK:
        cached = _BLOCK_PTR_PROBE_CACHE
        if cached is not None and cached[0] is make_block_ptr:
            return cached[1]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                make_block_ptr(*args, **kwargs)
        except NotImplementedError:
            supported = False
        except Exception:  # noqa: BLE001
            supported = True
        else:
            supported = True
        _BLOCK_PTR_PROBE_CACHE = (make_block_ptr, supported)
        return supported


def is_support_vendor():
    device = DeviceDetector()
    vendor_info = backend.get_vendor_info(device.vendor_name)
    return vendor_info.tle_enabled


def has_triton_tle(major: int = 0, minor: int = 0, patch: int = 0) -> bool:
    if not _triton_version_at_least(major, minor, patch):
        return False
    try:
        import triton.experimental.tle.language as _tle  # noqa: F401

        return is_support_vendor()
    except ImportError:
        return False


HAS_TLE = has_triton_tle()


def has_tle_device_mesh() -> bool:
    """Check if TLE device_mesh is available."""
    if not HAS_TLE:
        return False
    try:
        import triton.experimental.tle.language as tle_exp

        return hasattr(tle_exp, "device_mesh")
    except ImportError:
        return False


HAS_TLE_DEVICE_MESH = has_tle_device_mesh()
