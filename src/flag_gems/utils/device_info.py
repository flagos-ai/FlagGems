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

import os
import warnings
from dataclasses import dataclass
from functools import lru_cache

from flag_gems.runtime import device as runtime_device, torch_device_fn


@dataclass(frozen=True)
class DeviceInfo:
    device_id: int
    l2_cache_size: int
    sm_count: int


def _is_metax_env() -> bool:
    return getattr(runtime_device, "vendor_name", None) == "metax"


@dataclass(frozen=True)
class _MetaxLazyDeviceProps:
    name: str = "MetaX C500"
    major: int = 8
    minor: int = 0
    multi_processor_count: int = 104
    multiProcessorCount: int = 104
    L2_cache_size: int = 8388608
    l2_cache_size: int = 8388608
    max_shared_memory_per_multiprocessor: int = 65536
    shared_memory_per_multiprocessor: int = 65536
    max_shared_memory_per_block: int = 65536
    shared_memory_per_block: int = 65536
    warp_size: int = 64
    total_memory: int = 68719476736


def _install_metax_lazy_cuda_guards() -> None:
    try:
        import torch as _torch
        import triton as _triton

        if not _is_metax_env():
            return
        os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
        if not getattr(_torch.cuda, "_metax_lazy_query_patched", False):
            _orig_cd = _torch.cuda.current_device
            _orig_gdp = _torch.cuda.get_device_properties
            _orig_gdc = _torch.cuda.get_device_capability
            _orig_gdn = _torch.cuda.get_device_name
            _torch.cuda.current_device = lambda: (
                0 if not _torch.cuda.is_initialized() else _orig_cd()
            )
            _torch.cuda.get_device_properties = lambda device=None: (
                _MetaxLazyDeviceProps()
                if not _torch.cuda.is_initialized()
                else _orig_gdp(device)
            )
            _torch.cuda.get_device_capability = lambda device=None: (
                (8, 0) if not _torch.cuda.is_initialized() else _orig_gdc(device)
            )
            _torch.cuda.get_device_name = lambda device=None: (
                "MetaX C500" if not _torch.cuda.is_initialized() else _orig_gdn(device)
            )
            _torch.cuda._metax_lazy_query_patched = True
        _b = _triton.backends.backends.get("metax")
        if _b is not None:
            _drv = _b.driver
            _mu = _drv.__init__.__globals__.get("MacaUtils")
            if _mu is not None and not getattr(_mu, "_metax_lazy_patched", False):
                _orig_mu_init = _mu.__init__

                def _lazy_mu_init(self):
                    _orig_mu_init(self)
                    _orig_c_gdp = self.get_device_properties

                    def _lazy_c_gdp(device=0):
                        if not _torch.cuda.is_initialized():
                            return {
                                "max_shared_mem": 65536,
                                "multiprocessor_count": 104,
                                "sm_clock_rate": 1600000,
                                "mem_clock_rate": 1600000,
                                "mem_bus_width": 4096,
                                "warpSize": 64,
                            }
                        return _orig_c_gdp(device)

                    self.get_device_properties = _lazy_c_gdp

                _mu.__init__ = _lazy_mu_init
                _mu._metax_lazy_patched = True
    except Exception:
        pass


_install_metax_lazy_cuda_guards()


@lru_cache(maxsize=1)
def get_device_id() -> int:
    if _is_metax_env():
        is_init = getattr(torch_device_fn, "is_initialized", None)
        if callable(is_init) and not is_init():
            return 0
    try:
        return torch_device_fn.current_device()
    except Exception:
        warnings.warn(
            "[device_info] Failed to get current device, fallback to device_id=0."
        )
        return 0


@lru_cache(maxsize=1)
def get_device_properties():
    if _is_metax_env():
        is_init = getattr(torch_device_fn, "is_initialized", None)
        if callable(is_init) and not is_init():
            return _MetaxLazyDeviceProps()
    device_id = get_device_id()
    try:
        return torch_device_fn.get_device_properties(device_id)
    except Exception:
        warnings.warn(
            f"[device_info] Failed to get device properties for device_id={device_id}, fallback to None."
        )
        return None


@lru_cache(maxsize=1)
def get_max_shared_memory():
    """Per-block shared-memory budget reported by the active backend, in bytes.

    ``torch.cuda.get_device_properties`` does not expose the opt-in limit on
    every vendor (Hygon returns ``None`` there while its Triton backend
    enforces 64 KB), so ask Triton first and fall back to torch. Returns
    ``None`` when neither source knows, leaving callers free to pick their own
    conservative default.
    """
    device_id = get_device_id()
    try:
        import triton

        props = triton.runtime.driver.active.utils.get_device_properties(device_id)
        limit = props.get("max_shared_mem")
        if limit:
            return int(limit)
    except Exception:
        pass
    props = get_device_properties()
    if props is not None:
        for attr in (
            "shared_memory_per_block_optin",
            "shared_memory_per_block",
        ):
            limit = getattr(props, attr, None)
            if limit:
                return int(limit)
    return None


@lru_cache(maxsize=1)
def get_device_capability() -> tuple[int, int]:
    if _is_metax_env():
        is_init = getattr(torch_device_fn, "is_initialized", None)
        if callable(is_init) and not is_init():
            return (8, 0)
    device_id = get_device_id()
    try:
        result = torch_device_fn.get_device_capability(device_id)
        if result is None:
            warnings.warn(
                f"[device_info] torch_device_fn.get_device_capability returned None "
                f"for device_id={device_id}, fallback to (0, 0)."
            )
            return (0, 0)
        return result
    except Exception:
        warnings.warn(
            f"[device_info] Failed to get device capability for device_id={device_id} "
            f"using torch_device_fn, fallback to (0, 0)."
        )
        return (0, 0)


@lru_cache(maxsize=1)
def get_device_info() -> DeviceInfo:
    props = get_device_properties()
    l2_cache_size = None
    sm_count = None
    if props is not None:
        l2_cache_size = None
        if hasattr(props, "L2_cache_size"):
            l2_cache_size = props.L2_cache_size
        elif hasattr(props, "l2_cache_size"):
            l2_cache_size = props.l2_cache_size
        sm_count = getattr(props, "multi_processor_count", None) or getattr(
            props, "multiProcessorCount", None
        )
    if l2_cache_size is None:
        warnings.warn(
            "[device_info] Failed to get l2_cache_size, fallback to 40MB (A100 default)."
        )
        # default L2 cache size to 40MB for A100
        l2_cache_size = 40 * 1024 * 1024
    if sm_count is None:
        warnings.warn(
            "[device_info] Failed to get sm_count, fallback to 108 (A100 default)."
        )
        # default sm_count to 108 for A100
        sm_count = 108
    return DeviceInfo(
        device_id=get_device_id(),
        l2_cache_size=l2_cache_size,
        sm_count=sm_count,
    )


def get_l2_cache_size() -> int:
    return get_device_info().l2_cache_size


def get_sm_count() -> int:
    return get_device_info().sm_count


@lru_cache(maxsize=1)
def is_amd_radeon() -> bool:
    """AMD Radeon (RDNA3 gfx11xx / RDNA4 gfx120x) GPU.

    These have WMMA for 16-bit types but no fp32 matrix instruction, so an
    "ieee" fp32 tl.dot is unrolled into scalar FMAs. CDNA (gfx9xx) and
    GFX12.5 (gfx125x) are excluded, and so is every non-AMD vendor: other HIP
    platforms such as Hygon also report torch.version.hip but are not Radeon.
    """
    from flag_gems import runtime

    if runtime.device.vendor_name != "amd":
        return False
    props = get_device_properties()
    arch = (getattr(props, "gcnArchName", "") or "").split(":")[0]
    return arch.startswith("gfx11") or arch.startswith("gfx120")
