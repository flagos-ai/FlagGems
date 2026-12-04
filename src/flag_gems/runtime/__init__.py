"""Small runtime surface used by the PointwiseDynamic source snapshot."""

from dataclasses import dataclass
import os

import torch

from flag_gems.runtime.common import vendors


@dataclass(frozen=True)
class Device:
    name: str
    vendor_name: str
    vendor: vendors


def _detect_vendor() -> str:
    configured = os.getenv("FLAGGEMS_DEVICE_VENDOR")
    if configured:
        return configured.lower()
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "ascend"
    if hasattr(torch, "corex") and torch.cuda.is_available():
        return "iluvatar"
    if getattr(torch.version, "hip", None) and torch.cuda.is_available():
        return "hygon"
    return "nvidia"


_vendor_name = _detect_vendor()
_device_names = {
    "nvidia": "cuda",
    "iluvatar": "cuda",
    "hygon": "cuda",
    "thead": "cuda",
    "ascend": "npu",
    "kunlunxin": "cuda",
}
if _vendor_name not in _device_names:
    raise ValueError(f"Unsupported PointwiseDynamic demo vendor: {_vendor_name}")
if _vendor_name == "ascend":
    import torch_npu  # noqa: F401
elif _vendor_name == "kunlunxin":
    import torch_plugin  # noqa: F401

_vendor_key = vendors.get_all_vendors()[_vendor_name]
_device_name = _device_names[_vendor_name]
device = Device(name=_device_name, vendor_name=_vendor_name, vendor=_vendor_key)
torch_device_fn = getattr(torch, _device_name)
