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
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "ascend"
    except Exception:
        pass
    if getattr(torch.version, "hip", None) and torch.cuda.is_available():
        return "hygon"
    if torch.cuda.is_available():
        return "nvidia"
    for name in ("xpu", "musa"):
        module = getattr(torch, name, None)
        if module is not None and getattr(module, "is_available", lambda: False)():
            return {"xpu": "kunlunxin", "musa": "mthreads"}[name]
    return "nvidia"


_vendor_name = _detect_vendor()
_vendor_key = vendors.get_all_vendors().get(_vendor_name, vendors.NVIDIA)
_device_names = {
    "nvidia": "cuda",
    "iluvatar": "cuda",
    "hygon": "cuda",
    "thead": "ppu",
    "ascend": "npu",
    "kunlunxin": "xpu",
}
_device_name = os.getenv("FLAGGEMS_DEVICE_NAME", _device_names.get(_vendor_name, _vendor_name))
device = Device(name=_device_name, vendor_name=_vendor_name, vendor=_vendor_key)
torch_device_fn = getattr(torch, _device_name, torch.cuda)
