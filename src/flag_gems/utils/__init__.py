"""PointwiseDynamic utilities and backend selection."""

from importlib import import_module

import triton
import triton.language as tl

from flag_gems.runtime import device
from flag_gems.utils.libentry import libentry
from flag_gems.utils.pointwise_dynamic import ComplexMode, pointwise_dynamic


@triton.jit
def _pow(value, exponent):
    if exponent == 2 or exponent == 2.0:
        return value * value
    return tl.exp(tl.log(value) * exponent)


@triton.jit
def _tanh(value):
    return 2.0 / (1.0 + tl.exp(-2.0 * value)) - 1.0


@triton.jit
def _erf(value):
    return tl.math.erf(value.to(tl.float32))


def _libdevice():
    extra = {
        "ascend": "ascend",
        "hygon": "hip",
        "kunlunxin": "xpu",
    }.get(device.vendor_name, "cuda")
    for module in (f"triton.language.extra.{extra}.libdevice",
                   "triton.language.extra.libdevice"):
        try:
            return import_module(module)
        except ImportError:
            pass
    return tl.math


class _TritonMathShim:
    libdevice = _libdevice()

    def __getattr__(self, name):
        if name == "erf":
            return getattr(self.libdevice, name, _erf)
        if name == "pow":
            return _pow
        if name == "tanh":
            return getattr(self.libdevice, name, _tanh)
        return getattr(getattr(tl, "math", tl), name)


tl_extra_shim = _TritonMathShim()

if device.vendor_name in {"kunlunxin", "hygon"}:
    _backend_generator = import_module(
        f"flag_gems.runtime.backend._{device.vendor_name}.utils.pointwise_dynamic"
    )
    pointwise_dynamic = _backend_generator.pointwise_dynamic

__all__ = ["ComplexMode", "pointwise_dynamic", "libentry", "tl_extra_shim"]
