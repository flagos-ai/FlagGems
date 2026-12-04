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


@triton.jit
def _erf_ppu(value):
    # Abramowitz and Stegun 7.1.26. The installed PPU SDK cannot link the
    # vendor wheel's CUDA libdevice routines.
    x = value.to(tl.float32)
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(x))
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    magnitude = 1.0 - poly * tl.exp(-x * x)
    return tl.where(x < 0, -magnitude, magnitude)


@triton.jit
def _isfinite(value):
    return tl.abs(value) < float("inf")


@triton.jit
def _log1p(value):
    # Preserve small inputs when adding one would round them away.
    shifted = 1.0 + value
    delta = shifted - 1.0
    return tl.where(delta == 0.0, value, tl.log(shifted) * (value / delta))


def _libdevice():
    extra = {
        "ascend": "cann",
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
            if device.vendor_name == "thead":
                return _erf_ppu
            return getattr(self.libdevice, name, _erf)
        if name == "pow":
            return _pow
        if name == "tanh":
            if device.vendor_name == "thead":
                return _tanh
            return getattr(self.libdevice, name, _tanh)
        if name in {"finitef", "isfinited"}:
            return _isfinite
        if name == "log1p":
            if device.vendor_name in {"nvidia", "hygon"}:
                return getattr(self.libdevice, name, _log1p)
            return _log1p
        return getattr(getattr(tl, "math", tl), name)


tl_extra_shim = _TritonMathShim()

if device.vendor_name in {"kunlunxin", "hygon"}:
    _backend_generator = import_module(
        f"flag_gems.runtime.backend._{device.vendor_name}.utils.pointwise_dynamic"
    )
    pointwise_dynamic = _backend_generator.pointwise_dynamic

__all__ = ["ComplexMode", "pointwise_dynamic", "libentry", "tl_extra_shim"]
