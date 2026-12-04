"""PointwiseDynamic utilities and compatibility exports."""

from flag_gems.utils import pointwise_dynamic as _shared_pointwise_dynamic
from flag_gems.utils.pointwise_dynamic import ComplexMode
from flag_gems.runtime import device
import triton
import triton.language as tl


@triton.jit
def _pow(value, exponent):
    if exponent == 2 or exponent == 2.0:
        return value * value
    return tl.exp(tl.log(value) * exponent)


@triton.jit
def _tanh(value):
    return tl.extra.cuda.libdevice.tanh(value.to(tl.float32))


@triton.jit
def _erf(value):
    return tl.math.erf(value.to(tl.float32))


def libentry(*args, **kwargs):
    """No-op registration decorator for this operator-only demo."""
    def decorate(fn):
        return fn
    return decorate


class _TritonMathShim:
    def __getattr__(self, name):
        if name == "erf":
            return _erf
        if name == "pow":
            return _pow
        if name == "tanh":
            return _tanh
        return getattr(getattr(tl, "math", tl), name)


tl_extra_shim = _TritonMathShim()

pointwise_dynamic = _shared_pointwise_dynamic.pointwise_dynamic
if device.vendor_name in {"iluvatar", "kunlunxin", "hygon"}:
    from importlib import import_module

    _backend_generator = import_module(
        f"flag_gems.runtime.backend._{device.vendor_name}.utils.pointwise_dynamic"
    )
    pointwise_dynamic = _backend_generator.pointwise_dynamic

__all__ = ["ComplexMode", "pointwise_dynamic", "libentry", "tl_extra_shim"]
