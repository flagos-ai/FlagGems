"""FlagGems-shaped, PointwiseDynamic-only demo package."""

from importlib import import_module

from flag_gems import runtime

device = runtime.device.name
vendor_name = runtime.device.vendor_name

_backend_ops = {
    "nvidia": {"gelu"},
    "ascend": {"gelu", "silu"},
    "hygon": {"gelu", "silu"},
    "kunlunxin": {"add", "gelu", "mul", "silu"},
}


def _load_op(name):
    if name in _backend_ops.get(vendor_name, set()):
        module = import_module(f"flag_gems.runtime.backend._{vendor_name}.ops.{name}")
        return getattr(module, name)
    module = import_module(f"flag_gems.ops.{name}")
    return getattr(module, name)


def _load_optional_op(name):
    try:
        return _load_op(name)
    except (ImportError, AttributeError):
        return None


add = _load_op("add")
gelu = _load_op("gelu")
mul = _load_optional_op("mul")
silu = _load_op("silu")

__all__ = ["device", "vendor_name", "runtime", "add", "gelu", "mul", "silu"]
