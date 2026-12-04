"""FlagGems-shaped, PointwiseDynamic-only demo package."""

from importlib import import_module

from flag_gems import runtime

device = runtime.device.name
vendor_name = runtime.device.vendor_name

_backend_ops = {
    "nvidia": {"gelu"},
    "ascend": {"gelu"},
    "hygon": {"gelu"},
    "kunlunxin": {"add", "gelu", "ldexp", "mul"},
    "thead": {"ldexp"},
}


def _load_op(name):
    if name in _backend_ops.get(vendor_name, set()):
        module = import_module(f"flag_gems.runtime.backend._{vendor_name}.ops.{name}")
        return getattr(module, name)
    module = import_module(f"flag_gems.ops.{name}")
    return getattr(module, name)


add = _load_op("add")
gelu = _load_op("gelu")
mul = _load_op("mul")
isclose = _load_op("isclose")
isfinite = _load_op("isfinite")
isinf = _load_op("isinf")
ldexp = _load_op("ldexp")
masked_fill = _load_op("masked_fill")
softplus = _load_op("softplus")
binary_cross_entropy_with_logits = _load_op("binary_cross_entropy_with_logits")

__all__ = [
    "device", "vendor_name", "runtime", "add", "gelu", "mul", "isclose", "isfinite",
    "isinf", "ldexp", "masked_fill", "softplus", "binary_cross_entropy_with_logits",
]
