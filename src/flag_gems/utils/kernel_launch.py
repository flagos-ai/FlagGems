"""Reuse compiled launchers by argument types and constexpr metadata."""
import struct
import threading

import torch
import triton

try:
    from triton import knobs
except ImportError:
    knobs = None
from triton.runtime import driver

from flag_gems.runtime import device, torch_device_fn

CUDA_FAST_PATHS = device.vendor_name == "nvidia"


class _UnsupportedCacheArgument(TypeError):
    pass


_DIRECT_RUN_SUPPORTED = knobs is not None and triton.__version__.split(".")[:2] == [
    "3",
    "5",
]

_cache = {}
_lock = threading.Lock()


def kind(value):
    if hasattr(value, "data_ptr"):
        return ("pointer", value.dtype, value.data_ptr() % 16)
    if isinstance(value, (tuple, list)):
        return ("tuple", tuple(kind(v) for v in value))
    if isinstance(value, bool):
        return "i1"
    if isinstance(value, int):
        return (
            "i32"
            if -(2**31) <= value < 2**31
            else "i64"
            if value < 2**63
            else "u64"
        )
    if isinstance(value, float):
        return "fp32"
    if value is None:
        return "none"
    raise _UnsupportedCacheArgument(type(value).__name__)


def signature_value(value, specialize):
    value_type = type(value)
    if value_type is torch.Tensor:
        return ("pointer", value.dtype, value.data_ptr() % 16)
    if value_type is tuple:
        return ("tuple", tuple(signature_value(v, specialize) for v in value))
    if value_type is int:
        dtype = (
            "i32"
            if -(2**31) <= value < 2**31
            else "i64"
            if value < 2**63
            else "u64"
        )
        return (dtype, value) if specialize else dtype
    if value_type is float:
        return ("fp32", struct.pack("!d", value)) if specialize else "fp32"
    if value_type is bool:
        return ("i1", value) if specialize else "i1"
    if value is None:
        return ("none", None) if specialize else "none"
    if hasattr(value, "data_ptr"):
        return kind(value)
    if isinstance(value, (tuple, list)):
        # Aggregate kernel arguments can contain tensors. Never retain those
        # tensors in the cache: each launch must supply its current storage.
        return ("tuple", tuple(signature_value(v, specialize) for v in value))
    if not specialize:
        return kind(value)
    return (
        kind(value),
        struct.pack("!d", value) if isinstance(value, float) else value,
    )


def launch(fn, grid, *args, **options):
    if not CUDA_FAST_PATHS or not hasattr(fn, "params"):
        return fn[grid](*args, **options)
    try:
        signature = tuple(
            arg
            if parameter.is_constexpr
            else signature_value(arg, not parameter.do_not_specialize)
            for parameter, arg in zip(fn.params, args)
        )
        key = (
            fn.cache_key,
            torch_device_fn.current_device(),
            signature,
            tuple(sorted(options.items())),
        )
        kernel = _cache.get(key)
    except (TypeError, _UnsupportedCacheArgument):
        return fn[grid](*args, **options)
    if kernel is None:
        with _lock:
            kernel = _cache.get(key)
            if kernel is None:
                kernel = fn[grid](*args, **options)
                _cache[key] = kernel
                return
    padded_grid = tuple(grid) + (1, 1)
    grid = padded_grid[:3]
    if (
        not _DIRECT_RUN_SUPPORTED
        or knobs.runtime.launch_enter_hook is not None
        or knobs.runtime.launch_exit_hook is not None
    ):
        return kernel[grid](*args)
    # Use the current stream on every call; stream objects are never cached.
    stream = driver.active.get_current_stream(torch_device_fn.current_device())
    kernel._run(
        grid[0],
        grid[1],
        grid[2],
        stream,
        kernel.function,
        kernel.packed_metadata,
        None,
        None,
        None,
        *args,
    )
