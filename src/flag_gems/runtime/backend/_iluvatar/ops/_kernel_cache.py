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

"""Fast repeated launches for ``@libentry`` kernels on Iluvatar.

``libentry`` wraps every Triton kernel with Python-level argument binding and
cache-key construction.  That overhead is ~10-15 us per launch on the host,
which dominates when an operator dispatches several tiny kernels back to back
(e.g. the multi-pass radix/merge sort and the unique2 helpers).

The first launch of a (kernel, argument signature) pair still goes through
``libentry`` so that compilation, specialization and FlagTune handling happen
exactly as usual.  Afterwards the raw ``CompiledKernel`` is invoked directly
with the same positional arguments in signature order, which costs only ~5 us
per launch.  The cache key covers argument types, dtypes, pointer alignment,
scalar and constexpr values, and compile options.  Anything unusual falls back
to the normal ``libentry`` entry point.
"""

import inspect

from triton.compiler import CompiledKernel

_MAX_CACHE = 512
# id(entry) -> {key: (kernel, argument_sources, launch_grid, raw_launcher)}
_CACHE = {}
_PARAM_INFO = {}
_UNCACHEABLE = object()


def _normalize(value):
    """Key mirroring Triton's per-argument specialization rules.

    Integer scalars are grouped by specialization kind (``i32`` vs ``i64``)
    and tensors by dtype + alignment, exactly like the JIT binder; anything
    else is not cached.
    """
    value_type = type(value)
    if value is None:
        return ("none",)
    if value_type is bool:
        return ("i1", value)
    if value_type is int:
        if -(2**31) <= value <= 2**31 - 1:
            return ("i32", value)
        return ("i64", value)
    if value_type is float or value_type is str:
        return (value_type, value)
    if hasattr(value, "dtype") and hasattr(value, "data_ptr"):
        try:
            device = value.device
            return (
                "tensor",
                value.dtype,
                getattr(device, "type", None),
                getattr(device, "index", None),
                value.data_ptr() % 16 == 0,
            )
        except Exception:
            return _UNCACHEABLE
    if value_type is tuple or value_type is list:
        items = []
        for item in value:
            norm = _normalize(item)
            if norm is _UNCACHEABLE:
                return _UNCACHEABLE
            items.append(norm)
        return (value_type, tuple(items))
    return _UNCACHEABLE


def _normalize_kwargs(kwargs):
    items = []
    for name, value in kwargs.items():
        norm = _normalize(value)
        if norm is _UNCACHEABLE:
            # Only compile options reach here for our kernels; repr is stable.
            norm = ("repr", repr(value))
        items.append((name, norm))
    items.sort()
    return tuple(items)


def _grid3(grid):
    if isinstance(grid, int):
        return (grid, 1, 1)
    grid = tuple(grid)
    if len(grid) >= 3:
        return grid[:3]
    return grid + (1,) * (3 - len(grid))


def _eval_grid(grid, names, args, kwargs, constexprs):
    if not callable(grid):
        return _grid3(grid)
    meta = {**dict(zip(names, args)), **kwargs, **constexprs}
    return _grid3(grid(meta))


def _param_info(entry):
    info = _PARAM_INFO.get(id(entry))
    if info is not None:
        return info
    names = tuple(entry.signature.parameters.keys())
    defaults = {}
    try:
        for p in entry.jit_function.params:
            if p.default is not inspect._empty:
                defaults[p.name] = p.default
    except Exception:
        pass
    info = (names, defaults)
    if len(_PARAM_INFO) > 2048:
        _PARAM_INFO.clear()
    _PARAM_INFO[id(entry)] = info
    return info


def _make_raw_launcher(kernel, grid):
    """Return a fast positional launcher for ``kernel[grid]`` or ``None``.

    Mirrors ``CompiledKernel.__getitem__``'s runner but caches the kernel
    handles and stream lookup so repeated launches issue one C call.  Falls
    back to ``None`` when launch/metadata hooks are installed or the Triton
    driver internals differ, so the regular launch path handles it instead.
    """
    try:
        from triton import knobs
        from triton.backends.iluvatar.driver import CorexDriver
        from triton.runtime import driver

        if (
            knobs.runtime.launch_enter_hook.calls
            or knobs.runtime.launch_exit_hook.calls
        ):
            return None
        src_fn = getattr(getattr(kernel, "src", None), "fn", None)
        if getattr(src_fn, "launch_metadata", None) is not None:
            return None
        if not isinstance(driver.active, CorexDriver):
            return None
        kernel._init_handles()
        run = kernel.run
        fn = kernel.function
        metadata = kernel.packed_metadata
        get_device = driver.active.get_current_device
        get_stream = driver.active.get_current_stream
        enter = knobs.runtime.launch_enter_hook
        exit_ = knobs.runtime.launch_exit_hook
        gx, gy, gz = grid

        def raw_launch(*args):
            # Hooks can be attached after the kernel was cached; defer to the
            # standard launch path in that case.
            if enter.calls or exit_.calls:
                return kernel[grid](*args)
            stream = get_stream(get_device())
            run(gx, gy, gz, stream, fn, metadata, None, None, None, *args)

        return raw_launch
    except Exception:
        return None


def launch(entry, grid, *args, **kwargs):
    """Launch ``entry[grid](*args, **kwargs)`` reusing compiled kernels."""
    if not hasattr(entry, "signature"):
        return entry[grid](*args, **kwargs)

    key_args = []
    cacheable = True
    for value in args:
        norm = _normalize(value)
        if norm is _UNCACHEABLE:
            cacheable = False
            break
        key_args.append(norm)
    entry_cache = None
    key = None
    if cacheable:
        key = (tuple(key_args), _normalize_kwargs(kwargs))
        entry_cache = _CACHE.get(id(entry))
        if entry_cache is not None:
            cached = entry_cache.get(key)
            if cached is not None:
                kernel, sources, launch_grid, raw_launcher = cached
                raw = []
                for kind, payload in sources:
                    if kind == 0:
                        raw.append(args[payload])
                    elif kind == 1:
                        raw.append(kwargs[payload])
                    else:
                        raw.append(payload)
                if raw_launcher is not None:
                    raw_launcher(*raw)
                else:
                    kernel[launch_grid](*raw)
                return None

    result = entry[grid](*args, **kwargs)
    if not (isinstance(result, tuple) and len(result) >= 2):
        return result
    kernel, constexprs = result[0], result[1]
    if not isinstance(kernel, CompiledKernel) or not cacheable:
        return result
    constexprs = constexprs or {}

    names, defaults = _param_info(entry)
    npos = len(args)
    if npos > len(names):
        return result
    sources = [(0, i) for i in range(npos)]
    for name in names[npos:]:
        if name in kwargs:
            sources.append((1, name))
        elif name in constexprs:
            sources.append((2, constexprs[name]))
        elif name in defaults:
            sources.append((2, defaults[name]))
        else:
            return result
    if len(sources) != len(names):
        return result
    if callable(grid):
        # The grid function may depend on heuristic constexprs (e.g. ROW_BLOCK);
        # evaluate it once with the resolved constexprs and reuse the grid.
        try:
            launch_grid = _eval_grid(grid, names, args, kwargs, dict(constexprs))
        except Exception:
            return result
    else:
        launch_grid = _grid3(grid)
    raw_launcher = _make_raw_launcher(kernel, launch_grid)
    if entry_cache is None:
        if len(_CACHE) >= 1024:
            _CACHE.clear()
        entry_cache = _CACHE.setdefault(id(entry), {})
    if len(entry_cache) >= _MAX_CACHE:
        entry_cache.pop(next(iter(entry_cache)))
    entry_cache[key] = (kernel, tuple(sources), launch_grid, raw_launcher)
    return result


def clear_cache():
    _CACHE.clear()
    _PARAM_INFO.clear()
