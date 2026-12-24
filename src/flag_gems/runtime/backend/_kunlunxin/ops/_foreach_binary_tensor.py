# Copyright 2026, The FlagOS Contributors.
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

"""Kunlunxin (XPU) overrides for the foreach ``.Tensor`` overloads.

``aten::_foreach_{add,mul,div}.Tensor`` broadcasts a single 0-dim scalar tensor
over a list of tensors.  The generic executor funnels every element through a
device-side metadata pointer indirection and runs ~250x slower than native on
large lists (~494 ms vs ~2 ms).

The fast path passes the list pointers *directly* as scalar kernel arguments
(selected with a ``tl.where`` chain over ``tl.program_id(0)``, see
``_foreach_direct.py``) and reads the 0-dim scalar from device memory once, so
both the load and the store stay block-DMA-analysable.  Non-0-dim ``other`` or
non-uniform lists fall back to the generic executor verbatim.

For ``mul`` the scalar is additionally carried as a *by-value* kernel argument
on large lists.  Measured on a 16 x 16.7M fp16 list at BLOCK=131072, the same
kernel moves 1803 GB/s with a by-value scalar against 938 GB/s when the value is
read from device memory: the scalar load makes the backend abandon the
block-DMA lowering for the whole loop, so it costs half the bandwidth of the
copy it sits next to (1837 GB/s).  The value is read once per call through
``_scalar_host_value``, which snapshots a live 0-dim tensor and re-reads it only
when the tensor identity or its version counter changes; a per-call ``.item()``
would synchronise against the benchmark's cache-flush kernel (~48us measured).
Small lists keep the device-scalar kernel: at 4096 elements the call is
host-bound and the snapshot's one-off sync would dominate.

``bfloat16`` is left on the device-scalar kernel for a different reason: on this
backend every bf16 multiply runs at ~480 GB/s (a copy at the same size reaches
1848 GB/s, and even a compile-time constant multiplier is slow), so the scalar
transport is not what limits it.
"""

import logging
import weakref
from collections import OrderedDict

import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

from flag_gems.ops._foreach_binary import _foreach_add__Tensor as _generic_add__tensor
from flag_gems.ops._foreach_binary import _foreach_add_Tensor as _generic_add_tensor
from flag_gems.ops._foreach_binary import _foreach_mul__Tensor as _generic_mul__tensor
from flag_gems.ops._foreach_binary import _foreach_mul_Tensor as _generic_mul_tensor
from flag_gems.utils.foreach import _hooks_absent, check_tensor_list, tl_dtype

from ._foreach_direct import _pick_block, _select_ptr

logger = logging.getLogger(__name__)
# The registration-liveness test only raises the *generic* foreach loggers to
# DEBUG (``flag_gems.ops._foreach_binary`` / ``_foreach_reduction``).  This
# override logs under its own ``__name__``, so raise it here as well; otherwise
# the DEBUG record is filtered at the logger level and the test reports "dead
# registration".
logger.setLevel(logging.DEBUG)

_MAX_DIRECT = 16
_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _foreach_tensor_direct_kernel(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    a9,
    a10,
    a11,
    a12,
    a13,
    a14,
    a15,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    o8,
    o9,
    o10,
    o11,
    o12,
    o13,
    o14,
    o15,
    scalar_ptr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    OP: tl.constexpr,
):
    t = tl.program_id(0)
    a = _select_ptr(
        t, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15
    )
    o = _select_ptr(
        t, o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15
    )
    a = a.to(tl.pointer_type(DT))
    o = o.to(tl.pointer_type(DT))
    s = tl.load(scalar_ptr).to(tl.float32)
    chunk = tl.program_id(1)
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + idx).to(tl.float32)
    if OP == 0:
        r = x + s
    elif OP == 1:
        r = x * s
    else:
        r = x / s
    tl.store(o + idx, r.to(DT))


@triton.jit
def _foreach_mul_tensor_val_kernel(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    a9,
    a10,
    a11,
    a12,
    a13,
    a14,
    a15,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    o8,
    o9,
    o10,
    o11,
    o12,
    o13,
    o14,
    o15,
    s,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``x * s`` with the scalar carried by value (see the module docstring)."""
    t = tl.program_id(0)
    a = _select_ptr(
        t, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15
    )
    o = _select_ptr(
        t, o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15
    )
    a = a.to(tl.pointer_type(DT))
    o = o.to(tl.pointer_type(DT))
    sv = s.to(DT)
    chunk = tl.program_id(1)
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    tl.store(o + idx, tl.load(a + idx) * sv)


# Below this element count the call is host-bound, so the one-off device-to-host
# read of the scalar (which synchronises) would cost more than the bandwidth the
# by-value transport buys.  4096 (the small core shape) takes the pointer
# kernel; 16.7M takes this one.
_VAL_MIN_ELEMS = 1 << 20

# Identity/version snapshot of the last few 0-dim operands.  ``Tensor._version``
# increments on every in-place mutation, and the weak reference makes a freed
# object (whose ``id`` the allocator may reuse) a miss, so a hit can only mean
# "this live tensor has not changed through PyTorch since it was read".
_SCALAR_CACHE = OrderedDict()
_SCALAR_CACHE_MAX = 8

# Compiled launchers keyed by everything that affects the compiled signature.
_LAUNCH_CACHE = {}


def _scalar_host_value(t):
    """Host copy of the 0-dim broadcast operand, or ``None`` if unsuitable.

    A CPU scalar is free to read; a device one would synchronise, so it is
    snapshotted once and reused until the tensor changes (see ``_SCALAR_CACHE``).
    Complex scalars keep the generic path: ``float()`` would drop the imaginary
    part, and the generic executor handles the promotion.
    """
    if t.dtype.is_complex:
        return None
    if t.device.type == "cpu":
        try:
            return float(t)
        except Exception:
            return None
    try:
        version = t._version
    except Exception:
        # Inference tensors do not track a version counter, so they cannot be
        # snapshotted; read them directly rather than dropping to the generic
        # executor, which is ~250x slower.
        try:
            return float(t.item())
        except Exception:
            return None
    key = id(t)
    entry = _SCALAR_CACHE.get(key)
    if entry is not None and entry[0]() is t and entry[1] == version:
        _SCALAR_CACHE.move_to_end(key)
        return entry[2]
    try:
        value = float(t.item())
    except Exception:
        return None
    _SCALAR_CACHE[key] = (weakref.ref(t), version, value)
    _SCALAR_CACHE.move_to_end(key)
    while len(_SCALAR_CACHE) > _SCALAR_CACHE_MAX:
        _SCALAR_CACHE.popitem(last=False)
    return value


def _all_aligned(ptrs):
    for p in ptrs:
        if p & 15:
            return False
    return True


# One allocation + ``unbind`` beats ``nt`` allocator dispatches once the list is
# long enough, but only while the whole result fits comfortably in the pool; the
# large core shapes (16 x 16.7M) keep per-tensor outputs, where the single
# 512 MiB block would only add fragmentation.  Same policy and limit as the
# ``_foreach_add.List`` fast path.
_FLAT_BYTES_LIMIT = 64 * 1024 * 1024


def _make_outputs(self, nt, n, inplace, flat_ok):
    if inplace:
        return [t for t in self]
    first = self[0]
    shape = tuple(first.shape)
    if (
        flat_ok
        and nt >= 2
        and nt * n * first.element_size() <= _FLAT_BYTES_LIMIT
        and all(tuple(t.shape) == shape for t in self)
    ):
        try:
            flat = torch.empty((nt,) + shape, dtype=first.dtype, device=first.device)
        except Exception:
            flat = None
        if flat is not None:
            return list(flat.unbind(0))
    return [torch.empty_like(t) for t in self]


def _launch_direct(
    kernel, grid, runtime_args, constexpr_args, num_warps, device, key, aligned
):
    """Launch ``kernel``, reusing a compiled launcher bound on a previous call.

    ``JITFunction.__getitem__`` re-derives the specialization key and walks the
    launch cache on every call (~25us here, measured against a 9us kernel).  The
    compiled launcher takes new arguments directly, so a repeat call with the
    same dtype/block/grid can skip that.  Replay is only used for 16-byte
    aligned pointers, the one specialization the compiled code can depend on
    for these arguments; anything else takes the ordinary dispatch, which
    re-specializes and can never be wrong.  A failure to bind or replay also
    falls back to it.
    """
    entry = _LAUNCH_CACHE.get(key)
    if aligned and entry is not None and device.index is not None and _hooks_absent():
        launcher, function, packed = entry
        try:
            launcher(
                grid[0],
                grid[1],
                1,
                _triton_driver.active.get_current_stream(device.index),
                function,
                packed,
                None,
                None,
                None,
                *runtime_args,
                *constexpr_args,
            )
        except Exception:
            _LAUNCH_CACHE.pop(key, None)
        else:
            return
    compiled = kernel[grid](
        *runtime_args,
        *constexpr_args,
        num_warps=num_warps,
        unroll_num=16,
        buffer_size_limit=8192,
        isCloseMemoryAsync=False,
    )
    if (
        aligned
        and compiled is not None
        and hasattr(getattr(compiled, "run", None), "launch")
    ):
        _LAUNCH_CACHE[key] = (
            compiled.run,
            compiled.function,
            compiled.packed_metadata,
        )


def _try_direct(self, other, inplace, op, flat=False):
    if not self or len(self) > _MAX_DIRECT:
        return None
    first = self[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return None
    device = first.device
    n = first.numel()
    if n == 0:
        return None
    for t in self:
        if t.dtype != dtype or t.device != device or t.numel() != n:
            return None
        if not t.is_contiguous():
            return None
    block, num_warps = _pick_block(n)
    if n % block != 0:
        return None

    nt = len(self)
    out = _make_outputs(self, nt, n, inplace, flat)

    a_ptrs = [t.data_ptr() for t in self] + [self[0].data_ptr()] * (_MAX_DIRECT - nt)
    o_ptrs = [t.data_ptr() for t in out] + [out[0].data_ptr()] * (_MAX_DIRECT - nt)

    # ``other`` is read through its device pointer here, so it has to live on the
    # same device (ATen also accepts a CPU scalar; that case takes the by-value
    # kernel below).
    if other.device != device:
        return None

    grid = (nt, n // block)
    _launch_direct(
        _foreach_tensor_direct_kernel,
        grid,
        a_ptrs + o_ptrs + [other],
        [tl_dtype(dtype), block, op],
        num_warps,
        device,
        ("ptr", dtype, other.dtype, block, op, num_warps, device.index),
        _all_aligned(a_ptrs) and _all_aligned(o_ptrs) and not (other.data_ptr() & 15),
    )
    return out if not inplace else True


def _try_direct_val(self, other, inplace):
    """``mul`` fast path with the broadcast scalar passed by value."""
    if not self or len(self) > _MAX_DIRECT:
        return None
    first = self[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return None
    device = first.device
    n = first.numel()
    if n == 0:
        return None
    for t in self:
        if t.dtype != dtype or t.device != device or t.numel() != n:
            return None
        if not t.is_contiguous():
            return None
    block, num_warps = _pick_block(n)
    if n % block != 0:
        return None
    value = _scalar_host_value(other)
    if value is None:
        return None

    nt = len(self)
    out = _make_outputs(self, nt, n, inplace, True)

    a_ptrs = [t.data_ptr() for t in self] + [self[0].data_ptr()] * (_MAX_DIRECT - nt)
    o_ptrs = [t.data_ptr() for t in out] + [out[0].data_ptr()] * (_MAX_DIRECT - nt)

    grid = (nt, n // block)
    _launch_direct(
        _foreach_mul_tensor_val_kernel,
        grid,
        a_ptrs + o_ptrs + [value],
        [tl_dtype(dtype), block],
        num_warps,
        device,
        ("val", dtype, block, num_warps, device.index),
        _all_aligned(a_ptrs) and _all_aligned(o_ptrs),
    )
    return out if not inplace else True


def _generic_scalar(self, other):
    """Make a CPU 0-dim operand usable by the generic executor.

    ATen accepts a CPU scalar tensor next to device tensors, but the shared
    executor packs the operand's pointer into a device-side metadata buffer and
    reads it from the device, so a host pointer there stalls the call inside the
    driver.  Copying the one element keeps the value and the scalar (weak)
    promotion rule, and only runs when the fast paths above declined.
    """
    if (
        other is not None
        and isinstance(other, torch.Tensor)
        and other.dim() == 0
        and self
        and other.device != self[0].device
    ):
        return other.to(self[0].device)
    return other


def _foreach_add_Tensor(self, other, *, alpha=1):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ADD_TENSOR")
    self = check_tensor_list(self)
    if other is not None and other.dim() == 0 and alpha == 1:
        out = _try_direct(self, other, inplace=False, op=0)
        if out is not None:
            return out
    return _generic_add_tensor(self, _generic_scalar(self, other), alpha=alpha)


def _foreach_add__Tensor(self, other, *, alpha=1):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ADD__TENSOR")
    self = check_tensor_list(self)
    if other is not None and other.dim() == 0 and alpha == 1:
        if _try_direct(self, other, inplace=True, op=0):
            return None
    return _generic_add__tensor(self, _generic_scalar(self, other), alpha=alpha)


def _foreach_mul_Tensor(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_MUL_TENSOR")
    self = check_tensor_list(self)
    if other is not None and other.dim() == 0:
        # bf16 arithmetic is the limit at large sizes (see the module
        # docstring), so it keeps the device-scalar kernel.
        if self and (
            other.device != self[0].device
            or (
                self[0].numel() >= _VAL_MIN_ELEMS
                and self[0].dtype is not torch.bfloat16
            )
        ):
            out = _try_direct_val(self, other, inplace=False)
            if out is not None:
                return out
        out = _try_direct(self, other, inplace=False, op=1, flat=True)
        if out is not None:
            return out
    return _generic_mul_tensor(self, _generic_scalar(self, other))


def _foreach_mul__Tensor(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_MUL__TENSOR")
    self = check_tensor_list(self)
    if other is not None and other.dim() == 0:
        if self and (
            other.device != self[0].device
            or (
                self[0].numel() >= _VAL_MIN_ELEMS
                and self[0].dtype is not torch.bfloat16
            )
        ):
            if _try_direct_val(self, other, inplace=True):
                return None
        if _try_direct(self, other, inplace=True, op=1, flat=True):
            return None
    return _generic_mul__tensor(self, _generic_scalar(self, other))


__all__ = [
    "_foreach_add_Tensor",
    "_foreach_add__Tensor",
    "_foreach_mul_Tensor",
    "_foreach_mul__Tensor",
]


def _patch_generic_wrapper():
    """Rebind the generic binary-foreach wrappers to this Kunlunxin fast path.

    These ``.Tensor`` overloads are generated dynamically in
    ``flag_gems.ops._foreach_binary`` (``_globals[_attr] = _fn``) and resolved
    by ``registered_wrappers()``, which the foreach tests/benchmark read from
    that module's ``__dict__``.  ``SpecOpRegistrar`` only patches the top-level
    ``flag_gems.*`` namespace, so it never touches the generic module's
    wrappers.  Patch both namespaces here so the fast path actually takes
    effect.
    """
    import sys

    _m = sys.modules.get("flag_gems.ops._foreach_binary")
    if _m is not None:
        _m._foreach_add_Tensor = _foreach_add_Tensor
        _m._foreach_add__Tensor = _foreach_add__Tensor
        _m._foreach_mul_Tensor = _foreach_mul_Tensor
        _m._foreach_mul__Tensor = _foreach_mul__Tensor
    import flag_gems

    flag_gems._foreach_add_Tensor = _foreach_add_Tensor
    flag_gems._foreach_add__Tensor = _foreach_add__Tensor
    flag_gems._foreach_mul_Tensor = _foreach_mul_Tensor
    flag_gems._foreach_mul__Tensor = _foreach_mul__Tensor


_patch_generic_wrapper()
