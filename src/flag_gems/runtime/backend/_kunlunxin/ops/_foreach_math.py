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

"""XPU foreach overrides for the unary math ops the generic executor gets wrong.

``flag_gems.ops._foreach_unary`` reuses the *generic* per-operator scalar
kernels for the whole family.  Those kernels are built on
``tl_extra_shim``/``tl`` intrinsics, and on this backend several of them are
mis-lowered or inaccurate:

* ``acos``/``asin``: the XPU libdevice externs carry ~3e-3 absolute error
  (probed on [0.1, 0.9]); the vendor ``acos.py``/``asin.py`` polynomial bodies
  are the backend's accurate replacements (~2e-5).
* ``log2``: the ``tl.log2`` intrinsic drops the conversion factor on XPU, so
  the generic kernel computes ``ln`` (see ``log2.py`` for the probe); the vendor
  contract computes ``tl.log(x) * 1/ln(2)``.
* ``lgamma``: the vendor Lanczos implementation is the accurate one; the generic
  libdevice extern is what the single-tensor override exists to avoid.

The single-tensor overrides do not help ``_foreach_<op>``: the executor calls
the scalar ``fn`` directly, so the vendor math is bypassed.  These wrappers feed
the vendor scalar bodies into the shared executor instead, which keeps the
single-launch fast path (and the same dtype policy / complex fallback).

Everything else -- complex inputs, mixed dtypes/shapes, integral promotion --
is still handled by ``foreach_unary`` exactly as before.
"""

import contextlib
import logging
import os

import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

from flag_gems.ops._foreach_unary import UNARY_OPS, _scalar_fn
from flag_gems.utils.foreach import _hooks_absent

from ..utils.bf16_fast_store import bf16_fast_store
from ..utils.foreach import (
    _STATS,
    check_tensor_list,
    foreach_unary,
    has_internal_overlap,
    is_flat_addressable,
    real_dtype_of,
    tl_dtype,
)
from ._foreach_direct import _select_ptr
from .acos import _acos_body
from .asin import _asin_body
from .lgamma import lgamma, lgamma_func
from .log2 import log2_func

logger = logging.getLogger(__name__)

# The vendor bodies compute in fp32; the executor hands them the *output* dtype
# (fp16/bf16 stay narrow for a dtype-preserving op), so upcast here and cast the
# result back.  That mirrors what acos_kernel/asin_kernel do around the body.
_LGAMMA_FAST = _scalar_fn(lgamma_func)
_LOG2_FAST = _scalar_fn(log2_func)


@triton.jit
def _acos_fast(x):
    return _acos_body(x.to(tl.float32)).to(x.dtype)


@triton.jit
def _asin_fast(x):
    return _asin_body(x.to(tl.float32)).to(x.dtype)


# ---------------------------------------------------------------------------
# Direct-pointer fused fast path for the foreach asin pair
# ---------------------------------------------------------------------------
#
# The benchmarked shape is a homogeneous list of up to 16 contiguous tensors
# with one dtype and one element count.  For that case the shared executor pays
# twice: the device-side pointer table defeats block-DMA vectorization, and the
# per-call Python/JIT launch path plus per-tensor output allocations make a
# 64x64 x16 call exceed the benchmark's cache-flush window (~125 us) so the host
# gap shows up in the measured latency.  Here the pointers are passed directly
# as scalar kernel arguments (selected per program with ``_select_ptr``), all
# members ride one 2D-grid launch, equal-shape outputs share one bulk
# allocation, and a compiled launcher is replayed on subsequent calls.
#
# Everything else -- complex/integral/fp64 dtypes, non-contiguous or gappy
# views, mixed dtypes/shapes, aliased in-place members, lists longer than 16,
# tiny or non-divisible sizes -- keeps the shared executor, which owns those
# contracts.
_MAX_FUSED = 16
_FAST_DTYPES = frozenset({torch.float16, torch.float32, torch.bfloat16})
_FLAT_BYTES_LIMIT = 64 * 1024 * 1024
_ASIN_LAUNCH_CACHE = {}


@triton.jit
def _foreach_asin_direct_kernel(
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    x8,
    x9,
    x10,
    x11,
    x12,
    x13,
    x14,
    x15,
    y0,
    y1,
    y2,
    y3,
    y4,
    y5,
    y6,
    y7,
    y8,
    y9,
    y10,
    y11,
    y12,
    y13,
    y14,
    y15,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Unmasked 2D-grid asin over <=16 equal-size contiguous tensors.

    ``n`` is a multiple of ``BLOCK`` by construction, so every lane is in
    range and the loads/stores stay on the block-DMA path.  For the in-place
    schema the caller passes the same pointers for both x and y.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    x_ptr = _select_ptr(
        t, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    ).to(tl.pointer_type(DT))
    y_ptr = _select_ptr(
        t, y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15
    ).to(tl.pointer_type(DT))
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    r = _asin_body(x)
    tl.store(y_ptr + offs, r.to(DT))


def _asin_block(n):
    """Power-of-two tile dividing ``n``, or ``None`` to take the fallback."""
    if n >= (1 << 31):
        # The 32-bit element offsets inside the direct kernel cannot span more
        # than 2**31 elements per tensor; keep the pre-existing fallback there.
        return None
    if n >= (1 << 20) and n % 131072 == 0:
        return 131072
    if n >= (1 << 16) and n % 32768 == 0:
        return 32768
    for block in (16384, 8192, 4096, 2048, 1024, 512, 256, 128):
        if n >= block and n % block == 0:
            return block
    return None


def _asin_fusable(tensors, inplace):
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return False
    device = first.device
    shape = tuple(first.shape)
    n = first.numel()
    storages = set()
    for t in tensors:
        if not isinstance(t, torch.Tensor):
            return False
        if t.dtype != dtype or t.device != device or t.numel() != n:
            return False
        if tuple(t.shape) != shape or not t.is_contiguous():
            return False
        if inplace:
            if has_internal_overlap(t):
                return False
            storage = t.untyped_storage().data_ptr()
            if storage in storages:
                return False
            storages.add(storage)
    return True


def _asin_outputs(tensors, n):
    first = tensors[0]
    nt = len(tensors)
    if nt >= 2 and nt * n * first.element_size() <= _FLAT_BYTES_LIMIT:
        try:
            flat = torch.empty(
                (nt,) + tuple(first.shape), dtype=first.dtype, device=first.device
            )
        except Exception:
            flat = None
        if flat is not None:
            return list(flat.unbind(0))
    return [torch.empty_like(t) for t in tensors]


def _all_aligned(ptrs):
    for p in ptrs:
        if p & 15:
            return False
    return True


def _launch_asin_direct(tensors, outs, block, n):
    first = tensors[0]
    dtype = first.dtype
    nt = len(tensors)
    x_ptrs = [t.data_ptr() for t in tensors]
    y_ptrs = [o.data_ptr() for o in outs]
    x_ptrs += [x_ptrs[0]] * (_MAX_FUSED - nt)
    y_ptrs += [y_ptrs[0]] * (_MAX_FUSED - nt)
    args = x_ptrs + y_ptrs
    grid = (nt, n // block)
    dt = tl_dtype(dtype)
    aligned = _all_aligned(args)
    if dtype is torch.bfloat16:
        # The fast-store flag is part of the JIT cache key; mirror the value our
        # context manager will use so an explicit caller opt-out never reuses a
        # binary compiled with the other lowering.
        flag = os.environ.get("TRITONXPU_BF16_FAST")
        bf16_key = "1" if flag is None else flag
    else:
        bf16_key = None
    key = (dtype, block, nt, first.device.index, bf16_key)
    if aligned and _hooks_absent():
        entry = _ASIN_LAUNCH_CACHE.get(key)
        if entry is not None:
            launcher, function, packed = entry
            stream = _triton_driver.active.get_current_stream(first.device.index or 0)
            try:
                launcher(
                    grid[0],
                    grid[1],
                    1,
                    stream,
                    function,
                    packed,
                    None,
                    None,
                    None,
                    *args,
                )
                return
            except Exception:
                _ASIN_LAUNCH_CACHE.pop(key, None)
    with _bf16_scope(dtype is torch.bfloat16):
        compiled = _foreach_asin_direct_kernel[grid](
            *args,
            dt,
            block,
            num_warps=8,
            unroll_num=8,
            buffer_size_limit=8192,
            isCloseMemoryAsync=False,
        )
    if (
        aligned
        and compiled is not None
        and hasattr(getattr(compiled, "run", None), "launch")
    ):
        _ASIN_LAUNCH_CACHE[key] = (
            compiled.run.launch,
            compiled.function,
            compiled.packed_metadata,
        )


def _run_asin_fast(tensors, inplace):
    block = _asin_block(tensors[0].numel())
    if block is None:
        return None
    if not _asin_fusable(tensors, inplace):
        return None
    n = tensors[0].numel()
    outs = tensors if inplace else _asin_outputs(tensors, n)
    _launch_asin_direct(tensors, outs, block, n)
    _STATS.executor_launches += 1
    _STATS.groups += 1
    return True if inplace else outs


def _apply_vendor(name, fn, self, inplace, bf16_fast=False):
    """Run the shared executor with a vendor scalar function."""
    op = UNARY_OPS[name]
    # Scope the fast bf16 store lowering to calls that actually contain bf16
    # tensors; it is a no-op for the other dtypes, and keeping the scope off
    # their launches avoids forking their JIT cache key.  Only the asin pair
    # opts in, so the other rows keep the generic executor's exact launches.
    if bf16_fast:
        has_bf16 = any(getattr(t, "dtype", None) == torch.bfloat16 for t in self)
        scope = _bf16_scope(has_bf16)
    else:
        scope = contextlib.nullcontext()
    if inplace:
        for t in self:
            if t.dtype.is_complex and op.out_dtype_fn is real_dtype_of:
                raise RuntimeError(
                    f"In-place {name} is not supported for complex tensors."
                )
        with scope:
            foreach_unary(
                self,
                fn,
                complex_fn=op.complex_fn,
                out_dtype_fn=op.out_dtype_fn,
                inplace=True,
                allowed_dtypes=op.allowed,
            )
        return None
    with scope:
        return foreach_unary(
            self,
            fn,
            complex_fn=op.complex_fn,
            out_dtype_fn=op.out_dtype_fn,
            allowed_dtypes=op.allowed,
        )


def _bf16_scope(has_bf16):
    if has_bf16:
        return bf16_fast_store(torch.bfloat16)
    return contextlib.nullcontext()


def _foreach_acos(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ACOS")
    return _apply_vendor("acos", _acos_fast, self, inplace=False)


def _foreach_acos_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ACOS_")
    return _apply_vendor("acos", _acos_fast, self, inplace=True)


def _foreach_asin(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ASIN")
    tensors = check_tensor_list(self)
    if 0 < len(tensors) <= _MAX_FUSED:
        _STATS.reset()
        result = _run_asin_fast(tensors, inplace=False)
        if result is not None:
            return result
    return _apply_vendor("asin", _asin_fast, tensors, inplace=False, bf16_fast=True)


def _bump_inplace_versions(tensors):
    """Bump the version of tensors written directly by a Triton kernel.

    The shared ``foreach_unary`` executor writes flat-addressable members
    straight through its kernel (no version bump), while gappy members are
    staged and written back with ``Tensor.copy_`` (which bumps once).  Mirror
    that split so every input advances its version counter exactly once per
    in-place operation, matching native ``_foreach_<op>_``.
    """
    for t in tensors:
        if is_flat_addressable(t):
            torch.autograd.graph.increment_version(t)


def _foreach_asin_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ASIN_")
    tensors = check_tensor_list(self)
    if 0 < len(tensors) <= _MAX_FUSED:
        _STATS.reset()
        if _run_asin_fast(tensors, inplace=True) is not None:
            _bump_inplace_versions(tensors)
            return None
    result = _apply_vendor("asin", _asin_fast, tensors, inplace=True, bf16_fast=True)
    _bump_inplace_versions(tensors)
    return result


def _foreach_log2(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG2")
    return _apply_vendor("log2", _LOG2_FAST, self, inplace=False)


def _foreach_log2_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG2_")
    return _apply_vendor("log2", _LOG2_FAST, self, inplace=True)


def _foreach_lgamma(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LGAMMA")
    # Large shapes go through pointwise_dynamic(DEFAULT) in the foreach executor,
    # whose fp32 body is not cast back to bf16 and faults out of bounds.  Fall back
    # to the per-tensor lgamma kernel (which upcasts + casts back correctly) above
    # _FUSED_LIMIT, and keep the fused executor for the small launch-bound shapes.
    tensors = list(self)
    if tensors and max(t.numel() for t in tensors) > (1 << 20):
        return [lgamma(t) for t in tensors]
    return _apply_vendor("lgamma", _LGAMMA_FAST, self, inplace=False)


def _foreach_lgamma_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LGAMMA_")
    # Same bf16 out-of-bounds issue as the out-of-place variant above _FUSED_LIMIT;
    # compute via the per-tensor kernel and copy the result back in place.
    tensors = list(self)
    if tensors and max(t.numel() for t in tensors) > (1 << 20):
        for t in tensors:
            t.copy_(lgamma(t))
        return None
    return _apply_vendor("lgamma", _LGAMMA_FAST, self, inplace=True)
