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

"""XPU overrides for ``aten::_foreach_log`` / ``aten::_foreach_log_``.

A homogeneous list -- one device, one floating dtype (fp16/bf16/fp32), one
contiguous shape, at most sixteen members, and for the in-place form no
internal overlap or shared storage between members -- is processed by a single
fused launch whose signature carries sixteen direct data pointers;
``program_id(1)`` selects the member and ``program_id(0)`` the tile inside it.
Direct pointer arguments (rather than a metadata buffer reloaded on device) let
the backend lower the loads and stores to block-DMA, and the cached
``CompiledKernel`` replay skips Triton's per-call signature binding.  Every
out-of-place member is allocated with ``empty_like``, so the returned tensors
keep ATen's storage contract (no shared buffer across outputs).

Everything else -- integral/bool promotion, complex and float64, non-contiguous
views, ``expand``-style overlap, storage-sharing in-place members, mixed dtypes
or shapes, lists longer than sixteen -- falls back to the shared
``foreach_unary`` executor, so the dtype policy, the in-place promotion refusal
and ATen's error messages are unchanged.

The math runs in fp32 and the result is cast back to the tensor dtype.
``isCloseVectorization`` stays on, which is required for correct XPU log-family
code generation (open vectorization miscompiles these kernels).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_unary import UNARY_OPS
from flag_gems.utils import foreach as _generic_foreach
from flag_gems.utils.foreach import (
    _hooks_absent,
    check_tensor_list,
    foreach_unary,
    has_internal_overlap,
    is_flat_addressable,
)

from ..utils.foreach import _STATS as _KLX_STATS

logger = logging.getLogger(__name__)

_FAST_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))
_MAX_FUSED = 16
_OPTIONS = dict(
    isCloseVectorization=True,
    unroll_num=16,
    buffer_size_limit=8192,
    isCloseMemoryAsync=False,
)


@triton.jit
def _log_elem_out(xp, yp, offs, mask, MASKED: tl.constexpr):
    if MASKED:
        x = tl.load(xp + offs, mask=mask, other=0.0)
        y = tl.log(x.to(tl.float32))
        tl.store(yp + offs, y.to(yp.dtype.element_ty), mask=mask)
    else:
        x = tl.load(xp + offs)
        y = tl.log(x.to(tl.float32))
        tl.store(yp + offs, y.to(yp.dtype.element_ty))


@triton.jit
def _log_elem_in(p, offs, mask, MASKED: tl.constexpr):
    if MASKED:
        x = tl.load(p + offs, mask=mask, other=0.0)
        y = tl.log(x.to(tl.float32))
        tl.store(p + offs, y.to(p.dtype.element_ty), mask=mask)
    else:
        x = tl.load(p + offs)
        y = tl.log(x.to(tl.float32))
        tl.store(p + offs, y.to(p.dtype.element_ty))


@triton.jit
def _log_out_fused(
    x0,
    y0,
    x1,
    y1,
    x2,
    y2,
    x3,
    y3,
    x4,
    y4,
    x5,
    y5,
    x6,
    y6,
    x7,
    y7,
    x8,
    y8,
    x9,
    y9,
    x10,
    y10,
    x11,
    y11,
    x12,
    y12,
    x13,
    y13,
    x14,
    y14,
    x15,
    y15,
    n,
    NM: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    m = tl.program_id(1)
    if m == 0:
        _log_elem_out(x0, y0, offs, mask, MASKED)
    elif m == 1:
        _log_elem_out(x1, y1, offs, mask, MASKED)
    elif m == 2:
        _log_elem_out(x2, y2, offs, mask, MASKED)
    elif m == 3:
        _log_elem_out(x3, y3, offs, mask, MASKED)
    elif m == 4:
        _log_elem_out(x4, y4, offs, mask, MASKED)
    elif m == 5:
        _log_elem_out(x5, y5, offs, mask, MASKED)
    elif m == 6:
        _log_elem_out(x6, y6, offs, mask, MASKED)
    elif m == 7:
        _log_elem_out(x7, y7, offs, mask, MASKED)
    elif m == 8:
        _log_elem_out(x8, y8, offs, mask, MASKED)
    elif m == 9:
        _log_elem_out(x9, y9, offs, mask, MASKED)
    elif m == 10:
        _log_elem_out(x10, y10, offs, mask, MASKED)
    elif m == 11:
        _log_elem_out(x11, y11, offs, mask, MASKED)
    elif m == 12:
        _log_elem_out(x12, y12, offs, mask, MASKED)
    elif m == 13:
        _log_elem_out(x13, y13, offs, mask, MASKED)
    elif m == 14:
        _log_elem_out(x14, y14, offs, mask, MASKED)
    else:
        _log_elem_out(x15, y15, offs, mask, MASKED)


@triton.jit
def _log_in_fused(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    n,
    NM: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    m = tl.program_id(1)
    if m == 0:
        _log_elem_in(p0, offs, mask, MASKED)
    elif m == 1:
        _log_elem_in(p1, offs, mask, MASKED)
    elif m == 2:
        _log_elem_in(p2, offs, mask, MASKED)
    elif m == 3:
        _log_elem_in(p3, offs, mask, MASKED)
    elif m == 4:
        _log_elem_in(p4, offs, mask, MASKED)
    elif m == 5:
        _log_elem_in(p5, offs, mask, MASKED)
    elif m == 6:
        _log_elem_in(p6, offs, mask, MASKED)
    elif m == 7:
        _log_elem_in(p7, offs, mask, MASKED)
    elif m == 8:
        _log_elem_in(p8, offs, mask, MASKED)
    elif m == 9:
        _log_elem_in(p9, offs, mask, MASKED)
    elif m == 10:
        _log_elem_in(p10, offs, mask, MASKED)
    elif m == 11:
        _log_elem_in(p11, offs, mask, MASKED)
    elif m == 12:
        _log_elem_in(p12, offs, mask, MASKED)
    elif m == 13:
        _log_elem_in(p13, offs, mask, MASKED)
    elif m == 14:
        _log_elem_in(p14, offs, mask, MASKED)
    else:
        _log_elem_in(p15, offs, mask, MASKED)


def _geometry(n, dtype):
    """``(BLOCK, num_warps)`` for one member of ``n`` elements.

    The rungs come from an on-device sweep over the core shapes: 4096-element
    members peak at 4096/8w, while the 16.7M-element members need the widest
    tile that fits the per-dtype unified-SRAM budget -- 131072/32w for the
    16-bit dtypes, 65536/16w for fp32 (131072 fp32 exceeds ``uni_sram``).
    """
    if n >= (1 << 20):
        if dtype is torch.float32:
            return 65536, 16
        return 131072, 32
    if n >= 65536:
        if dtype is torch.float32:
            return 32768, 16
        return 65536, 16
    if n >= 4096:
        return 4096, 8
    if n >= 1024:
        return 1024, 4
    return max(128, triton.next_power_of_2(n)), 4


def _fusable(tensors, inplace):
    """Whether the fused launch reproduces the list semantics exactly."""
    if not tensors or len(tensors) > _MAX_FUSED:
        return False
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return False
    n = first.numel()
    if n == 0 or n >= (1 << 31):
        return False
    device = first.device
    shape = first.shape
    storages = set() if inplace else None
    for t in tensors:
        if (
            t.dtype is not dtype
            or t.device != device
            or t.shape != shape
            or not t.is_contiguous()
        ):
            return False
        if inplace:
            if has_internal_overlap(t):
                return False
            storage = t.untyped_storage().data_ptr()
            if storage in storages:
                return False
            storages.add(storage)
    return True


# Compiled kernels keyed by the full launch signature; replaying one avoids the
# Triton signature binding that otherwise shows up on the small core shapes.
_LAUNCH_CACHE = {}


def _launch_out(srcs, dsts, n, dtype):
    k = len(srcs)
    block, warps = _geometry(n, dtype)
    tiles = triton.cdiv(n, block)
    masked = (n % block) != 0
    args = []
    aligned = True
    for i in range(_MAX_FUSED):
        j = i if i < k else 0
        args.append(srcs[j])
        args.append(dsts[j])
    for t in args:
        if t.data_ptr() & 15:
            aligned = False
            break
    device_index = dsts[0].device.index or 0
    stream = torch._C._cuda_getCurrentRawStream(device_index)
    # Replay is only sound for 16-byte aligned pointers (the one specialization
    # Triton's compiled code can depend on), on the compiled device, and when no
    # launch hook is installed; anything else takes the ordinary dispatch.
    lkey = (0, device_index, dtype, n, block, warps, masked, k)
    use_cache = aligned and _hooks_absent()
    entry = _LAUNCH_CACHE.get(lkey) if use_cache else None
    if entry is None and use_cache:
        ck = _log_out_fused.run(
            *args,
            n,
            NM=k,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            grid=(tiles, k),
            warmup=True,
            **_OPTIONS,
        )
        if ck is not None and hasattr(getattr(ck, "run", None), "launch"):
            launch = ck.run
            n_const = launch._signature.get("n") == "constexpr"
            entry = (launch.launch, ck.function, ck.packed_metadata, n_const)
            _LAUNCH_CACHE[lkey] = entry
    if entry is None:
        _log_out_fused[(tiles, k)](
            *args,
            n,
            NM=k,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            **_OPTIONS,
        )
        return
    launch_fn, function, metadata, n_const = entry
    try:
        launch_fn(
            tiles,
            k,
            1,
            stream,
            function,
            metadata,
            None,
            None,
            None,
            *(args if n_const else args + [n]),
        )
    except Exception:
        _LAUNCH_CACHE.pop(lkey, None)
        _log_out_fused[(tiles, k)](
            *args,
            n,
            NM=k,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            **_OPTIONS,
        )


def _launch_in(tensors, n, dtype):
    k = len(tensors)
    block, warps = _geometry(n, dtype)
    tiles = triton.cdiv(n, block)
    masked = (n % block) != 0
    args = [tensors[i] if i < k else tensors[0] for i in range(_MAX_FUSED)]
    aligned = not any(t.data_ptr() & 15 for t in tensors)
    device_index = tensors[0].device.index or 0
    stream = torch._C._cuda_getCurrentRawStream(device_index)
    # Same replay conditions as the out-of-place launcher.
    lkey = (1, device_index, dtype, n, block, warps, masked, k)
    use_cache = aligned and _hooks_absent()
    entry = _LAUNCH_CACHE.get(lkey) if use_cache else None
    if entry is None and use_cache:
        ck = _log_in_fused.run(
            *args,
            n,
            NM=k,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            grid=(tiles, k),
            warmup=True,
            **_OPTIONS,
        )
        if ck is not None and hasattr(getattr(ck, "run", None), "launch"):
            launch = ck.run
            n_const = launch._signature.get("n") == "constexpr"
            entry = (launch.launch, ck.function, ck.packed_metadata, n_const)
            _LAUNCH_CACHE[lkey] = entry
    if entry is None:
        _log_in_fused[(tiles, k)](
            *args,
            n,
            NM=k,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            **_OPTIONS,
        )
        return
    launch_fn, function, metadata, n_const = entry
    try:
        launch_fn(
            tiles,
            k,
            1,
            stream,
            function,
            metadata,
            None,
            None,
            None,
            *(args if n_const else args + [n]),
        )
    except Exception:
        _LAUNCH_CACHE.pop(lkey, None)
        _log_in_fused[(tiles, k)](
            *args,
            n,
            NM=k,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            **_OPTIONS,
        )


_increment_versions = torch._C._increment_version


def _bump_versions(tensors):
    """Bump each tensor's version counter once, as an in-place op must."""
    if tensors:
        _increment_versions(tensors)


def _mirror_fallback_stats():
    """Report the generic executor's launch accounting on this backend."""
    src = _generic_foreach._STATS
    _KLX_STATS.reset()
    _KLX_STATS.executor_launches = src.executor_launches
    _KLX_STATS.groups = src.groups
    _KLX_STATS.staged_inputs = src.staged_inputs
    _KLX_STATS.writebacks = src.writebacks


def _foreach_log(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG")
    tensors = check_tensor_list(self)
    if _fusable(tensors, inplace=False):
        first = tensors[0]
        outs = [torch.empty_like(t) for t in tensors]
        _launch_out(tensors, outs, first.numel(), first.dtype)
        _KLX_STATS.reset()
        _KLX_STATS.executor_launches += 1
        _KLX_STATS.groups += 1
        return outs
    op = UNARY_OPS["log"]
    _KLX_STATS.reset()
    result = foreach_unary(
        tensors,
        op.fn,
        complex_fn=op.complex_fn,
        out_dtype_fn=op.out_dtype_fn,
        allowed_dtypes=op.allowed,
    )
    _mirror_fallback_stats()
    return result


def _foreach_log_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG_")
    tensors = check_tensor_list(self)
    if _fusable(tensors, inplace=True):
        first = tensors[0]
        _launch_in(tensors, first.numel(), first.dtype)
        _bump_versions(tensors)
        _KLX_STATS.reset()
        _KLX_STATS.executor_launches += 1
        _KLX_STATS.groups += 1
        return None
    op = UNARY_OPS["log"]
    _KLX_STATS.reset()
    foreach_unary(
        tensors,
        op.fn,
        complex_fn=op.complex_fn,
        out_dtype_fn=op.out_dtype_fn,
        inplace=True,
        allowed_dtypes=op.allowed,
    )
    # Staged (non-flat) views were written back through ``copy_``, which
    # already bumped their version counter; flat-addressable members were
    # written by the kernel directly and need the explicit bump.
    _bump_versions([t for t in tensors if is_flat_addressable(t)])
    _mirror_fallback_stats()
    return None
