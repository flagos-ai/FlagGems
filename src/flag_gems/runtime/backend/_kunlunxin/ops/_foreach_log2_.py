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

# Kunlunxin (XPU) in-place foreach-log2 override, registered through
# SpecOpRegistrar by exporting _foreach_log2_ from _kunlunxin/ops/__init__.py.
#
# Formal integration of the frozen generation candidate
#   sha256 6c60664b4db2624830a8eef96995b7b31fe744677dd7afba1cd19f7f1f5738a1
# The generic _foreach_log2_ borrows ops/log2.py's scalar, whose body is
# tl.log2(x.to(tl.float32)); on triton-XPU tl.log2 is mis-lowered to the
# natural log (see _kunlunxin/ops/log2.py), so the generic in-place foreach
# path is numerically wrong on this backend.  The candidate keeps the fused,
# stride-aware in-place kernel and corrects the lowering with log2(e).
#
# Candidate kernel bodies are unchanged; the integration adds the ATen list
# wrapper and the logger the master registration-liveness test requires.  The
# repair below makes the fused path decline any call it cannot represent
# exactly (complex, float64, internally-overlapping or >4-effective-dim
# views) and hand that call to the pre-existing backend executor, so the
# existing dtype/overlap/gappy-view contracts are preserved.
"""In-place foreach log2 (torch._foreach_log2_ equivalent) in Triton.

Measured facts that drive this design (see round history):
  * On this kunlunxin/flagtree target ``tl.log2``, ``tl.math.log2`` and
    ``libdevice.log2`` all lower to the *natural* log, so log2 == ln * log2(e).
    The correction multiply is bit-verified: max abs error 4.8e-7 on the pytest
    distribution (tolerance 1e-4) and special values map exactly
    (log2(0) = -inf, x<0 -> NaN, inf -> inf).
  * A hand-written bit-trick + polynomial log2 costs ~2x more than the backend's
    own log lowering (33.7 ms vs 16.6 ms on 16 x 16.7M elements), because integer
    ops and int/float conversions are the scarce resource here, so the cheap
    built-in lowering plus one multiply is used instead.
  * Tiny calls (16 x 64x64) are host-launch dominated: one fused launch over all
    same-dtype equal-numel tensors is ~8x faster than one launch per tensor.
  * In place means the caller's storage must be written; views use an explicit
    stride decomposition rather than copy/contiguous fallbacks.
"""

import logging

import torch
import triton
import triton.language as tl

# The pre-existing backend implementation owns the contracts this fused kernel
# cannot express: complex inputs, float64 precision, overlapping views (which it
# rejects) and gappy views that collapse to more than four effective strides.
# Unsupported calls are delegated to it instead of silently dropping a stride.
from ._foreach_math import _foreach_log2_ as _executor_foreach_log2_

_MAX_FUSED = 16
_LOG2E = 1.4426950408889634

# C++ helper bumps every list element once (including a tensor repeated in the
# list or two views of the same storage), matching ATen's per-item in-place
# version semantics.  The NPU torch build does not bump versions for
# ``_foreach_log2_`` on its own, so the override owns the bump.
_increment_version = getattr(torch._C, "_increment_version", None)


def _mark_written(tensors):
    if _increment_version is not None:
        _increment_version(tensors)
    else:
        for t in tensors:
            torch.autograd.graph.increment_version(t)


def _has_alias(tensors):
    """True when two tensors in the list can address the same memory.

    The fused multi-tensor kernel and the shared executor launch programs for
    all list entries concurrently, so aliased entries would race.  Comparing
    storage spans (conservatively for views) lets the caller fall back to the
    ordered per-tensor path, where a duplicate tensor or overlapping views are
    applied sequentially exactly as ATen does.
    """
    spans_by_device = {}
    for t in tensors:
        if t.numel() == 0:
            continue
        if t.is_contiguous():
            start = t.data_ptr()
            end = start + t.numel() * t.element_size()
        else:
            storage = t.untyped_storage()
            start = storage.data_ptr()
            end = start + storage.nbytes()
        spans_by_device.setdefault(t.device, []).append((start, end))
    for spans in spans_by_device.values():
        if len(spans) < 2:
            continue
        spans.sort()
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                return True
    return False


# The fused kernel addresses at most four effective strides and computes in
# fp32, so only these dtypes take that path; everything else (complex, float64,
# integral promotion) keeps the executor's exact policy.
_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


@triton.jit
def _log2_f32(x):
    """log2 for fp32 x; the backend's log2 is ln, so scale by log2(e)."""
    return tl.log2(x) * 1.4426950408889634


@triton.jit
def _log2_multi(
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
    NT: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """One launch over NT same-dtype tensors of identical numel."""
    pid_t = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ptr = p0
    if pid_t == 1:
        ptr = p1
    elif pid_t == 2:
        ptr = p2
    elif pid_t == 3:
        ptr = p3
    elif pid_t == 4:
        ptr = p4
    elif pid_t == 5:
        ptr = p5
    elif pid_t == 6:
        ptr = p6
    elif pid_t == 7:
        ptr = p7
    elif pid_t == 8:
        ptr = p8
    elif pid_t == 9:
        ptr = p9
    elif pid_t == 10:
        ptr = p10
    elif pid_t == 11:
        ptr = p11
    elif pid_t == 12:
        ptr = p12
    elif pid_t == 13:
        ptr = p13
    elif pid_t == 14:
        ptr = p14
    elif pid_t == 15:
        ptr = p15
    if EVEN:
        v = tl.load(ptr + offs)
        tl.store(ptr + offs, _log2_f32(v.to(tl.float32)).to(v.dtype))
    else:
        mask = offs < n
        v = tl.load(ptr + offs, mask=mask, other=1.0)
        tl.store(ptr + offs, _log2_f32(v.to(tl.float32)).to(v.dtype), mask=mask)


@triton.jit
def _log2_flat(x_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        v = tl.load(x_ptr + offs)
        tl.store(x_ptr + offs, _log2_f32(v.to(tl.float32)).to(v.dtype))
    else:
        mask = offs < n
        v = tl.load(x_ptr + offs, mask=mask, other=1.0)
        tl.store(x_ptr + offs, _log2_f32(v.to(tl.float32)).to(v.dtype), mask=mask)


@triton.jit
def _log2_strided(
    x_ptr, n, s0, s1, s2, s3, d1, d2, d3, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rem = offs
    i3 = rem % d3
    rem = rem // d3
    i2 = rem % d2
    rem = rem // d2
    i1 = rem % d1
    i0 = rem // d1
    ptrs = x_ptr + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3
    if EVEN:
        v = tl.load(ptrs)
        tl.store(ptrs, _log2_f32(v.to(tl.float32)).to(v.dtype))
    else:
        mask = offs < n
        v = tl.load(ptrs, mask=mask, other=1.0)
        tl.store(ptrs, _log2_f32(v.to(tl.float32)).to(v.dtype), mask=mask)


def _cfg(n):
    """Geometry for small/fused calls: one fat block per tensor, warps scaled."""
    block = triton.next_power_of_2(n)
    if block < 64:
        block = 64
    elif block > 4096:
        block = 4096
    warps = block // 256
    if warps < 1:
        warps = 1
    return block, warps


def _cfg_large(n):
    """Geometry for lazily streamed tensors: fatter blocks, more warps."""
    return 32768, 32


def _decompose(t):
    """Collapse a strided view to (sizes, strides) of at most four dims.

    Size-one dims are dropped first (their index is always zero), then adjacent
    dims are merged when they are contiguous in memory.  Returns ``None`` when
    more than four effective dims remain: flat address computation of this
    kernel cannot represent them, and truncating to the last four silently
    discards the outer stride (that wrote the wrong elements for a 5-dim
    ``permute``).  The caller must route such a tensor through the executor.
    """
    sizes = []
    strides = []
    for sz, st in zip(t.shape, t.stride()):
        if sz != 1:
            sizes.append(sz)
            strides.append(st)
    if not sizes:
        sizes, strides = [1], [0]
    msz = []
    mst = []
    for sz, st in zip(sizes, strides):
        if msz and mst[-1] == st * sz:
            msz[-1] *= sz
            mst[-1] = st
        else:
            msz.append(sz)
            mst.append(st)
    if len(msz) > 4:
        return None
    while len(msz) < 4:
        msz.insert(0, 1)
        mst.insert(0, 0)
    return msz, mst


def _handled_by_fused(t):
    """Whether the fused/strided kernel reproduces this tensor's semantics.

    ``False`` sends the whole call to the backend executor, which keeps the
    complex/float64 dtype policy, rejects internally-overlapping (``expand``)
    writes, and stages gappy views through a contiguous copy.  Contiguous
    tensors can never overlap internally, so the overlap probe is only paid on
    the strided path.
    """
    if t.dtype not in _FAST_DTYPES:
        return False
    if t.is_contiguous():
        return True
    if t.numel() >= (1 << 31):
        # _log2_strided computes the flat offset in 32 bits; the contiguous
        # path chunks at this size instead.  Leave giant views to the executor.
        return False
    if torch._debug_has_internal_overlap(t) == 1:
        return False
    return _decompose(t) is not None


def _run_one(t):
    n = t.numel()
    if n == 0:
        return
    if t.is_contiguous():
        if n >= (1 << 31):
            flat = t.view(-1)
            chunk = 1 << 30
            for start in range(0, n, chunk):
                piece = flat[start : start + chunk]
                m = piece.numel()
                block, warps = _cfg(m)
                _log2_flat[((m + block - 1) // block,)](
                    piece, m, BLOCK=block, EVEN=(m % block) == 0, num_warps=warps
                )
            return
        block, warps = _cfg_large(n) if n >= (1 << 20) else _cfg(n)
        _log2_flat[((n + block - 1) // block,)](
            t, n, BLOCK=block, EVEN=(n % block) == 0, num_warps=warps
        )
    else:
        decomposed = _decompose(t)
        if decomposed is None:
            # Unreachable after run()'s pre-scan; never truncate the outer
            # stride if that invariant ever changes.
            _executor_foreach_log2_([t])
            return
        sizes, strides = decomposed
        block, warps = _cfg(n)
        _log2_strided[((n + block - 1) // block,)](
            t,
            n,
            strides[0],
            strides[1],
            strides[2],
            strides[3],
            sizes[1],
            sizes[2],
            sizes[3],
            BLOCK=block,
            EVEN=(n % block) == 0,
            num_warps=warps,
        )


def run(self, *extra):
    if isinstance(self, list):
        tensors = self
    elif isinstance(self, (list, tuple)):
        tensors = list(self)
    else:
        tensors = [self]
        tensors.extend(extra)
    count = len(tensors)
    if count == 0:
        raise RuntimeError("torch._foreach_log2_ does not accept an empty tensor list")
    head = tensors[0]
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("argument 'self' must be tuple of Tensors")
    dt = head.dtype
    n = head.numel()
    # Any tensor outside the fused kernel's contract (complex/float64 dtypes,
    # internally-overlapping or >4-effective-dim views, a foreign device) sends
    # the whole list to the backend executor before anything is written.  Doing
    # it up front keeps a partially-mutated list from being observable when the
    # executor is about to reject the call.
    device = head.device
    needs_executor = False
    for t in tensors:
        if t.device != device or not _handled_by_fused(t):
            needs_executor = True
            break
    if needs_executor:
        # Aliased entries would race in the executor's grouped launch; keep the
        # ATen list-order semantics with one ordered call per tensor.
        if count > 1 and _has_alias(tensors):
            for t in tensors:
                if t.device == device and _handled_by_fused(t):
                    _run_one(t)
                else:
                    _executor_foreach_log2_([t])
        else:
            _executor_foreach_log2_(tensors)
        _mark_written(tensors)
        return None
    # Launch overhead only dominates while the whole call is tiny; above that a
    # plain single-pointer kernel is marginally better.
    fused = (
        count <= _MAX_FUSED
        and n * count <= (1 << 22)
        and n > 0
        and (dt is torch.float32 or dt is torch.float16 or dt is torch.bfloat16)
        and head.is_contiguous()
    )
    if fused:
        ptrs = []
        for t in tensors:
            if t.dtype is not dt or t.numel() != n or not t.is_contiguous():
                fused = False
                break
            ptrs.append(t.data_ptr())
        if fused:
            # Adjacent/overlapping address ranges (a repeated tensor or two
            # views of one storage) must run in list order, not as concurrent
            # grid programs that would each read the pre-write value.
            ptrs.sort()
            span = n * head.element_size()
            for p0, p1 in zip(ptrs, ptrs[1:]):
                if p1 - p0 < span:
                    fused = False
                    break
    if fused:
        block, warps = _cfg(n)
        args = list(tensors)
        args.extend([head] * (_MAX_FUSED - count))
        _log2_multi[((n + block - 1) // block, count)](
            *args, n, NT=count, BLOCK=block, EVEN=(n % block) == 0, num_warps=warps
        )
        _mark_written(tensors)
        return None
    for t in tensors:
        if not t.is_floating_point():
            raise RuntimeError(
                "result type Float can't be cast to the desired output type"
            )
        _run_one(t)
    _mark_written(tensors)
    return None


logger = logging.getLogger(__name__)


def _foreach_log2_(self):
    """ATen in-place schema: mutate the TensorList in place and return None."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG2_")
    return run(self)
