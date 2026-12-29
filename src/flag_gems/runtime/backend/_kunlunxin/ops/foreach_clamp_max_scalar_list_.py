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

"""Kunlunxin override of ``aten::_foreach_clamp_max_.ScalarList``.

The shared ``utils.foreach_clamp`` wrapper owns the ATen in-place contract
(preflight validation, ordered writes for aliased views, version accounting and
the direct-call autograd edge).  Only the numerical executor is specialized:

* ``_launch16``/``_launch1`` from ``_foreach_binary_scalar`` keep the tuned
  equal-shape and per-tensor kernels;
* a fused loop kernel serves short heterogeneous lists (one launch instead of
  one per tensor) while keeping the pointer arguments visible to the backend;
* ``tl.minimum(..., propagate_nan=ALL)`` matches ATen's NaN propagation at
  ``tl.minimum`` speed.  It misbehaves for zero and NaN bounds on this backend,
  so those (rare) calls use the explicit ``tl.where`` formulation instead.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.ops._foreach_binary import NO_BOOL
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.foreach import (
    _check_same_length,
    _dense,
    check_dtype_supported,
    check_tensor_list,
    has_internal_overlap,
)
from flag_gems.utils.foreach_clamp import clamp_max_inplace

from ..utils.pointwise_dynamic import pointwise_dynamic
from . import _foreach_binary_scalar as _kernels

logger = logging.getLogger(__name__)


@triton.jit
def _clamp_max_scalar(a, s):
    """Fast clamp_max: hardware minimum with NaN propagation."""
    if a.dtype == tl.bfloat16:
        a = a.to(tl.float32)
        s = s.to(tl.float32)
    if (
        a.dtype == tl.float16
        or a.dtype == tl.bfloat16
        or a.dtype == tl.float32
        or a.dtype == tl.float64
    ):
        return tl.minimum(a, s, propagate_nan=tl.PropagateNan.ALL)
    return tl.minimum(a, s)


@triton.jit
def _clamp_max_scalar_safe(a, s):
    """Explicit NaN/tie-safe clamp_max used for zero and NaN bounds."""
    if a.dtype == tl.bfloat16:
        a = a.to(tl.float32)
        s = s.to(tl.float32)
    return tl.where(s != s, s, tl.where(a > s, s, a))


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_kernels._PW_CONFIG,
)
@triton.jit
def _pw_clamp_max_scalar(a, s):
    return _clamp_max_scalar(a, s)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_kernels._PW_CONFIG,
)
@triton.jit
def _pw_clamp_max_scalar_safe(a, s):
    return _clamp_max_scalar_safe(a, s)


# ``_launch1`` routes bf16 through this codegen kernel for the large shapes.
_kernels._PW_FOR[_clamp_max_scalar] = _pw_clamp_max_scalar
_kernels._PW_FOR[_clamp_max_scalar_safe] = _pw_clamp_max_scalar_safe

_FUSED_MAX_NUMEL = 4096
_FUSED_RAW_CACHE = {}


@triton.jit
def _slot_loop(ptr, s, n, cid, ncta, tpc, fn: tl.constexpr, BLOCK: tl.constexpr):
    tiles = tl.cdiv(n, BLOCK)
    if cid < tiles:
        for j in range(tpc):
            offs = (cid + j * ncta) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            a = tl.load(ptr + offs, mask=m)
            tl.store(ptr + offs, fn(a, s).to(ptr.dtype.element_ty), mask=m)


@triton.jit
def _fused_small(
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
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    s8,
    s9,
    s10,
    s11,
    s12,
    s13,
    s14,
    s15,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    n8,
    n9,
    n10,
    n11,
    n12,
    n13,
    n14,
    n15,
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
    fn: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    cid = tl.program_id(1)
    ncta = tl.num_programs(1)
    if slot == 0:
        _slot_loop(a0, s0, n0, cid, ncta, p0, fn, BLOCK)
    elif slot == 1:
        _slot_loop(a1, s1, n1, cid, ncta, p1, fn, BLOCK)
    elif slot == 2:
        _slot_loop(a2, s2, n2, cid, ncta, p2, fn, BLOCK)
    elif slot == 3:
        _slot_loop(a3, s3, n3, cid, ncta, p3, fn, BLOCK)
    elif slot == 4:
        _slot_loop(a4, s4, n4, cid, ncta, p4, fn, BLOCK)
    elif slot == 5:
        _slot_loop(a5, s5, n5, cid, ncta, p5, fn, BLOCK)
    elif slot == 6:
        _slot_loop(a6, s6, n6, cid, ncta, p6, fn, BLOCK)
    elif slot == 7:
        _slot_loop(a7, s7, n7, cid, ncta, p7, fn, BLOCK)
    elif slot == 8:
        _slot_loop(a8, s8, n8, cid, ncta, p8, fn, BLOCK)
    elif slot == 9:
        _slot_loop(a9, s9, n9, cid, ncta, p9, fn, BLOCK)
    elif slot == 10:
        _slot_loop(a10, s10, n10, cid, ncta, p10, fn, BLOCK)
    elif slot == 11:
        _slot_loop(a11, s11, n11, cid, ncta, p11, fn, BLOCK)
    elif slot == 12:
        _slot_loop(a12, s12, n12, cid, ncta, p12, fn, BLOCK)
    elif slot == 13:
        _slot_loop(a13, s13, n13, cid, ncta, p13, fn, BLOCK)
    elif slot == 14:
        _slot_loop(a14, s14, n14, cid, ncta, p14, fn, BLOCK)
    else:
        _slot_loop(a15, s15, n15, cid, ncta, p15, fn, BLOCK)


def _raw_launch_fused(jit_fn, grid, const_key, tensors, args, num_warps):
    """Launch a cached 2D-grid kernel when its specialization is unchanged."""
    if _kernels.knobs is None:
        return False
    hook = _kernels.knobs.runtime.launch_enter_hook
    if hook is not None and getattr(hook, "calls", True):
        return False
    for t in tensors:
        if t.data_ptr() % 16:
            return False
    device = torch_device_fn.current_device()
    stream = driver.active.get_current_stream(device)
    key = (jit_fn, device, stream, grid, num_warps) + const_key
    entry = _FUSED_RAW_CACHE.get(key)
    if entry is None:
        kernel = jit_fn[grid](*args, num_warps=num_warps)
        _FUSED_RAW_CACHE[key] = (
            kernel.run,
            kernel.function,
            kernel.packed_metadata,
        )
        return True
    run, function, metadata = entry
    run(
        grid[0],
        grid[1],
        1,
        stream,
        function,
        metadata,
        None,
        None,
        _kernels.knobs.runtime.launch_exit_hook,
        *args,
    )
    return True


def _launch_fused_small(srcs, values, fn, max_numel):
    nt = len(srcs)
    if max_numel <= 1024:
        block = max(64, triton.next_power_of_2(max_numel))
        warps = 4
    else:
        block = _FUSED_MAX_NUMEL
        warps = 8
    numels = [s.numel() for s in srcs]
    tpcs = [(n + block - 1) // block for n in numels]
    sp = list(srcs) + [srcs[0]] * (16 - nt)
    sv = [float(v) for v in values] + [0.0] * (16 - nt)
    sn = numels + [0] * (16 - nt)
    st = tpcs + [0] * (16 - nt)
    grid = (nt, 1)
    args = (*sp, *sv, *sn, *st, fn, block)
    const_key = (
        fn,
        srcs[0].dtype,
        block,
        tuple(n % 16 == 0 for n in sn),
        tuple(n == 1 for n in sn),
        tuple(t % 16 == 0 for t in st),
        tuple(t == 1 for t in st),
    )
    if _raw_launch_fused(_fused_small, grid, const_key, sp, args, warps):
        return
    _fused_small[grid](*args, num_warps=warps)


def _scalar_needs_safe(v):
    if isinstance(v, torch.Tensor):
        if v.numel() != 1:
            return True
        v = v.item()
    return v == 0 or v != v


def _launch_one(src, value, fn):
    if src.dtype in (torch.float16, torch.bfloat16, torch.float32):
        if fn is _clamp_max_scalar:
            _pw_clamp_max_scalar(src, value, out0=src)
            return
        if src.dtype is torch.bfloat16:
            _pw_clamp_max_scalar_safe(src, value, out0=src)
            return
    _kernels._launch1(src, src, value, fn)


def _launch_bucket(srcs, values):
    # The hand-written single-tensor kernel builds ``tl.arange(0, tile)`` and
    # cannot lower a zero-width tile, so empty tensors never launch.
    if any(src.numel() == 0 for src in srcs):
        live = [(s, v) for s, v in zip(srcs, values) if s.numel() != 0]
        if not live:
            return
        srcs, values = zip(*live)
        srcs, values = list(srcs), list(values)
    safe = False
    for v in values:
        if _scalar_needs_safe(v):
            safe = True
            break
    fn = _clamp_max_scalar_safe if safe else _clamp_max_scalar
    n = len(srcs)
    if n <= 16:
        n0 = srcs[0].numel()
        if all(s.numel() == n0 for s in srcs[1:]):
            if n0 <= _kernels._K16_MAX_NUMEL:
                _kernels._launch(srcs, srcs, values, fn)
            else:
                for src, value in zip(srcs, values):
                    _launch_one(src, value, fn)
            return
        max_numel = max(s.numel() for s in srcs)
        if max_numel <= _FUSED_MAX_NUMEL:
            _launch_fused_small(srcs, values, fn, max_numel)
            return
    for src, value in zip(srcs, values):
        _launch_one(src, value, fn)


def _result_dtype(t: torch.Tensor, v):
    if isinstance(v, torch.Tensor):
        return torch.result_type(t, v)
    return _kernels._result_type(t, v)


def _write_clamp_max(tensors, bounds):
    # The shared autograd wrapper owns version counters, so a staged copy_
    # writeback must not add a second increment for a non-contiguous view.
    with torch._C._AutoDispatchBelowADInplaceOrView():
        srcs = []
        values = []
        writebacks = []
        for t, v in zip(tensors, bounds):
            check_dtype_supported(t.dtype, NO_BOOL, None)
            out_dtype = _result_dtype(t, v)
            if out_dtype != t.dtype:
                raise RuntimeError(
                    f"result type {_kernels._labels(out_dtype)} can't be cast to "
                    "the desired output type "
                    f"{_kernels._labels(t.dtype)}"
                )
            if t.is_contiguous():
                src = t
            else:
                src = _dense(t)
                if has_internal_overlap(t):
                    raise RuntimeError(
                        "unsupported operation: more than one element of the "
                        "written-to tensor refers to a single memory location. "
                        "Please clone() the tensor before performing the operation."
                    )
                writebacks.append((t, src))
            srcs.append(src)
            values.append(v)

        first = srcs[0]
        if all(s.dtype is first.dtype and s.device == first.device for s in srcs[1:]):
            _launch_bucket(srcs, values)
        else:
            buckets = {}
            for src, value in zip(srcs, values):
                bucket = buckets.get((src.device, src.dtype))
                if bucket is None:
                    bucket = buckets[(src.device, src.dtype)] = ([], [])
                bucket[0].append(src)
                bucket[1].append(value)
            for bucket_srcs, bucket_values in buckets.values():
                _launch_bucket(bucket_srcs, bucket_values)

        for dst_view, staged in writebacks:
            dst_view.copy_(staged)


def _launch_clamp_max(tensors, bounds):
    # Staging overlapping views together would copy stale values back over
    # earlier results; keep shared-storage views in list order.
    if len({t.untyped_storage()._cdata for t in tensors}) == len(tensors):
        _write_clamp_max(tensors, bounds)
        return
    for i, (tensor, bound) in enumerate(zip(tensors, bounds)):
        try:
            _write_clamp_max([tensor], [bound])
        except RuntimeError:
            # A late conversion error leaves earlier writes visible.
            torch.autograd.graph.increment_version(tensors[:i])
            raise


def _foreach_clamp_max__ScalarList(self, scalar):
    """Mutate each tensor with its corresponding upper bound."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_CLAMP_MAX_")
    tensors = check_tensor_list(self)
    bounds = scalar if isinstance(scalar, (list, tuple)) else [scalar] * len(tensors)
    _check_same_length(tensors, bounds, "scalar list")
    return clamp_max_inplace(tensors, bounds, _launch_clamp_max)
