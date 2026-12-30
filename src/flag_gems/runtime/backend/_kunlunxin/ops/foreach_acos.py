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

"""Kunlunxin (XPU) override for ``aten::_foreach_acos``.

The generic path loses on two fronts: branchy libdevice math, and
metadata-indirect pointers that defeat wide block-DMA.  This override keeps a
branch-free XPU recipe and splits launches by size: large tensors get one
direct-argument kernel each (full block-DMA), small/host-bound lists share a
single fused metadata launch (``NEED_MASK`` constexpr skips masking when
divisible).

Two measured XPU costs drive the details of this file:

* A degree-5 Chebyshev fit of ``acos(1-2t) / (2 sqrt(t))`` reaches a 3e-6
  fp32 maximum error, an order of magnitude tighter than the degree-8 body it
  replaces whose large cancelling coefficients bottom out near 4e-5, while
  saving three Horner steps on this compute-bound kernel.
* The metadata pointer table was rebuilt and copied to the device every call.
  Inside ``use_gems`` that host->device copy goes through the intercepted copy
  path and costs more than the kernel itself for small lists, so identical
  tables are cached (keyed by device, in/out pointers and element counts; the
  table contents depend only on those values).
* In-place lists write straight to the caller's storage, so ATen's per-entry
  version bump is reproduced explicitly, and aliasing entries fall back to
  sequential per-entry execution.

Complex and integral inputs fall back to ``apply_unary``, which the fast real
path does not handle.
"""

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.xpu.libdevice as xpu

from flag_gems.ops._foreach_unary import apply_unary
from flag_gems.utils.foreach import (
    check_tensor_list,
    has_internal_overlap,
    is_flat_addressable,
    tl_dtype,
)

logger = logging.getLogger(__name__)

UNROLL_NUM = 8
IS_CLOSE_MEMORY_ASYNC = False
# Above this per-tensor element count, direct-argument launches beat the
# metadata-indirect fused launch.
LARGE_THRESHOLD = 1_048_576
# Bounded cache of device-side metadata pointer tables (int64 triples of
# in-pointer, out-pointer, numel per tensor).
META_CACHE_LIMIT = 32
_META_CACHE = {}


@triton.jit
def _acos_body(x):
    # acos(x) = 2 * sqrt(t) * P(t) for t = (1 - |x|) / 2, mirrored for x < 0.
    # P is the Chebyshev degree-5 fit on t in [0, 0.5].
    t = 0.5 - 0.5 * tl.abs(x)
    s = t * xpu.rsqrt(t + 1e-30)
    p = 0.0954073837
    p = p * t + -0.0239055557
    p = p * t + 0.061229981
    p = p * t + 0.0727438898
    p = p * t + 0.16678623
    p = p * t + 0.999998515
    y = 2.0 * s * p
    m = tl.minimum(1.0, tl.maximum(0.0, -x * 8.50705917e37))
    return m * 3.1415927 + (1.0 - 2.0 * m) * y


def _pick_block(max_numel):
    if max_numel >= 1_048_576:
        return 131072, 8, 8192
    if max_numel >= 262_144:
        return 32768, 8, 8192
    if max_numel >= 16_384:
        return 16384, 8, 4096
    return 4096, 4, 0


@triton.jit
def _foreach_acos_direct_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Direct-argument pointers enable wide block-DMA.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        r = _acos_body(x)
        tl.store(out_ptr + idx, r.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        x = tl.load(x_ptr + idx).to(tl.float32)
        r = _acos_body(x)
        tl.store(out_ptr + idx, r.to(out_ptr.dtype.element_ty))


@triton.jit
def _foreach_acos_list_kernel(
    meta_ptr,
    NT: tl.constexpr,
    IN_DT: tl.constexpr,
    OUT_DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # meta layout (all int64): [0,NT) in ptrs | [NT,2NT) out ptrs | [2NT,3NT) numels
    t = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK
    in_ptr = tl.load(meta_ptr + t).to(tl.pointer_type(IN_DT))
    out_ptr = tl.load(meta_ptr + NT + t).to(tl.pointer_type(OUT_DT))
    n_elements = tl.load(meta_ptr + 2 * NT + t)

    idx = offset + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = idx < n_elements
        x = tl.load(in_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        r = _acos_body(x)
        tl.store(out_ptr + idx, r.to(OUT_DT), mask=mask)
    else:
        x = tl.load(in_ptr + idx).to(tl.float32)
        r = _acos_body(x)
        tl.store(out_ptr + idx, r.to(OUT_DT))


def _meta_table(srcs, dsts, numels, device):
    merged = (
        tuple(t.data_ptr() for t in srcs)
        + tuple(t.data_ptr() for t in dsts)
        + tuple(numels)
    )
    key = (device, merged)
    meta = _META_CACHE.get(key)
    if meta is None:
        # Blocking copy on a miss so the immutable table is complete before
        # another stream can hit this cache entry.
        meta = torch.tensor(merged, dtype=torch.int64).to(device)
        if len(_META_CACHE) >= META_CACHE_LIMIT:
            _META_CACHE.clear()
        _META_CACHE[key] = meta
    return meta


def _launch_direct(x, out):
    n = x.numel()
    block, num_warps, bsl = _pick_block(n)
    need_mask = n % block != 0
    grid = (triton.cdiv(n, block),)
    kwargs = dict(
        num_warps=num_warps,
        unroll_num=UNROLL_NUM,
        isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
    )
    if bsl:
        kwargs["buffer_size_limit"] = bsl
    _foreach_acos_direct_kernel[grid](x, out, n, block, need_mask, **kwargs)


def _launch_group(srcs, dsts, in_dtype, out_dtype, device):
    numels = [t.numel() for t in srcs]
    max_numel = max(numels)
    if max_numel == 0:
        return

    homogeneous = all(n == max_numel for n in numels)
    # Big tensors: one direct-argument launch each (full-bandwidth block-DMA).
    # Homogeneous 16-bit groups keep the fused launch: the metadata kernel
    # measured ~4% faster there while fp32 loses on the indirect pointer path.
    if max_numel >= LARGE_THRESHOLD:
        block, _, _ = _pick_block(max_numel)
        use_list = (
            homogeneous
            and out_dtype in (torch.float16, torch.bfloat16)
            and triton.cdiv(max_numel, block) <= 65535
        )
        if not use_list:
            for x, o in zip(srcs, dsts):
                if x.numel():
                    _launch_direct(x, o)
            return

    # Small / host-bound (and homogeneous 16-bit large): one fused metadata
    # launch over the whole group.
    nt = len(srcs)
    block, num_warps, bsl = _pick_block(max_numel)
    need_mask = (not homogeneous) or (max_numel % block != 0)

    meta = _meta_table(srcs, dsts, numels, device)

    grid = (nt, triton.cdiv(max_numel, block))
    kwargs = dict(
        num_warps=num_warps,
        unroll_num=UNROLL_NUM,
        isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
    )
    if bsl:
        kwargs["buffer_size_limit"] = bsl
    _foreach_acos_list_kernel[grid](
        meta,
        nt,
        tl_dtype(in_dtype),
        tl_dtype(out_dtype),
        block,
        need_mask,
        **kwargs,
    )


def _all_float(tensors):
    return all(t.dtype.is_floating_point for t in tensors)


def _has_overlap(tensors):
    """Whether any two tensors in an in-place list touch the same bytes.

    Native in-place foreach applies the unary op to each list entry in order,
    so aliasing entries (repeated tensor or overlapping views) must not be
    written concurrently by one fused launch.
    """
    spans = []
    for t in tensors:
        if t.numel() == 0:
            continue
        start = t.data_ptr()
        esize = t.element_size()
        if is_flat_addressable(t):
            end = start + t.numel() * esize
        else:
            max_offset = 1 + sum(
                (dim - 1) * stride for dim, stride in zip(t.shape, t.stride())
            )
            end = start + max_offset * esize
        spans.append((start, end))
    if len(spans) < 2:
        return False
    spans.sort()
    prev_end = spans[0][1]
    for start, end in spans[1:]:
        if start < prev_end:
            return True
        prev_end = end
    return False


def _run(tensors, inplace):
    tensors = check_tensor_list(tensors)
    if inplace and len(tensors) > 1 and _has_overlap(tensors):
        # Sequential per-entry execution, matching ATen's in-place semantics
        # (including its per-entry version bump) for aliased tensor lists.
        for t in tensors:
            _run([t], inplace=True)
        return list(tensors)
    results = [None] * len(tensors)
    buckets = {}  # (device, dtype) -> (srcs, dsts)
    writebacks = []
    direct_inplace = []

    for i, t in enumerate(tensors):
        dtype = t.dtype  # floating only here; out dtype == in dtype
        key = (t.device, dtype)
        if inplace:
            if has_internal_overlap(t):
                raise RuntimeError(
                    "unsupported operation: more than one element of the "
                    "written-to tensor refers to a single memory location. "
                    "Please clone() the tensor before performing the operation."
                )
            if is_flat_addressable(t):
                src = dst = t
                direct_inplace.append(t)
            else:
                src = dst = t.contiguous()
                writebacks.append((t, src))
            results[i] = t
        else:
            src = t if is_flat_addressable(t) else t.contiguous()
            dst = torch.empty_like(src)
            results[i] = dst
        bucket = buckets.setdefault(key, ([], []))
        bucket[0].append(src)
        bucket[1].append(dst)

    for (device, dtype), (srcs, dsts) in buckets.items():
        _launch_group(srcs, dsts, dtype, dtype, device)

    # The kernel writes flat tensors directly, so the storage was not updated
    # through a torch op; bump each in-place entry's version counter like ATen.
    for t in direct_inplace:
        torch.autograd.graph.increment_version(t)

    for dst_view, staged in writebacks:
        dst_view.copy_(staged)

    return results


def _foreach_acos(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ACOS")
    self = check_tensor_list(self)
    if not _all_float(self):  # complex64 / integral -> generic executor
        return apply_unary("acos", self, inplace=False)
    return _run(self, inplace=False)


def _foreach_acos_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_ACOS_")
    self = check_tensor_list(self)
    if not _all_float(self):
        return apply_unary("acos", self, inplace=True)
    _run(self, inplace=True)
    return None
