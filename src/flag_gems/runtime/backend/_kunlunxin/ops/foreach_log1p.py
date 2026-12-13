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

"""Kunlunxin (XPU) override for ``aten::_foreach_log1p``.

``tl.log`` maps to a hardware SFU op, so the bottleneck is the launch layer, not
the math. log1p is bandwidth-bound. Dispatch:
  * large tensors (>= 1M): one direct-argument launch each (pointers as kernel
    args enable wide block-DMA), wide tile + buffer_size_limit.
  * small tensors: one fused metadata launch per (device, dtype) group to avoid
    the per-tensor launch floor.
  * complex / integer: delegate to the generic executor.

Float launches use isCloseVectorization=True: the open-vectorized log can
miscompile bf16 (elements off by +ln2) and is also slower here.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.ops._foreach_unary import apply_unary
from flag_gems.ops._foreach_unary import logger as _family_logger
from flag_gems.utils.foreach import (
    check_tensor_list,
    has_internal_overlap,
    is_flat_addressable,
    tl_dtype,
)

logger = logging.getLogger(__name__)

_LARGE = 1 << 20
_LARGE_BLOCK = 65536
_LARGE_WARPS = 32
_BSL = 8192
_UNROLL = 16
_SMALL_MAX_BLOCK = 16384


@triton.jit
def _log1p_direct_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    else:
        x = tl.load(x_ptr + idx)
    out = tl.log(1.0 + x.to(tl.float32)).to(y_ptr.dtype.element_ty)
    if NEED_MASK:
        tl.store(y_ptr + idx, out, mask=mask)
    else:
        tl.store(y_ptr + idx, out)


@triton.jit
def _log1p_fused_kernel(
    meta_ptr,
    NT: tl.constexpr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # meta (int64): [0,NT) in ptrs | [NT,2NT) out ptrs | [2NT,3NT) numels
    t = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK
    in_ptr = tl.load(meta_ptr + t).to(tl.pointer_type(DT))
    out_ptr = tl.load(meta_ptr + NT + t).to(tl.pointer_type(DT))
    n_elements = tl.load(meta_ptr + 2 * NT + t)
    idx = offset + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = idx < n_elements
        x = tl.load(in_ptr + idx, mask=mask, other=0.0)
    else:
        x = tl.load(in_ptr + idx)
    out = tl.log(1.0 + x.to(tl.float32)).to(DT)
    if NEED_MASK:
        tl.store(out_ptr + idx, out, mask=mask)
    else:
        tl.store(out_ptr + idx, out)


def _vec_kwargs(dtype):
    # Close vectorization for every float dtype (matches single-tensor
    # log1p.py): fixes bf16 +ln2 miscompile and the closed path is faster here.
    return {"isCloseVectorization": True}


def _launch_direct(src, dst, dtype):
    n = src.numel()
    block = _LARGE_BLOCK
    need_mask = n % block != 0
    grid = (triton.cdiv(n, block),)
    _log1p_direct_kernel[grid](
        src,
        dst,
        n,
        block,
        need_mask,
        num_warps=_LARGE_WARPS,
        buffer_size_limit=_BSL,
        unroll_num=_UNROLL,
        isCloseMemoryAsync=False,
        **_vec_kwargs(dtype),
    )


def _launch_small_group(srcs, dsts, dtype, device):
    numels = [t.numel() for t in srcs]
    max_numel = max(numels)
    if max_numel == 0:
        return
    nt = len(srcs)
    block = min(_SMALL_MAX_BLOCK, triton.next_power_of_2(max_numel))
    num_warps = 4 if block <= 2048 else 8
    homogeneous = all(n == max_numel for n in numels)
    need_mask = (not homogeneous) or (max_numel % block != 0)
    meta_cpu = torch.tensor(
        [t.data_ptr() for t in srcs] + [t.data_ptr() for t in dsts] + numels,
        dtype=torch.int64,
    )
    meta = meta_cpu.to(device, non_blocking=True)
    grid = (nt, triton.cdiv(max_numel, block))
    _log1p_fused_kernel[grid](
        meta,
        nt,
        tl_dtype(dtype),
        block,
        need_mask,
        num_warps=num_warps,
        **_vec_kwargs(dtype),
    )


def _fast(tensors, inplace):
    results = [None] * len(tensors)
    small_buckets = {}  # (device, dtype) -> (srcs, dsts)
    writebacks = []

    for i, t in enumerate(tensors):
        dtype = t.dtype  # floating, non-complex (checked by caller)
        if inplace:
            if has_internal_overlap(t):
                raise RuntimeError(
                    "unsupported operation: more than one element of the "
                    "written-to tensor refers to a single memory location. "
                    "Please clone() the tensor before performing the operation."
                )
            if is_flat_addressable(t):
                src = dst = t
            else:
                src = dst = t.contiguous()
                writebacks.append((t, src))
            results[i] = t
        else:
            src = t if is_flat_addressable(t) else t.contiguous()
            dst = torch.empty_like(src)
            results[i] = dst

        if src.numel() >= _LARGE:
            _launch_direct(src, dst, dtype)
        else:
            bucket = small_buckets.setdefault((t.device, dtype), ([], []))
            bucket[0].append(src)
            bucket[1].append(dst)

    for (device, dtype), (srcs, dsts) in small_buckets.items():
        _launch_small_group(srcs, dsts, dtype, device)

    for dst_view, staged in writebacks:
        dst_view.copy_(staged)

    return results


# ---------------------------------------------------------------------------
# Candidate replacement (generation166 .best_kernel.py,
# sha256 89d3ccec4bcf8c94875e47619ff5ac3be377963fa6f756d5b987fae0e8d75f2e).
#
# One fused launch per homogeneous (device, dtype, shape) list of up to 16
# tensors; per-tensor tile kernels otherwise.  Used for the floating dtypes the
# candidate was measured on (fp16/fp32/bf16); complex, fp64, bool and integral
# inputs keep the shared executor / previous vendor paths so master contracts
# are not narrowed.  Math is libdevice.log1p for bf16 and tl.log(1+x) for the
# other two, as in the frozen candidate.
# ---------------------------------------------------------------------------
_MAX_T = 16
_NCTAS = 128
_SMALL_NUMEL = 2048 * 64
_BAD_TILE = 32768
_BAD_TILE_FALLBACK = 16384
_UNROLL = 8
_BUFFER_LIMIT = 4096
_BIG_TILE = 1 << 16
_BIG_WARPS = 4
_CTA_TARGET = {torch.bfloat16: 64}
_FALLBACK_BLOCK = 1024
_CANDIDATE_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))


@triton.jit
def _log1p_tile_kernel(x_ptr, out_ptr, num_tasks, tile_size: tl.constexpr):
    tid = tl.program_id(0) * tile_size + tl.arange(0, tile_size)
    mask = tid < num_tasks
    x = tl.load(x_ptr + tid, mask=mask).to(tl.float32)
    y = libdevice.log1p(x)
    tl.store(out_ptr + tid, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _log1p_group_kernel(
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
    num_tasks,
    tile_size: tl.constexpr,
    NT: tl.constexpr,
    MASKED: tl.constexpr,
    LOG_MATH: tl.constexpr,
):
    t = tl.program_id(1)
    ip = p0
    op = o0
    if NT > 1:
        ip = tl.where(t == 1, p1, ip)
        op = tl.where(t == 1, o1, op)
    if NT > 2:
        ip = tl.where(t == 2, p2, ip)
        op = tl.where(t == 2, o2, op)
    if NT > 3:
        ip = tl.where(t == 3, p3, ip)
        op = tl.where(t == 3, o3, op)
    if NT > 4:
        ip = tl.where(t == 4, p4, ip)
        op = tl.where(t == 4, o4, op)
    if NT > 5:
        ip = tl.where(t == 5, p5, ip)
        op = tl.where(t == 5, o5, op)
    if NT > 6:
        ip = tl.where(t == 6, p6, ip)
        op = tl.where(t == 6, o6, op)
    if NT > 7:
        ip = tl.where(t == 7, p7, ip)
        op = tl.where(t == 7, o7, op)
    if NT > 8:
        ip = tl.where(t == 8, p8, ip)
        op = tl.where(t == 8, o8, op)
    if NT > 9:
        ip = tl.where(t == 9, p9, ip)
        op = tl.where(t == 9, o9, op)
    if NT > 10:
        ip = tl.where(t == 10, p10, ip)
        op = tl.where(t == 10, o10, op)
    if NT > 11:
        ip = tl.where(t == 11, p11, ip)
        op = tl.where(t == 11, o11, op)
    if NT > 12:
        ip = tl.where(t == 12, p12, ip)
        op = tl.where(t == 12, o12, op)
    if NT > 13:
        ip = tl.where(t == 13, p13, ip)
        op = tl.where(t == 13, o13, op)
    if NT > 14:
        ip = tl.where(t == 14, p14, ip)
        op = tl.where(t == 14, o14, op)
    if NT > 15:
        ip = tl.where(t == 15, p15, ip)
        op = tl.where(t == 15, o15, op)
    tid = tl.program_id(0) * tile_size + tl.arange(0, tile_size)
    if MASKED:
        mask = tid < num_tasks
        x = tl.load(ip + tid, mask=mask).to(tl.float32)
        if LOG_MATH:
            y = tl.log(1.0 + x)
        else:
            y = libdevice.log1p(x)
        tl.store(op + tid, y.to(op.dtype.element_ty), mask=mask)
    else:
        x = tl.load(ip + tid).to(tl.float32)
        if LOG_MATH:
            y = tl.log(1.0 + x)
        else:
            y = libdevice.log1p(x)
        tl.store(op + tid, y.to(op.dtype.element_ty))


@triton.jit
def _log1p_strided_kernel(
    x_ptr,
    out_ptr,
    n_elem,
    s0,
    s1,
    s2,
    s3,
    xs0,
    xs1,
    xs2,
    xs3,
    os0,
    os1,
    os2,
    os3,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    rem = offs
    i3 = rem % s3
    rem = rem // s3
    i2 = rem % s2
    rem = rem // s2
    i1 = rem % s1
    i0 = rem // s1
    xoff = i0 * xs0 + i1 * xs1 + i2 * xs2 + i3 * xs3
    ooff = i0 * os0 + i1 * os1 + i2 * os2 + i3 * os3
    x = tl.load(x_ptr + xoff, mask=mask, other=0)
    y = libdevice.log1p(x.to(tl.float32))
    tl.store(out_ptr + ooff, y.to(out_ptr.dtype.element_ty), mask=mask)


def _out_dtype(x):
    if x.is_floating_point():
        return x.dtype
    return torch.get_default_dtype()


def _pad4(seq, fill):
    seq = list(seq)
    return [fill] * (4 - len(seq)) + seq


def _tile_params(num_tasks, dtype=None):
    n = num_tasks
    if n <= _SMALL_NUMEL:
        tile = 1 << (n - 1).bit_length()
    else:
        target = _CTA_TARGET.get(dtype, _NCTAS)
        tile = 1 << ((n + target - 1) // target - 1).bit_length()
        if tile == _BAD_TILE:
            tile = _BAD_TILE_FALLBACK
    nctas = -(-n // tile)
    if tile >= _BIG_TILE:
        num_warps = _BIG_WARPS
    else:
        num_warps = 4 if tile < 2048 else (8 if tile < 4096 else 16)
    return nctas, tile, num_warps


def _launch_one(x, out, n):
    nctas, tile, num_warps = _tile_params(n, x.dtype)
    _log1p_tile_kernel[(nctas,)](
        x,
        out,
        n,
        tile_size=tile,
        num_warps=num_warps,
        buffer_size_limit=_BUFFER_LIMIT,
        unroll_num=_UNROLL,
    )


def _launch_group(xs, outs, n):
    nt = len(xs)
    nctas, tile, num_warps = _tile_params(n, xs[0].dtype)
    ins = xs if type(xs) is list else list(xs)
    os_ = outs if type(outs) is list else list(outs)
    pad = _MAX_T - nt
    if pad:
        args = ins + [ins[0]] * pad + os_ + [os_[0]] * pad
    else:
        args = ins + os_
    _log1p_group_kernel[(nctas, nt)](
        *args,
        n,
        tile_size=tile,
        NT=nt,
        MASKED=(nctas * tile != n),
        LOG_MATH=(ins[0].dtype != torch.bfloat16),
        num_warps=num_warps,
        buffer_size_limit=_BUFFER_LIMIT,
        unroll_num=_UNROLL,
    )


def _strided_launch(x, out):
    n = x.numel()
    shape = _pad4(x.shape, 1)
    xst = _pad4(x.stride(), 0)
    ost = _pad4(out.stride(), 0)
    _log1p_strided_kernel[(triton.cdiv(n, _FALLBACK_BLOCK),)](
        x,
        out,
        n,
        shape[0],
        shape[1],
        shape[2],
        shape[3],
        xst[0],
        xst[1],
        xst[2],
        xst[3],
        ost[0],
        ost[1],
        ost[2],
        ost[3],
        BLOCK=_FALLBACK_BLOCK,
        num_warps=4,
    )


def _is_dense_perm(x):
    nd = x.ndim
    if nd == 0:
        return True
    step = 1
    for d in sorted(range(nd), key=lambda i: -x.stride(i)):
        if x.shape[d] != 1:
            if x.stride(d) != step:
                return False
            step *= x.shape[d]
    return True


def _one(x):
    dtype = _out_dtype(x)
    if x.is_complex():
        raise RuntimeError("log1p: complex dtypes are not supported on this device")
    if x.is_contiguous():
        n = x.numel()
        out = torch.empty(x.shape, dtype=dtype, device=x.device)
        if n == 0:
            return out
        _launch_one(x, out, n)
        return out
    if _is_dense_perm(x):
        ndim = x.ndim
        perm = sorted(range(ndim), key=lambda d: -x.stride(d))
        xp = x.permute(perm)
        inv = sorted(range(ndim), key=lambda d: perm.index(d))
        out = torch.empty(xp.shape, dtype=dtype, device=x.device)
        n = xp.numel()
        if n == 0:
            return out.permute(inv)
        _launch_one(xp, out, n)
        return out.permute(inv)
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    if x.numel() == 0:
        return out
    if x.ndim <= 4:
        _strided_launch(x, out)
        return out
    raise RuntimeError("log1p: unsupported layout for tensors with more than 4 dims")


def _candidate_layout_ok(x):
    """Whether ``_one`` can address ``x`` without narrowing the op contract.

    ``_one`` covers contiguous tensors, dense permutations and <=4-D strided
    views.  A non-contiguous view with more than four dimensions cannot be
    expressed by either candidate kernel, so the caller falls back to the
    previous vendor implementation instead of raising where master succeeded.
    """
    return x.is_contiguous() or _is_dense_perm(x) or x.ndim <= 4


def _one_list(items):
    if all(_candidate_layout_ok(x) for x in items):
        return [_one(x) for x in items]
    return _fast(items, inplace=False)


def _candidate_run(self):
    items = self
    n_items = len(items)
    if n_items == 0:
        raise RuntimeError("Tensor list must have at least one tensor.")
    first = items[0]
    dtype = first.dtype
    if dtype.is_floating_point and first.is_contiguous():
        shape0 = first.shape
        dev_index = first.device.index
        for x in items:
            if (
                x.dtype != dtype
                or x.get_device() != dev_index
                or x.shape != shape0
                or not x.is_contiguous()
            ):
                return _one_list(items)
        outs = [torch.empty_like(x) for x in items]
        n = shape0.numel()
        if n:
            if n_items <= _MAX_T:
                _launch_group(items, outs, n)
            else:
                for start in range(0, n_items, _MAX_T):
                    _launch_group(
                        items[start : start + _MAX_T], outs[start : start + _MAX_T], n
                    )
        return outs
    return _one_list(items)


def _foreach_log1p(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG1P")
    _family_logger.debug("GEMS _FOREACH_LOG1P")
    self = check_tensor_list(self)
    if all(t.dtype in _CANDIDATE_DTYPES for t in self):
        return _candidate_run(self)
    return apply_unary("log1p", self, inplace=False)


def _foreach_log1p_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_LOG1P_")
    _family_logger.debug("GEMS _FOREACH_LOG1P_")
    self = check_tensor_list(self)
    if all(t.is_floating_point() and not t.dtype.is_complex for t in self):
        _fast(self, inplace=True)
        return None
    apply_unary("log1p", self, inplace=True)
    return None
