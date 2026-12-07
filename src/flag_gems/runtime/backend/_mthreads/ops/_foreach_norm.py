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

"""Batched MUSA foreach norms with one block per contiguous input tile.

A single partial-reduction launch handles up to sixteen tensors. A second
launch combines those partials, while tiny inputs finish in the first launch.
Non-contiguous inputs retain a stride-aware reduction.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_reduction import _foreach_norm as default_foreach_norm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


_NUM_SLOTS = 16
# Fixed tiles bound the partial workspace and keep per-tensor reductions parallel.
_BLOCK = 4096
_NUM_WARPS = 8
_MAXDIM = 8

_M_ZERO = 0
_M_P1 = 1
_M_P2 = 2
_M_MAX = 3
_M_MIN = 4
_M_GEN = 5


@triton.jit
def _acc_init(MODE: tl.constexpr, BLOCK: tl.constexpr):
    if MODE == 3:
        return tl.full((BLOCK,), -float("inf"), tl.float32)
    elif MODE == 4:
        return tl.full((BLOCK,), float("inf"), tl.float32)
    return tl.zeros((BLOCK,), tl.float32)


@triton.jit
def _acc_update(acc, xv, m, ORD: tl.constexpr, MODE: tl.constexpr):
    if MODE == 0:
        acc = acc + tl.where(xv != 0.0, 1.0, 0.0)
    elif MODE == 1:
        acc = acc + tl.abs(xv)
    elif MODE == 2:
        acc = acc + xv * xv
    elif MODE == 3:
        acc = tl.maximum(
            acc,
            tl.where(m, tl.abs(xv), -float("inf")),
            propagate_nan=tl.PropagateNan.ALL,
        )
    elif MODE == 4:
        acc = tl.minimum(
            acc,
            tl.where(m, tl.abs(xv), float("inf")),
            propagate_nan=tl.PropagateNan.ALL,
        )
    else:
        acc = acc + tl.where(m, tl_extra_shim.pow(tl.abs(xv), ORD), 0.0)
    return acc


@triton.jit
def _nan_max(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _nan_min(a, b):
    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _acc_reduce(acc, MODE: tl.constexpr):
    if MODE == 3:
        return tl.reduce(acc, 0, _nan_max)
    elif MODE == 4:
        return tl.reduce(acc, 0, _nan_min)
    return tl.sum(acc, 0)


@triton.jit
def _finalize_scalar(s, ORD: tl.constexpr, MODE: tl.constexpr):
    if MODE == 2:
        s = tl.sqrt(s)
    elif MODE == 5:
        s = tl_extra_shim.pow(s, 1.0 / ORD)
    return s


@triton.jit
def _cast_load(xv, CAST: tl.constexpr):
    if CAST == 1:
        xv = xv.to(tl.float16).to(tl.float32)
    elif CAST == 2:
        xv = xv.to(tl.bfloat16).to(tl.float32)
    elif CAST == 3:
        xv = xv.to(tl.float32)
    return xv


@libentry()
@triton.jit
def _finalize_kernel(
    part_ptr, out_ptr, cpb, ORD: tl.constexpr, MODE: tl.constexpr, BLOCKP: tl.constexpr
):
    slot = tl.program_id(0)
    base = part_ptr + slot * cpb
    acc = _acc_init(MODE, BLOCKP)
    for start in range(0, cpb, BLOCKP):
        offs = start + tl.arange(0, BLOCKP)
        m = offs < cpb
        p = tl.load(base + offs, mask=m, other=0.0)
        if MODE == 3:
            acc = _nan_max(acc, tl.where(m, p, -float("inf")))
        elif MODE == 4:
            acc = _nan_min(acc, tl.where(m, p, float("inf")))
        else:
            acc = acc + tl.where(m, p, 0.0)
    tl.store(out_ptr + slot, _finalize_scalar(_acc_reduce(acc, MODE), ORD, MODE))


@libentry()
@triton.jit
def _strided_kernel(
    x_ptr,
    out_ptr,
    n,
    ORD: tl.constexpr,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    NDIM: tl.constexpr,
    MODE: tl.constexpr,
    CAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    acc = _acc_init(MODE, BLOCK)
    for start in range(0, n, BLOCK):
        idx = (start + tl.arange(0, BLOCK)).to(tl.int32)
        m = idx < n
        rem = idx
        addr = tl.zeros((BLOCK,), dtype=tl.int32)
        if NDIM > 0:
            addr = addr + (rem % s0) * t0
            rem = rem // s0
        if NDIM > 1:
            addr = addr + (rem % s1) * t1
            rem = rem // s1
        if NDIM > 2:
            addr = addr + (rem % s2) * t2
            rem = rem // s2
        if NDIM > 3:
            addr = addr + (rem % s3) * t3
            rem = rem // s3
        if NDIM > 4:
            addr = addr + (rem % s4) * t4
            rem = rem // s4
        if NDIM > 5:
            addr = addr + (rem % s5) * t5
            rem = rem // s5
        if NDIM > 6:
            addr = addr + (rem % s6) * t6
            rem = rem // s6
        if NDIM > 7:
            addr = addr + (rem % s7) * t7
        x = tl.load(x_ptr + addr, mask=m, other=0.0)
        xv = _cast_load(x.to(tl.float32), CAST)
        acc = _acc_update(acc, xv, m, ORD, MODE)
    tl.store(out_ptr, _finalize_scalar(_acc_reduce(acc, MODE), ORD, MODE))


def _mode_of(p):
    try:
        fp = float(p)
    except Exception:
        fp = 2.0
    if fp != fp:
        return _M_GEN, fp
    if fp == 0.0:
        return _M_ZERO, fp
    if fp == 1.0:
        return _M_P1, fp
    if fp == 2.0:
        return _M_P2, fp
    if fp == float("inf"):
        return _M_MAX, fp
    if fp == float("-inf"):
        return _M_MIN, fp
    return _M_GEN, fp


def _out_dtype(t, dtype):
    if dtype is not None:
        return dtype
    if t.is_complex():
        return torch.float32
    if t.is_floating_point():
        return t.dtype
    return torch.get_default_dtype()


def _cast_code(dtype):
    if dtype is None:
        return 0
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    if dtype == torch.float32:
        return 3
    return 0


@libentry()
@triton.jit
def _batch_norm(
    X,
    OUT,
    PART,
    SIZES: tl.constexpr,
    P: tl.constexpr,
    ORD: tl.constexpr,
    MODE: tl.constexpr,
    CAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(1)
    ptr = X[0]
    n = tl.full((), SIZES[0], tl.int32)
    for i in tl.static_range(1, len(X)):
        ptr = tl.where(slot == i, X[i], ptr)
        n = tl.where(slot == i, SIZES[i], n)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    x = _cast_load(tl.load(ptr + idx, mask, other=0).to(tl.float32), CAST)
    acc = _acc_update(_acc_init(MODE, BLOCK), x, mask, ORD, MODE)
    val = _acc_reduce(acc, MODE)
    if P == 1:
        tl.store(OUT + slot, _finalize_scalar(val, ORD, MODE))
    else:
        tl.store(PART + slot * P + tl.program_id(0), val)


def _launch_group(tensors, mode, ord_val, cast, out_dt):
    ns = tuple(t.numel() for t in tensors)
    block = min(4096, triton.next_power_of_2(max(1, max(ns))))
    cpb = triton.cdiv(max(ns), block)
    cpb = max(1, cpb)
    out = torch.empty(len(tensors), dtype=out_dt, device=tensors[0].device)
    part = (
        out
        if cpb == 1
        else torch.empty(
            (len(tensors), cpb), dtype=torch.float32, device=tensors[0].device
        )
    )
    _batch_norm[(cpb, len(tensors))](
        tuple(tensors),
        out,
        part,
        ns,
        cpb,
        ord_val,
        mode,
        cast,
        block,
        num_warps=4,
    )
    if cpb > 1:
        _finalize_kernel[(len(tensors),)](
            part,
            out,
            cpb,
            ORD=ord_val,
            MODE=mode,
            BLOCKP=min(1024, triton.next_power_of_2(cpb)),
            num_warps=4,
        )
    return out.unbind(0)


def _strided_meta(t):
    dims = [(int(s), int(st)) for s, st in zip(t.shape, t.stride()) if int(s) != 1]
    dims = sorted(dims, key=lambda x: x[1])
    collapsed = []
    for sz, st in dims:
        if collapsed and st == collapsed[-1][1] * collapsed[-1][0]:
            psz, pst = collapsed[-1]
            collapsed[-1] = (psz * sz, pst)
        else:
            collapsed.append((sz, st))
    if len(collapsed) > _MAXDIM:
        raise NotImplementedError("too many non-collapsible dimensions")
    shapes = [1] * _MAXDIM
    strides = [0] * _MAXDIM
    for i, (sz, st) in enumerate(collapsed):
        shapes[i] = sz
        strides[i] = st
    return shapes, strides, len(collapsed)


def _norm_strided(t, mode, ord_val, dtype):
    n = t.numel()
    out = torch.empty((), dtype=_out_dtype(t, dtype), device=t.device)
    shapes, strides, nd = _strided_meta(t)
    _strided_kernel[(1,)](
        t,
        out,
        n,
        ord_val,
        *shapes,
        *strides,
        NDIM=nd,
        MODE=mode,
        CAST=_cast_code(dtype),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out


def _run(self, ord=2, dtype=None):
    tensors = self
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    g = len(tensors)
    if g == 0:
        return []
    mode, ord_val = _mode_of(2 if ord is None else ord)
    cast = _cast_code(dtype)

    if g <= _NUM_SLOTS:
        t0 = tensors[0]
        dt0 = t0.dtype
        dev0 = t0.device
        same = t0.is_contiguous()
        if same:
            for t in tensors:
                if t.dtype != dt0 or t.device != dev0 or not t.is_contiguous():
                    same = False
                    break
        if same:
            outs = _launch_group(tensors, mode, ord_val, cast, _out_dtype(t0, dtype))
            return list(outs)[:g]

    results = [None] * g
    groups = {}
    for i, t in enumerate(tensors):
        if not t.is_contiguous():
            results[i] = _norm_strided(t, mode, ord_val, dtype)
            continue
        key = (t.device, t.dtype, _out_dtype(t, dtype), cast)
        bucket = groups.get(key)
        if bucket is None:
            groups[key] = [i]
        else:
            bucket.append(i)
    for key, idxs in groups.items():
        out_dt = key[2]
        for start in range(0, len(idxs), _NUM_SLOTS):
            sub = idxs[start : start + _NUM_SLOTS]
            outs = _launch_group([tensors[i] for i in sub], mode, ord_val, cast, out_dt)
            for j, i in enumerate(sub):
                results[i] = outs[j]
    return results


def _foreach_norm(self, ord=2, dtype=None):
    logger.debug("GEMS_MTHREADS _FOREACH_NORM")
    if not isinstance(self, (list, tuple)) or not self:
        return default_foreach_norm(self, ord, dtype=dtype)
    if dtype is not None and dtype not in _SUPPORTED_DTYPES:
        return default_foreach_norm(self, ord, dtype=dtype)
    if any(
        not isinstance(t, torch.Tensor)
        or t.device.type != "musa"
        or t.dtype not in _SUPPORTED_DTYPES
        or t.numel() == 0
        or t.numel() >= 2**31
        or sum(size != 1 for size in t.shape) > _MAXDIM
        for t in self
    ):
        return default_foreach_norm(self, ord, dtype=dtype)
    device = self[0].device
    if any(t.device != device for t in self):
        return default_foreach_norm(self, ord, dtype=dtype)
    with torch_device_fn.device(device):
        return _run(self, ord, dtype)
