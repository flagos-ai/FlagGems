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

"""Triton implementation of aten::_foreach_max.

Computes one full reduction (maximum over all elements) per input tensor and
returns a list of 0-dim tensors preserving each input's dtype/device.

Semantics matched to torch.max full reduction:
  * NaN propagates (any NaN element forces a NaN result),
  * the reduction identity is the dtype minimum / -inf,
  * a zero-element input raises RuntimeError like torch.max does,
  * inputs are never mutated, and the returned tensors never alias inputs.

Architecture: tensors of one dtype/device are batched into a single fused
launch with grid (chunks, tensors); the input pointer is selected
by program_id(1), so a list of up to 32 same-dtype tensors costs one
reduction launch plus one small combine launch regardless of the list length.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_reduction import _foreach_max as default_foreach_max
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


# Fixed reduction tiles balance occupancy and the partial-result workspace.
_BLOCK = 4096
_MAX_PROGS = 480
_NUM_WARPS = 8

# mode: 0 = float compare with an fp32 lane accumulator (fp32/fp16/bf16),
#       2 = integer compare, 3 = float64 compare
_MODE_TABLE = {
    torch.float64: (3, float("-inf")),
    torch.float32: (0, float("-inf")),
    torch.float16: (0, float("-inf")),
    torch.bfloat16: (0, float("-inf")),
    torch.int64: (2, -(1 << 63)),
    torch.int32: (2, -(1 << 31)),
    torch.int16: (2, -(1 << 15)),
    torch.int8: (2, -128),
    torch.uint8: (2, 0),
    torch.bool: (2, -128),
}


@triton.jit
def _fmax(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _imax(a, b):
    return tl.maximum(a, b)


@libentry()
@triton.jit
def _fused_combine(
    part_ptr,
    out_ptr,
    P,
    IDENT: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
):
    k = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(part_ptr + k * P + offs, mask=offs < P, other=IDENT)
    if MODE == 0:
        val = tl.reduce(x.to(tl.float32), 0, _fmax).to(part_ptr.dtype.element_ty)
    elif MODE == 3:
        val = tl.reduce(x, 0, _fmax)
    else:
        val = tl.reduce(x, 0, _imax)
    tl.store(out_ptr + k, val)


@libentry()
@triton.jit
def _strided_kernel(
    x_ptr,
    out_ptr,
    part_ptr,
    n,
    chunk,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    IDENT: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    DIRECT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int32)
    start = pid * chunk
    end = tl.minimum(n, start + chunk)
    base = start + tl.arange(0, BLOCK).to(tl.int32)
    n_tiles = tl.cdiv(end - start, BLOCK)
    NDIM: tl.constexpr = len(SHAPE)

    off = tl.zeros([BLOCK], tl.int32)
    rem = base
    for d in tl.static_range(NDIM - 1, -1, -1):
        idx = rem % SHAPE[d]
        rem = rem // SHAPE[d]
        off += idx * STRIDE[d]
    x0 = tl.load(x_ptr + off, mask=base < end, other=IDENT)
    if MODE == 0:
        acc = x0.to(tl.float32)
    else:
        acc = x0

    for i in range(1, n_tiles):
        lidx = base + i * BLOCK
        off = tl.zeros([BLOCK], tl.int32)
        rem = lidx
        for d in tl.static_range(NDIM - 1, -1, -1):
            idx = rem % SHAPE[d]
            rem = rem // SHAPE[d]
            off += idx * STRIDE[d]
        y = tl.load(x_ptr + off, mask=lidx < end, other=IDENT)
        if MODE == 0:
            acc = _fmax(acc, y.to(tl.float32))
        elif MODE == 3:
            acc = _fmax(acc, y)
        else:
            acc = _imax(acc, y)

    if MODE == 2:
        val = tl.reduce(acc, 0, _imax)
    else:
        val = tl.reduce(acc, 0, _fmax)
    if MODE == 0:
        val = val.to(x_ptr.dtype.element_ty)
    if DIRECT:
        tl.store(out_ptr, val)
    else:
        tl.store(part_ptr + pid, val)


@libentry()
@triton.jit
def _strided_combine(
    part_ptr,
    out_ptr,
    p,
    IDENT: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    x = tl.load(part_ptr + offs, mask=offs < p, other=IDENT)
    if MODE == 0:
        val = tl.reduce(x.to(tl.float32), 0, _fmax).to(part_ptr.dtype.element_ty)
    elif MODE == 3:
        val = tl.reduce(x, 0, _fmax)
    else:
        val = tl.reduce(x, 0, _imax)
    tl.store(out_ptr, val)


_EMPTY_MSG = (
    "max(): Expected reduction dim to be specified for input.numel() == 0. "
    "Specify the reduction dim with the 'dim' argument."
)


def _progs(n):
    tiles = -(-n // _BLOCK)
    return 1 if tiles <= 1 else min(_MAX_PROGS, tiles)


@libentry()
@triton.jit
def _batch_max(
    X,
    OUT,
    PART,
    SIZES: tl.constexpr,
    P: tl.constexpr,
    IDENT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(1)
    ptr = X[0]
    n = tl.full((), SIZES[0], tl.int32)
    for i in tl.static_range(1, len(X)):
        ptr = tl.where(slot == i, X[i], ptr)
        n = tl.where(slot == i, SIZES[i], n)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(ptr + idx, idx < n, other=IDENT)
    if MODE == 0:
        x = x.to(tl.float32)
    if MODE == 2:
        val = tl.reduce(x, 0, _imax)
    else:
        val = tl.reduce(x, 0, _fmax)
    if P == 1:
        tl.store(OUT + slot, val)
    else:
        tl.store(PART + slot * P + tl.program_id(0), val)


def _run(self):
    tensors = list(self)
    nt = len(tensors)
    if nt == 0:
        return []

    outs = [None] * nt
    raw = [None] * nt
    groups = {}
    for i, t in enumerate(tensors):
        if t.numel() == 0:
            raise RuntimeError(_EMPTY_MSG)
        groups.setdefault((t.device, t.dtype), []).append(i)

    for (dev, dt), idxs in groups.items():
        sdt = torch.int8 if dt is torch.bool else dt
        mode, ident = _MODE_TABLE[dt]
        is_bool = dt is torch.bool
        cw = []
        sw = []
        for i in idxs:
            t = tensors[i]
            w = t.view(torch.int8) if is_bool else t
            if t.is_contiguous():
                cw.append(w)
            else:
                sw.append((i, w))
        buf = torch.empty(len(idxs), dtype=sdt, device=dev)
        # contiguous tensors take buffer slots [0, len(cw)), strided ones follow
        slots = buf.unbind(0)
        pos = 0
        for i in idxs:
            if tensors[i].is_contiguous():
                raw[i] = slots[pos]
                outs[i] = slots[pos].view(torch.bool) if is_bool else slots[pos]
                pos += 1
        for i, w in sw:
            raw[i] = slots[pos]
            outs[i] = slots[pos].view(torch.bool) if is_bool else slots[pos]
            pos += 1

        nc = len(cw)
        for start in range(0, nc, 32):
            work = cw[start : start + 32]
            ns = tuple(w.numel() for w in work)
            block = min(4096, triton.next_power_of_2(max(ns)))
            parts = triton.cdiv(max(ns), block)
            obuf = buf if start == 0 else buf.narrow(0, start, len(work))
            part = (
                obuf
                if parts == 1
                else torch.empty((len(work), parts), dtype=sdt, device=dev)
            )
            _batch_max[(parts, len(work))](
                tuple(work),
                obuf,
                part,
                ns,
                parts,
                ident,
                mode,
                block,
                num_warps=4,
            )
            if parts > 1:
                _fused_combine[(len(work),)](
                    part,
                    obuf,
                    parts,
                    IDENT=ident,
                    BLOCK=triton.next_power_of_2(parts),
                    MODE=mode,
                    num_warps=4,
                )

        for i, w in sw:
            n = w.numel()
            p = _progs(n)
            chunk = -(-n // p)
            if p > 1:
                chunk = -(-chunk // _BLOCK) * _BLOCK
                p = -(-n // chunk)
            direct = p == 1
            out = raw[i]
            if direct:
                part = out
            else:
                part = torch.empty(p, dtype=sdt, device=dev)
            _strided_kernel[(p,)](
                w,
                out,
                part,
                n,
                chunk,
                SHAPE=tuple(w.shape),
                STRIDE=tuple(w.stride()),
                IDENT=ident,
                BLOCK=_BLOCK,
                MODE=mode,
                DIRECT=direct,
                num_warps=_NUM_WARPS,
            )
            if not direct:
                _strided_combine[(1,)](
                    part,
                    out,
                    p,
                    IDENT=ident,
                    BLOCK=triton.next_power_of_2(p),
                    MODE=mode,
                    num_warps=4,
                )

    return outs


def _foreach_max(self):
    logger.debug("GEMS_MTHREADS _FOREACH_MAX")
    if not isinstance(self, (list, tuple)) or not self:
        return default_foreach_max(self)
    if any(
        not isinstance(t, torch.Tensor)
        or t.device.type != "musa"
        or t.dtype not in _SUPPORTED_DTYPES
        or t.numel() == 0
        or t.numel() >= 2**31
        for t in self
    ):
        return default_foreach_max(self)
    device = self[0].device
    if any(t.device != device for t in self):
        return default_foreach_max(self)
    with torch_device_fn.device(device):
        return _run(self)
