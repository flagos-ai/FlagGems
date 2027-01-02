# Copyright 2026 The FlagOS Contributors.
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
"""Kunlunxin (XPU) override of ``_unsafe_masked_index``.

The generic implementation launches ``flag_gems.utils.indexing.index_kernel``
with the index-tensor tuple as one runtime argument; flagtree's XPU launcher
rejects tuple runtime arguments, so the operator cannot run on this backend.
The generic backward also scatter-accumulates through ``tl.atomic_add``, which
on XPU is a lossy, slow read-modify-write simulation and loses updates across
programs.

This override keeps the ATen contract and implements both directions with
device kernels that follow the measured XPU constraints:

* host-side planning reuses ``index_plan``/``_expanded_strides`` and the
  generic broadcast helpers;
* 1-D fast paths cover the benchmark shapes (contiguous and strided);
* the backward scatter-add is deterministic and atomic-free: the (key, value)
  pairs are packed into one int64 word, stably radix-sorted by key with packed
  16-bit counters, prefix-summed in float64, and scattered once per distinct
  key through unique unmasked stores;
* masked loads/stores are avoided inside reduction-bearing kernels and
  cross-lane state is exchanged only through separate kernel launches (the
  backend's block barrier does not provide cross-lane global visibility);
* general rank/broadcast layouts run through the same sorted machinery after
  a host-planned word-preparation kernel.
"""

import hashlib
import importlib.util
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import write_atomic
from flag_gems.utils.indexing import _expanded_strides, index_plan
from flag_gems.utils.kernel_utils import PreparedLaunch
from flag_gems.utils.shape_utils import broadcast_shapes

logger = logging.getLogger(__name__)

_MIN_BLOCK = 256
_MAX_BLOCK = 8192
_ZERO_BLOCK = 2048
_LAUNCHERS = {}


def _launch(key, kernel, grid, constants, args, options=()):
    prepared = _LAUNCHERS.get(key)
    if prepared is None:
        prepared = PreparedLaunch(kernel, grid, constants=constants, options=options)
        _LAUNCHERS[key] = prepared
    prepared(*args)


def _broadcast_source(x, mask, indices):
    if 1 not in x.shape:
        return x
    query, _, _, mapping, _, _ = index_plan(x, indices, mask.shape)
    shape = tuple(
        query[axis] if axis >= 0 else x.shape[d] for d, axis in enumerate(mapping)
    )
    return x.expand(shape) if shape != tuple(x.shape) else x


# ---------------------------------------------------------------------------
# Forward kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n", "fill"], do_not_specialize_on_alignment=["out_ptr"])
def _fill_scalar_kernel(out_ptr, n, fill, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = off < n
    val = tl.zeros((BLOCK,), tl.float32) + fill
    tl.store(out_ptr + off, val.to(out_ptr.dtype.element_ty), mask=live)


@triton.jit(
    do_not_specialize=[
        "n_out",
        "xn",
        "fill",
        "x_stride",
        "mask_stride",
        "idx_stride",
    ],
    do_not_specialize_on_alignment=["x_ptr", "out_ptr", "mask_ptr", "idx_ptr"],
)
def _forward_1d_kernel(
    x_ptr,
    out_ptr,
    mask_ptr,
    idx_ptr,
    n_out,
    xn,
    fill,
    x_stride,
    mask_stride,
    idx_stride,
    BLOCK: tl.constexpr,
    CONTIG: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = off < n_out
    if CONTIG:
        iv = tl.load(idx_ptr + off, mask=live, other=0).to(tl.int64)
        iv = tl.minimum(tl.maximum(iv, -xn), xn - 1)
        iv = iv + xn
        iv = tl.where(iv >= xn, iv - xn, iv)
        mv = tl.load(mask_ptr + off, mask=live, other=0) != 0
        xv = tl.load(x_ptr + iv, mask=live, other=0.0)
    else:
        safe = tl.minimum(off, n_out - 1)
        iv = tl.load(idx_ptr + safe * idx_stride).to(tl.int64)
        iv = tl.minimum(tl.maximum(iv, -xn), xn - 1)
        iv = iv + xn
        iv = tl.where(iv >= xn, iv - xn, iv)
        mv = tl.load(mask_ptr + safe * mask_stride) != 0
        xv = tl.load(x_ptr + iv * x_stride)
    tl.store(out_ptr + off, tl.where(mv, xv, fill), mask=live)


# ---------------------------------------------------------------------------
# Backward kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize_on_alignment=["p"])
def _zero_unmasked_kernel(p, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(p + off, tl.zeros((BLOCK,), p.dtype.element_ty))


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["p"])
def _zero_contig_kernel(p, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(p + off, tl.zeros((BLOCK,), p.dtype.element_ty), mask=off < n)


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["src", "dst"])
def _cast_kernel(src, dst, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = off < n
    safe = tl.minimum(off, n - 1)
    v = tl.load(src + safe)
    tl.store(dst + off, v.to(dst.dtype.element_ty), mask=live)


@triton.jit(
    do_not_specialize=["m", "n", "idx_stride", "mask_stride", "grad_stride"],
    do_not_specialize_on_alignment=["idx", "mask", "grad", "words"],
)
def _prep_words_1d_kernel(
    idx,
    mask,
    grad,
    words,
    m,
    n,
    idx_stride,
    mask_stride,
    grad_stride,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    live = off < m
    safe = tl.minimum(off, m - 1)
    iv = tl.load(idx + safe * idx_stride).to(tl.int64)
    iv = tl.minimum(tl.maximum(iv, -n), n - 1)
    iv = iv + n
    iv = tl.where(iv >= n, iv - n, iv)
    mv = tl.load(mask + safe * mask_stride) != 0
    gv = tl.load(grad + safe * grad_stride).to(tl.float32)
    gv = tl.where(live & mv, gv, 0.0)
    bits = gv.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    key = tl.where(live, iv, 0).to(tl.int64)
    tl.store(words + off, (key << 32) | bits)


@triton.jit(do_not_specialize_on_alignment=["ws"])
def _count_words_kernel(
    ws, BLOCK: tl.constexpr, PASSES: tl.constexpr, TOTALS_OFF: tl.constexpr
):
    p = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + off)
    one = tl.full((BLOCK,), 1, tl.int64)
    packed = one << (((w >> (32 + 2 * p)) & 3).to(tl.int64) * 16)
    tl.store(ws + TOTALS_OFF + p, tl.sum(packed, axis=0))


@triton.jit(do_not_specialize_on_alignment=["ws"])
def _radix_pass_kernel(
    ws,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
    SRC_OFF: tl.constexpr,
    DST_OFF: tl.constexpr,
    TOTALS_OFF: tl.constexpr,
    PIDX: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    d = ((w >> SHIFT) & 3).to(tl.int32)
    one = tl.full((BLOCK,), 1, tl.int64)
    packed = one << (d.to(tl.int64) * 16)
    c = tl.cumsum(packed, axis=0)
    tot = tl.load(ws + TOTALS_OFF + PIDX)
    c0 = (tot & 0xFFFF).to(tl.int32)
    c1 = ((tot >> 16) & 0xFFFF).to(tl.int32)
    c2 = ((tot >> 32) & 0xFFFF).to(tl.int32)
    base = tl.where(
        d == 0, 0, tl.where(d == 1, c0, tl.where(d == 2, c0 + c1, c0 + c1 + c2))
    )
    cc = c >> (d.to(tl.int64) * 16)
    rank = (cc & 0xFFFF).to(tl.int32) - 1
    tl.store(ws + DST_OFF + base + rank, w)


@triton.jit(
    do_not_specialize=["m", "n", "idx_stride", "mask_stride", "grad_stride"],
    do_not_specialize_on_alignment=["idx", "mask", "grad", "ws"],
)
def _pass0_fused_kernel(
    idx,
    mask,
    grad,
    ws,
    m,
    n,
    idx_stride,
    mask_stride,
    grad_stride,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
    DST_OFF: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    live = off < m
    safe = tl.minimum(off, m - 1)
    iv = tl.load(idx + safe * idx_stride).to(tl.int64)
    iv = tl.minimum(tl.maximum(iv, -n), n - 1)
    iv = iv + n
    iv = tl.where(iv >= n, iv - n, iv)
    mv = tl.load(mask + safe * mask_stride) != 0
    gv = tl.load(grad + safe * grad_stride).to(tl.float32)
    gv = tl.where(live & mv, gv, 0.0)
    bits = gv.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    key = tl.where(live, iv, 0).to(tl.int64)
    w = (key << 32) | bits
    d = ((w >> SHIFT) & 3).to(tl.int32)
    one = tl.full((BLOCK,), 1, tl.int64)
    packed = one << (d.to(tl.int64) * 16)
    c = tl.cumsum(packed, axis=0)
    tot = tl.sum(packed, axis=0)
    c0 = (tot & 0xFFFF).to(tl.int32)
    c1 = ((tot >> 16) & 0xFFFF).to(tl.int32)
    c2 = ((tot >> 32) & 0xFFFF).to(tl.int32)
    base = tl.where(
        d == 0, 0, tl.where(d == 1, c0, tl.where(d == 2, c0 + c1, c0 + c1 + c2))
    )
    cc = c >> (d.to(tl.int64) * 16)
    rank = (cc & 0xFFFF).to(tl.int32) - 1
    tl.store(ws + DST_OFF + base + rank, w)


@triton.jit(do_not_specialize_on_alignment=["ws"])
def _pass_fused_kernel(
    ws,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
    SRC_OFF: tl.constexpr,
    DST_OFF: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    d = ((w >> SHIFT) & 3).to(tl.int32)
    one = tl.full((BLOCK,), 1, tl.int64)
    packed = one << (d.to(tl.int64) * 16)
    c = tl.cumsum(packed, axis=0)
    tot = tl.sum(packed, axis=0)
    c0 = (tot & 0xFFFF).to(tl.int32)
    c1 = ((tot >> 16) & 0xFFFF).to(tl.int32)
    c2 = ((tot >> 32) & 0xFFFF).to(tl.int32)
    base = tl.where(
        d == 0, 0, tl.where(d == 1, c0, tl.where(d == 2, c0 + c1, c0 + c1 + c2))
    )
    cc = c >> (d.to(tl.int64) * 16)
    rank = (cc & 0xFFFF).to(tl.int32) - 1
    tl.store(ws + DST_OFF + base + rank, w)


@triton.jit
def _radix8_step(
    w, ws, BLOCK: tl.constexpr, SHIFT: tl.constexpr, DST_OFF: tl.constexpr
):
    d = ((w >> SHIFT) & 7).to(tl.int32)
    dd = d & 3
    one = tl.full((BLOCK,), 1, tl.int64)
    z0 = tl.full((BLOCK,), 0, tl.int64)
    pk = one << (dd.to(tl.int64) * 16)
    p0 = tl.where(d < 4, pk, z0)
    p1 = tl.where(d >= 4, pk, z0)
    c0 = tl.cumsum(p0, axis=0)
    c1 = tl.cumsum(p1, axis=0)
    t0 = tl.sum(p0, axis=0)
    t1 = tl.sum(p1, axis=0)
    a0 = (t0 & 0xFFFF).to(tl.int32)
    a1 = ((t0 >> 16) & 0xFFFF).to(tl.int32)
    a2 = ((t0 >> 32) & 0xFFFF).to(tl.int32)
    a3 = ((t0 >> 48) & 0xFFFF).to(tl.int32)
    b0 = (t1 & 0xFFFF).to(tl.int32)
    b1 = ((t1 >> 16) & 0xFFFF).to(tl.int32)
    b2 = ((t1 >> 32) & 0xFFFF).to(tl.int32)
    s0 = a0 + a1 + a2 + a3
    base_lo = tl.where(
        d == 0, 0, tl.where(d == 1, a0, tl.where(d == 2, a0 + a1, a0 + a1 + a2))
    )
    base_hi = tl.where(
        d == 4,
        s0,
        tl.where(d == 5, s0 + b0, tl.where(d == 6, s0 + b0 + b1, s0 + b0 + b1 + b2)),
    )
    base = tl.where(d < 4, base_lo, base_hi)
    cc = tl.where(d < 4, c0, c1) >> (dd.to(tl.int64) * 16)
    rank = (cc & 0xFFFF).to(tl.int32) - 1
    tl.store(ws + DST_OFF + base + rank, w)


@triton.jit(
    do_not_specialize=["m", "n", "idx_stride", "mask_stride", "grad_stride"],
    do_not_specialize_on_alignment=["idx", "mask", "grad", "ws"],
)
def _pass0_fused8_kernel(
    idx,
    mask,
    grad,
    ws,
    m,
    n,
    idx_stride,
    mask_stride,
    grad_stride,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
    DST_OFF: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    live = off < m
    safe = tl.minimum(off, m - 1)
    iv = tl.load(idx + safe * idx_stride).to(tl.int64)
    iv = tl.minimum(tl.maximum(iv, -n), n - 1)
    iv = iv + n
    iv = tl.where(iv >= n, iv - n, iv)
    mv = tl.load(mask + safe * mask_stride) != 0
    gv = tl.load(grad + safe * grad_stride).to(tl.float32)
    gv = tl.where(live & mv, gv, 0.0)
    bits = gv.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    key = tl.where(live, iv, 0).to(tl.int64)
    w = (key << 32) | bits
    _radix8_step(w, ws, BLOCK, SHIFT, DST_OFF)


@triton.jit(do_not_specialize_on_alignment=["ws"])
def _pass_fused8_kernel(
    ws,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
    SRC_OFF: tl.constexpr,
    DST_OFF: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    _radix8_step(w, ws, BLOCK, SHIFT, DST_OFF)


@triton.jit(
    do_not_specialize=["n"], do_not_specialize_on_alignment=["ws", "base_table"]
)
def _stepA32_kernel(
    ws,
    base_table,
    n,
    BLOCK: tl.constexpr,
    SRC_OFF: tl.constexpr,
    ACCUM: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    key = (w >> 32).to(tl.int32)
    bits = (w & 0xFFFFFFFF).to(tl.int32)
    val = bits.to(tl.float32, bitcast=True)
    prefix = tl.cumsum(val, axis=0)
    wprev = tl.load(ws + SRC_OFF + tl.maximum(off - 1, 0))
    kprev = (wprev >> 32).to(tl.int32)
    is_start = (off == 0) | (key != kprev)
    excl = prefix - val
    addr_a = tl.where(is_start, key, n + off)
    tl.store(base_table + addr_a, tl.where(is_start, -excl, 0.0))


@triton.jit(
    do_not_specialize=["n"], do_not_specialize_on_alignment=["ws", "base_table", "out"]
)
def _stepB32_kernel(
    ws,
    base_table,
    out,
    n,
    BLOCK: tl.constexpr,
    SRC_OFF: tl.constexpr,
    ACCUM: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    key = (w >> 32).to(tl.int32)
    bits = (w & 0xFFFFFFFF).to(tl.int32)
    val = bits.to(tl.float32, bitcast=True)
    prefix = tl.cumsum(val, axis=0)
    wnext = tl.load(ws + SRC_OFF + tl.minimum(off + 1, BLOCK - 1))
    knext = (wnext >> 32).to(tl.int32)
    is_end = (off == BLOCK - 1) | (key != knext)
    basev = tl.load(base_table + key)
    sums = prefix + basev
    if ACCUM:
        sums = sums + tl.load(out + key)
    storeval = tl.where(is_end, sums, 0.0)
    addr_b = tl.where(is_end, key, n + off)
    tl.store(out + addr_b, storeval.to(out.dtype.element_ty))


@triton.jit(
    do_not_specialize=["n"], do_not_specialize_on_alignment=["ws", "base_table"]
)
def _stepA64_kernel(
    ws,
    base_table,
    n,
    BLOCK: tl.constexpr,
    SRC_OFF: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    key = (w >> 32).to(tl.int32)
    bits = (w & 0xFFFFFFFF).to(tl.int32)
    val = bits.to(tl.float32, bitcast=True).to(tl.float64)
    prefix = tl.cumsum(val, axis=0)
    wprev = tl.load(ws + SRC_OFF + tl.maximum(off - 1, 0))
    kprev = (wprev >> 32).to(tl.int32)
    is_start = (off == 0) | (key != kprev)
    excl = prefix - val
    addr_a = tl.where(is_start, key, n + off)
    bbits = tl.where(is_start, -excl, 0.0).to(tl.int64, bitcast=True)
    tl.store(base_table + addr_a, bbits)


@triton.jit(
    do_not_specialize=["n"], do_not_specialize_on_alignment=["ws", "base_table", "out"]
)
def _stepB64_kernel(
    ws,
    base_table,
    out,
    n,
    BLOCK: tl.constexpr,
    SRC_OFF: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    w = tl.load(ws + SRC_OFF + off)
    key = (w >> 32).to(tl.int32)
    bits = (w & 0xFFFFFFFF).to(tl.int32)
    val = bits.to(tl.float32, bitcast=True).to(tl.float64)
    prefix = tl.cumsum(val, axis=0)
    wnext = tl.load(ws + SRC_OFF + tl.minimum(off + 1, BLOCK - 1))
    knext = (wnext >> 32).to(tl.int32)
    is_end = (off == BLOCK - 1) | (key != knext)
    bbits = tl.load(base_table + key)
    basev = bbits.to(tl.float64, bitcast=True)
    sums = prefix + basev
    storeval = tl.where(is_end, sums, 0.0)
    addr_b = tl.where(is_end, key, n + off)
    tl.store(out + addr_b, storeval.to(tl.float32).to(out.dtype.element_ty))


@triton.jit(
    do_not_specialize=["m", "n", "idx_stride", "mask_stride", "grad_stride"],
    do_not_specialize_on_alignment=["idx", "mask", "grad", "out"],
)
def _direct_1d_backward_kernel(
    idx,
    mask,
    grad,
    out,
    m,
    n,
    idx_stride,
    mask_stride,
    grad_stride,
    TILE: tl.constexpr,
):
    j = tl.arange(0, TILE)
    acc = tl.zeros((TILE,), tl.float32)
    for q in range(0, m):
        mv = tl.load(mask + q * mask_stride) != 0
        iv = tl.load(idx + q * idx_stride).to(tl.int64)
        iv = tl.minimum(tl.maximum(iv, -n), n - 1)
        iv = iv + n
        iv = tl.where(iv >= n, iv - n, iv)
        gv = tl.load(grad + q * grad_stride).to(tl.float32)
        gv = tl.where(mv, gv, 0.0)
        acc += gv * (j - iv == 0).to(tl.float32)
    tl.store(out + j, acc.to(out.dtype.element_ty), mask=j < n)


# ---------------------------------------------------------------------------
# Host-side helpers
# ---------------------------------------------------------------------------


_GEN_CACHE = {}


def _load_generated(kind, source):
    digest = hashlib.md5(source.encode()).hexdigest()[:16]
    key = (kind, digest)
    fn = _GEN_CACHE.get(key)
    if fn is not None:
        return fn
    name = f"_klx_umi_{kind}_{digest}"
    path = code_cache_dir() / f"{name}.py"
    if not path.exists():
        write_atomic(path, source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = module.kernel
    _GEN_CACHE[key] = fn
    return fn


def _coord_lines(q):
    lines = []
    if not q:
        return lines, []
    lines.append("    rem = safe")
    names = [None] * len(q)
    for d in range(len(q) - 1, -1, -1):
        nm = f"c{d}"
        names[d] = nm
        lines.append(f"    {nm} = rem % {q[d]}")
        lines.append(f"    rem = rem // {q[d]}")
    return lines, names


def _gen_general_forward(
    q, xshape, xstrides, bpos, mapping, slots, istrides, mstrides, nptrs
):
    q = tuple(q)
    xshape = tuple(xshape)
    xstrides = tuple(xstrides)
    bpos = tuple(bpos)
    mapping = tuple(mapping)
    slots = tuple(slots)
    istrides = tuple(tuple(s) for s in istrides)
    mstrides = tuple(mstrides)
    digest = hashlib.md5(
        repr(
            (q, xshape, xstrides, bpos, mapping, slots, istrides, mstrides, nptrs)
        ).encode()
    ).hexdigest()[:16]
    cache_key = ("fgen", digest)
    fn = _GEN_CACHE.get(cache_key)
    if fn is not None:
        return fn
    ptrs = [f"i{i}" for i in range(nptrs)]
    sig = ["x_ptr", "out_ptr", "mask_ptr"] + ptrs + ["numel", "fill"]
    dns = ["numel", "fill"]
    align = ["x_ptr", "out_ptr", "mask_ptr"] + ptrs
    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit(do_not_specialize="
        + repr(dns)
        + ", do_not_specialize_on_alignment="
        + repr(align)
        + ")",
        "def kernel(" + ", ".join(sig) + ", BLOCK: tl.constexpr):",
        "    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
        "    live = off < numel",
        "    safe = tl.minimum(off, numel - 1)",
    ]
    clines, cnames = _coord_lines(q)
    lines += clines
    lines.append("    moff = tl.zeros((BLOCK,), tl.int64)")
    for d in range(len(q)):
        if mstrides[d]:
            lines.append(f"    moff = moff + {cnames[d]}.to(tl.int64) * {mstrides[d]}")
    lines.append("    active = live & (tl.load(mask_ptr + moff) != 0)")
    lines.append("    address = tl.zeros((BLOCK,), tl.int64)")
    for d in range(len(xshape)):
        slot = slots[d]
        if slot >= 0:
            terms = []
            for k in range(len(bpos)):
                st = istrides[slot][k]
                if st:
                    terms.append(f"{cnames[bpos[k]]}.to(tl.int64) * {st}")
            ioff = " + ".join(terms) if terms else "tl.zeros((BLOCK,), tl.int64)"
            lines.append(f"    ioff_{d} = {ioff}")
            lines.append(f"    v_{d} = tl.load(i{slot} + ioff_{d}).to(tl.int64)")
            lines.append(
                f"    v_{d} = tl.minimum(tl.maximum(v_{d}, {-xshape[d]}), {xshape[d] - 1})"
            )
            lines.append(f"    v_{d} = v_{d} + {xshape[d]}")
            lines.append(
                f"    v_{d} = tl.where(v_{d} >= {xshape[d]}, v_{d} - {xshape[d]}, v_{d})"
            )
        else:
            lines.append(f"    v_{d} = {cnames[mapping[d]]}.to(tl.int64)")
        if xstrides[d]:
            lines.append(f"    address = address + v_{d} * {xstrides[d]}")
    lines.append("    value = tl.load(x_ptr + address)")
    lines.append(
        "    tl.store(out_ptr + off, tl.where(active, value, fill), mask=live)"
    )
    fn = _load_generated("fgen", "\n".join(lines) + "\n")
    _GEN_CACHE[cache_key] = fn
    return fn


def _gen_general_prep(
    q, xshape, xstrides, bpos, mapping, slots, istrides, mstrides, gstrides, nptrs
):
    q = tuple(q)
    xshape = tuple(xshape)
    xstrides = tuple(xstrides)
    bpos = tuple(bpos)
    mapping = tuple(mapping)
    slots = tuple(slots)
    istrides = tuple(tuple(s) for s in istrides)
    mstrides = tuple(mstrides)
    gstrides = tuple(gstrides)
    digest = hashlib.md5(
        repr(
            (
                q,
                xshape,
                xstrides,
                bpos,
                mapping,
                slots,
                istrides,
                mstrides,
                gstrides,
                nptrs,
            )
        ).encode()
    ).hexdigest()[:16]
    cache_key = ("pgen", digest)
    fn = _GEN_CACHE.get(cache_key)
    if fn is not None:
        return fn
    ptrs = [f"i{i}" for i in range(nptrs)]
    sig = ["mask_ptr", "grad_ptr", "words_ptr"] + ptrs + ["q_numel"]
    dns = ["q_numel"]
    align = ["mask_ptr", "grad_ptr", "words_ptr"] + ptrs
    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit(do_not_specialize="
        + repr(dns)
        + ", do_not_specialize_on_alignment="
        + repr(align)
        + ")",
        "def kernel(" + ", ".join(sig) + ", BLOCK: tl.constexpr):",
        "    off = tl.arange(0, BLOCK)",
        "    live = off < q_numel",
        "    safe = tl.minimum(off, q_numel - 1)",
    ]
    clines, cnames = _coord_lines(q)
    lines += clines
    lines.append("    moff = tl.zeros((BLOCK,), tl.int64)")
    lines.append("    goff = tl.zeros((BLOCK,), tl.int64)")
    for d in range(len(q)):
        if mstrides[d]:
            lines.append(f"    moff = moff + {cnames[d]}.to(tl.int64) * {mstrides[d]}")
        if gstrides[d]:
            lines.append(f"    goff = goff + {cnames[d]}.to(tl.int64) * {gstrides[d]}")
    lines.append("    mval = tl.load(mask_ptr + moff) != 0")
    lines.append("    gval = tl.load(grad_ptr + goff).to(tl.float32)")
    lines.append("    gval = tl.where(live & mval, gval, 0.0)")
    lines.append("    address = tl.zeros((BLOCK,), tl.int64)")
    for d in range(len(xshape)):
        slot = slots[d]
        if slot >= 0:
            terms = []
            for k in range(len(bpos)):
                st = istrides[slot][k]
                if st:
                    terms.append(f"{cnames[bpos[k]]}.to(tl.int64) * {st}")
            ioff = " + ".join(terms) if terms else "tl.zeros((BLOCK,), tl.int64)"
            lines.append(f"    ioff_{d} = {ioff}")
            lines.append(f"    v_{d} = tl.load(i{slot} + ioff_{d}).to(tl.int64)")
            lines.append(
                f"    v_{d} = tl.minimum(tl.maximum(v_{d}, {-xshape[d]}), {xshape[d] - 1})"
            )
            lines.append(f"    v_{d} = v_{d} + {xshape[d]}")
            lines.append(
                f"    v_{d} = tl.where(v_{d} >= {xshape[d]}, v_{d} - {xshape[d]}, v_{d})"
            )
        else:
            lines.append(f"    v_{d} = {cnames[mapping[d]]}.to(tl.int64)")
        if xstrides[d]:
            lines.append(f"    address = address + v_{d} * {xstrides[d]}")
    lines.append("    bits = gval.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF")
    lines.append("    key = tl.where(live, address, 0)")
    lines.append("    tl.store(words_ptr + off, (key << 32) | bits)")
    fn = _load_generated("pgen", "\n".join(lines) + "\n")
    _GEN_CACHE[cache_key] = fn
    return fn


def _gen_reduce(target, exp_strides, red_shapes, red_strides):
    target = tuple(target)
    exp_strides = tuple(exp_strides)
    red_shapes = tuple(red_shapes)
    red_strides = tuple(red_strides)
    digest = hashlib.md5(
        repr((target, exp_strides, red_shapes, red_strides)).encode()
    ).hexdigest()[:16]
    cache_key = ("red", digest)
    fn = _GEN_CACHE.get(cache_key)
    if fn is not None:
        return fn
    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        '@triton.jit(do_not_specialize=["n_out", "exp_numel", "rmax"], '
        'do_not_specialize_on_alignment=["val_ptr", "out_ptr"])',
        "def kernel(val_ptr, out_ptr, n_out, exp_numel, rmax, BLOCK: tl.constexpr):",
        "    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
        "    live = off < n_out",
        "    safe = tl.minimum(off, n_out - 1)",
    ]
    clines, cnames = _coord_lines(target)
    lines += clines
    lines.append("    base = tl.zeros((BLOCK,), tl.int64)")
    for d in range(len(target)):
        if target[d] > 1:
            lines.append(
                f"    base = base + {cnames[d]}.to(tl.int64) * {exp_strides[d]}"
            )
    # build roff expression from r (scalar)
    if red_shapes:
        terms = []
        # flatten order: axis j coordinate has stride prod(red_shapes[j+1:])
        suffix = 1
        for k in range(len(red_shapes) - 1, -1, -1):
            sz = red_shapes[k]
            if k == len(red_shapes) - 1:
                coord = f"(r % {sz})"
            else:
                coord = f"((r // {suffix}) % {sz})"
            if red_strides[k]:
                terms.append(f"{coord} * {red_strides[k]}")
            suffix *= sz
        roff_expr = " + ".join(terms) if terms else "0"
    else:
        roff_expr = "0"
    lines.append("    acc = tl.zeros((BLOCK,), tl.float32)")
    lines.append("    for r in range(0, rmax):")
    lines.append(f"        roff = {roff_expr}")
    lines.append("        idx = tl.minimum(tl.maximum(base + roff, 0), exp_numel - 1)")
    lines.append("        acc += tl.load(val_ptr + idx).to(tl.float32)")
    lines.append(
        "    tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty), mask=live)"
    )
    fn = _load_generated("red", "\n".join(lines) + "\n")
    _GEN_CACHE[cache_key] = fn
    return fn


def _pow2_at_least(n, minimum=_MIN_BLOCK, maximum=_MAX_BLOCK):
    block = max(minimum, triton.next_power_of_2(max(n, 1)))
    return min(block, maximum)


def _bit_passes(n, bits_per_pass=2):
    if n <= 1:
        return 1
    key_bits = (n - 1).bit_length()
    return max(1, (key_bits + bits_per_pass - 1) // bits_per_pass)


def _launch_sort_and_sum(
    *,
    ws,
    block,
    passes,
    words_precomputed,
    idx,
    mask,
    grad,
    strides,
    m,
    n,
    base_table,
    out,
    totals_off,
    use_fused_first,
    use_f64,
    accum=False,
    bits_per_pass=2,
    dtype_key=None,
):
    if words_precomputed:
        # words live in ws[0:block]; counts of each digit are permutation
        # invariant, so a single parallel count pass serves every pass.
        _launch(
            ("cw", block, passes, totals_off),
            _count_words_kernel,
            (passes,),
            (block, passes, totals_off),
            (ws,),
        )
        cur = 0
        for p in range(passes):
            if p == 0:
                src = 0
                dst = block
            else:
                src = cur
                dst = 2 * block if cur == block else block
            _launch(
                ("rp", block, 32 + 2 * p, src, dst, totals_off, p),
                _radix_pass_kernel,
                (1,),
                (block, 32 + 2 * p, src, dst, totals_off, p),
                (ws,),
            )
            cur = dst
    else:
        if use_fused_first and bits_per_pass == 3:
            _launch(
                ("p0f8", block, 32, block, strides, dtype_key),
                _pass0_fused8_kernel,
                (1,),
                (block, 32, block),
                (idx, mask, grad, ws, m, n, *strides),
            )
        elif use_fused_first:
            _launch(
                (
                    "p0f",
                    block,
                    32,
                    block,
                    strides,
                    dtype_key,
                ),
                _pass0_fused_kernel,
                (1,),
                (block, 32, block),
                (idx, mask, grad, ws, m, n, *strides),
            )
        else:
            _launch(
                ("prep1d", block, strides, dtype_key),
                _prep_words_1d_kernel,
                (1,),
                (block,),
                (idx, mask, grad, ws, m, n, *strides),
            )
            _launch(
                ("cw", block, passes, totals_off),
                _count_words_kernel,
                (passes,),
                (block, passes, totals_off),
                (ws,),
            )
            _launch(
                ("rp", block, 32, 0, block, totals_off, 0),
                _radix_pass_kernel,
                (1,),
                (block, 32, 0, block, totals_off, 0),
                (ws,),
            )
        cur = block
        for p in range(1, passes):
            src = cur
            dst = 2 * block if src == block else block
            shift = 32 + bits_per_pass * p
            if use_fused_first and bits_per_pass == 3:
                _launch(
                    ("pf8", block, shift, src, dst),
                    _pass_fused8_kernel,
                    (1,),
                    (block, shift, src, dst),
                    (ws,),
                )
            elif use_fused_first:
                _launch(
                    ("pf", block, shift, src, dst, dtype_key),
                    _pass_fused_kernel,
                    (1,),
                    (block, shift, src, dst),
                    (ws,),
                )
            else:
                _launch(
                    ("rp", block, shift, src, dst, totals_off, p),
                    _radix_pass_kernel,
                    (1,),
                    (block, shift, src, dst, totals_off, p),
                    (ws,),
                )
            cur = dst
    if use_f64:
        _launch(
            ("sA64", block, cur),
            _stepA64_kernel,
            (1,),
            (block, cur),
            (ws, base_table, n),
        )
        _launch(
            ("sB64", block, cur, out.dtype),
            _stepB64_kernel,
            (1,),
            (block, cur),
            (ws, base_table, out, n),
        )
    else:
        _launch(
            ("sA32", block, cur, accum),
            _stepA32_kernel,
            (1,),
            (block, cur, accum),
            (ws, base_table, n),
        )
        _launch(
            ("sB32", block, cur, out.dtype, accum),
            _stepB32_kernel,
            (1,),
            (block, cur, accum),
            (ws, base_table, out, n),
        )
    return cur


def _zeros_tensor(shape, dtype, device):
    n = 1
    for s in shape:
        n *= s
    out = torch.empty(shape, dtype=dtype, device=device)
    if n:
        _launch(
            ("zcnt", dtype, n),
            _zero_contig_kernel,
            (triton.cdiv(n, 1024),),
            (1024,),
            (out, n),
        )
    return out


def _masked_index_forward(self, mask, indices, fill):
    fill_val = fill.item() if isinstance(fill, torch.Tensor) else fill
    if not self.numel():
        query = index_plan(self, indices, mask.shape)[0]
        out = torch.empty(query, dtype=self.dtype, device=self.device)
        if out.numel():
            with torch_device_fn.device(self.device):
                _launch(
                    ("fill", self.dtype, out.numel()),
                    _fill_scalar_kernel,
                    (triton.cdiv(out.numel(), 256),),
                    (256,),
                    (out, out.numel(), fill_val),
                )
        return out

    idx0 = indices[0] if len(indices) == 1 else None
    if (
        self.ndim == 1
        and mask.ndim == 1
        and idx0 is not None
        and idx0.ndim == 1
        and idx0.shape == mask.shape
        and idx0.device == self.device
        and mask.device == self.device
        and self.dtype.is_floating_point
        and self.numel() < (1 << 31)
        and mask.numel() < (1 << 31)
    ):
        n_out = mask.numel()
        out = torch.empty(mask.shape, dtype=self.dtype, device=self.device)
        if n_out == 0:
            return out
        contig = self.is_contiguous() and mask.is_contiguous() and idx0.is_contiguous()
        block = 1024 if n_out >= 1024 else 256
        grid = (triton.cdiv(n_out, block),)
        with torch_device_fn.device(self.device):
            _launch(
                (
                    "f1d",
                    self.dtype,
                    block,
                    contig,
                    grid,
                    idx0.dtype,
                    mask.dtype,
                ),
                _forward_1d_kernel,
                grid,
                (block, contig),
                (
                    self,
                    out,
                    mask,
                    idx0,
                    n_out,
                    self.numel(),
                    fill_val,
                    self.stride(0),
                    mask.stride(0),
                    idx0.stride(0),
                ),
            )
        return out

    expanded = _broadcast_source(self, mask, indices)
    q, ptrs, bpos, mapping, slots, istrides = index_plan(expanded, indices, mask.shape)
    out = torch.empty(q, dtype=self.dtype, device=self.device)
    n = out.numel()
    if n == 0:
        return out
    block = 256
    mstrides = _expanded_strides(mask, q)
    fn = _gen_general_forward(
        q,
        expanded.shape,
        expanded.stride(),
        bpos,
        mapping,
        slots,
        istrides,
        mstrides,
        len(ptrs),
    )
    with torch_device_fn.device(self.device):
        fn[(triton.cdiv(n, block),)](
            expanded, out, mask, *ptrs, n, fill_val, BLOCK=block
        )
    return out


def _fast_backward_1d(grad_output, self, mask, idx):
    n = self.numel()
    m_total = grad_output.numel()
    out_dtype = self.dtype
    if n == 0:
        return torch.empty(self.shape, dtype=out_dtype, device=self.device)
    if m_total == 0:
        return _zeros_tensor(self.shape, out_dtype, self.device)

    # Single-kernel small case: one query loop over a wide output tile.
    if n <= 256 and m_total <= 64:
        out = torch.empty(self.shape, dtype=out_dtype, device=self.device)
        with torch_device_fn.device(self.device):
            _launch(
                (
                    "dir1d",
                    out_dtype,
                    grad_output.dtype,
                    mask.dtype,
                    idx.dtype,
                    n,
                    m_total,
                    grad_output.stride(0),
                    mask.stride(0),
                    idx.stride(0),
                ),
                _direct_1d_backward_kernel,
                (1,),
                (256,),
                (
                    idx,
                    mask,
                    grad_output,
                    out,
                    m_total,
                    n,
                    idx.stride(0),
                    mask.stride(0),
                    grad_output.stride(0),
                ),
                options=(("isCloseUnrollControl", True),),
            )
        return out

    use_accum_f32 = m_total > _MAX_BLOCK
    chunk = m_total if not use_accum_f32 else _MAX_BLOCK
    block = _pow2_at_least(min(m_total, chunk))
    use_fused_first = block <= 2048
    bits_per_pass = 3 if use_fused_first else 2
    passes = _bit_passes(n, bits_per_pass)
    use_f64 = out_dtype == torch.float32 and block > 2048 and not use_accum_f32
    totals_off = 3 * block
    ws_len = 3 * block + passes
    ws = torch.empty(ws_len, dtype=torch.int64, device=self.device)
    if use_f64:
        base_table = torch.empty(n + block, dtype=torch.int64, device=self.device)
    else:
        base_table = torch.empty(n + block, dtype=torch.float32, device=self.device)

    if use_accum_f32:
        need = max(n + block, n)
        out_len = triton.cdiv(need, _ZERO_BLOCK) * _ZERO_BLOCK
        acc_out = torch.empty(out_len, dtype=torch.float32, device=self.device)
        _launch(
            ("zu", torch.float32, out_len),
            _zero_unmasked_kernel,
            (out_len // _ZERO_BLOCK,),
            (_ZERO_BLOCK,),
            (acc_out,),
        )
        with torch_device_fn.device(self.device):
            for start in range(0, m_total, chunk):
                end = min(start + chunk, m_total)
                idx_c = idx[start:end]
                mask_c = mask[start:end]
                grad_c = grad_output[start:end]
                m = end - start
                strides = (idx_c.stride(0), mask_c.stride(0), grad_c.stride(0))
                _launch_sort_and_sum(
                    ws=ws,
                    block=block,
                    passes=passes,
                    words_precomputed=False,
                    idx=idx_c,
                    mask=mask_c,
                    grad=grad_c,
                    strides=strides,
                    m=m,
                    n=n,
                    base_table=base_table,
                    out=acc_out,
                    totals_off=totals_off,
                    use_fused_first=use_fused_first,
                    use_f64=False,
                    accum=start > 0,
                    bits_per_pass=bits_per_pass,
                    dtype_key=(out_dtype, grad_output.dtype, mask.dtype, idx.dtype),
                )
        result = torch.empty(self.shape, dtype=out_dtype, device=self.device)
        _launch(
            ("cast", out_dtype, n),
            _cast_kernel,
            (triton.cdiv(n, 1024),),
            (1024,),
            (acc_out, result, n),
        )
        return result

    need = max(n + block, n)
    out_len = triton.cdiv(need, _ZERO_BLOCK) * _ZERO_BLOCK
    out = torch.empty(out_len, dtype=out_dtype, device=self.device)
    _launch(
        ("zu", out_dtype, out_len),
        _zero_unmasked_kernel,
        (out_len // _ZERO_BLOCK,),
        (_ZERO_BLOCK,),
        (out,),
    )
    with torch_device_fn.device(self.device):
        _launch_sort_and_sum(
            ws=ws,
            block=block,
            passes=passes,
            words_precomputed=False,
            idx=idx,
            mask=mask,
            grad=grad_output,
            strides=(idx.stride(0), mask.stride(0), grad_output.stride(0)),
            m=m_total,
            n=n,
            base_table=base_table,
            out=out,
            totals_off=totals_off,
            use_fused_first=use_fused_first,
            use_f64=use_f64,
            accum=False,
            bits_per_pass=bits_per_pass,
            dtype_key=(out_dtype, grad_output.dtype, mask.dtype, idx.dtype),
        )
    return out[:n]


def _general_backward(grad_output, self, mask, indices):
    expanded = _broadcast_source(self, mask, indices)
    q = broadcast_shapes([mask.shape, grad_output.shape])
    query, ptrs, bpos, mapping, slots, istrides = index_plan(expanded, indices, q)
    exp_shape = tuple(expanded.shape)
    exp_numel = expanded.numel()
    if exp_numel == 0:
        return torch.empty(self.shape, dtype=self.dtype, device=self.device)
    m = 1
    for s in query:
        m *= s
    if m == 0:
        return _zeros_tensor(self.shape, self.dtype, self.device)

    block = _pow2_at_least(m)
    passes = _bit_passes(exp_numel)
    use_fused_first = block <= 2048
    totals_off = 3 * block
    ws = torch.empty(3 * block + passes, dtype=torch.int64, device=self.device)
    base_table = torch.empty(exp_numel + block, dtype=torch.float32, device=self.device)
    dense_len = (
        triton.cdiv(max(exp_numel + block, exp_numel), _ZERO_BLOCK) * _ZERO_BLOCK
    )
    dense = torch.empty(dense_len, dtype=torch.float32, device=self.device)
    _launch(
        ("zu", torch.float32, dense_len),
        _zero_unmasked_kernel,
        (dense_len // _ZERO_BLOCK,),
        (_ZERO_BLOCK,),
        (dense,),
    )
    mstrides = _expanded_strides(mask, query)
    gstrides = _expanded_strides(grad_output, query)
    # contiguous dense strides for expanded shape
    strides_list = []
    stride = 1
    for dim in reversed(exp_shape):
        strides_list.append(stride)
        stride *= max(dim, 1)
    xstrides = tuple(reversed(strides_list))
    prep_fn = _gen_general_prep(
        query,
        exp_shape,
        xstrides,
        bpos,
        mapping,
        slots,
        istrides,
        mstrides,
        gstrides,
        len(ptrs),
    )
    with torch_device_fn.device(self.device):
        prep_fn[(1,)](mask, grad_output, ws, *ptrs, m, BLOCK=block)
        _launch_sort_and_sum(
            ws=ws,
            block=block,
            passes=passes,
            words_precomputed=True,
            idx=None,
            mask=None,
            grad=None,
            strides=(1, 1, 1),
            m=m,
            n=exp_numel,
            base_table=base_table,
            out=dense,
            totals_off=totals_off,
            use_fused_first=use_fused_first,
            use_f64=False,
            accum=False,
            dtype_key=torch.float32,
        )

    if exp_shape == tuple(self.shape):
        dst = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        _launch(
            ("cast", self.dtype, exp_numel),
            _cast_kernel,
            (triton.cdiv(exp_numel, 1024),),
            (1024,),
            (dense, dst, exp_numel),
        )
        return dst

    # Broadcast reduction from expanded shape back to the original shape.
    target = (1,) * (len(exp_shape) - self.ndim) + tuple(self.shape)
    red_shapes = []
    red_strides = []
    for d in range(len(exp_shape)):
        if target[d] == 1 and exp_shape[d] != 1:
            red_shapes.append(exp_shape[d])
            red_strides.append(xstrides[d])
    rmax = 1
    for s in red_shapes:
        rmax *= s
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    n_out = self.numel()
    if n_out:
        block_r = 256
        red_fn = _gen_reduce(target, xstrides, red_shapes, red_strides)
        red_fn[(triton.cdiv(n_out, block_r),)](
            dense,
            out,
            n_out,
            exp_numel,
            rmax,
            BLOCK=block_r,
            isCloseUnrollControl=True,
        )
    return out


def unsafe_masked_index_backward(grad_output, self, mask, indices):
    logger.debug("GEMS_KUNLUNXIN UNSAFE_MASKED_INDEX_BACKWARD")
    if (
        self.ndim == 1
        and len(indices) == 1
        and indices[0] is not None
        and mask.ndim == 1
        and grad_output.ndim == 1
        and indices[0].ndim == 1
        and grad_output.shape == mask.shape == indices[0].shape
        and self.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and grad_output.device == self.device
        and mask.device == self.device
        and indices[0].device == self.device
    ):
        if indices[0].dtype not in (torch.int32, torch.int64):
            raise RuntimeError("unsafe indexing requires integer indices")
        if self.numel() < (1 << 31) and grad_output.numel() <= (1 << 31):
            return _fast_backward_1d(grad_output, self, mask, indices[0])
    return _general_backward(grad_output, self, mask, indices)


def _unsafe_masked_index(self, mask, indices, fill):
    logger.debug("GEMS_KUNLUNXIN UNSAFE_MASKED_INDEX")
    if torch.is_grad_enabled() and self.requires_grad:
        return IndexBackwardFunction.apply(self, mask, tuple(indices), fill)
    return _masked_index_forward(self, mask, indices, fill)


class IndexBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, indices, fill):
        ctx.indexed_axes = tuple(index is not None for index in indices)
        ctx.input_spec = (tuple(x.shape), x.dtype, x.device)
        ctx.save_for_backward(mask, *(index for index in indices if index is not None))
        return _masked_index_forward(x, mask, indices, fill)

    @staticmethod
    def backward(ctx, grad, *unused):
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad, *unused)
        mask, *saved = ctx.saved_tensors
        shape, dtype, device = ctx.input_spec
        x = torch.empty_strided(shape, (0,) * len(shape), dtype=dtype, device=device)
        saved = iter(saved)
        indices = [
            next(saved) if indexed_axis else None for indexed_axis in ctx.indexed_axes
        ]
        return unsafe_masked_index_backward(grad, x, mask, indices), None, None, None


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad, *unused):
    return IndexBackwardFunction.backward(ctx, grad, *unused)


__all__ = ["_unsafe_masked_index", "unsafe_masked_index_backward"]
