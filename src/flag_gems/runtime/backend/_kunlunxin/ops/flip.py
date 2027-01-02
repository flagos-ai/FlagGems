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

"""Kunlunxin (XPU) specialization of ``aten::flip`` and its autograd backward.

``flip`` is an involution, so ``dL/dself = flip(dL/dout, dims)``: one
gather/copy kernel serves both the forward and the backward pass.  The output
is dense, so its linear index is the program index; per-axis integer division
is what makes a naive flip slow.  Axes are first collapsed into straight-line
groups (adjacent axes merge when they share the flip status and the input is
packed), which turns every benchmark shape of ``aten::flip`` into a single
flipped group ``[S, Q]``: ``S`` runs of ``Q`` elements are mirrored.

All fast kernels use one-dimensional ``tl.arange`` tiles only: a 2-D
``[rows, run]`` broadcast tile measured ~22x slower than a flat 1-D tile on
this backend, so each program copies exactly one mirrored run.  Dense
reversals are lowered to 8-byte-word reversal with the intra-word permutation
folded into registers.

The autograd path is required on this backend because the Kunlunxin vendor
override replaces the generic implementation; without it the backward of
``flag_gems.flip`` has no ``grad_fn``.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAX_AXES = 8

_COPY_BLOCK = 2048
_REV_BLOCK = 2048
_RUN_BLOCK = 1024
_GEN16_BLOCK = 2048
_WORD_BLOCK = 512
_FAST_WARPS = 4


@triton.jit
def _flip_run_kernel(
    in_ptr,
    out_ptr,
    S,
    Q,
    sd,
    BQ: tl.constexpr,
    EXACT: tl.constexpr,
):
    """Copy one mirrored run: out[s, :] = in[S-1-s, :], fully ascending."""
    s = tl.program_id(0)
    q = tl.arange(0, BQ)
    src_off = (S - 1 - s) * sd + q
    out_off = s * Q + q
    if EXACT:
        val = tl.load(in_ptr + src_off)
        tl.store(out_ptr + out_off, val)
    else:
        mask = q < Q
        val = tl.load(in_ptr + src_off, mask=mask, other=0)
        tl.store(out_ptr + out_off, val, mask=mask)


@triton.jit
def _flip_rev_kernel(
    in_ptr,
    out_ptr,
    S,
    sd,
    BLOCK: tl.constexpr,
):
    """Reverse one dense run of S elements (sd is the source stride)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < S
    src_off = ((S - 1) - offs) * sd
    val = tl.load(in_ptr + src_off, mask=mask, other=0)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _flip_rev_words_kernel(
    in_ptr,
    out_ptr,
    N,
    SWAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reverse a dense run at 8-byte-word granularity.

    Reversing an element run is the word run reversed *and* each word's
    elements reordered, so the per-word permutation is folded into registers:
    two 32-bit halves for 4-byte elements, four 16-bit fields for 2-byte ones.
    """
    pid = tl.program_id(0)
    w = pid * BLOCK + tl.arange(0, BLOCK)
    mask = w < N
    src = (N - 1) - w
    v = tl.load(in_ptr + src, mask=mask, other=0)
    u = v.to(tl.uint64, bitcast=True)
    if SWAP == 2:
        r = (u >> 32) | (u << 32)
    elif SWAP == 4:
        r = (
            ((u & 0xFFFF) << 48)
            | (((u >> 16) & 0xFFFF) << 32)
            | (((u >> 32) & 0xFFFF) << 16)
            | (u >> 48)
        )
    else:
        r = u
    tl.store(out_ptr + w, r.to(tl.int64, bitcast=True), mask=mask)


@triton.jit
def _copy_kernel(
    in_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(in_ptr + offs, mask=mask, other=0)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _flip_generic_kernel(
    in_ptr,
    out_ptr,
    N,
    C0,
    c0,
    s0,
    d0,
    c1,
    s1,
    d1,
    c2,
    s2,
    d2,
    c3,
    s3,
    d3,
    c4,
    s4,
    d4,
    c5,
    s5,
    d5,
    c6,
    s6,
    d6,
    c7,
    s7,
    d7,
    BLOCK: tl.constexpr,
    NDIM: tl.constexpr,
    IDX64: tl.constexpr,
):
    pid = tl.program_id(0)
    if IDX64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        src = tl.zeros((BLOCK,), dtype=tl.int64) + C0
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        src = tl.zeros((BLOCK,), dtype=tl.int32) + C0
    if NDIM > 0:
        src += c0 * ((offs // d0) % s0)
    if NDIM > 1:
        src += c1 * ((offs // d1) % s1)
    if NDIM > 2:
        src += c2 * ((offs // d2) % s2)
    if NDIM > 3:
        src += c3 * ((offs // d3) % s3)
    if NDIM > 4:
        src += c4 * ((offs // d4) % s4)
    if NDIM > 5:
        src += c5 * ((offs // d5) % s5)
    if NDIM > 6:
        src += c6 * ((offs // d6) % s6)
    if NDIM > 7:
        src += c7 * ((offs // d7) % s7)
    mask = offs < N
    val = tl.load(in_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _flip_nd_kernel(
    in_ptr,
    out_ptr,
    N,
    C0,
    meta_ptr,
    BLOCK: tl.constexpr,
    NDIM: tl.constexpr,
):
    """Arbitrary-rank flip: per-axis (coeff, size, div) come from ``meta_ptr``.

    ``NDIM`` is a constexpr, so the loop is unrolled at compile time and every
    metadata access is a constant-offset scalar load.  This keeps the existing
    eight-axis fast kernel untouched while covering tensors with more than
    ``_MAX_AXES`` dimensions.  Address arithmetic is 64-bit because a high-rank
    view can have a large storage offset even when ``numel`` is small.
    """
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    src = tl.zeros((BLOCK,), dtype=tl.int64) + C0
    for d in tl.static_range(NDIM):
        c = tl.load(meta_ptr + 3 * d)
        sz = tl.load(meta_ptr + 3 * d + 1)
        dv = tl.load(meta_ptr + 3 * d + 2)
        src += c * ((offs // dv) % sz)
    mask = offs < N
    val = tl.load(in_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + offs, val, mask=mask)


def _max_rel_offset(shape, strides):
    """Largest element offset reachable from the first element of the view."""
    total = 0
    for sz, st in zip(shape, strides):
        if sz > 1:
            total += (sz - 1) * abs(int(st))
    return total


def _build_nd_meta(t, flip, ndim):
    """(coeff, size, div) triples and the flipped base offset for the ND kernel."""
    shape = [int(x) for x in t.shape]
    strides = [int(x) for x in t.stride()]
    divs = [1] * ndim
    div = 1
    for d in range(ndim - 1, -1, -1):
        divs[d] = div if div > 0 else 1
        div *= shape[d]
    coeffs = [0] * ndim
    sizes = [1] * ndim
    c0 = 0
    for d in range(ndim):
        st = strides[d]
        sz = shape[d] if shape[d] > 0 else 1
        if flip[d]:
            coeffs[d] = -st
            c0 += (sz - 1) * st
        else:
            coeffs[d] = st
        sizes[d] = sz
    meta = []
    for d in range(ndim):
        meta.extend((coeffs[d], sizes[d], divs[d]))
    return meta, c0


def _launch_nd(t, out, numel, flip, block=_RUN_BLOCK):
    """Uncached arbitrary-rank launch (used by the >_MAX_AXES safety net)."""
    ndim = t.dim()
    meta_list, c0 = _build_nd_meta(t, flip, ndim)
    meta = torch.tensor(meta_list, dtype=torch.int64, device=t.device)
    grid = (max(1, (numel + block - 1) // block),)
    _flip_nd_kernel[grid](t, out, numel, c0, meta, BLOCK=block, NDIM=ndim, num_warps=4)
    return out


_HIGH_NDIM_CACHE = {}
_HIGH_NDIM_CACHE_LIMIT = 64


def _flip_high_ndim(t, dims):
    """Correct arbitrary-rank path for tensors with more than _MAX_AXES dims.

    The eight-axis fast kernel cannot represent more axes (and truncating them
    would silently drop flips).  ``aten::flip`` is defined for arbitrary rank,
    so route those tensors through the metadata-driven kernel instead.  The
    plan cache key includes the device because the metadata tensor and the
    compiled kernel handle are device-bound.
    """
    ndim = t.dim()
    flip = _normalize_dims(ndim, dims)
    ds = dims if dims.__class__ is tuple else tuple(dims)
    key = (tuple(t.shape), tuple(t.stride()), t.dtype, t.device, ds)
    entry = _HIGH_NDIM_CACHE.get(key)
    if entry is None:
        numel = 1
        for x in t.shape:
            numel *= int(x)
        if numel == 0:
            entry = (None, 0, 0, ndim, _RUN_BLOCK, (1,))
        else:
            meta_list, c0 = _build_nd_meta(t, flip, ndim)
            meta = torch.tensor(meta_list, dtype=torch.int64, device=t.device)
            block = _RUN_BLOCK
            grid = (max(1, (numel + block - 1) // block),)
            entry = (meta, numel, c0, ndim, block, grid)
            if len(_HIGH_NDIM_CACHE) >= _HIGH_NDIM_CACHE_LIMIT:
                _HIGH_NDIM_CACHE.clear()
        _HIGH_NDIM_CACHE[key] = entry
    out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    meta, numel, c0, nd, block, grid = entry
    if meta is None:
        return out
    _flip_nd_kernel[grid](t, out, numel, c0, meta, BLOCK=block, NDIM=nd, num_warps=4)
    return out


def _normalize_dims(ndim, dims):
    flip = [False] * ndim
    for raw in dims:
        d = int(raw)
        i = d + ndim if d < 0 else d
        if i < 0 or i >= ndim:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[{}, {}], but got {})".format(-ndim, ndim - 1, d)
            )
        # aten::flip (and the generic FlagGems implementation) reject a dim
        # repeated in the list; keep that contract instead of silently
        # treating the repetition as idempotent.
        assert not flip[i], "dim {} appears multiple times in the list of dims".format(
            d
        )
        flip[i] = True
    return flip


def _merge_groups(shape, strides, flip, ndim):
    """Collapse axes into straight-line groups; returns (sizes, strides, flips)."""
    sizes = []
    gstr = []
    gfl = []
    for d in range(ndim - 1, -1, -1):
        sz = shape[d]
        if sz == 1:
            # this axis always contributes offset 0
            continue
        st = strides[d]
        fl = flip[d]
        if sizes and gfl[-1] == fl and st == gstr[-1] * sizes[-1]:
            sizes[-1] *= sz
            continue
        sizes.append(sz)
        gstr.append(st)
        gfl.append(fl)
    sizes.reverse()
    gstr.reverse()
    gfl.reverse()
    return sizes, gstr, gfl


def _launch_generic(t, out, numel, flip, block=_RUN_BLOCK):
    ndim = t.dim()
    if ndim > _MAX_AXES:
        # Safety net: the public entry points intercept this above, but never
        # truncate axes if an internal caller reaches here.
        return _launch_nd(t, out, numel, flip, block)
    shape = [int(x) for x in t.shape]
    strides = [int(x) for x in t.stride()]
    coeffs = [0] * _MAX_AXES
    sizes = [1] * _MAX_AXES
    divs = [1] * _MAX_AXES

    div = 1
    for d in range(ndim - 1, -1, -1):
        divs[d] = div if div > 0 else 1
        div *= shape[d]

    c0 = 0
    for d in range(ndim):
        st = strides[d]
        sz = shape[d] if shape[d] > 0 else 1
        if flip[d]:
            coeffs[d] = -st
            c0 += (sz - 1) * st
        else:
            coeffs[d] = st
        sizes[d] = sz

    # int32 address arithmetic is safe while the largest reachable source
    # offset fits; a small slice of a huge-stride view can overflow even when
    # numel is far below 2**31, so use the real offset bound, not numel alone.
    idx64 = numel >= 2**31 or _max_rel_offset(shape, strides) >= 2**31
    grid = (max(1, (numel + block - 1) // block),)
    _flip_generic_kernel[grid](
        t,
        out,
        numel,
        c0,
        coeffs[0],
        sizes[0],
        divs[0],
        coeffs[1],
        sizes[1],
        divs[1],
        coeffs[2],
        sizes[2],
        divs[2],
        coeffs[3],
        sizes[3],
        divs[3],
        coeffs[4],
        sizes[4],
        divs[4],
        coeffs[5],
        sizes[5],
        divs[5],
        coeffs[6],
        sizes[6],
        divs[6],
        coeffs[7],
        sizes[7],
        divs[7],
        BLOCK=block,
        NDIM=min(ndim, _MAX_AXES),
        IDX64=idx64,
        num_warps=4,
    )


_PLAN_CACHE = {}
_PLAN_CACHE_LIMIT = 512

_GEN = 0
_COPY = 1
_SINGLE = 2
_REV = 3
_RUN = 4
_GEN16 = 5
_WORD16 = 6
_REVW = 7


def _build_plan(t, dims):
    """Launch plan derived from tensor metadata only (no element values)."""
    ndim = t.dim()
    shape = list(t.shape)
    numel = 1
    for x in shape:
        numel *= x
    flip = _normalize_dims(ndim, dims)

    if numel == 0 or numel >= 2**31:
        return (_GEN, numel, flip)

    strides = [int(x) for x in t.stride()] if ndim > 0 else []
    sizes, gstr, gfl = _merge_groups(shape, strides, flip, ndim)
    n = len(sizes)
    if n == 0:
        # single element (every axis has extent 1)
        return (_SINGLE,)

    d_star = -1
    for i, f in enumerate(gfl):
        if f:
            d_star = i

    if d_star < 0:
        if n == 1 and gstr[0] == 1:
            block = _COPY_BLOCK
            return (_COPY, numel, block, ((numel + block - 1) // block,))
        return (_GEN, numel, flip)

    S = sizes[d_star]
    sd = gstr[d_star]
    Q = 1
    for i in range(d_star + 1, n):
        Q *= sizes[i]
    P = 1
    for i in range(d_star):
        P *= sizes[i]

    fast = P == 1 and gstr[-1] == 1
    if fast:
        for i in range(d_star + 1, n - 1):
            if gstr[i] != gstr[i + 1] * sizes[i + 1]:
                fast = False
                break
    if not fast:
        return (_GEN, numel, flip)

    if Q == 1:
        esz = t.element_size()
        if sd == 1 and 8 % esz == 0:
            ratio = 8 // esz
            if ratio in (1, 2, 4) and S % ratio == 0 and (S // ratio) < 2**31:
                W = S // ratio
                # 8 KiB per program for large runs (4 KiB measured 5.0 Gwords/s
                # against 8.7 Gwords/s at 8 KiB); small runs keep ~2 programs.
                if W > 4096:
                    bw = 1024
                else:
                    bw = W >> 1
                    if bw < 32:
                        bw = 32
                    bw = 1 << (bw.bit_length() - 1)
                # [kind, W, block_words, swap, grid, S, sd, block_elem, warps]
                return [
                    _REVW,
                    W,
                    bw,
                    ratio,
                    ((W + bw - 1) // bw,),
                    S,
                    sd,
                    _REV_BLOCK,
                    _FAST_WARPS,
                ]
        block = _REV_BLOCK
        nprog = (S + block - 1) // block
        # slot 6 holds a lazily resolved direct launch handle (or False)
        return [_REV, S, sd, block, _FAST_WARPS, (nprog,), None]

    bq = triton.next_power_of_2(Q)
    if bq > _RUN_BLOCK:
        return (_GEN, numel, flip)
    # Whole mirrored runs are copied as 8-byte words for every element width:
    # measured throughput is ~100 GB/s at 8-byte elements against 83 GB/s at
    # 4-byte and 37 GB/s at 2-byte on this target. The element launch is kept
    # as a fallback for tensors whose dtype view is refused.
    return [_WORD16, numel, flip, S, Q, sd, bq, bq == Q]


def _execute(t, plan):
    kind = plan[0]
    out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    if kind == _GEN:
        _launch_generic(t, out, plan[1], plan[2])
    elif kind == _GEN16:
        _launch_generic(t, out, plan[1], plan[2], _GEN16_BLOCK)
    elif kind == _REV:
        runner = plan[6]
        if runner is None:
            # resolve the compiled kernel once per plan so repeated calls skip
            # JIT argument binding / cache-key / specialisation work
            try:
                ck = _flip_rev_kernel.warmup(
                    t,
                    out,
                    plan[1],
                    plan[2],
                    BLOCK=plan[3],
                    num_warps=plan[4],
                    grid=plan[5],
                )
                runner = ck[(plan[5][0], 1, 1)]
            except Exception:
                runner = False
            plan[6] = runner
        if runner and t.data_ptr() % 16 == 0:
            runner(t, out, plan[1], plan[2])
        else:
            _flip_rev_kernel[plan[5]](
                t, out, plan[1], plan[2], BLOCK=plan[3], num_warps=plan[4]
            )
    elif kind == _RUN:
        _flip_run_kernel[plan[6]](
            t,
            out,
            plan[1],
            plan[2],
            plan[3],
            BQ=plan[4],
            EXACT=plan[5],
            num_warps=_FAST_WARPS,
        )
    elif kind == _WORD16:
        # Whole-run copies as 8-byte words through the validated flat kernel.
        # The dtype view covers contiguity and storage-offset alignment; the
        # explicit pointer check also rejects a base address that is not
        # 8-byte aligned.  Any doubt falls back to the element launch.
        tin = tout = None
        if t.data_ptr() % 8 == 0 and out.data_ptr() % 8 == 0:
            try:
                tin = t.view(torch.int64)
                tout = out.view(torch.int64)
            except Exception:
                tin = tout = None
        if tin is None:
            if t.element_size() % 4:
                _launch_generic(t, out, plan[1], plan[2], _GEN16_BLOCK)
            else:
                _flip_run_kernel[(plan[3],)](
                    t,
                    out,
                    plan[3],
                    plan[4],
                    plan[5],
                    BQ=plan[6],
                    EXACT=plan[7],
                    num_warps=_FAST_WARPS,
                )
        else:
            _launch_generic(tin, tout, tin.numel(), plan[2], _WORD_BLOCK)
    elif kind == _REVW:
        # Word-granularity reversal.  The dtype view covers contiguity and
        # storage-offset alignment; the explicit pointer check also rejects a
        # base address that is not 8-byte aligned.  Any doubt falls back to the
        # element form.
        tin = tout = None
        if t.data_ptr() % 8 == 0 and out.data_ptr() % 8 == 0:
            try:
                tin = t.view(torch.int64)
                tout = out.view(torch.int64)
            except Exception:
                tin = tout = None
        if tin is None:
            block = plan[7]
            _flip_rev_kernel[((plan[5] + block - 1) // block,)](
                t, out, plan[5], plan[6], BLOCK=block, num_warps=plan[8]
            )
        else:
            _flip_rev_words_kernel[plan[4]](
                tin,
                tout,
                plan[1],
                SWAP=plan[3],
                BLOCK=plan[2],
                num_warps=_FAST_WARPS,
            )
    elif kind == _COPY:
        _copy_kernel[plan[3]](t, out, plan[1], BLOCK=plan[2], num_warps=_FAST_WARPS)
    else:
        _copy_kernel[(1,)](t, out, 1, BLOCK=1, num_warps=1)
    return out


def _flip_forward(self, dims):
    ds = dims if dims.__class__ is tuple else tuple(dims)
    if self.dim() > _MAX_AXES:
        return _flip_high_ndim(self, ds)
    # The cached plan carries a device-bound compiled kernel handle, so the
    # device must be part of the key (a shape/stride/dtype tuple alone can
    # repeat across devices).
    key = (self.shape, self.stride(), self.dtype, self.device, ds)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = _build_plan(self, ds)
        if len(_PLAN_CACHE) >= _PLAN_CACHE_LIMIT:
            _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = plan
    return _execute(self, plan)


class _FlipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, dims):
        ctx.dims = dims
        return _flip_forward(self, dims)

    @staticmethod
    def backward(ctx, grad_out):
        return _flip_forward(grad_out, ctx.dims), None


def flip(A, dims):
    logger.debug("GEMS_KUNLUNXIN FLIP")
    if A.requires_grad and torch.is_grad_enabled():
        return _FlipFunction.apply(A, tuple(dims))
    return _flip_forward(A, dims)
