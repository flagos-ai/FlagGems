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
#
# Kunlunxin specialization of ``diagonal_scatter_backward``.
# Frozen KernelGen candidate sha256
# 3d170b8ea397172b4ad1f7873a09189dc0dbebe1a90f1114bc8a1f34ec551ca8
# (module body below is the frozen candidate; the only body change is
#  pinned-black 26.5.1 reflow of the kernel signature layout, AST-equivalent.
#  The original candidate file is left immutable.)

"""Backward of diagonal_scatter.

grad_input = grad_output with the (offset, dim1, dim2) diagonal replaced by exact
zeros in fresh storage (the input is never aliased or mutated);
grad_src = the diagonal gathered into a fresh contiguous tensor shaped like src.

No arithmetic is involved - every output element is a copy of a grad_output bit
pattern - so the operator is pure memory bandwidth.

Fast path (contiguous grad_output whose innermost dim is one of the paired dims,
which covers the benchmark shapes), two launches:
  1. flat 1-D vectorized copy grad_output -> grad_input (boundary mask only)
  2. dense 1-D diagonal pass over q in [0, batch*L): it re-reads each diagonal
     element once, stores the exact zero into grad_input and the gathered value
     into grad_src[q].
Launch order makes the zero land after the copy, and every address is written by
exactly one lane, so no ordering, atomics or reductions are involved.

Generic path (any strides, or paired dims not innermost): one scalar kernel, one
element per program, that rebuilds the diagonal predicate from the per-dim
decomposition. Slow by construction, but it only handles untested layouts.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _copy_kernel(g_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nb = (n + BLOCK - 1) // BLOCK
    full = n // BLOCK
    iters = (nb + nprog - 1) // nprog
    for j in range(iters):
        blk = pid + j * nprog
        if blk < full:
            off = blk * BLOCK + tl.arange(0, BLOCK)
            tl.store(o_ptr + off, tl.load(g_ptr + off))
        else:
            if blk < nb:
                off2 = blk * BLOCK + tl.arange(0, BLOCK)
                msk = off2 < n
                tl.store(o_ptr + off2, tl.load(g_ptr + off2, mask=msk), mask=msk)


@triton.jit
def _diag_kernel(
    g_ptr,
    o_ptr,
    s_ptr,
    nq,
    L,
    ishift,
    k,
    P: tl.constexpr,
    B: tl.constexpr,
    S_INNER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nb = (nq + BLOCK - 1) // BLOCK
    iters = (nb + nprog - 1) // nprog
    for j in range(iters):
        blk = pid + j * nprog
        if blk < nb:
            q = blk * BLOCK + tl.arange(0, BLOCK)
            msk = q < nq
            outer = q // L
            i = q - outer * L
            prow = i + ishift
            a = outer // B
            row = (a * P + prow) * B + (outer - a * B)
            off = row.to(tl.int64) * S_INNER + (prow + k)
            v = tl.load(g_ptr + off, mask=msk)
            tl.store(s_ptr + q, v, mask=msk)
            tl.store(o_ptr + off, tl.zeros_like(v), mask=msk)


@triton.jit
def _generic_scalar_kernel(
    g_ptr,
    out_ptr,
    src_ptr,
    N,
    L,
    off,
    off1,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    T0,
    T1,
    T2,
    T3,
    T4,
    T5,
    T6,
    T7,
    O0,
    O1,
    O2,
    O3,
    O4,
    O5,
    O6,
    O7,
    A0,
    A1,
    A2,
    A3,
    A4,
    A5,
    A6,
    A7,
    B0,
    B1,
    B2,
    B3,
    B4,
    B5,
    B6,
    B7,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    iters = (N + nprog - 1) // nprog
    for j in range(iters):
        idx = pid + j * nprog
        if idx < N:
            rem = idx
            c = rem % S7
            rem = rem // S7
            srco = c.to(tl.int64) * T7
            oute = c.to(tl.int64) * O7
            i1 = c * A7
            i2 = c * B7
            c = rem % S6
            rem = rem // S6
            srco += c.to(tl.int64) * T6
            oute += c.to(tl.int64) * O6
            i1 += c * A6
            i2 += c * B6
            c = rem % S5
            rem = rem // S5
            srco += c.to(tl.int64) * T5
            oute += c.to(tl.int64) * O5
            i1 += c * A5
            i2 += c * B5
            c = rem % S4
            rem = rem // S4
            srco += c.to(tl.int64) * T4
            oute += c.to(tl.int64) * O4
            i1 += c * A4
            i2 += c * B4
            c = rem % S3
            rem = rem // S3
            srco += c.to(tl.int64) * T3
            oute += c.to(tl.int64) * O3
            i1 += c * A3
            i2 += c * B3
            c = rem % S2
            rem = rem // S2
            srco += c.to(tl.int64) * T2
            oute += c.to(tl.int64) * O2
            i1 += c * A2
            i2 += c * B2
            c = rem % S1
            rem = rem // S1
            srco += c.to(tl.int64) * T1
            oute += c.to(tl.int64) * O1
            i1 += c * A1
            i2 += c * B1
            c = rem % S0
            srco += c.to(tl.int64) * T0
            oute += c.to(tl.int64) * O0
            i1 += c * A0
            i2 += c * B0
            i = i1 - off1
            v = tl.load(g_ptr + srco)
            tl.store(out_ptr + idx, v)
            if (i2 - i1 == off) & (i >= 0) & (i < L):
                tl.store(out_ptr + idx, tl.zeros_like(v))
                tl.store(src_ptr + oute * L + i, v)


_COPY_TUNE = {
    2097152: (32768, 8),
    16777216: (32768, 4),
    67108864: (32768, 4),
    268435456: (32768, 8),
}

_DIAG_TUNE = {
    4096: (1024, 4),
    32768: (512, 4),
    262144: (4096, 4),
    65536: (1024, 4),
}


def _word_view(t, nbytes, pref):
    """Zero-copy reinterpretation of a contiguous buffer as the widest integer
    word not exceeding `pref` bytes, so a streaming copy can move full sectors.

    ``view(dtype)`` reinterprets the buffer *address*, so it is only valid when
    the byte length and the start address are both aligned to the target word.
    A contiguous tensor can still start at an odd element offset (for example
    an fp16 ``base[1:]`` slice whose ``data_ptr`` is 2 mod 4), so check the
    pointer explicitly and fall back to the element-wise copy instead of
    issuing misaligned wide loads.
    """
    if pref >= 8 and nbytes % 8 == 0 and t.data_ptr() % 8 == 0:
        return t.view(-1).view(torch.int64), nbytes // 8, 8
    if pref >= 4 and nbytes % 4 == 0 and t.data_ptr() % 4 == 0:
        return t.view(-1).view(torch.int32), nbytes // 4, 4
    return t.view(-1), nbytes // t.element_size(), t.element_size()


def run(grad_output, src, offset=0, dim1=0, dim2=1):
    g = grad_output
    shp = g.shape
    nd = len(shp)
    off = int(offset)
    d1 = int(dim1) % nd
    d2 = int(dim2) % nd
    if d1 == d2:
        # Same contract as the generic implementation: ``torch.diagonal``
        # itself rejects identical (post-normalisation) plane dimensions.
        raise ValueError("dim1 and dim2 must be different")
    off1 = -off if off < 0 else 0
    off2 = off if off > 0 else 0
    L = shp[d1] - off1
    t = shp[d2] - off2
    if t < L:
        L = t
    if L < 0:
        L = 0
    oshape = [shp[q] for q in range(nd) if q != d1 and q != d2]
    oshape.append(L)
    dtype = g.dtype
    dev = g.device
    gi = torch.empty(shp, dtype=dtype, device=dev)
    gs = torch.empty(oshape, dtype=dtype, device=dev)
    n = g.numel()
    if n <= 0:
        return gi, gs
    inner = nd - 1
    if g.is_contiguous() and (inner == d1 or inner == d2):
        if inner == d2:
            dp = d1
            P = shp[d1]
            k = off
            ishift = off1
        else:
            dp = d2
            P = shp[d2]
            k = -off
            ishift = off2
        B = 1
        for q in range(dp + 1, inner):
            B *= shp[q]
        # 1) flat word copy of grad_output into grad_input.  This target issues
        # roughly one memory transaction per element element, so 2-byte dtypes
        # waste half of every sector; reinterpreting the buffers as a 4-byte
        # integer word (zero-copy view, bit-exact) restores full-sector
        # transactions.  A large per-CTA footprint with one block per program is
        # markedly faster than a small footprint or a grid-stride loop.
        nbytes = n * g.element_size()
        gs_, nw, wsz = _word_view(g, nbytes, 4)
        gd_, _, wsz_d = _word_view(gi, nbytes, 4)
        if wsz_d != wsz:
            # The fresh destination is word-aligned but a sliced source (e.g.
            # ``base[1:]``) may not be; force both legs onto the element width
            # so the copy keeps one element size and stays bit-exact.
            wsz = g.element_size()
            gs_, gd_, nw = g.view(-1), gi.view(-1), n
        blk, wps = _COPY_TUNE.get(n, (32768, 8))
        if wsz < 4:
            # The XPU legalizer rejects a 32k-element ``tt.arange`` for 1/2-byte
            # element copies; a modest block is ample for this slow fallback.
            blk = min(blk, 4096)
            wps = 4
        nb = (nw + blk - 1) // blk
        _copy_kernel[(nb if nb < 65535 else 65535,)](
            gs_,
            gd_,
            nw,
            BLOCK=blk,
            num_warps=wps,
        )
        # 2) diagonal: exact zero into grad_input, gather into grad_src
        nq = gs.numel()
        if nq > 0:
            qb, dwp = _DIAG_TUNE.get(nq, (1024, 4))
            nqb = (nq + qb - 1) // qb
            _diag_kernel[(nqb if nqb < 8192 else 8192,)](
                g,
                gi,
                gs,
                nq,
                L,
                ishift,
                k,
                P=P,
                B=B,
                S_INNER=shp[inner],
                BLOCK=qb,
                num_warps=dwp,
            )
        return gi, gs
    if nd > 8:
        # The scalar generic kernel below decomposes the per-dim index with a
        # fixed eight-entry shape/stride tuple, so it cannot describe a tensor
        # of rank > 8.  Delegate those to the established generic FlagGems
        # implementation, which supports arbitrary rank (still the Triton
        # operator, not a torch/CPU fallback) and mirrors master's behaviour.
        from flag_gems.ops.diagonal_scatter_backward import (
            diagonal_scatter_backward as _generic_diagonal_scatter_backward,
        )

        return _generic_diagonal_scatter_backward(grad_output, src, offset, dim1, dim2)
    S = [1] * 8
    T = [0] * 8
    A = [0] * 8
    Bw = [0] * 8
    O = [0] * 8  # noqa: E741
    strides = g.stride()
    surv = [q for q in range(nd) if q != d1 and q != d2]
    for q in range(nd):
        S[q] = shp[q]
        T[q] = strides[q]
    for pos, q in enumerate(surv):
        w = 1
        for q2 in surv[pos + 1 :]:
            w *= shp[q2]
        O[q] = w
    A[d1] = 1
    Bw[d2] = 1
    grid = n if n < 65536 else 65536
    _generic_scalar_kernel[(grid,)](
        g,
        gi,
        gs,
        n,
        L,
        off,
        off1,
        S[0],
        S[1],
        S[2],
        S[3],
        S[4],
        S[5],
        S[6],
        S[7],
        T[0],
        T[1],
        T[2],
        T[3],
        T[4],
        T[5],
        T[6],
        T[7],
        O[0],
        O[1],
        O[2],
        O[3],
        O[4],
        O[5],
        O[6],
        O[7],
        A[0],
        A[1],
        A[2],
        A[3],
        A[4],
        A[5],
        A[6],
        A[7],
        Bw[0],
        Bw[1],
        Bw[2],
        Bw[3],
        Bw[4],
        Bw[5],
        Bw[6],
        Bw[7],
        num_warps=1,
    )
    return gi, gs


def diagonal_scatter_backward(
    grad_output: torch.Tensor,
    src: torch.Tensor,
    offset: int = 0,
    dim1: int = 0,
    dim2: int = 1,
):
    """Kunlunxin entry for the gradients of ``diagonal_scatter``.

    Thin wrapper over the frozen candidate ``run`` so the backend ops module
    exports the same public name as the generic implementation and
    ``SpecOpRegistrar`` can rebind ``flag_gems.diagonal_scatter_backward``.
    """
    logger.debug("GEMS_KUNLUNXIN DIAGONAL_SCATTER_BACKWARD")
    return run(grad_output, src, offset, dim1, dim2)
