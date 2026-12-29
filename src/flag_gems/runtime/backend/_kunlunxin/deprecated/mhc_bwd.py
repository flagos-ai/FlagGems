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

"""Kunlunxin (XPU) Sinkhorn backward.

Fast path (default call, n_stream == 4): one fused Triton kernel runs the same
2 * n_stream = 8 conjugate-gradient iterations as the generic `mhc_bwd_ref`,
so the truncated-CG semantics are preserved for every valid input -- including
inputs on which 8 iterations are not yet converged (the loop is not replaced by
a direct solve, which would silently return the converged value instead of the
reference's truncated one).  Only the memory access changes: each token's 16
adjacent fp32 values are loaded through a zero-copy int64 view as 8 packed
pairs and stored the same way, halving the per-token gather/store instruction
count.  The emitted arithmetic is the reference's scalar recurrence in the same
order.

Every other call -- an explicit `cg_iters`, n_stream != 4, or empty input --
delegates to the general implementation.

The generic reference (and therefore this kernel) uses the identity-block
saddle system ``[[I, R], [R^T, I]]``.  The unresolved upstream dispute
flagos-ai/FlagGems#10580 / #10581 proposes row/column-sum diagonal blocks; that
formula change is deliberately NOT adopted here, this implementation keeps
master's contract.  All ops stay 1-D because this XPU Triton backend rejects
the 3-D reshape/reduce forms used elsewhere.
"""

import torch
import triton
import triton.language as tl

from flag_gems.deprecated.mhc.mhc_bwd import mhc_bwd as _general_mhc_bwd
from flag_gems.ops import pad as _gems_pad

_BLOCK_S = 64  # must match BLOCK_S in the general _mhc_bwd_kernel_n4
_CG_ITERS = 8  # n_stream == 4 default: 2 * n_stream, as mhc_bwd_ref

_BLOCK = 128
_WARPS = 4


@triton.jit
def _ldp(p, base, m, s1, s2, i: tl.constexpr, k: tl.constexpr):
    return tl.load(p + (base + i * s1 + k * s2), mask=m, other=0)


@triton.jit
def _lo(v):
    return (
        (v.to(tl.uint64, bitcast=True) & 0xFFFFFFFF)
        .to(tl.uint32)
        .to(tl.float32, bitcast=True)
    )


@triton.jit
def _hi(v):
    return (
        (v.to(tl.uint64, bitcast=True) >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    )


@triton.jit
def _pk(a, b):
    lo = a.to(tl.uint32, bitcast=True).to(tl.uint64)
    hi = b.to(tl.uint32, bitcast=True).to(tl.uint64)
    return (lo | (hi << 32)).to(tl.int64, bitcast=True)


@triton.jit
def _mhc_bwd_n4_kernel(
    out_ptr,  # (rows, 4, 2) int64 view of the fp32 (rows, 4, 4) Sinkhorn output R
    dout_ptr,  # (rows, 4, 2) int64 view of the fp32 upstream gradient dR
    res_ptr,  # (rows, 4, 2) int64 view of the fp32 result
    nrows,
    so0,
    so1,
    so2,
    sd0,
    sd1,
    sd2,
    sr0,
    sr1,
    sr2,
    CG_ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    seq = pid * BLOCK + tl.arange(0, BLOCK)
    m = seq < nrows

    bo = seq * so0
    bd = seq * sd0
    br = seq * sr0

    R00 = _lo(_ldp(out_ptr, bo, m, so1, so2, 0, 0))
    R01 = _hi(_ldp(out_ptr, bo, m, so1, so2, 0, 0))
    R02 = _lo(_ldp(out_ptr, bo, m, so1, so2, 0, 1))
    R03 = _hi(_ldp(out_ptr, bo, m, so1, so2, 0, 1))
    R10 = _lo(_ldp(out_ptr, bo, m, so1, so2, 1, 0))
    R11 = _hi(_ldp(out_ptr, bo, m, so1, so2, 1, 0))
    R12 = _lo(_ldp(out_ptr, bo, m, so1, so2, 1, 1))
    R13 = _hi(_ldp(out_ptr, bo, m, so1, so2, 1, 1))
    R20 = _lo(_ldp(out_ptr, bo, m, so1, so2, 2, 0))
    R21 = _hi(_ldp(out_ptr, bo, m, so1, so2, 2, 0))
    R22 = _lo(_ldp(out_ptr, bo, m, so1, so2, 2, 1))
    R23 = _hi(_ldp(out_ptr, bo, m, so1, so2, 2, 1))
    R30 = _lo(_ldp(out_ptr, bo, m, so1, so2, 3, 0))
    R31 = _hi(_ldp(out_ptr, bo, m, so1, so2, 3, 0))
    R32 = _lo(_ldp(out_ptr, bo, m, so1, so2, 3, 1))
    R33 = _hi(_ldp(out_ptr, bo, m, so1, so2, 3, 1))

    G00 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 0, 0))
    G01 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 0, 0))
    G02 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 0, 1))
    G03 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 0, 1))
    G10 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 1, 0))
    G11 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 1, 0))
    G12 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 1, 1))
    G13 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 1, 1))
    G20 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 2, 0))
    G21 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 2, 0))
    G22 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 2, 1))
    G23 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 2, 1))
    G30 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 3, 0))
    G31 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 3, 0))
    G32 = _lo(_ldp(dout_ptr, bd, m, sd1, sd2, 3, 1))
    G33 = _hi(_ldp(dout_ptr, bd, m, sd1, sd2, 3, 1))

    W00 = R00 * G00
    W01 = R01 * G01
    W02 = R02 * G02
    W03 = R03 * G03
    W10 = R10 * G10
    W11 = R11 * G11
    W12 = R12 * G12
    W13 = R13 * G13
    W20 = R20 * G20
    W21 = R21 * G21
    W22 = R22 * G22
    W23 = R23 * G23
    W30 = R30 * G30
    W31 = R31 * G31
    W32 = R32 * G32
    W33 = R33 * G33

    # b1 = row sums of W, b2 = column sums of W
    b1_0 = W00 + W01 + W02 + W03
    b1_1 = W10 + W11 + W12 + W13
    b1_2 = W20 + W21 + W22 + W23
    b1_3 = W30 + W31 + W32 + W33

    b2_0 = W00 + W10 + W20 + W30
    b2_1 = W01 + W11 + W21 + W31
    b2_2 = W02 + W12 + W22 + W32
    b2_3 = W03 + W13 + W23 + W33

    # mhc_bwd_ref's conjugate gradient, verbatim ordering: x = 0, r = p = b.
    x1_0 = tl.zeros_like(b1_0)
    x1_1 = tl.zeros_like(b1_1)
    x1_2 = tl.zeros_like(b1_2)
    x1_3 = tl.zeros_like(b1_3)
    x2_0 = tl.zeros_like(b2_0)
    x2_1 = tl.zeros_like(b2_1)
    x2_2 = tl.zeros_like(b2_2)
    x2_3 = tl.zeros_like(b2_3)

    r1_0 = b1_0
    r1_1 = b1_1
    r1_2 = b1_2
    r1_3 = b1_3
    r2_0 = b2_0
    r2_1 = b2_1
    r2_2 = b2_2
    r2_3 = b2_3

    p1_0 = r1_0
    p1_1 = r1_1
    p1_2 = r1_2
    p1_3 = r1_3
    p2_0 = r2_0
    p2_1 = r2_1
    p2_2 = r2_2
    p2_3 = r2_3

    r_normsq = (
        r1_0 * r1_0
        + r1_1 * r1_1
        + r1_2 * r1_2
        + r1_3 * r1_3
        + r2_0 * r2_0
        + r2_1 * r2_1
        + r2_2 * r2_2
        + r2_3 * r2_3
    )

    # A real loop (not unrolled): the 8-iteration unrolled form exceeds the
    # XPU compiler's unroll/SRAM limits once BLOCK grows.
    for _ in tl.range(0, CG_ITERS, loop_unroll_factor=1):
        # y1 = R @ p2 + p1
        Ap1_0 = (R00 * p2_0 + R01 * p2_1 + R02 * p2_2 + R03 * p2_3) + p1_0
        Ap1_1 = (R10 * p2_0 + R11 * p2_1 + R12 * p2_2 + R13 * p2_3) + p1_1
        Ap1_2 = (R20 * p2_0 + R21 * p2_1 + R22 * p2_2 + R23 * p2_3) + p1_2
        Ap1_3 = (R30 * p2_0 + R31 * p2_1 + R32 * p2_2 + R33 * p2_3) + p1_3

        # y2 = R^T @ p1 + p2
        Ap2_0 = (R00 * p1_0 + R10 * p1_1 + R20 * p1_2 + R30 * p1_3) + p2_0
        Ap2_1 = (R01 * p1_0 + R11 * p1_1 + R21 * p1_2 + R31 * p1_3) + p2_1
        Ap2_2 = (R02 * p1_0 + R12 * p1_1 + R22 * p1_2 + R32 * p1_3) + p2_2
        Ap2_3 = (R03 * p1_0 + R13 * p1_1 + R23 * p1_2 + R33 * p1_3) + p2_3

        pAp = (
            p1_0 * Ap1_0
            + p1_1 * Ap1_1
            + p1_2 * Ap1_2
            + p1_3 * Ap1_3
            + p2_0 * Ap2_0
            + p2_1 * Ap2_1
            + p2_2 * Ap2_2
            + p2_3 * Ap2_3
        )

        alpha = r_normsq / (pAp + 1e-10)

        x1_0 = x1_0 + alpha * p1_0
        x1_1 = x1_1 + alpha * p1_1
        x1_2 = x1_2 + alpha * p1_2
        x1_3 = x1_3 + alpha * p1_3
        x2_0 = x2_0 + alpha * p2_0
        x2_1 = x2_1 + alpha * p2_1
        x2_2 = x2_2 + alpha * p2_2
        x2_3 = x2_3 + alpha * p2_3

        r1_0 = r1_0 - alpha * Ap1_0
        r1_1 = r1_1 - alpha * Ap1_1
        r1_2 = r1_2 - alpha * Ap1_2
        r1_3 = r1_3 - alpha * Ap1_3
        r2_0 = r2_0 - alpha * Ap2_0
        r2_1 = r2_1 - alpha * Ap2_1
        r2_2 = r2_2 - alpha * Ap2_2
        r2_3 = r2_3 - alpha * Ap2_3

        r_new_normsq = (
            r1_0 * r1_0
            + r1_1 * r1_1
            + r1_2 * r1_2
            + r1_3 * r1_3
            + r2_0 * r2_0
            + r2_1 * r2_1
            + r2_2 * r2_2
            + r2_3 * r2_3
        )

        beta = r_new_normsq / (r_normsq + 1e-10)

        p1_0 = r1_0 + beta * p1_0
        p1_1 = r1_1 + beta * p1_1
        p1_2 = r1_2 + beta * p1_2
        p1_3 = r1_3 + beta * p1_3
        p2_0 = r2_0 + beta * p2_0
        p2_1 = r2_1 + beta * p2_1
        p2_2 = r2_2 + beta * p2_2
        p2_3 = r2_3 + beta * p2_3

        r_normsq = r_new_normsq

    # res[i,j] = (dR[i,j] - x1[i] - x2[j]) * R[i,j]
    tl.store(
        res_ptr + br + 0 * sr1 + 0 * sr2,
        _pk((G00 - x1_0 - x2_0) * R00, (G01 - x1_0 - x2_1) * R01),
        mask=m,
    )
    tl.store(
        res_ptr + br + 0 * sr1 + 1 * sr2,
        _pk((G02 - x1_0 - x2_2) * R02, (G03 - x1_0 - x2_3) * R03),
        mask=m,
    )
    tl.store(
        res_ptr + br + 1 * sr1 + 0 * sr2,
        _pk((G10 - x1_1 - x2_0) * R10, (G11 - x1_1 - x2_1) * R11),
        mask=m,
    )
    tl.store(
        res_ptr + br + 1 * sr1 + 1 * sr2,
        _pk((G12 - x1_1 - x2_2) * R12, (G13 - x1_1 - x2_3) * R13),
        mask=m,
    )
    tl.store(
        res_ptr + br + 2 * sr1 + 0 * sr2,
        _pk((G20 - x1_2 - x2_0) * R20, (G21 - x1_2 - x2_1) * R21),
        mask=m,
    )
    tl.store(
        res_ptr + br + 2 * sr1 + 1 * sr2,
        _pk((G22 - x1_2 - x2_2) * R22, (G23 - x1_2 - x2_3) * R23),
        mask=m,
    )
    tl.store(
        res_ptr + br + 3 * sr1 + 0 * sr2,
        _pk((G30 - x1_3 - x2_0) * R30, (G31 - x1_3 - x2_1) * R31),
        mask=m,
    )
    tl.store(
        res_ptr + br + 3 * sr1 + 1 * sr2,
        _pk((G32 - x1_3 - x2_2) * R32, (G33 - x1_3 - x2_3) * R33),
        mask=m,
    )


def _general_path(
    out: torch.Tensor,
    dout: torch.Tensor,
    cg_iters: int = None,
) -> torch.Tensor:
    """Master iteration semantics, with the XPU seqlen-padding guard."""
    if out.numel() == 0:
        return torch.empty(out.shape, dtype=torch.float32, device=out.device)

    seqlen = out.shape[0]
    if seqlen % _BLOCK_S != 0:
        pad = (-seqlen) % _BLOCK_S
        out_p = _gems_pad(out, (0, 0, 0, 0, 0, pad))
        dout_p = _gems_pad(dout, (0, 0, 0, 0, 0, pad))
        res = _general_mhc_bwd(out_p, dout_p, cg_iters=cg_iters)
        return res[:seqlen]

    return _general_mhc_bwd(out, dout, cg_iters=cg_iters)


def mhc_bwd(
    out: torch.Tensor,
    dout: torch.Tensor,
    cg_iters: int = None,
) -> torch.Tensor:
    """Sinkhorn backward (kunlunxin / XPU).

    Same interface and semantics as `flag_gems.deprecated.mhc.mhc_bwd.mhc_bwd`.
    The fused n_stream == 4 kernel runs the same 2 * n_stream CG iterations as
    the general reference; an explicit `cg_iters` is delegated to the general
    implementation so any requested iteration count is honoured exactly.
    """
    assert out.shape == dout.shape, "out and dout must have same shape"
    assert out.ndim == 3, "Expected 3D tensors (seqlen, n_stream, n_stream)"
    assert out.shape[1] == out.shape[2], "n_stream dimensions must match"

    seqlen = out.shape[0]
    n_stream = out.shape[1]

    # Same contract as the general implementation: contiguous float32 work
    # buffers and a float32 result.
    out = out.contiguous().float()
    dout = dout.contiguous().float()

    if cg_iters is None and n_stream == 4:
        strides = (out.stride(), dout.stride())
        if strides == ((16, 4, 1), (16, 4, 1)):
            res = torch.empty_like(out)
            if seqlen != 0:
                o64 = out.view(torch.int64)
                d64 = dout.view(torch.int64)
                r64 = res.view(torch.int64)
                # The CG state is ~64 live vectors; keep one token per thread
                # (BLOCK / (32 * _WARPS) == 1), matching the general kernel's
                # register profile.  Larger blocks exhaust the XPU registers.
                grid = ((seqlen + _BLOCK - 1) // _BLOCK,)
                _mhc_bwd_n4_kernel[grid](
                    o64,
                    d64,
                    r64,
                    seqlen,
                    8,
                    2,
                    1,
                    8,
                    2,
                    1,
                    8,
                    2,
                    1,
                    CG_ITERS=_CG_ITERS,
                    BLOCK=_BLOCK,
                    num_warps=_WARPS,
                    num_stages=1,
                )
            return res

    return _general_path(out, dout, cg_iters)


def _install():
    """Wire the XPU entry into the direct-import entrypoint.

    The mhc fused family is called via direct module import
    (`from flag_gems.deprecated.mhc.mhc_bwd import mhc_bwd`) in both
    tests/test_mhc_ops.py and benchmark/test_mhc.py, so the normal
    SpecOpRegistrar namespace swap can not reach it. Replace the attribute on
    the already-imported module (loaded during `import flag_gems`).
    """
    import sys

    mod = sys.modules.get("flag_gems.deprecated.mhc.mhc_bwd")
    if mod is not None:
        cur = getattr(mod, "mhc_bwd", None)
        if cur is _general_mhc_bwd:
            mod.mhc_bwd = mhc_bwd


_install()
