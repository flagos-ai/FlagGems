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

"""Triton implementation of ``torch.special.bessel_y0``.

Observable semantics (frozen correctness suite): ``y0(nan) = nan``,
``y0(x < 0) = nan``, ``y0(+/-0) = -inf``; at ``+inf`` this backend's own
reference yields ``nan``, which is reproduced here.

Numerical design
----------------
``tl.log`` already has the exact limiting behaviour needed
(``log(+/-0) = -inf``, ``log(negative) = nan``, ``log(nan) = nan``), so the
sign / zero / NaN behaviour is free.

``0 < x <= 8``:  ``y0(x) = A(u) * log(x) + B(u)`` with two minimax polynomials
in ``u = x^2 * S + T``.  ``x > 8``: the classical asymptotic folded into a single
sine, ``sqrt((2/pi)/x) * R(8/x) * sin(x - pi/4 + PH(8/x))``.

The asymptotic branch is evaluated *per tile* only when the tile actually
contains an element above 8.  This is exact, not an approximation: for a tile in
which every ``|x| <= 8`` the branch result could only ever be discarded by the
elementwise select, and the branch's other role - producing NaN at ``+inf`` -
cannot arise there because ``+inf`` trips the tile test.  Tiles are classified
with a NaN-ignoring maximum, so NaN lanes never suppress the branch either.
Because ``8/x`` is only meaningful for ``x >= 8``, the branch is evaluated with a
fixed ``x >= 8`` substitute on the lanes below 8 and discarded there.

Measured on the P800: skipping the branch for tiles without large elements
removes a divide, a sqrt, a sine and two polynomial chains from every element of
those tiles, which is most of the kernel's cost for the shipped workloads.

All arithmetic runs in fp32 (``|y0| <= 1.6`` on the input domain, so the 1e-4
absolute tolerance dominates); fp64 tensors are loaded, evaluated and stored back
as fp64.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# u = x*x*_S + _T maps the fitting interval onto [-1, 1] for the small branch
_S = 0.03125239276132079
_T = -1.0001531367245304

# pi/4, used as the asymptotic phase offset
_PI_4 = 0.7853981633974483


@triton.jit
def _y0_small(xf):
    """Small-argument branch, 0 < x <= 8 (and the natural behaviour at x <= 0)."""
    u = (xf * xf) * 0.03125239276132079 - 1.0001531367245304
    lx = tl.log(xf)

    # Minimax fit of y0(x) ~ A(u)*log(x) + B(u) in the kernel's own variable.
    # 13 Horner steps hold the fp32 absolute error at ~6.5e-6 over x in [0.1, 8]
    # and at the same level down to x = 0.02, i.e. >15x inside the 1e-4 atol.
    a = -2.3387263472283335
    a = a * u - 5.363214819279993
    a = a * u - 5.692365800425026
    a = a * u + 2.0371313014296404
    a = a * u + 6.304081773702548
    a = a * u + 2.2349137618080435

    b = 0.00010566846348966573
    b = b * u - 0.012476765350024094
    b = b * u + 0.22593330060236405
    b = b * u + 5.967427375044768
    b = b * u + 11.886996090477002
    b = b * u + 8.952455502213438
    b = b * u - 4.90304839646451
    b = b * u - 11.829058432183086
    b = b * u - 4.204572039560848

    return lx * a + b


@triton.jit
def _y0_big(xf):
    """Asymptotic branch for x > 8, as a single sine."""
    xr = 1.0 / xf
    t = 8.0 * xr
    pf = tl.sqrt(xr * 0.6366197723675814)
    z = xf - 0.7853981633974483

    # R and PH are minimax fits of hypot(Pa, t*Qa) and atan2(t*Qa, Pa) for the
    # reference degree-3 asymptotic pair, in t = 8/x.
    rr = -0.00046676498315341116 * t - 0.0007232431870359424
    rr = rr * t + 1.0002354700863587

    pp = 9.57096448901442e-05 * t - 0.015559535954671437
    pp = pp * t - 4.1487488883318164e-05

    return pf * rr * tl.sin(z + pp)


@triton.jit
def _needs_big(xf):
    """True when any lane exceeds 8 in magnitude.

    Uses a NaN-ignoring maximum (``tl.maximum`` lowers to maxnumf), so NaN lanes
    do not mask the presence of a large element elsewhere in the tile; an
    infinite lane still trips the threshold and therefore takes the full path.
    """
    return tl.max(tl.maximum(tl.abs(xf), 0.0), axis=0) > 8.0


@triton.jit
def _y0_kernel(
    x_ptr, o_ptr, n, BLOCK: tl.constexpr, EVEN: tl.constexpr, VEC: tl.constexpr
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        xf = tl.load(x_ptr + off).to(tl.float32)
    else:
        m = off < n
        xf = tl.load(x_ptr + off, mask=m, other=1.0).to(tl.float32)

    if _needs_big(xf):
        # A tile containing an element above 8 needs the asymptotic branch.  The
        # branch is evaluated with a fixed x >= 8 substitute on the small lanes,
        # whose results the select discards, so the argument never leaves the
        # domain where 8/x is meaningful.
        y = tl.where(xf > 8.0, _y0_big(tl.where(xf > 8.0, xf, 9.0)), _y0_small(xf))
        if VEC:
            y = y.to(tl.float64)
        if EVEN:
            tl.store(o_ptr + off, y)
        else:
            tl.store(o_ptr + off, y, mask=m)
    else:
        # No element exceeds 8: the branch could only be discarded, and +inf is
        # excluded because it would have tripped the tile test.
        y = _y0_small(xf)
        if VEC:
            y = y.to(tl.float64)
        if EVEN:
            tl.store(o_ptr + off, y)
        else:
            tl.store(o_ptr + off, y, mask=m)


@triton.jit
def _y0_kernel_strided(
    x_ptr,
    o_ptr,
    n,
    s0,
    s1,
    s2,
    s3,
    q1,
    q2,
    q3,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
    VEC: tl.constexpr,
):
    """Strided read path; the destination is always a fresh contiguous tensor.

    ``qi`` is the product of the logical sizes after dimension ``i``, so a flat
    row-major index decomposes with a divide/subtract ladder.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    if RANK == 1:
        ptr = x_ptr + off * s0
    elif RANK == 2:
        i0 = off // q1
        i1 = off - i0 * q1
        ptr = x_ptr + i0 * s0 + i1 * s1
    elif RANK == 3:
        i0 = off // q1
        r = off - i0 * q1
        i1 = r // q2
        i2 = r - i1 * q2
        ptr = x_ptr + i0 * s0 + i1 * s1 + i2 * s2
    else:
        i0 = off // q1
        r = off - i0 * q1
        i1 = r // q2
        r = r - i1 * q2
        i2 = r // q3
        i3 = r - i2 * q3
        ptr = x_ptr + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3

    xf = tl.load(ptr, mask=m, other=1.0).to(tl.float32)
    if _needs_big(xf):
        y = tl.where(xf > 8.0, _y0_big(tl.where(xf > 8.0, xf, 9.0)), _y0_small(xf))
        if VEC:
            y = y.to(tl.float64)
        tl.store(o_ptr + off, y, mask=m)
    else:
        y = _y0_small(xf)
        if VEC:
            y = y.to(tl.float64)
        tl.store(o_ptr + off, y, mask=m)


def _block_for(n):
    if n >= (1 << 20):
        return 8192, 8
    if n >= 8192:
        return 2048, 4
    return max(16, min(1024, triton.next_power_of_2(n))), 4


def run(self):
    logger.debug("GEMS_KUNLUNXIN SPECIAL_BESSEL_Y0")
    """``special_bessel_y0(self) -> Tensor`` (no mutation, no alias)."""
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("SPECIAL_BESSEL_Y0")

    x = self
    if x.is_contiguous():
        out = torch.empty_like(x)
    else:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

    n = x.numel()
    if n == 0:
        return out

    vec = 1 if x.dtype == torch.float64 else 0
    blk, warps = _block_for(n)
    if x.is_contiguous():
        even = (n % blk) == 0
        _y0_kernel[((n + blk - 1) // blk,)](
            x, out, n, BLOCK=blk, EVEN=even, VEC=vec, num_warps=warps
        )
    else:
        shape = x.shape
        strides = x.stride()
        rank = len(shape)
        pad = list(strides) + [0, 0, 0, 0]
        q = []
        acc = 1
        for d in reversed(range(rank)):
            q.append(acc)
            acc *= shape[d]
        q = list(reversed(q)) + [1, 1, 1]
        sblk, swarps = _block_for(n)
        _y0_kernel_strided[((n + sblk - 1) // sblk,)](
            x,
            out,
            n,
            pad[0],
            pad[1],
            pad[2],
            pad[3],
            q[0],
            q[1],
            q[2],
            BLOCK=sblk,
            RANK=rank,
            VEC=vec,
            num_warps=swarps,
        )
    return out


special_bessel_y0 = run
