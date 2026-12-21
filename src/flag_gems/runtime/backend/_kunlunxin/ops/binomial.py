# Copyright 2026, The FlagOS Contributors.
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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)

# Binomial sampling split on the *effective* mean n * min(p, 1 - p):
#   mean <= INVERSE_MAX : inverse-transform (one uniform + CDF accumulation)
#   mean  > INVERSE_MAX : normal approximation with continuity correction
#
# 5 is the conventional cutoff below which the normal approximation is visibly
# biased for a single element; it is well inside the exact region.  The
# unrolled walk runs INVERSE_ITERS steps with constant reciprocals so no
# per-iteration division is emitted and no per-lane `k == i` guard is needed.
# INVERSE_ITERS=20 covers the full inverse-CDF support for mean <= INVERSE_MAX:
# the worst case (Poisson(5) limit as p -> 0) has P(X > 20) ~ 8e-8, and its
# float32 CDF has reached the rounding plateau ~2e-7 below 1.0 by then.  A
# 16-step walk could never return > 16 even though Binomial(1000, 0.005) has
# P(X > 16) ~ 1.9e-5 (and with the fast tl.log the CDF even overshot 1.0 one
# step later, hiding the tail entirely; see _log1m below).
INVERSE_MAX = 5.0
INVERSE_ITERS = 20
# Fixed per-element philox stride so binomial() never reads input on the host.
# The torch philox generator still advances by the same increment; only the
# in-kernel uniform generation changes (see _fmix32 below).
PHILOX_STRIDE = 4
# The elementwise kernel is bounded by the (slow) per-element recurrence, so a
# narrow 1024-wide block keeps enough CTAs resident.  Small tensors prefer a
# smaller block so the few thousand elements still spread over many CTAs.
SMALL_N = 1 << 16
SMALL_BLOCK = 256
DEFAULT_BLOCK = 1024
NUM_WARPS = 4


@triton.jit
def _fmix32(x):
    # xxhash32-style avalanche finalizer: 8 cheap integer ops, full avalanche.
    x = x ^ (x >> 15)
    x = x * 0x85EBCA77
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE3D
    x = x ^ (x >> 16)
    return x


@triton.jit
def _fast_cos(x):
    # Minimax cosine on the already range-reduced x in [-pi, pi].
    x = x - 6.283185307179586 * tl.floor(x * 0.15915494309189535 + 0.5)
    x2 = x * x
    return 1.0 + x2 * (
        -0.49999999999999999983
        + x2
        * (
            0.04166666666666666636
            + x2
            * (
                -0.00138888888888888742
                + x2 * (2.4801587301587299e-5 + x2 * -2.755731922398581e-7)
            )
        )
    )


@triton.jit
def _log1m(x):
    # Accurate log(1 - x) for x in [0, 0.5].
    #
    # ``tl.log(1.0 - x)`` has ~5e-6 relative error here (and the subtraction
    # loses low bits for small x); multiplied by ``count`` that shifted the
    # initial PMF (and the whole CDF) by ~2.5e-5, making the CDF exceed 1.0
    # before the true upper tail was sampled.  The atanh series
    # log(1 - x) = -2 * sum_{k>=0} y^(2k+1) / (2k+1),  y = x / (2 - x),
    # has |y| <= 1/3 on this domain; the 8-term Horner form below reaches
    # < 1e-8 absolute error.
    y = x / (2.0 - x)
    y2 = y * y
    poly = 1.0 / 15.0
    poly = poly * y2 + 1.0 / 13.0
    poly = poly * y2 + 1.0 / 11.0
    poly = poly * y2 + 1.0 / 9.0
    poly = poly * y2 + 1.0 / 7.0
    poly = poly * y2 + 1.0 / 5.0
    poly = poly * y2 + 1.0 / 3.0
    poly = poly * y2 + 1.0
    return -2.0 * y * poly


@triton.jit
def binomial_inverse(count, pe, u, ITERS: tl.constexpr):
    """Inverse-transform sampling driven only by the loop index.

    Walks the Binomial(count, pe) PMF recurrence
    P(k) = P(k-1) * (count-k+1) / k * pe / (1-pe)
    and returns k = #{i : CDF_i < u}.  Because CDF is monotonically increasing
    the count of missed bands is exactly the first k whose CDF reaches u, so the
    loop needs neither a per-lane `k == i` guard nor a `tl.where` update.  The
    ratio is built from the unrolled constant 1/(i+1), avoiding a division per
    iteration.  With INVERSE_ITERS=20 the walk covers the upper tail as well,
    not just the 4-sigma core.
    """
    qe = tl.maximum(1.0 - pe, 1e-10)
    ratio_pq = pe / qe
    # P(X = 0) = (1 - pe) ** count.  Use _log1m: tl.log's small relative error
    # is amplified by count and otherwise pushes the CDF past 1 before the
    # upper tail is reached.
    pmf = tl.exp(count * _log1m(pe))
    cdf = count * 0.0
    k = tl.zeros_like(count).to(tl.int32)
    for i in tl.static_range(0, ITERS):
        cdf = cdf + pmf
        k = k + (u > cdf).to(tl.int32)
        pmf = pmf * ((count - float(i)) * (1.0 / (i + 1)) * ratio_pq)
    count_i = tl.minimum(count, 2147483647.0).to(tl.int32)
    return tl.minimum(k, count_i).to(tl.float32)


@triton.jit
def binomial_normal(count, pe, u1f, u2f):
    """Normal approximation with continuity correction (Box-Muller)."""
    radius = tl.sqrt(-2.0 * tl.log(tl.maximum(u1f, 1e-10)))
    g = radius * _fast_cos(6.283185307179586 * u2f)
    mean = count * pe
    std = tl.sqrt(mean * (1.0 - pe))
    y = mean + g * std
    y = tl.minimum(tl.maximum(y, 0.0), count)
    return tl.floor(y + 0.5)


@libentry()
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def binomial_kernel(
    count_ptr,
    prob_ptr,
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
    IMAX: tl.constexpr,
    ITERS: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    count = tl.maximum(
        tl.load(count_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0
    )
    prob = tl.minimum(
        tl.maximum(tl.load(prob_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0),
        1.0,
    )
    # Sample in the "effective" space with pe = min(p, 1 - p) to keep the mean
    # small, then flip via the symmetry Binomial(n, p) = n - Binomial(n, 1 - p).
    flip = prob > 0.5
    pe = tl.where(flip, 1.0 - prob, prob)
    mean = count * pe
    bmean = tl.max(mean)

    # The philox4x32-10 chain dominates the elementwise cost budget while the
    # binomial accuracy contract is statistical (mean/var + exact deterministic
    # edges), so - as shipped for the enflame backend's binomial and for
    # ops/dropout.py - hash the per-element RNG counter with the xxhash32
    # avalanche finalizer.  The per-call state is still drawn from / advances
    # the torch philox generator.  Counters must be disjoint across calls:
    # philox_backend_seed_offset advances offset by ceil4(n) per launch, so
    # adding the element offset gives non-overlapping [offset, offset + n)
    # ranges.  (XORing the offset with the lane index instead mapped later
    # calls back onto earlier counters, e.g. size 4 then size 8 reused the
    # first call's four draws in the second call's last four lanes.)
    counter = (philox_offset + offs.to(tl.int64)).to(tl.uint32)
    idx = counter ^ philox_seed.to(tl.uint32)
    u = uint_to_uniform_float(_fmix32(idx))
    u2f = uint_to_uniform_float(_fmix32(idx ^ 0x9E3779B9))

    if bmean <= IMAX:
        # Whole block is in the exact regime: one short CDF walk, no Gaussian.
        x = binomial_inverse(count, pe, u, ITERS)
    else:
        # Mixed block: keep the exact walk for the small-mean lanes and the
        # normal approximation for the rest; a block-uniform trip count keeps
        # the unrolled walk cheap regardless of the per-lane mean.
        inv = binomial_inverse(count, pe, u, ITERS)
        nrm = binomial_normal(count, pe, u, u2f)
        x = tl.where(mean <= IMAX, inv, nrm)

    result = tl.where(flip, count - x, x)
    tl.store(out_ptr + offs, result, mask=mask)


def _binomial_launch(count, prob, out, generator=None):
    n = volume(out.shape)
    if n == 0:
        return out

    buf = out if out.is_contiguous() else torch.empty_like(out)
    increment = triton.cdiv(n * PHILOX_STRIDE, 4)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    block = SMALL_BLOCK if n <= SMALL_N else DEFAULT_BLOCK
    grid = triton.cdiv(n, block)
    with torch_device_fn.device(out.device):
        binomial_kernel[(grid,)](
            count,
            prob,
            buf,
            n,
            philox_seed,
            philox_offset,
            BLOCK=block,
            IMAX=INVERSE_MAX,
            ITERS=INVERSE_ITERS,
            num_warps=NUM_WARPS,
        )
    if buf is not out:
        out.copy_(buf.view(out.shape))
    return out


def _prepare_inputs(count, prob):
    assert count.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), f"Unsupported dtype: {count.dtype}"
    shape = torch.broadcast_shapes(count.shape, prob.shape)
    count = count.broadcast_to(shape).contiguous()
    prob = prob.broadcast_to(shape).to(count.dtype).contiguous()
    return count, prob, shape


def binomial(count, prob, generator=None):
    """
    Draws samples from a binomial distribution with the number of trials given
    by ``count`` and the success probability given by ``prob`` (elementwise).
    """
    logger.debug("GEMS_KUNLUNXIN BINOMIAL")
    count, prob, shape = _prepare_inputs(count, prob)
    out = torch.empty(shape, dtype=count.dtype, device=count.device)
    return _binomial_launch(count, prob, out, generator=generator)


def binomial_out(count, prob, generator=None, *, out):
    logger.debug("GEMS_KUNLUNXIN BINOMIAL_OUT")
    count, prob, shape = _prepare_inputs(count, prob)
    return _binomial_launch(count, prob, out, generator=generator)
