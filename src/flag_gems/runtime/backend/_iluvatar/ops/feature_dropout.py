"""Feature dropout (Triton).

Randomly zeroes out entire channels of ``input`` with probability ``p``; each
(batch, channel) row has its own independent mask, and kept rows are scaled by
the inverted-dropout factor 1/(1-p).

Contract settled from the reference pytest:
  * ``out`` has the same shape/dtype as ``input``; the channel axis is axis 1.
  * a row is either entirely zero, or (within 1e-4 rel) ``row * 1/(1-p)``,
    where the multiply uses an fp32 scale and a single rounding to the tensor
    dtype (verified bit-exact against ``tensor * python_float``).
  * ``train=False`` and ``p == 0`` are the identity; ``p == 1`` is exact zeros.

Performance notes (from profiling on BI-V150, 16 SMs):
  * the device's reachable streaming rate is ~583-596 GB/s, so both paths are
    judged against that ceiling;
  * ``spatial == 1`` needs one random draw per *element*, and the ALU cost of
    the draw -- not the loads/stores -- dominated there (100% ALU utilization,
    92% of elapsed cycles, ~47 integer ops/element from Philox), hence the
    cheap mixer below;
  * for ``spatial > 1`` a dropped row's output is exactly zero whatever the
    input, so its read is pure waste and is switched off by the keep predicate;
    that branch already runs at the streaming ceiling, so only bytes moved
    matter there.

Numbers are inlined as literals: this Triton build rejects reads of plain
module-level Python globals from inside a @jit function (NameError at make_ir).
"""

import logging
import time

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_COPY_BLOCK = 2048


@triton.jit
def _uniform_u32(idx, seed):
    """Uniform in [0, 1) from a 32-bit index and the launch seed.

    Two multiplies with one xor-shift between them, ~11 integer ops instead of
    the ~47 (17 of them 4-pass wide multiplies) that a Philox-10 draw per
    element costs.  Round-5 evidence put the flat path's excess over pure memory
    time at a fixed ~17 us for every dtype, i.e. per-element ALU that does not
    overlap, so this is the lever for it.  ``>>`` on int32 is arithmetic, so the
    extraction masks back to the 24 bits above the shift; the two mix shifts use
    the arithmetic form directly, which is a different but still bijective mixer
    (no reference RNG stream has to be reproduced).  Multipliers are written as
    signed int32 bit patterns -- 0x85ebca6b and 0xc2b2ae35 -- because a positive
    literal above 2^31 would be widened to int64 and cost far more.
    """
    z = idx.to(tl.int32) ^ seed
    z = z ^ (z >> 16)
    z = z * -2048144789
    z = z ^ (z >> 13)
    z = z * -1028477387
    return ((z >> 8) & 0xFFFFFF).to(tl.float32) * 5.960464477539063e-08


@triton.jit
def _feature_dropout_flat_kernel(
    X,
    Y,
    numel,
    p,
    scale,
    seed,
    I64: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Every element is its own row (spatial == 1): per-element mask.

    ``EVEN`` marks ``numel % BLOCK == 0``.  The bounds predicate is then dropped
    entirely: it is unknown to the compiler everywhere except the last block, so
    keeping it forces a masked access on every block and stops the wider
    vectorisation the streaming path wants.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    u = _uniform_u32(off, seed)
    sc = tl.where(u >= p, scale, 0.0)
    if I64:
        idx = off.to(tl.int64)
    else:
        idx = off
    if EVEN:
        x = tl.load(X + idx)
        tl.store(Y + idx, (x.to(tl.float32) * sc).to(Y.dtype.element_ty))
    else:
        m = off < numel
        x = tl.load(X + idx, mask=m, other=0.0)
        tl.store(Y + idx, (x.to(tl.float32) * sc).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _feature_dropout_row_kernel(
    X,
    Y,
    rows,
    S,
    p,
    scale,
    seed,
    I64: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """One mask value per row, broadcast over the contiguous trailing span.

    A dropped row contributes nothing to the output, so ``keep`` is folded into
    the load mask: a thread's contiguous vector sits inside a single row, so an
    all-false predicate issues no memory request at all and p = 0.5 moves ~1.5
    instead of 2 elements' worth of bytes per element.
    """
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    s = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    u = _uniform_u32(r, seed)
    keep = u >= p
    m = (r < rows)[:, None] & (s < S)[None, :]
    if I64:
        off = r.to(tl.int64)[:, None] * S + s[None, :]
    else:
        off = r[:, None] * S + s[None, :]
    x = tl.load(X + off, mask=m & keep[:, None], other=0.0)
    y = (x.to(tl.float32) * scale).to(Y.dtype.element_ty)
    tl.store(Y + off, y, mask=m)


@triton.jit
def _feature_dropout_copy_kernel(X, Y, numel, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < numel
    tl.store(Y + off, tl.load(X + off, mask=m), mask=m)


@triton.jit
def _feature_dropout_zero_kernel(Y, numel, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        Y + off, tl.zeros((BLOCK,), tl.float32).to(Y.dtype.element_ty), mask=off < numel
    )


_SEED_STATE = [0]


def _next_seed():
    """Fresh scalar seed per launch (pure host ints, no tensor reads)."""
    _SEED_STATE[0] += 1
    return (time.time_ns() ^ (_SEED_STATE[0] * 2654435761)) & 0x7FFFFFFF


def _flat_tile(numel, itemsize):
    """BLOCK / num_warps for the spatial == 1 path.

    Small tensors are launch-latency bound, so favour more concurrent blocks;
    larger ones want one 16-byte access per thread.
    """
    if numel <= 65536:
        return 1024, 8
    return 256 * (16 // itemsize), 4


def _row_tile(S):
    """BLOCK_R / BLOCK_S for the spatial > 1 path.

    A block holds ~1K elements of one row span.  Round 6 showed that forcing one
    row per block while also shrinking num_warps to keep 16 bytes/thread leaves
    fp16/bf16 blocks with a single 64-thread warp for 512 lanes, which costs
    more in memory-level parallelism (7-9% slower) than the uniform keep
    decision saves, so this keeps the round-3/4/5 shape and default warps.
    """
    if S >= 1024:
        return 1, 1024
    block_s = triton.next_power_of_2(S)
    return max(1, min(64, 1024 // block_s)), block_s


def _launch_dropout(x, out, p, train):
    """Run the dropout kernels from contiguous ``x`` into ``out``.

    ``out`` may alias ``x``: every program reads and writes one offset span and
    the spans are disjoint, so an in-place launch (``out is x``) is safe and
    lets ``feature_dropout_`` skip the extra full-tensor copy an out-of-place
    pass would otherwise need.
    """
    numel = x.numel()
    if numel == 0:
        return out

    pf = float(p)
    if (not bool(train)) or pf <= 0.0:
        if out is not x:
            _feature_dropout_copy_kernel[((numel + _COPY_BLOCK - 1) // _COPY_BLOCK,)](
                x, out, numel, BLOCK=_COPY_BLOCK
            )
        return out
    if pf >= 1.0:
        _feature_dropout_zero_kernel[((numel + _COPY_BLOCK - 1) // _COPY_BLOCK,)](
            out, numel, BLOCK=_COPY_BLOCK
        )
        return out

    scale = 1.0 / (1.0 - pf)
    seed = _next_seed()
    shape = x.shape
    i64 = numel >= 2**31

    if len(shape) < 2:
        rows, S = numel, 1
    else:
        rows = shape[0] * shape[1]
        S = numel // rows

    if S == 1:
        block, warps = _flat_tile(numel, x.element_size())
        _feature_dropout_flat_kernel[((numel + block - 1) // block,)](
            x,
            out,
            numel,
            pf,
            scale,
            seed,
            I64=i64,
            EVEN=(numel % block == 0),
            BLOCK=block,
            num_warps=warps,
        )
    else:
        block_r, block_s = _row_tile(S)
        _feature_dropout_row_kernel[
            ((rows + block_r - 1) // block_r, (S + block_s - 1) // block_s)
        ](
            x,
            out,
            rows,
            S,
            pf,
            scale,
            seed,
            I64=i64,
            BLOCK_R=block_r,
            BLOCK_S=block_s,
        )
    return out


def feature_dropout(input, p, train=True):
    """Out-of-place feature dropout: return a fresh tensor, leaving ``input`` as is.

    Kept deliberately lean: with 4 KB-8 MB tensors the fixed per-call cost is
    what dominates ((64,64) is ~4.2 us for 32 KB), so this does one shape and
    one size read, uses integer arithmetic for the grids instead of helper
    calls, and touches the tensor interface as few times as possible.
    """
    logger.debug("GEMS_ILUVATAR FEATURE_DROPOUT")
    x = input if input.is_contiguous() else input.contiguous()
    out = torch.empty_like(x)
    return _launch_dropout(x, out, p, train)


def feature_dropout_(input, p, train=True):
    """In-place feature dropout: write the result back into ``input``.

    Contiguous input is dropped out directly in its own buffer (``out is x``),
    so no second full-tensor pass is needed.  Non-contiguous input cannot be
    written at its own strides, so it falls back to one owned contiguous buffer
    and a single copy back -- one temporary instead of a fresh output plus a
    separate copy.
    """
    logger.debug("GEMS_ILUVATAR FEATURE_DROPOUT_")
    pf = float(p)
    if (not bool(train)) or pf <= 0.0:
        return input
    if pf >= 1.0:
        input.zero_()
        return input

    if input.is_contiguous():
        _launch_dropout(input, input, p, train)
        return input

    x = input.contiguous()
    _launch_dropout(x, x, p, train)
    input.copy_(x)
    return input
