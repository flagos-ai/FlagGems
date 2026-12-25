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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# K==1 (innermost-dim scan) tiers:
#  - N == 1: numeric identity (log(exp(x)) == x) -> device copy.
#  - N <= _ROW_MAX_N: one row per program, full row as a single 1D tile
#    (TILE_N = next_pow2(N); the scan is a 1D tl.cumsum, which is the only
#    scan path that lowers correctly on this XPU backend -- the 2D axis=1
#    cumsum silently mis-computes, so no multirow 2D tiles here). The tile is
#    masked whenever TILE_N != N *or* TILE_N < 64: `tl.arange` is widened to
#    round_up(TILE_N, 64) lanes, so a narrower tile would touch lanes past the
#    row on both the load and the store.
#  - N >  _ROW_MAX_N: per-row chunked online scan (BN=4096): uint32-key
#    chunk max, per-chunk cumsum with a numerically-stable running rescale.
#    A masked tail chunk (masked load with -inf + masked store) is proven ok.
# Both scan tiers derive the max-shift from a monotone uint32 key that ranks
# non-finite lanes below every finite one, so a row containing +inf/NaN still
# computes a correct finite prefix instead of overflowing to +inf/NaN. The
# chunk tier additionally pins the running sum at +inf once a +inf lane has
# been seen (the blanket max would otherwise turn the next chunk's rescale
# `inf * 0` into NaN and poison the rest of the row).
_ROW_MAX_N = 4096

# The common shift must leave earlier finite prefixes inside the normal FP32
# exp range. The bound leaves margin before exp(-87) becomes subnormal (XPU
# may flush denormals). Preserve the ordinary unconditional 1D scan, and use
# prefix-max recurrence when a much later maximum could erase an early prefix.
_PREFIX_EXP_LIMIT = 80.0


@triton.jit
def _lce_prefix_step(m, total, x):
    # Preserve the running maximum and its scaled sum as two FP32 values
    # rather than carrying a rounded logarithm. Repeated logaddexp would
    # lose increments for long prefixes with a large common offset.
    finite = (x != float("inf")) & (x != -float("inf")) & (x == x)
    new_m = tl.maximum(m, tl.where(finite, x, -float("inf")))
    shift = tl.where(new_m == -float("inf"), 0.0, new_m)
    carry = tl.where(
        (m == new_m) | (total == float("inf")), total, total * tl.exp(m - shift)
    )
    new_total = carry + tl.exp(x - shift)
    # Nonfinite x enters the sum directly: +inf stays pinned, NaN remains
    # NaN, and an all-negative-infinity prefix still yields log(0).
    return new_m, new_total, shift + tl.log(new_total)


@triton.jit
def _lce_prefix_needs_log_domain(x, bits, shift, limit: tl.constexpr):
    finite = (bits & 0x7F800000) != 0x7F800000
    return tl.sum((finite & ((x - shift) < -limit)).to(tl.int32), 0) > 0


@triton.jit
def _lce_rewrite_row_stable(inp_ptr, out_ptr, base, N):
    m = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0.0, tl.float32)
    for i in range(0, N):
        x = tl.load(inp_ptr + base + i).to(tl.float32)
        m, total, result = _lce_prefix_step(m, total, x)
        tl.store(out_ptr + base + i, result)


@libentry()
@triton.jit
def logcumsumexp_row_kernel(
    inp_ptr,
    out_ptr,
    N: tl.constexpr,
    TILE_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
    RANGE_LIMIT: tl.constexpr,
):
    """One row per program; single 1D tile scan with order-preserving uint32
    key max (the fp32 wide-row `tl.max` serial chain is avoided)."""
    pid = ext.program_id(0)
    row_offset = pid * N
    n_offsets = tl.arange(0, TILE_N)
    if NEED_MASK:
        mask = n_offsets < N
        x = tl.load(
            inp_ptr + row_offset + n_offsets, mask=mask, other=-float("inf")
        ).to(tl.float32)
    else:
        x = tl.load(inp_ptr + row_offset + n_offsets).to(tl.float32)
    if NEED_MASK:
        x = tl.where(mask, x, -float("inf"))
    bits = x.to(tl.uint32, bitcast=True)
    # Monotone uint32 key (radix-sort family). `s` is the sign mask when the
    # bitcast is read as int32 and shifted *arithmetically* (0xFFFFFFFF for
    # negatives, 0 otherwise), so key = bits ^ (0x80000000 | s) reproduces the
    # standard order: -inf < negatives < -0 < +0 < positives < +inf < NaN.
    # The old `bits ^ (0x80000000 | (bits >> 31))` shifted a *uint32* (logical
    # >> 31 gives 1, i.e. mask 0x80000001) and so mapped negatives to a
    # *decreasing* key order: an all-negative row then searched from its
    # minimum and overflowed exp() to +inf for any row whose spread exceeded
    # ~88. Same defect and same fix as `_kunlunxin/ops/logsumexp.py`.
    s = (bits.to(tl.int32, bitcast=True) >> 31).to(tl.uint32, bitcast=True)
    key = bits ^ (0x80000000 | s)
    # A scan needs more than a correct max: the shift must stay *finite*
    # whenever the row holds a finite entry, otherwise a single +inf/NaN lane
    # becomes the exponent base and exp() turns the whole finite prefix into
    # +inf (or NaN). In the standard order the non-finite keys are exactly
    # {+inf, +NaN} >= 0xFF800000 at the top (and -inf/-NaN already sit at the
    # bottom, below every finite negative), so one threshold compare on the key
    # we just built blankets them: key 0x007FFFFF decodes back to -inf, so an
    # all-non-finite row still reaches the base-0 guard below and keeps
    # log(0)=-inf / exp(+inf)=+inf / NaN propagation.
    key = tl.where(key < 0xFF800000, key, 0x007FFFFF)
    m_key = tl.max(key, axis=0)
    m = tl.where(m_key < 0x80000000, m_key ^ 0xFFFFFFFF, m_key ^ 0x80000000).to(
        tl.float32, bitcast=True
    )
    # exp base: -inf or +inf rows fall back to base 0 so that e=exp(x-0)
    # keeps log(0)=-inf / exp(+inf)=+inf semantics (torch-compatible scan).
    ms = tl.where(m == -float("inf"), 0.0, tl.where(m == float("inf"), 0.0, m))
    e = tl.exp(x - ms)
    c = tl.cumsum(e, axis=0)
    res = ms + tl.log(c)
    if NEED_MASK:
        tl.store(out_ptr + row_offset + n_offsets, res, mask=mask)
    else:
        tl.store(out_ptr + row_offset + n_offsets, res)
    # The current tile max may belong to a future prefix. The scan above
    # can underflow earlier finite prefixes even though the final sum is
    # accurate. Keep tt.scan unconditional (XPU cannot legalize it under a
    # data-dependent branch), then overwrite only such rows.
    if _lce_prefix_needs_log_domain(x, bits, ms, RANGE_LIMIT):
        _lce_rewrite_row_stable(inp_ptr, out_ptr, row_offset, N)


@libentry()
@triton.jit
def logcumsumexp_chunk_kernel(
    inp_ptr,
    out_ptr,
    N,
    BN: tl.constexpr,
    NEED_TAIL: tl.constexpr,
    RANGE_LIMIT: tl.constexpr,
):
    """Per-row chunked online scan for N > _ROW_MAX_N.

    Loop-carried (m_prev, s_prev) keep the scan numerically stable across
    chunks: s_prev is the max-shifted prefix sum of the row so far. The
    rescaled prefix ``carry = s_prev * exp(m_prev - ms)`` degenerates to
    ``s_prev`` whenever the chunk max does not move the running max, which
    also keeps the all-(-inf) rows free of NaN.  A non-finite prefix is pinned
    too (``s_prev == +inf`` -> ``carry = +inf``): otherwise an all-+inf chunk
    leaves ``m_prev = -inf`` with ``s_prev = +inf`` and the next finite chunk's
    ``inf * exp(-inf - ms) = inf * 0`` would turn the row into NaN instead of
    the ``+inf`` torch keeps.  1D masked load (-inf) and masked store are used
    for the tail chunk and are verified exact.
    """
    pid = ext.program_id(0)
    row_offset = pid * N
    m_prev = tl.full([BN], -float("inf"), tl.float32)
    s_prev = tl.zeros([BN], tl.float32)
    needs_log_domain = False
    for start in range(0, N, BN):
        n_offsets = start + tl.arange(0, BN)
        if NEED_TAIL:
            mask = n_offsets < N
            x = tl.load(
                inp_ptr + row_offset + n_offsets, mask=mask, other=-float("inf")
            ).to(tl.float32)
        else:
            x = tl.load(inp_ptr + row_offset + n_offsets).to(tl.float32)
        if NEED_TAIL:
            x = tl.where(mask, x, -float("inf"))
        bits = x.to(tl.uint32, bitcast=True)
        # Same monotone uint32 key + non-finite blanket as the row kernel (see
        # the long note there). This matters more here than anywhere: without
        # it a single +inf/NaN lane in one chunk sets the base for that whole
        # chunk and poisons the running (m_prev, s_prev) carry.
        s = (bits.to(tl.int32, bitcast=True) >> 31).to(tl.uint32, bitcast=True)
        key = bits ^ (0x80000000 | s)
        key = tl.where(key < 0xFF800000, key, 0x007FFFFF)
        m_key = tl.max(key, axis=0)
        m_c = tl.where(m_key < 0x80000000, m_key ^ 0xFFFFFFFF, m_key ^ 0x80000000).to(
            tl.float32, bitcast=True
        )
        m_new = tl.maximum(m_prev, m_c)
        # +inf/NaN never reach here: the key blanket above maps them to the
        # -inf key, so the running max is always a finite value or -inf.
        ms = tl.where(m_new == -float("inf"), 0.0, m_new)
        # A later chunk maximum can erase a previous finite prefix before
        # the earlier values in this chunk are visited. m_prev is replicated.
        lose_carry = (m_prev != -float("inf")) & (m_prev - ms < -RANGE_LIMIT)
        needs_log_domain = (
            needs_log_domain
            | _lce_prefix_needs_log_domain(x, bits, ms, RANGE_LIMIT)
            | (tl.sum(lose_carry.to(tl.int32), 0) > 0)
        )
        e = tl.exp(x - ms)
        cs = tl.cumsum(e, axis=0)
        # The rescale `s_prev * exp(m_prev - ms)` is only valid while s_prev is
        # finite.  As soon as a +inf lane entered the prefix, s_prev is +inf and
        # the product is inf * 0 = NaN for any chunk that moves the running max:
        # chunk0 = [+inf]*4096 leaves m_prev = -inf (its blanket max) with
        # s_prev = +inf, and the next finite chunk would then turn the whole
        # remainder of the row into NaN although torch's cumsum stays +inf from
        # the first +inf lane on.  +inf contributes +inf to the prefix sum
        # whatever the shift, so pin it.  NaN needs no special case -- NaN * 0
        # is already NaN and propagates on its own.
        carry = tl.where(
            (m_prev == m_new) | (s_prev == float("inf")),
            s_prev,
            s_prev * tl.exp(m_prev - ms),
        )
        res = ms + tl.log(cs + carry)
        if NEED_TAIL:
            tl.store(out_ptr + row_offset + n_offsets, res, mask=mask)
        else:
            tl.store(out_ptr + row_offset + n_offsets, res)
        s_prev = carry + tl.sum(e, axis=0)
        m_prev = m_new
    if needs_log_domain:
        _lce_rewrite_row_stable(inp_ptr, out_ptr, row_offset, N)


@libentry()
@triton.jit
def logcumsumexp_lines_kernel(inp_ptr, out_ptr, N, K, n_ib, BLOCK: tl.constexpr):
    """Stable prefix-max scan of independent inner lanes."""
    pid = ext.program_id(0)
    m = pid // n_ib
    ib = pid - m * n_ib
    k = ib * BLOCK + tl.arange(0, BLOCK)
    mask = k < K
    safe_k = tl.minimum(k, K - 1)
    base = m.to(tl.int64) * N * K + safe_k
    m = tl.full((BLOCK,), -float("inf"), tl.float32)
    total = tl.zeros((BLOCK,), tl.float32)
    for i in range(0, N):
        off = base + i.to(tl.int64) * K
        x = tl.load(inp_ptr + off, mask=mask, other=-float("inf")).to(tl.float32)
        m, total, result = _lce_prefix_step(m, total, x)
        tl.store(out_ptr + off, result, mask=mask)


def _result_dtype(inp, dtype):
    if dtype is not None:
        return dtype
    if inp.dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        return torch.float32
    return inp.dtype


def _scan_rows_into(inp, out, M, N):
    """K==1 fast paths: N==1 identity copy; N<=4096 single-shot row kernel;
    N>4096 chunked online scan kernel."""
    if N == 1:
        out.copy_(inp)
        return
    if N <= _ROW_MAX_N:
        TILE_N = triton.next_power_of_2(N)
        # This backend silently widens `tl.arange(0, TILE_N)` to
        # round_up(TILE_N, 64) lanes, so a TILE_N < 64 tile is 64 lanes wide.
        # The unmasked fast path would then read and write 64 - TILE_N lanes
        # past every row: neighbouring rows get clobbered (non-deterministically
        # -- whichever program stores last wins) and the final rows write beyond
        # the output allocation. Verified by sentinel-padded buffers: N=2/4/8/16/32
        # leaked 62/60/56/48/32 elements per row, N>=64 leaked 0. The boundary
        # mask `n_offsets < N` is honoured for 1D stores (unlike 2D tiles), so
        # masking whenever the tile is narrower than the 64-lane floor fixes it.
        need_mask = 1 if (TILE_N != N or TILE_N < 64) else 0
        num_warps = 8 if TILE_N > 2048 else 4
        grid = (M, 1, 1)
        logcumsumexp_row_kernel[grid](
            inp,
            out,
            N=N,
            TILE_N=TILE_N,
            NEED_MASK=need_mask,
            RANGE_LIMIT=_PREFIX_EXP_LIMIT,
            num_warps=num_warps,
            buffer_size_limit=2048,
        )
    else:
        BN = _ROW_MAX_N
        need_tail = 1 if N % BN else 0
        grid = (M, 1, 1)
        logcumsumexp_chunk_kernel[grid](
            inp,
            out,
            N,
            BN=BN,
            NEED_TAIL=need_tail,
            RANGE_LIMIT=_PREFIX_EXP_LIMIT,
            num_warps=8,
            buffer_size_limit=2048,
        )


def _logcumsumexp_impl(inp, dim, dtype=None, out_buffer=None):
    """Shared implementation for both overloads.

    K==1 writes directly into out_buffer when provided (no extra copy; the .out
    variant benefits from a full-tensor copy saved). K>1 uses a fresh
    destination and performs each lane's prefix with its running max.
    """
    assert -inp.ndim <= dim < inp.ndim, "Invalid dim"
    dim %= inp.ndim
    result_dtype = _result_dtype(inp, dtype)

    if inp.numel() == 0:
        if out_buffer is not None:
            out_buffer.resize_(inp.shape)
            return out_buffer
        return torch.empty_like(inp, dtype=result_dtype)

    shape = inp.shape
    M = 1
    for size in shape[:dim]:
        M *= size
    N = shape[dim]
    K = inp.numel() // M // N

    inp = inp.contiguous()

    if K == 1:
        if out_buffer is None:
            out = torch.empty_like(inp, dtype=result_dtype)
        else:
            out = out_buffer
        with torch_device_fn.device(inp.device):
            _scan_rows_into(inp, out, M, N)
        return out.view(shape)

    # K > 1: the same lane-wise structure as the existing stable middle-
    # dimension backward. Each output only depends on earlier values.
    out = torch.empty_like(inp, dtype=result_dtype)
    block = 64
    n_ib = triton.cdiv(K, block)
    with torch_device_fn.device(inp.device):
        logcumsumexp_lines_kernel[(M * n_ib,)](
            inp,
            out,
            N,
            K,
            n_ib,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
    return out.view(shape)


# --------------------------------------------------------------- backward
#
# For ``y = logcumsumexp(x)`` the reverse-mode derivative is
#
#     gx_i = exp(x_i - y_i) * R_i,   R_i = g_i + exp(y_i - y_{i+1}) * R_{i+1}
#
# with ``R_N = 0``.  ``y`` is non-decreasing along the scan axis, so both
# exponentials have a non-positive argument and every carried factor is <= 1.
# The generic implementation evaluates this affine recurrence with
# ``tl.associative_scan``; that lowers to ``tt.scan`` with a tuple-region
# combine, which this backend's compiler rejects ("tt.scan ... explicitly
# marked illegal").  The scanned values are therefore evaluated here with
# ``tl.cumsum`` instead, which this backend does support:
#
#   * short-range rows (the normal case, including every benchmark shape) are
#     processed in reverse order with an intra-chunk ``cumsum``.  The chunk
#     values are rescaled by the chunk's last ``y`` before summing, so all
#     exponents stay in ``[0, _LCE_RANGE_LIMIT]``;
#   * rows whose ``y`` spans more than ``_LCE_RANGE_LIMIT`` would overflow that
#     intermediate, so they walk the row one element at a time in the same
#     factored recurrence, which is unconditionally stable.
#
# Chunked path derivation, with ``S`` the chunk's last (largest) ``y`` and
# ``c`` the incoming ``R`` at the first index above the chunk:
#
#   t_j = g_j * exp(S - y_j)
#   D_i = sum_{j >= i, j in chunk} t_j
#   gx_i = exp(x_i - S) * (D_i + exp(S - y_next) * c)
#   c'   = exp(y_head - S) * (D_head + exp(S - y_next) * c)
#
# where ``y_next`` is the first ``y`` above the chunk (``c = 0`` for the top
# chunk).  Both correction factors are <= 1 because ``y`` is non-decreasing.

_LCE_RANGE_LIMIT = 30.0


@triton.jit
def _lce_bwd_row_kernel(
    grad_ptr,
    inp_ptr,
    out_ptr,
    grad_in_ptr,
    L,
    NCH,
    RANGE_LIMIT,
    BLOCK: tl.constexpr,
):
    """Reverse scan of one contiguous row, chunked by ``BLOCK``.

    The chunked scan is unconditional: this backend's compiler fails to
    legalize ``tt.scan``/``tt.reduce`` when a reduction sits under a
    data-dependent ``if`` (observed at BLOCK 4096/8192), so the wide-range
    fallback overwrites the (then non-finite) result afterwards instead of
    guarding the scan.
    """
    pid = ext.program_id(0)
    base = pid * L
    y_first = tl.load(out_ptr + base).to(tl.float32)
    y_last = tl.load(out_ptr + base + L - 1).to(tl.float32)
    cols = tl.arange(0, BLOCK)
    carry = 0.0
    y_next = 0.0
    for kk in range(0, NCH):
        head = (NCH - 1 - kk) * BLOCK
        off = base + head + cols
        y = tl.load(out_ptr + off).to(tl.float32)
        g = tl.load(grad_ptr + off).to(tl.float32)
        # y is non-decreasing, so the chunk's last value is its maximum; a
        # scalar load avoids the wide-tile fp32 tl.max reduction, which this
        # backend cannot legalize above BLOCK 4096.
        shift = tl.load(out_ptr + base + head + BLOCK - 1).to(tl.float32)
        t = g * tl.exp(shift - y)
        cs = tl.cumsum(t, axis=0)
        tot = tl.sum(t, axis=0)
        suffix = tot - cs + t
        carry_scaled = tl.where(kk == 0, 0.0, tl.exp(shift - y_next) * carry)
        x = tl.load(inp_ptr + off).to(tl.float32)
        tl.store(
            grad_in_ptr + off,
            (tl.exp(x - shift) * (suffix + carry_scaled)).to(
                grad_in_ptr.dtype.element_ty
            ),
        )
        y_head = tl.sum(tl.where(cols == 0, y, 0.0), axis=0)
        carry = tl.exp(y_head - shift) * (tot + carry_scaled)
        y_next = y_head

    if y_last - y_first > RANGE_LIMIT:
        # Wide-range rows: the rescaled intermediates above overflowed, so
        # redo the row with the unconditionally stable element-wise
        # recurrence and overwrite the stored values.
        acc = 0.0
        y_next = 0.0
        for kk in range(0, L):
            idx = L - 1 - kk
            g = tl.load(grad_ptr + base + idx).to(tl.float32)
            y = tl.load(out_ptr + base + idx).to(tl.float32)
            weight = tl.where(kk == 0, 0.0, tl.exp(y - y_next))
            acc = g + weight * acc
            x = tl.load(inp_ptr + base + idx).to(tl.float32)
            tl.store(
                grad_in_ptr + base + idx,
                (tl.exp(x - y) * acc).to(grad_in_ptr.dtype.element_ty),
            )
            y_next = y


@triton.jit
def _lce_bwd_lines_kernel(
    grad_ptr,
    inp_ptr,
    out_ptr,
    grad_in_ptr,
    L,
    inner,
    n_ib,
    go,
    gl,
    gi,
    xo,
    xl,
    xi,
    ro,
    rl,
    ri,
    BLOCK: tl.constexpr,
):
    """Stable lane walk for middle-dim scans and non-chunked tails."""
    pid = ext.program_id(0)
    o = pid // n_ib
    ib = pid - o * n_ib
    ii = ib * BLOCK + tl.arange(0, BLOCK)
    imask = ii < inner
    isafe = tl.minimum(ii, inner - 1)
    gb = o * go + isafe * gi
    xb = o * xo + isafe * xi
    rb = o * ro + isafe * ri

    acc = tl.zeros((BLOCK,), tl.float32)
    y_next = tl.zeros((BLOCK,), tl.float32)
    for kk in range(0, L):
        idx = L - 1 - kk
        g = tl.load(grad_ptr + gb + idx * gl, mask=imask, other=0.0).to(tl.float32)
        y = tl.load(out_ptr + rb + idx * rl, mask=imask, other=0.0).to(tl.float32)
        weight = tl.where(kk == 0, 0.0, tl.exp(y - y_next))
        acc = g + weight * acc
        x = tl.load(inp_ptr + xb + idx * xl, mask=imask, other=0.0).to(tl.float32)
        tl.store(
            grad_in_ptr + xb + idx * xl,
            (tl.exp(x - y) * acc).to(grad_in_ptr.dtype.element_ty),
            mask=imask,
        )
        y_next = y


def _launch_block(n):
    block = 64
    while block < n and block < 8192:
        block <<= 1
    return block


def _logcumsumexp_backward(grad_output, inp, out, dim):
    """Gradient of ``logcumsumexp`` for a contiguous (outer, L, inner) view."""
    grad_output = grad_output.contiguous()
    if inp.numel() == 0 or inp.ndim == 0:
        return grad_output.clone()
    inp = inp.contiguous()
    out = out.contiguous()
    grad_in = torch.empty_like(inp)

    shape = inp.shape
    d = dim % inp.ndim
    outer = 1
    for size in shape[:d]:
        outer *= size
    L = shape[d]
    inner = 1
    for size in shape[d + 1 :]:
        inner *= size

    # Contiguous (outer, L, inner) strides for every operand.
    stride_o = L * inner
    stride_l = inner

    if inner == 1:
        block = _launch_block(L)
        if L % block == 0:
            num_warps = 1 if block <= 64 else (2 if block <= 256 else 4)
            _lce_bwd_row_kernel[(outer,)](
                grad_output,
                inp,
                out,
                grad_in,
                L,
                L // block,
                _LCE_RANGE_LIMIT,
                BLOCK=block,
                num_warps=num_warps,
                num_stages=1,
            )
            return grad_in
        # Non-chunked length: stable one-lane walk (correctness path).
        _lce_bwd_lines_kernel[(outer,)](
            grad_output,
            inp,
            out,
            grad_in,
            L,
            1,
            1,
            stride_o,
            stride_l,
            1,
            stride_o,
            stride_l,
            1,
            stride_o,
            stride_l,
            1,
            BLOCK=1,
            num_warps=1,
            num_stages=1,
        )
        return grad_in

    block = min(128, triton.next_power_of_2(inner))
    n_ib = (inner + block - 1) // block
    _lce_bwd_lines_kernel[(outer * n_ib,)](
        grad_output,
        inp,
        out,
        grad_in,
        L,
        inner,
        n_ib,
        stride_o,
        stride_l,
        1,
        stride_o,
        stride_l,
        1,
        stride_o,
        stride_l,
        1,
        BLOCK=block,
        num_warps=4 if n_ib > 1 else 1,
        num_stages=1,
    )
    return grad_in


def logcumsumexp_wrapper(inp, dim=1, dtype=None, out=None):
    """Patchable forward seam, matching ``flag_gems.ops.logcumsumexp``."""
    return _logcumsumexp_impl(inp, dim, dtype, out_buffer=out)


class LogcumsumexpFunction(torch.autograd.Function):
    """Autograd entry for the Kunlunxin ``logcumsumexp``."""

    @staticmethod
    def forward(ctx, inp, dim=1, dtype=None):
        if inp.ndim == 0:
            # A 0-D scan is the identity; mirror the generic entry's dim check
            # and reuse the 1-D machinery through a view.
            if dim not in (0, -1):
                raise IndexError(
                    "Dimension out of range (expected to be in range of [-1, 0])"
                )
            out = logcumsumexp_wrapper(inp.reshape(1), 0, dtype).reshape(())
        else:
            out = logcumsumexp_wrapper(inp, dim, dtype)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(inp.contiguous(), out)
            ctx.dim = dim
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        inp, out = ctx.saved_tensors
        return _logcumsumexp_backward(grad_output, inp, out, ctx.dim), None, None


def logcumsumexp(inp, dim=1, *, dtype=None):
    logger.debug("GEMS_KUNLUNXIN LOGCUMSUMEXP")
    if torch.is_grad_enabled() and inp.requires_grad:
        return LogcumsumexpFunction.apply(inp, dim, dtype)
    return _logcumsumexp_impl(inp, dim, dtype, out_buffer=None)


def logcumsumexp_out(inp, dim=1, *, dtype=None, out):
    logger.debug("GEMS_KUNLUNXIN LOGCUMSUMEXP_OUT")
    result_dtype = _result_dtype(inp, dtype)
    if out.dtype != result_dtype:
        raise RuntimeError(
            f"logcumsumexp.out: expected out dtype {result_dtype}, got {out.dtype}"
        )
    if tuple(out.shape) != tuple(inp.shape):
        out.resize_(inp.shape)

    inp_c = inp.contiguous()
    out_c = out.contiguous() if not out.is_contiguous() else out
    aliasing = out_c.data_ptr() == inp_c.data_ptr()

    if (
        inp_c.dim() == out_c.dim()
        and tuple(inp_c.shape) == tuple(out_c.shape)
        and not aliasing
    ):
        # fast path: scan directly into the provided out buffer (K==1 only,
        # the block kernel path allocates its own destination).
        shape = inp_c.shape
        dim2 = dim % inp_c.ndim
        M = 1
        for size in shape[:dim2]:
            M *= size
        K = inp_c.numel() // M // shape[dim2]
        if K == 1:
            with torch_device_fn.device(inp_c.device):
                _scan_rows_into(inp_c, out_c, M, shape[dim2])
            if out_c is not out:
                out.copy_(out_c)
            return out
        # K > 1 direct path does not apply; fall through to the generic flow.
    return _generic_out_fallback(inp, dim, result_dtype, out)


def _generic_out_fallback(inp, dim, result_dtype, out):
    result = logcumsumexp(inp, dim, dtype=result_dtype)
    if tuple(out.shape) != tuple(inp.shape):
        out.resize_(inp.shape)
    out.copy_(result)
    return out
