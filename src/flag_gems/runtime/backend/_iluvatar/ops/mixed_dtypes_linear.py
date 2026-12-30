"""Fused mixed-dtype (uint8/int4) linear layer in Triton.

Semantics (matching the FlagGems reference for this operator):

  input   : (..., M, K) float16 | bfloat16
  weight  : (K, ncols) uint8, with ncols == N   (int8 mode, value = byte - 128)
                              or  2*ncols == N  (packed int4 mode: byte j of a
                                row holds column 2j in its low nibble and
                                column 2j+1 in its high nibble, value = nib - 8)
  scale   : (N,) same dtype as input
  bias    : (N,) or None
  out     : (..., M, N), dtype = input.dtype

  fp16   : acc = f32(x) @ f32(w)          then acc * scale
  bf16   : wdq = bf16(f32(w) * f32(scale)) then acc = f32(x) @ f32(wdq)
  then + bias (f32), activation, cast to input dtype.

Packed int4 keeps two half-width accumulators (even / odd output column) so the
nibble pair is joined only once, in the epilogue, instead of permuting a
(BK, BN) tile on every K iteration.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_ACT_CODE = {"none": 0, None: 0, "relu": 1, "silu": 2}

# Bounded per-shape search.  BM takes part so a tall row tile (one conversion
# per weight byte) can compete with flat ones; BK=32 with deep pipelining is
# included because the converted weight tile's shared-memory hop is what limits
# occupancy.
_CONFIGS = [
    # small row tiles: full BK sweep, including the BK=128 family that the
    # narrow lists dropped even though it won several small-M keys before
    triton.Config({"BM": 16, "BN": 64, "BK": 32}, num_warps=4, num_stages=6),
    triton.Config({"BM": 16, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 16, "BN": 64, "BK": 128}, num_warps=4, num_stages=3),
    triton.Config({"BM": 16, "BN": 128, "BK": 64}, num_warps=8, num_stages=3),
    triton.Config({"BM": 16, "BN": 128, "BK": 128}, num_warps=4, num_stages=3),
    triton.Config({"BM": 32, "BN": 64, "BK": 32}, num_warps=4, num_stages=6),
    triton.Config({"BM": 32, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 32, "BN": 64, "BK": 128}, num_warps=4, num_stages=3),
    triton.Config({"BM": 32, "BN": 128, "BK": 64}, num_warps=8, num_stages=3),
    triton.Config({"BM": 32, "BN": 128, "BK": 128}, num_warps=4, num_stages=3),
    # tall row tiles (one weight conversion per byte for M >= 64)
    triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=6),
    triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 64}, num_warps=8, num_stages=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 128}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64, "BN": 128, "BK": 64}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=8, num_stages=4),
    triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128, "BN": 64, "BK": 128}, num_warps=8, num_stages=3),
]


def _prune_configs(configs, named_args=None, **kwargs):
    """Drop configs whose row/column tile is wider than the problem itself.

    Padding a tile beyond the real extent only adds MMA work, shared traffic and
    redundant activation loads, but such a config can still win the tuning pass
    by measurement noise.  Falls back to the full list if the runtime arguments
    are not available in the expected form.
    """
    try:
        M = int(named_args["M"])
        N = int(named_args["N"])
    except Exception:
        return configs
    max_bm = max(16, triton.next_power_of_2(M))
    max_bn = max(64, triton.next_power_of_2(N))
    keep = [
        c
        for c in configs
        if c.kwargs.get("BM", 16) <= max_bm and c.kwargs.get("BN", 64) <= max_bn
    ]
    return keep if keep else configs[:1]


@triton.autotune(
    configs=_CONFIGS,
    key=["M", "N", "K", "INT4", "SCALE_W"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def _mixed_dtypes_linear_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    b_ptr,
    o_ptr,
    M,
    N,
    K,
    ncols,
    stride_xm,
    stride_wk,
    stride_wn,
    stride_om,
    HAS_BIAS: tl.constexpr,
    ACT: tl.constexpr,
    INT4: tl.constexpr,
    SCALE_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    om = pid_m * BM + tl.arange(0, BM)
    ok = tl.arange(0, BK)
    m_mask = om < M
    x_ptrs = x_ptr + om[:, None] * stride_xm + ok[None, :]

    if INT4:
        # One byte carries output columns 2j (low nibble) and 2j+1 (high).
        onb = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        nb_mask = onb < ncols
        ocol = onb * 2
        cmask = ocol < N
        w_ptrs = w_ptr + ok[:, None] * stride_wk + onb[None, :] * stride_wn
        if SCALE_W:
            s0 = tl.load(s_ptr + ocol, mask=cmask, other=0.0).to(tl.float32)
            s1 = tl.load(s_ptr + ocol + 1, mask=cmask, other=0.0).to(tl.float32)
        acc0 = tl.zeros((BM, BN // 2), dtype=tl.float32)
        acc1 = tl.zeros((BM, BN // 2), dtype=tl.float32)
    else:
        on = pid_n * BN + tl.arange(0, BN)
        n_mask = on < N
        w_ptrs = w_ptr + ok[:, None] * stride_wk + on[None, :] * stride_wn
        if SCALE_W:
            s = tl.load(s_ptr + on, mask=n_mask, other=0.0).to(tl.float32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, tl.cdiv(K, BK)):
        k_mask = ok < K - k0 * BK
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        if INT4:
            b = tl.load(w_ptrs, mask=nb_mask[None, :] & k_mask[:, None], other=0)
            b16 = b.to(tl.int16)
            # Exact bitcast decode: fp16 bits 0x6400|n are 1024 + n for n < 1024
            # (10-bit mantissa, exponent 2^10), so subtracting 1032 gives n - 8
            # without an integer->float conversion instruction.
            lo = ((b16 & 0xF) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
            hi = (((b16 >> 4) & 0xF) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
            if SCALE_W:
                lo = (lo.to(tl.float32) * s0[None, :]).to(x.dtype)
                hi = (hi.to(tl.float32) * s1[None, :]).to(x.dtype)
            acc0 = tl.dot(x, lo, acc0)
            acc1 = tl.dot(x, hi, acc1)
        else:
            bu = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0)
            # Same identity for the int8 code bias: 0x6400|v is 1024 + v exactly,
            # so subtracting 1152 yields v - 128 bit-for-bit.
            w = (bu.to(tl.int16) | 0x6400).to(tl.float16, bitcast=True) - 1152.0
            if SCALE_W:
                w = (w.to(tl.float32) * s[None, :]).to(x.dtype)
            acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK * stride_wk

    if INT4:
        if not SCALE_W:
            s0 = tl.load(s_ptr + ocol, mask=cmask, other=0.0).to(tl.float32)
            s1 = tl.load(s_ptr + ocol + 1, mask=cmask, other=0.0).to(tl.float32)
            acc0 = acc0 * s0[None, :]
            acc1 = acc1 * s1[None, :]
        if HAS_BIAS:
            acc0 = (
                acc0
                + tl.load(b_ptr + ocol, mask=cmask, other=0.0).to(tl.float32)[None, :]
            )
            acc1 = (
                acc1
                + tl.load(b_ptr + ocol + 1, mask=cmask, other=0.0).to(tl.float32)[
                    None, :
                ]
            )
        if ACT == 1:
            acc0 = tl.maximum(acc0, 0.0)
            acc1 = tl.maximum(acc1, 0.0)
        elif ACT == 2:
            acc0 = acc0 * tl.sigmoid(acc0)
            acc1 = acc1 * tl.sigmoid(acc1)
        res = tl.interleave(acc0, acc1)
        on = pid_n * BN + tl.arange(0, BN)
        o_ptrs = o_ptr + om[:, None] * stride_om + on[None, :]
        tl.store(
            o_ptrs,
            res.to(o_ptr.dtype.element_ty),
            mask=m_mask[:, None] & (on < N)[None, :],
        )
    else:
        if not SCALE_W:
            s = tl.load(s_ptr + on, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc * s[None, :]
        if HAS_BIAS:
            acc = (
                acc
                + tl.load(b_ptr + on, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            )
        if ACT == 1:
            acc = tl.maximum(acc, 0.0)
        elif ACT == 2:
            acc = acc * tl.sigmoid(acc)
        o_ptrs = o_ptr + om[:, None] * stride_om + on[None, :]
        tl.store(
            o_ptrs,
            acc.to(o_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _launch(x2d, weight, scale, bias, out2d, M, int4, act_code, scw, N, K):
    grid = lambda META: (
        triton.cdiv(N, META["BN"]),
        triton.cdiv(M, META["BM"]),
    )
    _mixed_dtypes_linear_kernel[grid](
        x2d,
        weight,
        scale,
        bias if bias is not None else out2d,
        out2d,
        M,
        N,
        K,
        weight.shape[1],
        x2d.stride(-2),
        weight.stride(0),
        weight.stride(1),
        out2d.stride(0),
        HAS_BIAS=bias is not None,
        ACT=act_code,
        INT4=int4,
        SCALE_W=scw,
    )


def run(input, weight, scale, bias=None, activation=None):
    logger.debug("GEMS_ILUVATAR MIXED_DTYPES_LINEAR")
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"input must be float16 or bfloat16, got {input.dtype}"
    assert weight.dtype == torch.uint8, f"weight must be uint8, got {weight.dtype}"
    assert (
        scale.dtype == input.dtype
    ), f"scale dtype {scale.dtype} must match input dtype {input.dtype}"
    act = "none" if activation is None else activation
    assert act in _ACT_CODE, f"unsupported activation: {activation}"

    K = input.shape[-1]
    N = scale.shape[0]
    ncols = weight.shape[1]
    assert ncols == N or 2 * ncols == N, (
        f"weight columns {ncols} must equal scale size {N} (int8) "
        f"or half of it (packed int4)"
    )
    int4 = ncols != N
    act_code = _ACT_CODE[act]
    scw = input.dtype == torch.bfloat16

    out_shape = (*input.shape[:-1], N)
    out = torch.empty(out_shape, dtype=input.dtype, device=input.device)
    if input.dim() == 0:
        return out

    assert input.stride(-1) == 1, "input last dimension must be contiguous"
    rows = input.numel() // K if K > 0 else 0
    if rows == 0 or N == 0:
        return out

    lead = input.shape[:-2]
    slab_rows = input.shape[-2] if input.dim() >= 2 else 1
    uniform = True
    for i in range(input.dim() - 2):
        if input.stride(i) != input.shape[i + 1] * input.stride(i + 1):
            uniform = False
            break

    if uniform:
        x2d = input if input.dim() >= 2 else input.view(1, K)
        out2d = out.view(rows, N)
        _launch(x2d, weight, scale, bias, out2d, rows, int4, act_code, scw, N, K)
        return out

    # Rare non-uniformly strided activations: one launch per leading slab.
    n_slabs = 1
    for d in lead:
        n_slabs *= d
    idx = [0] * len(lead)
    for slab in range(n_slabs):
        rem = slab
        for i in range(len(lead) - 1, -1, -1):
            idx[i] = rem % lead[i]
            rem //= lead[i]
        _launch(
            input[tuple(idx)],
            weight,
            scale,
            bias,
            out[tuple(idx)],
            slab_rows,
            int4,
            act_code,
            scw,
            N,
            K,
        )
    return out


mixed_dtypes_linear = run
