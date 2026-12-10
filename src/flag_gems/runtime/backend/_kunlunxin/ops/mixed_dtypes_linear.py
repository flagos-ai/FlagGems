"""Mixed-dtype linear: weight decode + dequantizing GEMM + epilogue/pack pass.

out[..., n] = act( sum_k input[..., k] * w_int[k, n] * scale[n] + bias[n] )

Semantics reproduced from the reference oracle:
  * int8 mode (weight columns == N): w_int = uint8_byte - 128
  * int4 mode (weight columns == N/2): low nibble -> even n, high nibble -> odd n,
    w_int = nibble - 8
  * fp32 accumulation; scale/bias/activation in fp32; one cast to the output dtype.
  * for bfloat16 the reference rounds (w_int * scale) to bf16 before the matmul,
    so the kernel reproduces exactly that rounding.

Measured target-backend (P800 / flagtree xpu) behaviour that shapes the code:
  * `x.to(tl.bfloat16).to(tl.float32)` is elided to a no-op, so the bf16 rounding
    is done in fp32 with a Veltkamp split (hi = c - (c - x), c = x*(2^16+1)),
    verified to match torch's bf16 round-to-nearest bit-exactly.
  * nibble extraction with float floor inside a dot kernel is pathologically slow
    (~5.5 us per output column, ~300x the int8 path) and uint8 bit-op tiles break
    the dot operand, so packed int4 is first decoded by a 1-D pass into a
    widened byte buffer holding (nibble + 120) in the plane order
    [even columns | odd columns]; the GEMM then only does (byte - 128).
  * tl.join/reshape (rank-3), stride-2 stores and duplicated-index int8 loads are
    unsupported/miscompiled, hence the plane order plus a 1-D pack pass.
  * 1/(1+exp(-y)) and exp(-y)/(1+exp(-y)) are rewritten into sigmoid/silu ops the
    backend cannot lower and selects with two vector operands are not lowered, so
    activations run in a 1-D pass using e = exp(-min(|x|, 15)) with a tensor
    numerator.
  * fp16 products are exact while the bf16 MMA rounds them, so bf16 inputs are
    converted to fp16 once by a small device kernel.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_ACT_MAP = {"none": 0, None: 0, "relu": 1, "silu": 2}
_CHUNK = 1024


@triton.jit
def _to_fp16_kernel(src_ptr, dst_ptr, M, K, stride_xm, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * CHUNK + tl.arange(0, CHUNK)
    mask = offs < M * K
    row = offs // K
    col = offs % K
    v = tl.load(src_ptr + row * stride_xm + col, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, v.to(tl.float16), mask=mask)


@triton.jit
def _decode_int4_kernel(w_ptr, o_ptr, ncol, stride_wn, nchunks, CHUNK: tl.constexpr):
    """packed int4 (rows, ncol) -> widened bytes (rows, 2*ncol):
    first half = low nibble + 120, second half = high nibble + 120."""
    pid = tl.program_id(0)
    row = pid // nchunks
    j = (pid % nchunks) * CHUNK + tl.arange(0, CHUNK)
    mask = j < ncol
    v = tl.load(w_ptr + row * stride_wn + j, mask=mask, other=0).to(tl.float32)
    hi = tl.floor(v * 0.0625)
    lo = v - hi * 16.0
    dst = o_ptr + row * (2 * ncol)
    tl.store(dst + j, (lo + 120.0).to(tl.uint8), mask=mask)
    tl.store(dst + ncol + j, (hi + 120.0).to(tl.uint8), mask=mask)


@triton.jit
def _mdl_kernel(
    x_ptr,
    w_ptr,
    scale_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    ncols,
    stride_xm,
    stride_wn,
    INT4: tl.constexpr,
    PARITY: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    EVEN_K: tl.constexpr,
    PLANE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Writes scale/bias-applied fp32 accumulators (no activation, no cast).

    int8: out[m, n]                        (row-major, result order)
    int4: out[m, PARITY*PLANE + j], j indexing the packed bytes.
    """
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(PLANE, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    a_mask = m_mask[:, None]
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    k_loops = tl.cdiv(K, BK)

    j = pid_n * BN + tl.arange(0, BN)
    j_mask = j < PLANE
    if INT4:
        offs_n = 2 * j + PARITY  # real output column
    else:
        offs_n = j
    w_ptrs = w_ptr + offs_k[:, None] * stride_wn + j[None, :]
    w_mask = j_mask[None, :]

    if FOLD_SCALE:
        s = tl.load(scale_ptr + offs_n, mask=j_mask, other=0.0).to(tl.float32)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, k_loops):
        if EVEN_K:
            a = tl.load(x_ptrs, mask=a_mask, other=0.0)
            wb = tl.load(w_ptrs, mask=w_mask, other=0)
        else:
            k_mask = offs_k < K
            a = tl.load(x_ptrs, mask=a_mask & k_mask[None, :], other=0.0)
            wb = tl.load(w_ptrs, mask=k_mask[:, None] & w_mask, other=0)
        if INT4:
            # exact div/mod 16 with a compare ladder (tl.floor is very slow in a
            # dot kernel, and integer bit ops corrupt the dot operand)
            v = wb.to(tl.float32)
            b1 = (v >= 128.0).to(tl.float32)
            r = v - b1 * 128.0
            b2 = (r >= 64.0).to(tl.float32)
            r = r - b2 * 64.0
            b3 = (r >= 32.0).to(tl.float32)
            r = r - b3 * 32.0
            b4 = (r >= 16.0).to(tl.float32)
            if PARITY == 0:
                wf = (r - b4 * 16.0) - 8.0
            else:
                wf = (b1 * 8.0 + b2 * 4.0 + b3 * 2.0 + b4) - 8.0
        else:
            # decoded weight byte = w_int + 128
            wf = wb.to(tl.float32) - 128.0
        if FOLD_SCALE:
            wf = wf * s
            # bf16 round-to-nearest without a bf16-typed tile (Veltkamp split)
            cc = wf * 65537.0
            wf = cc - (cc - wf)
        acc = tl.dot(a.to(tl.float16), wf.to(tl.float16), acc)
        x_ptrs += BK
        w_ptrs += BK * stride_wn
        if not EVEN_K:
            offs_k += BK

    if not FOLD_SCALE:
        acc = (
            acc
            * tl.load(scale_ptr + offs_n, mask=j_mask, other=0.0).to(tl.float32)[
                None, :
            ]
        )
    if HAS_BIAS:
        acc = (
            acc
            + tl.load(bias_ptr + offs_n, mask=j_mask, other=0.0).to(tl.float32)[None, :]
        )

    o_ptrs = (
        out_ptr
        + offs_m[:, None] * N
        + PARITY * (PLANE if INT4 else 0)
        + pid_n * BN
        + tl.arange(0, BN)[None, :]
    )
    tl.store(o_ptrs, acc, mask=a_mask & j_mask[None, :])


@triton.jit
def _epilogue_kernel(
    sc_ptr,
    out_ptr,
    N,
    nchunks,
    INT4: tl.constexpr,
    ACT: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """1-D pass: int4 column packing and the activation, then the output cast."""
    pid = tl.program_id(0)
    row = pid // nchunks
    t = (pid % nchunks) * CHUNK + tl.arange(0, CHUNK)
    mask = t < N
    if INT4:
        jj = t // 2
        v0 = tl.load(sc_ptr + row * N + jj, mask=mask, other=0.0)
        v1 = tl.load(sc_ptr + row * N + (N // 2) + jj, mask=mask, other=0.0)
        par = (t % 2).to(tl.float32)
        acc = (1.0 - par) * v0 + par * v1
    else:
        acc = tl.load(sc_ptr + row * N + t, mask=mask, other=0.0)
    if ACT == 1:
        acc = tl.maximum(acc, 0.0)
    elif ACT == 2:
        e = tl.exp(-tl.minimum(tl.abs(acc), 15.0))
        num = tl.where(acc >= 0, 1.0, e)
        acc = acc * num / (1.0 + e)
    tl.store(out_ptr + row * N + t, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _next_pow2(x):
    p = 16
    while p < x and p < 256:
        p *= 2
    return p


def mixed_dtypes_linear(input, weight, scale, bias=None, activation=None):
    logger.debug("GEMS_KUNLUNXIN MIXED_DTYPES_LINEAR")
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"input must be float16 or bfloat16, got {input.dtype}"
    assert weight.dtype == torch.uint8, f"weight must be uint8, got {weight.dtype}"
    assert (
        scale.dtype == input.dtype
    ), f"scale dtype {scale.dtype} must match input dtype {input.dtype}"
    act = activation if activation is not None else "none"
    assert act in _ACT_MAP, f"unsupported activation: {activation}"

    K = input.shape[-1]
    assert (
        weight.shape[0] == K
    ), f"weight rows {weight.shape[0]} must equal reduction dim {K}"
    M = input.numel() // K
    N = scale.shape[0]
    ncols = weight.shape[1]
    assert ncols == N or 2 * ncols == N, (
        f"weight columns {ncols} must equal scale size {N} (int8) "
        f"or half of it (packed int4)"
    )
    int4 = ncols != N

    out = torch.empty(input.shape[:-1] + (N,), dtype=input.dtype, device=input.device)
    if M == 0 or N == 0:
        return out

    bf16 = input.dtype == torch.bfloat16
    if bf16:
        x_arg = torch.empty(input.shape, dtype=torch.float16, device=input.device)
        _to_fp16_kernel[(triton.cdiv(M * K, _CHUNK),)](
            input,
            x_arg,
            M,
            K,
            input.stride(-2) if input.dim() > 1 else K,
            CHUNK=_CHUNK,
            num_warps=4,
        )
    else:
        x_arg = input

    scratch = torch.empty(M * N, dtype=torch.float32, device=input.device)
    BM = _next_pow2(M)
    plane = (N // 2) if int4 else N
    BN = max(16, min(128, _next_pow2(plane)))
    BK = 64
    warps = 4 if BM <= 32 else 8
    stages = 2 if BM >= 128 else 4
    stride_xm = x_arg.stride(-2) if x_arg.dim() > 1 else 0

    if int4:
        # packed int4 weight is decoded inside the GEMM: no widened buffer, so
        # only N*K/2 weight bytes are read (half of the int8 path)
        grid = (triton.cdiv(M, BM) * triton.cdiv(plane, BN),)
        for parity in (0, 1):
            _mdl_kernel[grid](
                x_arg,
                weight,
                scale,
                bias if bias is not None else input,
                scratch,
                M,
                N,
                K,
                ncols,
                stride_xm,
                weight.stride(0),
                INT4=True,
                PARITY=parity,
                HAS_BIAS=bias is not None,
                FOLD_SCALE=bf16,
                EVEN_K=(K % BK == 0),
                PLANE=plane,
                BM=BM,
                BN=BN,
                BK=BK,
                num_warps=warps,
                num_stages=stages,
            )
    else:
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _mdl_kernel[grid](
            x_arg,
            weight,
            scale,
            bias if bias is not None else input,
            scratch,
            M,
            N,
            K,
            ncols,
            stride_xm,
            weight.stride(0),
            INT4=False,
            PARITY=0,
            HAS_BIAS=bias is not None,
            FOLD_SCALE=bf16,
            EVEN_K=(K % BK == 0),
            PLANE=N,
            BM=BM,
            BN=BN,
            BK=BK,
            num_warps=warps,
            num_stages=stages,
        )

    nchunks = max(1, triton.cdiv(N, _CHUNK))
    _epilogue_kernel[(M * nchunks,)](
        scratch,
        out,
        N,
        nchunks,
        INT4=int4,
        ACT=_ACT_MAP[act],
        CHUNK=_CHUNK,
        num_warps=4,
    )
    return out
