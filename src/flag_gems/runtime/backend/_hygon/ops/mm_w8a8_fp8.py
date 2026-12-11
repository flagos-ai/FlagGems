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


"""Prequantized FP8 GEMM and whole-operation tuning on Hygon."""

import hashlib
import threading
from functools import cached_property, lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.libentry import LibTuner

_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)


@triton.jit
def _stream_kernel(
    A,
    B,
    SA,
    SB,
    P,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
):
    """``P[sk] = sum_k B[N,K] @ A[M,K].T`` in FP32, scaled once at the end.

    The accumulator is ``[BN, 16]`` -- the swapped layout -- so N feeds the MMA
    M slot while K stays inside the reduction.
    """
    pid = tl.program_id(0)
    sk = tl.program_id(1)
    num_k_blocks = tl.cdiv(K, BK)
    per_split = tl.cdiv(num_k_blocks, SK)

    on = pid * BN + tl.arange(0, BN)
    om = tl.arange(0, 16)
    mask_m = om < M
    mask_n = on < N

    acc = tl.zeros((BN, 16), dtype=tl.float32)
    base = sk * per_split * BK
    for _ in tl.range(0, per_split):
        if base < K:
            ok = base + tl.arange(0, BK)
            mask_k = ok < K
            a = tl.load(
                A + om[:, None] * stride_am + ok[None, :] * stride_ak,
                mask_m[:, None] & mask_k[None, :],
                0.0,
            )
            b = tl.load(
                B + on[:, None] * stride_bn + ok[None, :] * stride_bk,
                mask_n[:, None] & mask_k[None, :],
                0.0,
            )
            acc = tl.dot(b, tl.trans(a), acc)
        base += BK

    if SA_SCALAR:
        acc = acc * tl.load(SA).to(tl.float32)
    else:
        sa = tl.load(SA + om * SA_STRIDE, mask_m, 0.0).to(tl.float32)
        acc = acc * sa[None, :]
    if SB_SCALAR:
        acc = acc * tl.load(SB).to(tl.float32)
    else:
        sb = tl.load(SB + on * SB_STRIDE, mask_n, 0.0).to(tl.float32)
        acc = acc * sb[:, None]

    if SK == 1:
        # No reduction is needed, so write the result directly and save the
        # second kernel launch entirely.
        tl.store(
            C + om[None, :] * stride_cm + on[:, None] * stride_cn,
            acc.to(C.dtype.element_ty),
            mask=mask_n[:, None] & mask_m[None, :],
        )
    else:
        tl.store(
            P + sk * M * N + om[None, :] * N + on[:, None],
            acc,
            mask=mask_n[:, None] & mask_m[None, :],
        )


@triton.jit
def _stream_reduce(P, C, MN, SK: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SK):
        acc += tl.load(P + s * MN + idx, mask, 0.0)
    tl.store(C + idx, acc.to(C.dtype.element_ty), mask)


@triton.jit
def _mm_w8a8_fp8_kernel(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # grouped ordering: adjacent workgroups share a B tile in L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # A is [M,K]; B is read as [K,N] whatever its strides (column-major [K,N]
    # and row-major [N,K] both reduce to the same index arithmetic).
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        # Every branch below is chosen by a constexpr, so only one survives
        # compilation. Dropping the M/N predicates removes the per-iteration
        # v_cmp/v_cndmask pair; real model shapes are multiples of 128.
        if EVEN_K and EVEN_M and EVEN_N:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        elif EVEN_K and EVEN_M:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        elif EVEN_K and EVEN_N:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs)
        elif EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            k_remain = K - k0 * BLOCK_K
            mask_k = offs_k < k_remain
            if EVEN_M and EVEN_N:
                a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
            elif EVEN_M:
                a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
            elif EVEN_N:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # per-token / per-channel scale folded into the epilogue.  The A scale is
    # broadcast along M and the B scale along N: a bare ``acc * sa * sb`` would
    # align both 1-D operands with the trailing (N) axis, which fails to
    # compile for non-square tiles and silently applies the A scale along N for
    # square ones.
    if SA_SCALAR:
        acc = acc * tl.load(SA).to(tl.float32)
    elif EVEN_M:
        sa = tl.load(SA + offs_m * SA_STRIDE).to(tl.float32)
        acc = acc * sa[:, None]
    else:
        sa = tl.load(SA + offs_m * SA_STRIDE, mask=mask_m, other=0.0).to(tl.float32)
        acc = acc * sa[:, None]
    if SB_SCALAR:
        acc = acc * tl.load(SB).to(tl.float32)
    elif EVEN_N:
        sb = tl.load(SB + offs_n * SB_STRIDE).to(tl.float32)
        acc = acc * sb[None, :]
    else:
        sb = tl.load(SB + offs_n * SB_STRIDE, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * sb[None, :]

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, acc.to(C.dtype.element_ty))
    else:
        tl.store(
            c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :]
        )


@triton.jit
def _splitk_kernel(
    A,
    B,
    P,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tiles = num_pid_m * num_pid_n
    pid_k = pid // tiles
    pmn = pid % tiles
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pmn // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pmn % group_size_m)
    pid_n = (pmn % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    kb = tl.cdiv(K, BLOCK_K)
    per = tl.cdiv(kb, SPLIT_K)
    k_start = pid_k * per
    k_end = min(k_start + per, kb)
    k_off = k_start * BLOCK_K

    a_ptrs = A + offs_m[:, None] * stride_am + (k_off + offs_k)[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + (k_off + offs_k)[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end):
        # Constexpr-specialised like the tiled kernel: dropping the masks removes
        # the per-iteration v_cmp/v_cndmask pair when the extent is exact.
        if EVEN_K and EVEN_M and EVEN_N:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        elif EVEN_K and EVEN_M:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        elif EVEN_K and EVEN_N:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs)
        elif EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            rem = K - k0 * BLOCK_K
            mk = offs_k < rem
            if EVEN_M and EVEN_N:
                a = tl.load(a_ptrs, mask=mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mk[:, None], other=0.0)
            elif EVEN_M:
                a = tl.load(a_ptrs, mask=mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mk[:, None], other=0.0)
            elif EVEN_N:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mk[:, None], other=0.0)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mk[:, None], other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    p = (
        P
        + pid_k.to(tl.int64) * tl.cast(M, tl.int64) * N
        + offs_m[:, None].to(tl.int64) * N
        + offs_n[None, :]
    )
    if EVEN_M and EVEN_N:
        tl.store(p, acc)
    elif EVEN_M:
        tl.store(p, acc, mask=mask_n[None, :])
    elif EVEN_N:
        tl.store(p, acc, mask=mask_m[:, None])
    else:
        tl.store(p, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _splitk_reduce(
    P,
    SA,
    SB,
    C,
    M,
    N,
    stride_cm,
    stride_cn,
    BLOCK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mn = tl.cast(M, tl.int64) * N
    mask = offs < mn
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * mn + offs, mask=mask, other=0.0)
    n_idx = offs % N
    m_idx = offs // N
    if SA_SCALAR:
        sa = tl.load(SA)
    else:
        sa = tl.load(SA + m_idx * SA_STRIDE, mask=mask, other=0.0)
    if SB_SCALAR:
        sb = tl.load(SB)
    else:
        sb = tl.load(SB + n_idx * SB_STRIDE, mask=mask, other=0.0)
    val = acc * sa * sb
    outc = C + m_idx * stride_cm + n_idx * stride_cn
    if OUT_BF16:
        tl.store(outc, val.to(tl.bfloat16), mask=mask)
    else:
        tl.store(outc, val, mask=mask)


def _validate(a, b, scale_a, scale_b):
    if not all(isinstance(x, torch.Tensor) for x in (a, b, scale_a, scale_b)):
        raise TypeError("A, B and scales must be tensors")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise TypeError("A and B must be prequantized FP8")
    if a.device.type != "cuda" or any(
        x.device != a.device for x in (b, scale_a, scale_b)
    ):
        raise ValueError("inputs and scales must be on the same Hygon device")
    m, k = a.shape
    n = b.shape[1]
    for scale, size, name in ((scale_a, m, "A"), (scale_b, n, "B")):
        if scale.numel() != 1 and scale.numel() != size:
            raise ValueError(
                f"expected scalar or per-{name} scale, got {tuple(scale.shape)}"
            )
        if scale.dtype != torch.float32:
            raise ValueError("scales must be FP32 tensors")
    return m, n, k


_KEYS = ["M", "N", "K", "SA_SCALAR", "SB_SCALAR", "DEVICE"]
_ARGS = ["A", "B", "SA", "SB", "C", *_KEYS]
_LOCK = threading.RLock()


def _use_stream(m, n, k):
    return m <= 8 and n <= 1024 and k >= 4096


def _pipeline(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N,
    K,
    SA_SCALAR,
    SB_SCALAR,
    DEVICE,
    BLOCK_M,
    BLOCK_N,
    BLOCK_K,
    GROUP_M,
    SPLIT_K,
    num_warps,
    num_stages,
    FAMILY=0,
    **unused,
):
    if FAMILY not in (0, 1):
        raise ValueError("unsupported FP8 kernel family")
    # FAMILY=0 retains the existing routing; FAMILY=1 competes with it
    # using tiled GEMM in the narrow-N domain.
    stream = FAMILY == 0 and _use_stream(M, N, K)
    tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    params = dict(
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        EVEN_M=M % BLOCK_M == 0,
        EVEN_N=N % BLOCK_N == 0,
        EVEN_K=K % BLOCK_K == 0,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    scales = dict(
        SA_SCALAR=SA_SCALAR,
        SB_SCALAR=SB_SCALAR,
        SA_STRIDE=SA.stride(0),
        SB_STRIDE=SB.stride(0),
    )
    strides = (*A.stride(), B.stride(1), B.stride(0))
    # A launch-local workspace also has the correct lifetime for Graph replay.
    partial = (
        torch.empty((SPLIT_K, M, N), device=A.device, dtype=torch.float32)
        if SPLIT_K > 1
        else C
    )
    if stream:
        _stream_kernel[(triton.cdiv(N, BLOCK_N), SPLIT_K)](
            A,
            B,
            SA,
            SB,
            partial,
            C,
            M,
            N,
            K,
            *strides,
            *C.stride(),
            BN=BLOCK_N,
            BK=BLOCK_K,
            SK=SPLIT_K,
            **scales,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if SPLIT_K > 1:
            _stream_reduce[(triton.cdiv(M * N, 1024),)](
                partial, C, M * N, SK=SPLIT_K, BLOCK=1024, num_warps=4
            )
    elif SPLIT_K == 1:
        _mm_w8a8_fp8_kernel[(tiles,)](
            A, B, SA, SB, C, M, N, K, *strides, *C.stride(), **params, **scales
        )
    else:
        _splitk_kernel[(tiles * SPLIT_K,)](
            A, B, partial, M, N, K, *strides, SPLIT_K=SPLIT_K, **params
        )
        _splitk_reduce[(triton.cdiv(M * N, 1024),)](
            partial,
            SA,
            SB,
            C,
            M,
            N,
            *C.stride(),
            BLOCK=1024,
            SPLIT_K=SPLIT_K,
            OUT_BF16=C.dtype == torch.bfloat16,
            **scales,
            num_warps=4,
        )
    return C


class _Pipeline:
    fn = staticmethod(_pipeline)
    arg_names = _ARGS
    run = staticmethod(_pipeline)


def _prune(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = (args[key] for key in ("M", "N", "K"))
    narrow = _use_stream(m, n, k)
    seen_stream = set()
    legal = []
    for config in configs:
        meta = config.kwargs
        family = meta.get("FAMILY", 0)
        if family not in (0, 1) or (family == 1 and not narrow):
            continue
        stream = family == 0 and narrow
        bm, bn, bk, sk = (
            meta[key] for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "SPLIT_K")
        )
        if not stream and bm * bn < 256 * config.num_warps:
            continue
        if bm > max(16, triton.next_power_of_2(m)) * 2:
            continue
        if sk > 1 and (sk > triton.cdiv(k, bk) or sk * m * n * 4 > 64 * 1024**2):
            continue
        if stream:
            # The swapped kernel has a fixed 16-row fragment and no GROUP_M.
            signature = (bn, bk, sk, config.num_warps, config.num_stages)
            if signature in seen_stream:
                continue
            seen_stream.add(signature)
        legal.append(config)
    return legal


class _PipelineTuner(LibTuner.get("flagtune")):
    @cached_property
    def cache_key(self):
        backend = Path(__file__).parent.parent
        files = (
            Path(__file__),
            backend / "tune_configs.yaml",
            backend / "mm_w8a8_fp8_hygon_expand.yaml",
        )
        return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


@lru_cache(maxsize=1)
def _get_tuner():
    return _PipelineTuner(
        _Pipeline(),
        _ARGS,
        runtime.get_tuned_config("mm_w8a8_fp8"),
        _KEYS,
        None,
        None,
        strategy="default",
        prune_configs_by={"early_config_prune": _prune},
        warmup=5,
        rep=10,
        use_cuda_graph=True,
        flagtune_op_name="mm_w8a8_fp8",
        flagtune_expand_op_name="mm_w8a8_fp8_hygon",
    )


def _run(a, b, scale_a, scale_b, out, m, n, k):
    if m == 0 or n == 0:
        return out
    sa, sb = scale_a.reshape(-1), scale_b.reshape(-1)
    with torch_device_fn.device(a.device), _LOCK:
        tuner = _get_tuner()
        tuner.apply_flagtune()
        tuner.run(
            a, b, sa, sb, out, m, n, k, sa.numel() == 1, sb.numel() == 1, str(a.device)
        )
    return out


def mm_w8a8_fp8(a, b, scale_a, scale_b, out_dtype=torch.bfloat16):
    """Compute (A @ B) * scale_a * scale_b from prequantized FP8 inputs.

    A is [M,K] and B is [K,N] in any stride order that keeps one of them
    contiguous along K. Scales are FP32 and may be scalar or per-token ([M])
    / per-channel ([N]). Quantization is the caller's responsibility.
    """
    m, n, k = _validate(a, b, scale_a, scale_b)
    if out_dtype not in _FLOATS:
        raise TypeError("unsupported output dtype")
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    return _run(a, b, scale_a, scale_b, out, m, n, k)


def mm_w8a8_fp8_out(a, b, scale_a, scale_b, *, out):
    """``torch._scaled_mm.out``-compatible variant with a caller-owned output."""
    m, n, k = _validate(a, b, scale_a, scale_b)
    if not isinstance(out, torch.Tensor) or out.dtype not in _FLOATS:
        raise TypeError("out must be an FP16/BF16/FP32 tensor")
    if out.shape != (m, n) or out.device != a.device or not out.is_contiguous():
        raise ValueError("out must be contiguous [M,N] on the input device")
    return _run(a, b, scale_a, scale_b, out, m, n, k)
