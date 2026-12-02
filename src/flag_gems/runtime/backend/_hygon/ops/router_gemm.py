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

"""Hygon Triton/FlagTree implementation of the MoE router GEMM.

Compute ``x @ weight.T`` for FP16/BF16/FP32 inputs with FP32 output.
Weights remain in their native [N, K] layout. GEMM and reduction use Triton.
The host dispatch selects GEMV, shared-row GEMV, two-stage Split-K, or GEMM.
FlagTune searches a bounded candidate set within the selected kernel family.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

__all__ = ["router_gemm"]


_TUNE_OPTIONS = dict(policy="flagtune", flagtune_op_name="router_gemm", warmup=2, rep=8)


def _benchmark_split_reduction(args, exception):
    if exception is None:
        # Tuning may benchmark a caller-allocated workspace on a side stream.
        args["P"].record_stream(torch_device_fn.current_stream())
        _launch_split_reduction(args["P"], args["OUT"], args["SK"])


_SPLIT_TUNE_OPTIONS = dict(
    _TUNE_OPTIONS, use_cuda_graph=True, post_hook=_benchmark_split_reduction
)


def _active_splits(k, bk, splits):
    # Each slice owns ceil(K / (BK * SK)) consecutive K tiles.
    return triton.cdiv(k, triton.cdiv(k, bk * splits) * bk)


def _prune_empty_splits(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    kept = []
    for config in configs:
        splits = config.kwargs.get("SK", args.get("SK"))
        if _active_splits(args["K"], config.kwargs["BK"], splits) == splits:
            kept.append(config)
    return kept


@lru_cache(maxsize=256)
def _can_split_k(k):
    configs = runtime.get_tuned_config("router_gemm_hygon_split")
    return bool(_prune_empty_splits(configs, {"K": k}))


def _prune_aligned_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = args["m"], args["N"], args["K"]
    row_limit = max(16, triton.next_power_of_2(m))
    return [
        config
        for config in configs
        if config.kwargs["BM"] <= row_limit
        and n % config.kwargs["BN"] == 0
        and k % (config.kwargs["SK"] * config.kwargs["BK"]) == 0
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("router_gemm_hygon_matrix"),
    flagtune_expand_op_name="router_gemm_hygon_matrix",
    key=[
        "M",
        "N",
        "K",
        "stride_xm",
        "stride_xk",
        "stride_wk",
        "stride_wn",
        "stride_om",
        "stride_on",
    ],
    **_TUNE_OPTIONS,
)
@triton.heuristics(
    {
        "EVEN_N": lambda a: a["N"] % a["BLOCK_N"] == 0,
        "EVEN_K": lambda a: a["K"] % a["BLOCK_K"] == 0,
    }
)
@triton.jit
def router_gemm_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = ext.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # Group neighbouring M tiles so a weight tile remains hot in L2.  This is
    # particularly useful for router decode, where M is often below 32.
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    group_size_m = tl.minimum(num_pid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_index_type: tl.constexpr = (
        tl.int64
        if K >= 2**31 or BLOCK_K * stride_xk >= 2**31 or BLOCK_K * stride_wk >= 2**31
        else tl.int32
    )
    offs_k = tl.arange(0, BLOCK_K).to(k_index_type)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # The modulo form provides a valid aligned hint for the last tile while
    # the original offsets are retained for the store mask.  N is aligned on
    # the model shapes, so avoid carrying a tail mask through every K step.
    load_m = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        load_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
    else:
        load_n = tl.max_contiguous(tl.multiple_of(offs_n % N, BLOCK_N), BLOCK_N)
    x_ptrs = x_ptr + load_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # Read the [N, K] storage through its logical [K, N] transpose.  The
    # resulting K dimension is contiguous and avoids a register transpose.
    w_ptrs = weight_ptr + offs_k[:, None] * stride_wk + load_n[None, :] * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_step = tl.full((), BLOCK_K, k_index_type)
    for _ in range(K // BLOCK_K):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        if EVEN_N:
            weight = tl.load(w_ptrs)
        else:
            weight = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(x, weight, acc, input_precision="ieee")
        x_ptrs += k_step * stride_xk
        w_ptrs += k_step * stride_wk

    if not EVEN_K:
        rk = (K // BLOCK_K) * BLOCK_K + offs_k
        mask_k = rk < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        weight = tl.load(
            w_ptrs,
            mask=mask_k[:, None] & (mask_n[None, :] if not EVEN_N else True),
            other=0.0,
        )
        acc = tl.dot(x, weight, acc, input_precision="ieee")

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["X", "W", "OUT", "M"])
def _router_vector_tile(
    X,
    W,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    XM: tl.constexpr,
    XK: tl.constexpr,
    WN: tl.constexpr,
    WK: tl.constexpr,
    M_FASTEST: tl.constexpr = False,
    WIDE_ROWS: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if M_FASTEST:
        num_m = tl.cdiv(M, BM)
        pid_m = pid % num_m
        pid_n = pid // num_m
    else:
        num_n: tl.constexpr = (N + BN - 1) // BN
        pid_m = pid // num_n
        pid_n = pid % num_n
    if WIDE_ROWS:
        pid_m = pid_m.to(tl.int64)
    if N >= 2**31 or N * WN >= 2**31:
        pid_n = pid_n.to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    if BM == 1:
        # Single-row tiles need less shared memory with a 2D accumulator.
        acc = tl.zeros((BN, BK), tl.float32)
    else:
        rows = pid_m * BM + tl.arange(0, BM)
        acc = tl.zeros((BM, BN, BK), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        if K >= 2**31 or K * XK >= 2**31 or K * WK >= 2**31:
            k = block.to(tl.int64) * BK + offs_k
        else:
            k = block * BK + offs_k
        if BM == 1:
            x = tl.load(X + pid_m * XM + k * XK, (pid_m < M) & (k < K), 0).to(
                tl.float32
            )
        else:
            x = tl.load(
                X + rows[:, None] * XM + k[None, :] * XK,
                (rows[:, None] < M) & (k[None, :] < K),
                0,
            ).to(tl.float32)
        w = tl.load(
            W + cols[:, None] * WN + k[None, :] * WK,
            (cols[:, None] < N) & (k[None, :] < K),
            0,
        ).to(tl.float32)
        if BM == 1:
            acc = tl.fma(w, x[None, :], acc)
        else:
            acc = tl.fma(x[:, None, :], w[None, :, :], acc)
    if BM == 1:
        tl.store(OUT + pid_m * N + cols, tl.sum(acc, 1), (pid_m < M) & (cols < N))
    else:
        tl.store(
            OUT + rows[:, None] * N + cols[None, :],
            tl.sum(acc, 2),
            (rows[:, None] < M) & (cols[None, :] < N),
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("router_gemm_hygon_vector"),
    key=["M", "N", "K", "XM", "XK", "WN", "WK"],
    warmup=2,
    rep=8,
)
@triton.jit
def router_gemm_vector_kernel(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XM: tl.constexpr,
    XK: tl.constexpr,
    WN: tl.constexpr,
    WK: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    _router_vector_tile(
        X,
        W,
        OUT,
        M,
        N,
        K,
        1,
        BN,
        BK,
        XM,
        XK,
        WN,
        WK,
        WIDE_ROWS=M * XM >= 2**31 or M * N >= 2**31,
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("router_gemm_hygon_shared_vector"),
    key=["M", "N", "K"],
    warmup=2,
    rep=8,
)
@triton.jit
def router_gemm_shared_vector_kernel(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    _router_vector_tile(
        X,
        W,
        OUT,
        M,
        N,
        K,
        BM,
        BN,
        BK,
        K,
        1,
        K,
        1,
        M_FASTEST=True,
        WIDE_ROWS=M * K >= 2**31 or M * N >= 2**31,
    )


@triton.jit
def _router_split_k(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    GROUP_M: tl.constexpr = 1,
    FULL_TILES: tl.constexpr = False,
    TRANSPOSED_W: tl.constexpr = False,
    WIDE_ROWS: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    num_n: tl.constexpr = (N + BN - 1) // BN
    if GROUP_M > 1:
        group = pid // (GROUP_M * num_n)
        group_m = tl.minimum(tl.cdiv(M, BM) - group * GROUP_M, GROUP_M)
        tile = pid % (GROUP_M * num_n)
        pid_m = group * GROUP_M + tile % group_m
        pid_n = tile // group_m
    else:
        pid_m = pid // num_n
        pid_n = pid % num_n
    steps: tl.constexpr = (K + SK * BK - 1) // (SK * BK)
    wn: tl.constexpr = 1 if TRANSPOSED_W else K
    wk: tl.constexpr = N if TRANSPOSED_W else 1
    k_index_type: tl.constexpr = tl.int64 if SK * steps * BK * wk >= 2**31 else tl.int32
    if N * wn >= 2**31:
        pid_n = pid_n.to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    if WIDE_ROWS:
        pid_m = pid_m.to(tl.int64)
        split = split.to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    valid_rows = rows[:, None] < M
    first_k = split.to(k_index_type) * (steps * BK) + tl.arange(0, BK)
    a_ptrs = X + rows[:, None] * K + first_k[None, :]
    b_ptrs = W + cols[None, :] * wn + first_k[:, None] * wk
    b_step = tl.full((), BK, k_index_type) * wk
    k = first_k
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(steps):
        if FULL_TILES:
            # The BF16 dispatch uses only full tiles along N and K.
            a = tl.load(a_ptrs, valid_rows, 0)
            b = tl.load(b_ptrs)
        else:
            valid_k = k < K
            a = tl.load(a_ptrs, valid_rows & valid_k[None, :], 0)
            b = tl.load(b_ptrs, (cols[None, :] < N) & valid_k[:, None], 0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BK
        b_ptrs += b_step
        k += BK
    mask = valid_rows if FULL_TILES else valid_rows & (cols[None, :] < N)
    tl.store(P + (split * M + rows[:, None]) * N + cols[None, :], acc, mask)


@libentry(cache_binding=True)
@libtuner(
    configs=runtime.get_tuned_config("router_gemm_hygon_split"),
    key=["M", "N", "K"],
    flagtune_expand_op_name="router_gemm_hygon_split",
    prune_configs_by={"early_config_prune": _prune_empty_splits},
    **_SPLIT_TUNE_OPTIONS,
)
@triton.jit(do_not_specialize=["P", "OUT"])
def router_gemm_partial_kernel(
    X,
    W,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    OUT,
):
    # Retain input specialization for Hygon buffer loads. Scratch stores do
    # not need pointer-range/alignment specialization on the host.
    _router_split_k(
        X,
        W,
        P,
        M,
        N,
        K,
        BM,
        BN,
        BK,
        SK,
        WIDE_ROWS=M * K >= 2**31 or SK * M * N >= 2**31,
    )


@libentry(cache_binding=True)
@libtuner(
    configs=runtime.get_tuned_config("router_gemm_hygon_split"),
    key=["M", "N", "K"],
    flagtune_expand_op_name="router_gemm_hygon_split",
    prune_configs_by={"early_config_prune": _prune_empty_splits},
    **_SPLIT_TUNE_OPTIONS,
)
@triton.jit(do_not_specialize=["X", "W", "P", "OUT"])
def router_gemm_partial_generic_kernel(
    X,
    W,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ALIGNED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    OUT,
):
    # Small output tiles are sensitive to dispatch overhead.
    # Only assert alignment after the caller has checked the actual pointers.
    if ALIGNED:
        X = tl.multiple_of(X, 16)
        W = tl.multiple_of(W, 16)
        P = tl.multiple_of(P, 16)
    _router_split_k(
        X,
        W,
        P,
        M,
        N,
        K,
        BM,
        BN,
        BK,
        SK,
        WIDE_ROWS=M * K >= 2**31 or SK * M * N >= 2**31,
    )


@triton.jit
def _reduce_router_slices(
    P, OUT, MN, SK: tl.constexpr, B: tl.constexpr, WIDE: tl.constexpr
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
        MN = MN.to(tl.int64)
    offsets = pid * B + tl.arange(0, B)
    total = tl.zeros((B,), tl.float32)
    for split in tl.static_range(SK):
        total += tl.load(P + split * MN + offsets, offsets < MN, 0)
    tl.store(OUT + offsets, total, offsets < MN)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["P", "OUT", "MN"])
def router_gemm_reduce_kernel(
    P, OUT, MN, SK: tl.constexpr, B: tl.constexpr, WIDE_INDEX: tl.constexpr
):
    _reduce_router_slices(P, OUT, MN, SK, B, WIDE_INDEX)


def _launch_split_reduction(partials, out, splits):
    mn = out.numel()
    router_gemm_reduce_kernel[(triton.cdiv(mn, 256),)](
        partials, out, mn, splits, 256, splits * mn >= 2**31
    )


@libentry(cache_binding=True)
@libtuner(
    configs=runtime.get_tuned_config("router_gemm_hygon_aligned_split"),
    key=["m", "N", "K"],
    flagtune_expand_op_name="router_gemm_hygon_aligned_split",
    prune_configs_by={"early_config_prune": _prune_aligned_configs},
    **_SPLIT_TUNE_OPTIONS,
)
@triton.jit(do_not_specialize=["P", "OUT"])
def _bf16_split_kernel(
    X,
    W,
    P,
    m: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    GROUP_M: tl.constexpr,
    OUT,
):
    _router_split_k(
        X,
        W,
        P,
        m,
        N,
        K,
        BM,
        BN,
        BK,
        SK,
        GROUP_M,
        True,
        WIDE_ROWS=m * K >= 2**31 or SK * m * N >= 2**31,
    )


def _use_aligned_split(m, n, k):
    # Split K when there are too few output tiles to fill the device. The
    # scratch limit bounds the work added by the second launch.
    return (
        m >= 4
        and (m > 4 or n > 256)
        and n >= 256
        and n % 32 == 0
        and k >= 2048
        and k % 1024 == 0
        and m <= 160
        and (n <= 512 or m <= 64)
        and m * n <= 128 * 1024
    )


@lru_cache(maxsize=256)
def _split_launcher(kernel, device, dtype, m, n, k, *options):
    # Keep the selected split count per tuning mode. Each call owns its
    # workspace and verifies its size against the actual launch config.
    splits_by_mode = {}

    def launch(x, weight, out):
        mode = runtime.resolve_tuning_mode("router_gemm")
        first_splits = splits_by_mode.get(mode, 0)
        partials = torch.empty((first_splits, m, n), device=device, dtype=torch.float32)

        def grid(meta):
            nonlocal first_splits
            splits = meta["SK"]
            if splits != first_splits:
                # Cold tuning can try several sizes and streams before the
                # final launch. LibEntry passes the same tensor to each one.
                workspace = meta["P"]
                current_splits = workspace.size(0)
                if current_splits:
                    workspace.record_stream(torch_device_fn.current_stream())
                if current_splits != splits:
                    if first_splits is not None and first_splits > splits:
                        # An invalidated hint must not retain oversized storage.
                        workspace.set_()
                    workspace.resize_((splits, m, n))
            first_splits = None
            return triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), splits

        _, meta = kernel[grid](x, weight, partials, m, n, k, *options, OUT=out)
        splits_by_mode[mode] = meta["SK"]
        _launch_split_reduction(partials, out, meta["SK"])
        return out

    return launch


@triton.jit(do_not_specialize=["X", "W", "P"])
def _narrow_router_matrix(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    INPUT_TYPE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    GROUP: tl.constexpr,
    TRANSPOSED_W: tl.constexpr = False,
):
    x = tl.multiple_of(X.to(tl.pointer_type(INPUT_TYPE)), 16)
    w = tl.multiple_of(W.to(tl.pointer_type(INPUT_TYPE)), 16)
    p = tl.multiple_of(P.to(tl.pointer_type(tl.float32)), 16)
    _router_split_k(
        x,
        w,
        p,
        M,
        N,
        K,
        BM,
        BN,
        BK,
        SK,
        GROUP,
        N % BN == 0 and K % (SK * BK) == 0,
        TRANSPOSED_W,
    )


@triton.jit(do_not_specialize=["P", "OUT", "MN"])
def _narrow_router_reduce(P, OUT, MN, SK: tl.constexpr):
    partials = P.to(tl.pointer_type(tl.float32))
    out = OUT.to(tl.pointer_type(tl.float32))
    # Narrow dispatch bounds both the output and the full workspace to int32.
    _reduce_router_slices(partials, out, MN, SK, 256, False)


_NARROW_MATRIX_TUNER = libentry()(
    libtuner(
        configs=runtime.get_tuned_config("router_gemm_hygon_narrow_matrix"),
        key=["M", "N", "K", "INPUT_TYPE", "SK", "GROUP"],
        flagtune_expand_op_name="router_gemm_hygon_narrow_matrix",
        prune_configs_by={"early_config_prune": _prune_empty_splits},
        disable_aabs=True,
        **_TUNE_OPTIONS,
    )(_narrow_router_matrix)
)


def _narrow_matrix_config(m, n):
    # More output tiles already provide parallel work, allowing fewer K slices.
    # Configs contain BM, BN, BK, split count, group size, warps and stages.
    if n <= 16:
        if m <= 512:
            return 16, 16, 256, 8, 1, 4, 2
        if m <= 2048:
            return 16, 16, 128, 8, 1, 2, 2
        return 16, 16, 256, 1, 1, 2, 2
    if n <= 64 and m <= 512:
        if m <= 128:
            return 16, 16, 128, 16, 1, 2, 2
        return 16, triton.next_power_of_2(n), 128, 16, 1, 4, 2
    if m >= 512:
        if m <= 2048:
            return 64, 64, 128, 4, 2, 4, 2
        return 64, 64, 256, 1, 4, 4, 1
    return None


def _packed_matrix_config(m, n, k, transposed):
    # BM, BN, BK, split count, group size, warps, stages, instruction size, kpack.
    if m >= 8192:
        if n <= 64:
            return 64, 64, 256, 1, 4, 4, 1, 16, 2
        if 128 < n <= 512 and k <= 3072:
            return 128, 256, 64, 1, 8, 8, 1, 0, 1
    if transposed and 8 <= m <= 128 and n <= 64:
        return 16, triton.next_power_of_2(max(n, 16)), 128, 16, 1, 4, 2, 16, 2
    if 128 < n <= 512:
        # Short reductions and uneven K slices benefit from the masked tiled
        # kernel. Packed transposed weights use their own coalesced loads.
        if 8 <= m <= 128 and (transposed or k <= 3072 or k % 2048 != 0):
            if transposed or k <= 3072:
                return 16, 32, 128, 8, 1, 2, 2, 16, 2
            if m <= 32:
                return 16, 16, 128, 16, 1, 2, 2, 16, 2
            return 32, 32, 128, 8, 1, 4, 2, 16, 2
        if 256 <= m <= 2048 and k <= 3072:
            return 64, 64, 128, 4, 2, 4, 2, 16, 2
    return None


def _launch_narrow_router(x, weight, out, m, n, k, transposed):
    if not transposed and n <= 16 and m <= 128:
        tile = 1 if m <= 32 else 2
        grid = (triton.cdiv(m, tile) * triton.cdiv(n, tile),)
        _router_vector_tile[grid](
            x, weight, out, m, n, k, tile, tile, 512, k, 1, k, 1, num_warps=4
        )
        return True

    packed_config = _packed_matrix_config(m, n, k, transposed)
    if packed_config is not None:
        bm, bn, bk, splits, group, warps, stages, instr, pack = packed_config
    else:
        if transposed or n > 128 or m > 8192:
            return False
        config = _narrow_matrix_config(m, n)
        if config is None:
            return False
        bm, bn, bk, splits, group, warps, stages = config
        instr, pack = 16, 2
    splits = _active_splits(k, bk, splits)
    x_ptr, w_ptr = x.data_ptr(), weight.data_ptr()
    if (x_ptr | w_ptr) % 16:
        return False
    partials = (
        torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
        if splits > 1
        else out
    )
    input_type = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16
    # Storage is contiguous, bounded and aligned. Passing the live addresses
    # avoids HCU tensor specialization on both launches.
    args = (x_ptr, w_ptr, partials.data_ptr(), m, n, k, input_type)
    if (
        packed_config is None
        and runtime.resolve_tuning_mode("router_gemm") is runtime.TuningMode.EXPANDED
    ):
        # Preserve the split count selected for the end-to-end path. The
        # producer-only tuner does not measure the cost of a different reduce.
        grid = lambda a: (triton.cdiv(m, a["BM"]) * triton.cdiv(n, a["BN"]), splits)
        _NARROW_MATRIX_TUNER[grid](
            *args, SK=splits, GROUP=group, matrix_instr_nonkdim=16, kpack=2
        )
    else:
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), splits)
        _narrow_router_matrix[grid](
            *args,
            bm,
            bn,
            bk,
            splits,
            group,
            TRANSPOSED_W=transposed,
            num_warps=warps,
            num_stages=stages,
            matrix_instr_nonkdim=instr,
            kpack=pack,
        )
    if splits > 1:
        _narrow_router_reduce[(triton.cdiv(m * n, 256),)](
            partials.data_ptr(), out.data_ptr(), m * n, splits
        )
    return True


def _router_fast(x, weight):
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    x_contiguous = x.is_contiguous()
    contiguous = x_contiguous and weight.is_contiguous()
    if (
        x_contiguous
        and x.dtype != torch.float32
        and n <= 512
        and m <= 32768
        and 1024 <= k <= 8192
    ):
        packed_transpose = not contiguous and weight.stride() == (1, n)
        if (contiguous or packed_transpose) and _launch_narrow_router(
            x, weight, out, m, n, k, packed_transpose
        ):
            return out
    if (
        contiguous
        and x.dtype == torch.bfloat16
        and _use_aligned_split(m, n, k)
        and x.data_ptr() % 16 == weight.data_ptr() % 16 == 0
    ):
        return _split_launcher(_bf16_split_kernel, x.device, x.dtype, m, n, k)(
            x, weight, out
        )

    # Keep dimensions in LibEntry's dispatch key so every shape is tuned
    # independently. The framework also handles dtype, strides and mode changes.
    if (
        contiguous
        and (
            (8 < m <= 274) or (4 < m <= 8 and n > 512) or (274 < m <= 2048 and n <= 512)
        )
        and _can_split_k(k)
    ):
        if (x.dtype != torch.float32 and m <= 128 and m * n <= 65536) or (
            x.dtype == torch.float32 and m <= 64 and n <= 512
        ):
            aligned = x.data_ptr() % 16 == weight.data_ptr() % 16 == 0
            launch = _split_launcher(
                router_gemm_partial_generic_kernel, x.device, x.dtype, m, n, k, aligned
            )
        else:
            launch = _split_launcher(
                router_gemm_partial_kernel, x.device, x.dtype, m, n, k
            )
        return launch(x, weight, out)
    elif contiguous and 4 < m <= 8 and n <= 512:
        router_gemm_shared_vector_kernel[
            lambda a: (triton.cdiv(m, a["BM"]) * triton.cdiv(n, a["BN"]),)
        ](x, weight, out, m, n, k)
    elif m <= 4:
        router_gemm_vector_kernel[lambda a: (m * triton.cdiv(n, a["BN"]),)](
            x, weight, out, m, n, k, *x.stride(), *weight.stride()
        )
    else:
        router_gemm_kernel[
            lambda a: (triton.cdiv(m, a["BLOCK_M"]) * triton.cdiv(n, a["BLOCK_N"]),)
        ](
            x,
            weight,
            out,
            m,
            n,
            k,
            *x.stride(),
            weight.stride(1),
            weight.stride(0),
            *out.stride(),
        )
    return out


def router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP16/BF16/FP32 router projection, with FP32 accumulation and output."""
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("router_gemm expects two rank-2 tensors")
    if x.shape[1] != weight.shape[1]:
        raise ValueError("router_gemm expects x.shape[1] == weight.shape[1]")
    if x.device != weight.device:
        raise ValueError("router_gemm inputs must be on the same device")
    if x.dtype != weight.dtype:
        raise ValueError("router_gemm inputs must have the same dtype")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("router_gemm supports float16, bfloat16, and float32 inputs")
    m, k = x.shape
    n = weight.shape[0]
    # Empty dimensions require no GEMM; K=0 produces a zero output.
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), dtype=torch.float32, device=x.device)
    x = x.resolve_neg()
    weight = weight.resolve_neg()
    if torch_device_fn.current_device() == x.device.index:
        return _router_fast(x, weight)
    with torch_device_fn.device(x.device):
        return _router_fast(x, weight)
