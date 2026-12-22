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

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.mm_streamk import swizzle_tile
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import _supports_flagtune_cost_model

from .bmm.gemm import launch_tuned_gemm, use_tuned_path

logger = logging.getLogger(__name__)

__all__ = ["router_gemm"]


def _router_dtypes(args):
    return args["X"].dtype, args["W"].dtype, torch.float32


_TUNE_OPTIONS = dict(
    policy="flagtune",
    flagtune_op_name="router_gemm",
    flagtune_op_id="flaggems/router_gemm",
    warmup=2,
    rep=8,
)


def _benchmark_split_reduction(args, exception):
    if exception is None:
        # Tuning may benchmark a caller-allocated workspace on a side stream.
        if args["P"].device.type != "meta":
            args["P"].record_stream(torch_device_fn.current_stream())
        _launch_split_reduction(args["P"], args["OUT"], args["SK"])


_SPLIT_CONFIG = "router_gemm_hygon_split"
_SPLIT_TUNE_OPTIONS = dict(
    _TUNE_OPTIONS,
    flagtune_dtype_resolver=_router_dtypes,
    use_cuda_graph=True,
    post_hook=_benchmark_split_reduction,
)


def _ceil_div(n, d):
    # Host launch grids use Python integers. Triton's constexpr wrapper adds
    # dispatch overhead to each division on the small decode paths.
    return (n + d - 1) // d


def _active_splits(k, bk, splits):
    # Each slice owns ceil(K / (BK * SK)) consecutive K tiles.
    return _ceil_div(k, _ceil_div(k, bk * splits) * bk)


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
    configs = runtime.get_tuned_config(_SPLIT_CONFIG)
    return bool(_prune_empty_splits(configs, {"K": k}))


def _prune_aligned_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = args["M"], args["N"], args["K"]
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
    flagtune_variant="hygon_matrix",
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
):
    pid_m, pid_n = swizzle_tile(ext.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_index_type: tl.constexpr = (
        tl.int64
        if K >= 2**31 or BLOCK_K * stride_xk >= 2**31 or BLOCK_K * stride_wk >= 2**31
        else tl.int32
    )
    offs_k = tl.arange(0, BLOCK_K).to(k_index_type)
    valid_m = offs_m[:, None] < M
    valid_n = True if N % BLOCK_N == 0 else offs_n[None, :] < N
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = weight_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_step = tl.full((), BLOCK_K, k_index_type)
    for _ in range(K // BLOCK_K):
        x = tl.load(x_ptrs, valid_m, 0.0)
        weight = tl.load(w_ptrs, valid_n, 0.0)
        acc = tl.dot(x, weight, acc, input_precision="ieee")
        x_ptrs += k_step * stride_xk
        w_ptrs += k_step * stride_wk

    if K % BLOCK_K:
        valid_k = (K // BLOCK_K) * BLOCK_K + offs_k < K
        x = tl.load(x_ptrs, valid_m & valid_k[None, :], 0.0)
        weight = tl.load(w_ptrs, valid_k[:, None] & valid_n, 0.0)
        acc = tl.dot(x, weight, acc, input_precision="ieee")

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc, valid_m & valid_n)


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


@triton.jit
def _tuned_router_vector(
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
    M_FASTEST: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr = 1,
):
    wide: tl.constexpr = M * XM >= 2**31 or M * N >= 2**31
    _router_vector_tile(X, W, OUT, M, N, K, BM, BN, BK, XM, XK, WN, WK, M_FASTEST, wide)


def _vector_entry(config_name, variant, key):
    tuner = libtuner(
        configs=runtime.get_tuned_config(config_name),
        key=key,
        flagtune_expand_op_name=config_name,
        flagtune_variant=variant,
        disable_aabs=True,
        **_TUNE_OPTIONS,
    )
    return libentry()(tuner(_tuned_router_vector))


router_gemm_vector_kernel = _vector_entry(
    "router_gemm_hygon_vector", "hygon_vector", ["M", "N", "K", "XM", "XK", "WN", "WK"]
)
router_gemm_shared_vector_kernel = _vector_entry(
    "router_gemm_hygon_shared_vector", "hygon_shared_vector", ["M", "N", "K"]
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
    full_tiles: tl.constexpr = N % BN == 0 and K % (SK * BK) == 0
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
        if full_tiles:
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
    mask = valid_rows if full_tiles else valid_rows & (cols[None, :] < N)
    tl.store(P + (split * M + rows[:, None]) * N + cols[None, :], acc, mask)


@triton.jit(do_not_specialize=["P", "OUT"])
def _partial_kernel(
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
    GROUP_M: tl.constexpr = 1,
):
    wide: tl.constexpr = M * K >= 2**31 or SK * M * N >= 2**31
    _router_split_k(X, W, P, M, N, K, BM, BN, BK, SK, GROUP_M, WIDE_ROWS=wide)


@triton.jit(do_not_specialize=["X", "W", "P", "OUT"])
def _generic_partial_kernel(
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
    # Small tiles avoid pointer specialization; the caller checks alignment.
    if ALIGNED:
        X = tl.multiple_of(X, 16)
        W = tl.multiple_of(W, 16)
        P = tl.multiple_of(P, 16)
    _partial_kernel(X, W, P, M, N, K, BM, BN, BK, SK, OUT)


@triton.jit(do_not_specialize=["P", "OUT"])
def _aligned_partial_kernel(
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
    GROUP_M: tl.constexpr = 1,
):
    _partial_kernel(X, W, P, M, N, K, BM, BN, BK, SK, OUT, GROUP_M)


def _split_entry(kernel, config_name, variant, prune):
    tuner = libtuner(
        configs=runtime.get_tuned_config(config_name),
        key=["M", "N", "K"],
        flagtune_expand_op_name=config_name,
        flagtune_variant=variant,
        prune_configs_by={"early_config_prune": prune},
        **_SPLIT_TUNE_OPTIONS,
    )
    return libentry(cache_binding=True)(tuner(kernel))


router_gemm_partial_kernel = _split_entry(
    _partial_kernel, _SPLIT_CONFIG, "hygon_split", _prune_empty_splits
)
router_gemm_partial_generic_kernel = _split_entry(
    _generic_partial_kernel, _SPLIT_CONFIG, "hygon_split_generic", _prune_empty_splits
)
_bf16_split_kernel = _split_entry(
    _aligned_partial_kernel,
    "router_gemm_hygon_aligned_split",
    "hygon_aligned_split",
    _prune_aligned_configs,
)


@triton.jit(do_not_specialize=["P", "OUT", "MN"])
def _router_reduce(P, OUT, MN, SK: tl.constexpr, WIDE_INDEX: tl.constexpr = False):
    # The narrow path passes addresses; the tuned path passes FP32 tensors.
    P = P.to(tl.pointer_type(tl.float32))
    OUT = OUT.to(tl.pointer_type(tl.float32))
    pid = tl.program_id(0)
    if WIDE_INDEX:
        pid = pid.to(tl.int64)
        MN = MN.to(tl.int64)
    offsets = pid * 256 + tl.arange(0, 256)
    total = tl.zeros((256,), tl.float32)
    for split in tl.static_range(SK):
        total += tl.load(P + split * MN + offsets, offsets < MN, 0)
    tl.store(OUT + offsets, total, offsets < MN)


router_gemm_reduce_kernel = libentry(cache_binding=True)(_router_reduce)


def _launch_split_reduction(partials, out, splits):
    mn = out.numel()
    router_gemm_reduce_kernel[(_ceil_div(mn, 256),)](
        partials, out, mn, splits, splits * mn >= 2**31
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
        mode = runtime.resolve_tuning_mode(
            "router_gemm", supports_cost_model=_supports_flagtune_cost_model(kernel.fn)
        )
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
            return _ceil_div(m, meta["BM"]) * _ceil_div(n, meta["BN"]), splits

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
    _router_split_k(x, w, p, M, N, K, BM, BN, BK, SK, GROUP, TRANSPOSED_W)


_NARROW_MATRIX_TUNER = libentry()(
    libtuner(
        configs=runtime.get_tuned_config("router_gemm_hygon_narrow_matrix"),
        key=["M", "N", "K", "INPUT_TYPE", "SK", "GROUP", "TRANSPOSED_W"],
        flagtune_expand_op_name="router_gemm_hygon_narrow_matrix",
        flagtune_variant="hygon_narrow_matrix",
        prune_configs_by={"early_config_prune": _prune_empty_splits},
        disable_aabs=True,
        **_TUNE_OPTIONS,
    )(_narrow_router_matrix)
)


def _narrow_matrix_config(m, n, k, transposed):
    # Return (BM, BN, BK, SK, group, warps, stages, instruction size, kpack)
    # and whether Expanded may tune the producer for this shape and layout.
    if n > 128:
        if m >= 8192 and k <= 3072:
            return (128, 256, 64, 1, 8, 8, 1, 0, 1), False
        if 8 <= m <= 128:
            if transposed or k <= 3072:
                return (16, 32, 128, 8, 1, 2, 2, 16, 2), False
            if k % 2048:
                if m <= 32:
                    return (16, 16, 128, 16, 1, 2, 2, 16, 2), False
                return (32, 32, 128, 8, 1, 4, 2, 16, 2), False
        if k > 3072 or not 256 <= m <= 2048:
            return None
        tunable = False
    elif m >= 8192 and n <= 64:
        tunable = False
    elif transposed and 8 <= m <= 128 and n <= 64:
        bn = triton.next_power_of_2(max(n, 16))
        return (16, bn, 128, 16, 1, 4, 2, 16, 2), False
    else:
        if transposed or m > 8192:
            return None
        if n <= 16:
            if m <= 512:
                return (16, 16, 256, 8, 1, 4, 2, 16, 2), True
            if m <= 2048:
                return (16, 16, 128, 8, 1, 2, 2, 16, 2), True
            return (16, 16, 256, 1, 1, 2, 2, 16, 2), True
        if n <= 64 and 4 < m <= 512:
            if m <= 128:
                return (16, 16, 128, 16, 1, 2, 2, 16, 2), True
            return (16, triton.next_power_of_2(n), 128, 16, 1, 4, 2, 16, 2), True
        if m < 512:
            return None
        tunable = True
    if m <= 2048:
        return (64, 64, 128, 4, 2, 4, 2, 16, 2), tunable
    return (64, 64, 256, 1, 4, 4, 1, 16, 2), tunable


def _launch_narrow_router(x, weight, out, m, n, k, transposed):
    if not transposed and n <= 16 and m <= 128:
        tile = 1 if m <= 32 else 2
        grid = (_ceil_div(m, tile) * _ceil_div(n, tile),)
        _router_vector_tile[grid](
            x, weight, out, m, n, k, tile, tile, 512, k, 1, k, 1, num_warps=4
        )
        return True

    selection = _narrow_matrix_config(m, n, k, transposed)
    if selection is None:
        return False
    config, _ = selection
    bm, bn, bk, splits, group, warps, stages, instr, pack = config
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
    # Preserve the local Cost Model coverage for packed and narrow inputs.
    tensors = dict(X=x, W=weight, P=partials)
    if use_tuned_path(_NARROW_MATRIX_TUNER.fn, **tensors):
        # Preserve the split count selected for the end-to-end path. The
        # producer-only tuner does not measure the cost of a different reduce.
        grid = lambda a: (_ceil_div(m, a["BM"]) * _ceil_div(n, a["BN"]), splits)
        launch_tuned_gemm(
            _NARROW_MATRIX_TUNER,
            grid,
            tensors,
            m,
            n,
            k,
            input_type,
            SK=splits,
            GROUP=group,
            TRANSPOSED_W=transposed,
            matrix_instr_nonkdim=instr,
            kpack=pack,
        )
    else:
        grid = (_ceil_div(m, bm) * _ceil_div(n, bn), splits)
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
        _router_reduce[(_ceil_div(m * n, 256),)](
            partials.data_ptr(), out.data_ptr(), m * n, splits, splits * m * n >= 2**31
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
        and (contiguous or weight.stride() == (1, n))
        and _launch_narrow_router(x, weight, out, m, n, k, not contiguous)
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
    min_m, max_m = (8, 2048) if n <= 512 else (4, 274)
    if contiguous and min_m < m <= max_m and _can_split_k(k):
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
            lambda a: (_ceil_div(m, a["BM"]) * _ceil_div(n, a["BN"]),)
        ](x, weight, out, m, n, k, k, 1, k, 1, True)
    elif m <= 4:
        router_gemm_vector_kernel[lambda a: (m * _ceil_div(n, a["BN"]),)](
            x, weight, out, m, n, k, *x.stride(), *weight.stride(), False
        )
    else:
        router_gemm_kernel[
            lambda a: (_ceil_div(m, a["BLOCK_M"]) * _ceil_div(n, a["BLOCK_N"]),)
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
    logger.debug("GEMS_HYGON ROUTER_GEMM")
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
