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
import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems import runtime
from flag_gems.ops.bmm import _zero_bmm_output
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.gemm_contract import matrix_contract

from .bmm import (
    _bmm_forward,
    _contiguous_bf16_path_eligible,
    _fast_output_eligible,
    _new_fast_output,
    _small_m_path_eligible,
    _square_fp32_path_eligible,
    _square_persistent_path_eligible,
    _try_direct_tiled_bmm,
    is_supported_sqmma_layout,
)

# Reuse the warp-specialized mm building blocks: the TLE tile pipeline, the
# column-panel rasterization helper and the tuned 256x256x64 tile shape are
# shared with the single-GEMM path, only the batch bookkeeping differs.
from .mm import (  # noqa: E402
    _WS_BLOCK_K,
    _WS_BLOCK_M,
    _WS_BLOCK_N,
    _WS_NUM_WARPS,
    _WS_PANEL_WIDTH,
    _WS_STAGES,
    TLE_WS_ON,
    _ws_rasterization_2d_column,
)

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - depends on the installed Triton build
    tle = None

try:
    from triton.experimental.tle import is_tle_supported
except ImportError:
    is_tle_supported = None


_BMM_TLE_PRIMITIVES = (
    "pipe",
    "pipe.reader",
    "pipe.reader.wait",
    "pipe.reader.release",
    "pipe.writer",
    "pipe.writer.acquire",
    "pipe.writer.commit",
    "gpu.alloc",
    "gpu.copy",
    "gpu.alloc_barrier",
    "gpu.alloc_barriers",
    "gpu.barrier_arrive",
    "gpu.barrier_wait",
    "gpu.warp_specialize",
    "gpu.wgmma",
    "gpu.wgmma_wait",
)
_BMM_TLE_ON = (
    tle is not None
    and is_tle_supported is not None
    and is_tle_supported(_BMM_TLE_PRIMITIVES)
    and hasattr(tle, "gpu")
    and hasattr(tle.gpu, "buffered_tensor")
    and hasattr(tle.gpu.buffered_tensor, "subslice")
)

if _BMM_TLE_ON:
    from .bmm_kernels import (
        cooperative_split_m,
        cooperative_split_n_spmc,
        explicit_barrier_ws,
        persistent_ws,
        small_m,
        square_kernels,
    )
else:
    cooperative_split_m = cooperative_split_n_spmc = explicit_barrier_ws = None
    persistent_ws = small_m = square_kernels = None

logger = logging.getLogger(__name__)

_PERSISTENT_BM256_BN256_BK64_S3_GROUP2_UNROLL2_SHAPE = (16384, 7168, 1024)
_PERSISTENT_BM256_BN256_BK64_S3_GROUP4_UNROLL1_SHAPE = (16384, 2112, 7168)
_EXPLICIT_BARRIER_BM256_BN256_BK64_S2_COOP_M4_SHAPE = (448, 7168, 256)
_SPLIT_M_BM384_BN256_BK32_S3_COOP_M2_SHAPE = (14429, 7168, 1024)
_SPMC_BM256_BN320_BK64_S2_COOP_N2_SHAPE = (14429, 2112, 7168)
_SQUARE_DIRECT_BM32_BN32_BK128_SHAPE = (2, 384, 384, 384)
EXPAND_CONFIG_FILENAME = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "bmm_mthreads_expand.yaml")
)


_SQMMA_MAX_BATCH = 65_535

_BMM_SMALL_M_CONFIG = triton.Config(
    {"TILE_M": 32, "TILE_N": 32, "TILE_K": 128, "GROUP_M": 1},
    num_warps=4,
    num_stages=2,
)

_SQMMA_MAX_BLOCK_M = 128


def bmm_sqmma_descriptor_pre_hook(nargs):
    nargs["a_desc"].block_shape = [nargs["BLOCK_SIZE_M"], nargs["BLOCK_SIZE_K"]]
    block_k, block_n = nargs["BLOCK_SIZE_K"], nargs["BLOCK_SIZE_N"]
    nargs["b_desc"].block_shape = (
        [block_n, block_k] if nargs["B_TRANSPOSED"] else [block_k, block_n]
    )
    nargs["c_desc"].block_shape = [nargs["BLOCK_SIZE_M"], nargs["BLOCK_SIZE_N"]]


_SQMMA_NARROW_CONFIGS = [
    triton.Config(
        {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_M": 8,
        },
        num_stages=stages,
        num_warps=4,
        pre_hook=bmm_sqmma_descriptor_pre_hook,
    )
    for block_m, stages in ((64, 2), (64, 3), (128, 2))
]

_WS_MIN_OUTPUT_TILES = 16

_WS_MIN_K = 512

_WS_MAX_K = 64 * _WS_BLOCK_K

_WS_LONG_K_VALUES = (128256, 151936, 152064)

_WS_BATCH4_NK = {
    (512, 3584),
    (1024, 4096),
    (3584, 3584),
    (3584, 18944),
    (4096, 4096),
    (4096, 14336),
    (4608, 3584),
    (6144, 4096),
    (14336, 4096),
    (18944, 3584),
    (28672, 4096),
    (37888, 3584),
    (128256, 4096),
    (152064, 3584),
}

_BMM_PACK_NT_SHAPES = {(4, 4096, 512, 3584)}


def _is_batched_transpose(tensor):
    return tensor.ndim == 3 and tensor.transpose(1, 2).is_contiguous()


def is_sqmma_compatible(a, b, N, K, *, allow_transposed_b=False):
    return (
        a.shape[0] <= _SQMMA_MAX_BATCH
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and is_supported_sqmma_layout(a)
        and (
            is_supported_sqmma_layout(b)
            or (allow_transposed_b and a.is_contiguous() and _is_batched_transpose(b))
        )
        and N % 8 == 0
        and K % 8 == 0
    )


def _can_use_descriptor_sqmma(a, b, M, N, K):

    if M < 128 and not (M == 98 and K > 0 and K % 256 == 0):
        return False
    return is_sqmma_compatible(a, b, N, K, allow_transposed_b=True)


def _prune_bmm_pointer_configs(configs, named_args, **kwargs):
    m, n, k = named_args["M"], named_args["N"], named_args["K"]
    b_transposed = kwargs.get("B_TRANSPOSED", named_args.get("B_TRANSPOSED", False))
    if (
        named_args["A"].dtype in (torch.float16, torch.bfloat16)
        and 1 <= m <= 8
        and 128 <= n <= 1024
        and 1024 <= k <= 8192
        and k % 128 == 0
        and (not b_transposed or m > 4)
    ):
        return configs
    return [config for config in configs if config != _BMM_SMALL_M_CONFIG]


@libentry()
@libtuner(
    configs=[*runtime.get_tuned_config("bmm"), _BMM_SMALL_M_CONFIG],
    key=["M", "N", "K", "B_TRANSPOSED"],
    strategy=["default", "default", "default", "default"],
    prune_configs_by={"early_config_prune": _prune_bmm_pointer_configs},
)
@triton.heuristics(runtime.get_heuristic_config("bmm"))
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    B_TRANSPOSED: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    # batch offsets
    gridx = tl.cdiv(M, TILE_M)
    gridy = tl.cdiv(N, TILE_N)
    flat_pid = ext.program_id(0)
    pid_b = (flat_pid // (gridx * gridy)).to(tl.int64)
    tile_pid = flat_pid % (gridx * gridy)
    A += pid_b * M * K
    B += pid_b * K * N
    O += pid_b * M * N

    pidx = tile_pid % gridx
    pidy = tile_pid // gridx

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        # reorder CTAs
        pid = pidx + pidy * gridx

        num_CTA_per_group = gridy * GROUP_M

        group_id = pid // num_CTA_per_group
        inner_group_id = pid % num_CTA_per_group
        GROUP_SIZE = tl.where(
            (group_id * GROUP_M + GROUP_M) > gridx, gridx % GROUP_M, GROUP_M
        )
        pid_m = group_id * GROUP_M + inner_group_id % GROUP_SIZE
        pid_n = inner_group_id // GROUP_SIZE

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    if B_TRANSPOSED:
        b_ptrs = B + offs_k[:, None] + offs_n[None, :].to(tl.int64) * K
    else:
        b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]

    num_iters = tl.cdiv(K, TILE_K)
    if IS_FP64:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for _ in range(num_iters):
        if DIVISIBLE_K:
            if DIVISIBLE_M:
                mask_a = None
            else:
                mask_a = mask_m[:, None]
            if DIVISIBLE_N:
                mask_b = None
            else:
                mask_b = mask_n[None, :]
        else:
            mask_k = offs_k < K
            if DIVISIBLE_M:
                mask_a = mask_k[None, :]
            else:
                mask_a = mask_m[:, None] & mask_k[None, :]
            if DIVISIBLE_N:
                mask_b = mask_k[:, None]
            else:
                mask_b = mask_k[:, None] & mask_n[None, :]

        a = (
            tl.load(a_ptrs)
            if DIVISIBLE_M and DIVISIBLE_K
            else tl.load(a_ptrs, mask_a, other=0)
        )
        b = (
            tl.load(b_ptrs)
            if DIVISIBLE_N and DIVISIBLE_K
            else tl.load(b_ptrs, mask_b, other=0)
        )

        offs_k += TILE_K
        a_ptrs += TILE_K
        if B_TRANSPOSED:
            b_ptrs += TILE_K
        else:
            b_ptrs += TILE_K * N

        o += tl.dot(a, b, allow_tf32=False)

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = None
    elif DIVISIBLE_M and not DIVISIBLE_N:
        mask_c = mask_n[None, :]
    elif not DIVISIBLE_M and DIVISIBLE_N:
        mask_c = mask_m[:, None]
    else:
        mask_c = mask_m[:, None] & mask_n[None, :]
    tl.store(o_ptrs, o, mask_c)


@triton.jit
def _bmm_nt_small_m_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    row = tl.program_id(1)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    a_row = a_ptr + (batch * M + row) * K
    b_rows = b_ptr + (batch * N + cols) * K
    acc = tl.full((BLOCK_N, BLOCK_K), 0, tl.float32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        idx = block * BLOCK_K + k
        a = tl.load(a_row + idx, idx < K, other=0).to(tl.float32)
        b = tl.load(
            b_rows[:, None] + idx[None, :],
            (cols[:, None] < N) & (idx[None, :] < K),
            other=0,
        ).to(tl.float32)
        acc += b * a[None, :]
    tl.store(out_ptr + (batch * M + row) * N + cols, tl.sum(acc, axis=1), cols < N)


@triton.jit
def _bmm_nn_small_m_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    row = tl.program_id(1)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    a_row = a_ptr + (batch * M + row) * K
    b_cols = b_ptr + batch * K * N + cols
    acc = tl.full((BLOCK_K, BLOCK_N), 0, tl.float32)
    for block in tl.range(K // BLOCK_K, loop_unroll_factor=4):
        idx = block * BLOCK_K + k
        a = tl.load(a_row + idx).to(tl.float32)
        b = tl.load(b_cols[None, :] + idx[:, None] * N).to(tl.float32)
        acc = tl.fma(a[:, None], b, acc)
    tl.store(out_ptr + (batch * M + row) * N + cols, tl.sum(acc, axis=0))


@triton.jit
def _bmm_small_m_split_k_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B_TRANSPOSED: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    rows = tl.arange(0, BLOCK_M)
    k_tiles: tl.constexpr = K // (SPLITS * BLOCK_K)
    k_start = split * k_tiles * BLOCK_K + tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in range(k_tiles):
        k = k_start + block * BLOCK_K
        a = tl.load(
            a_ptr + (batch * M + rows[:, None]) * K + k[None, :],
            rows[:, None] < M,
            other=0,
        )
        if B_TRANSPOSED:
            b = tl.load(b_ptr + (batch * N + cols[None, :]) * K + k[:, None])
        else:
            b = tl.load(b_ptr + (batch * K + k[:, None]) * N + cols[None, :])
        acc = tl.dot(a, b, acc, allow_tf32=False)
    offsets = ((batch * SPLITS + split) * M + rows[:, None]) * N + cols[None, :]
    tl.store(partial_ptr + offsets, acc, rows[:, None] < M)


@triton.jit
def _bmm_small_m_split_k_reduce(
    partial_ptr,
    out_ptr,
    SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    split = tl.arange(0, SPLITS)
    partial = tl.load(
        partial_ptr + (batch * SPLITS + split[:, None]) * SIZE + idx[None, :],
        idx[None, :] < SIZE,
        other=0,
    )
    tl.store(out_ptr + batch * SIZE + idx, tl.sum(partial, axis=0), idx < SIZE)


@triton.jit
def _bmm_long_k_gemv_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLITS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    split = tl.program_id(1)
    batch = tl.program_id(2)
    lanes = tl.arange(0, BLOCK_K)
    tiles: tl.constexpr = tl.cdiv(K, SPLITS * BLOCK_K)
    start = split * tiles * BLOCK_K
    a_rows = a_ptr + (batch * M + rows[:, None]).to(tl.int64) * K
    b_col = b_ptr + batch * K
    acc = tl.full((BLOCK_M, BLOCK_K), 0, tl.float32)
    for tile in range(tiles):
        k = start + tile * BLOCK_K + lanes
        a = tl.load(a_rows + k[None, :], k[None, :] < K, other=0).to(tl.float32)
        b = tl.load(b_col + k, k < K, other=0).to(tl.float32)
        acc = tl.fma(a, b[None, :], acc)
    partial = partial_ptr + (batch * SPLITS + split) * M + rows
    tl.store(partial, tl.sum(acc, axis=1))


def bmm_fma(A, B, C=None):
    logger.debug("GEMS_MTHREADS BMM_FMA")
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    b_transposed = not B.is_contiguous() and _is_batched_transpose(B)
    if not b_transposed:
        B = B.contiguous()
    out = C
    if out is None:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

    half_inputs = (
        batch <= _SQMMA_MAX_BATCH
        and A.dtype == B.dtype
        and A.dtype in (torch.float16, torch.bfloat16)
    )
    if half_inputs and (batch, M, N, K) == (8, 4096, 1, 152064):
        splits = 8
        partial = torch.empty((batch, splits, M), device=A.device, dtype=torch.float32)
        with torch_device_fn.device(A.device):
            _bmm_long_k_gemv_kernel[(M // 4, splits, batch)](
                A, B, partial, M, K, 4, 1024, splits, num_warps=4
            )
            _bmm_small_m_split_k_reduce[(M // 128, batch)](
                partial, out, M, splits, 128, num_warps=4
            )
        return out

    split_512 = (N, K) == (512, 3584) and (M in (4, 8) or (M == 3 and not b_transposed))
    split_1024 = (batch, N, K) == (4, 1024, 4096) and (not b_transposed or M >= 3)
    if half_inputs and 1 <= M <= 8 and (split_512 or split_1024):
        splits = 2 if split_1024 and b_transposed else 4
        block_k = 64 if split_1024 and not b_transposed else 128
        partial = torch.empty(
            (batch, splits, M, N), device=A.device, dtype=torch.float32
        )
        with torch_device_fn.device(A.device):
            _bmm_small_m_split_k_kernel[(N // 32, splits, batch)](
                A,
                B,
                partial,
                M,
                N,
                K,
                b_transposed,
                splits,
                32,
                32,
                block_k,
                num_warps=4,
                num_stages=2,
            )
            _bmm_small_m_split_k_reduce[(triton.cdiv(M * N, 128), batch)](
                partial, out, M * N, splits, 128, num_warps=4
            )
        return out

    if half_inputs and 1 <= M <= 8 and (batch, N, K) == (4, 3584, 18944):
        with torch_device_fn.device(A.device):
            _bmm_small_m_split_k_kernel[(N // 64, 1, batch)](
                A,
                B,
                out,
                M,
                N,
                K,
                b_transposed,
                1,
                32,
                64,
                128,
                num_warps=4,
                num_stages=2,
            )
        return out

    if (
        half_inputs
        and not b_transposed
        and (N, K) == (512, 3584)
        and (M == 2 or (batch == 4 and M == 1))
    ):
        block_n, block_k = (4 if M == 1 else 8), 256
        with torch_device_fn.device(A.device):
            _bmm_nn_small_m_kernel[(N // block_n, M, batch)](
                A, B, out, M, N, K, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=4
            )
        return out

    if (
        b_transposed
        and half_inputs
        and 1 <= M <= 4
        and 128 <= N <= 1024
        and 1024 <= K <= 8192
    ):
        block_n = 16 if (M, N, K) == (2, 1024, 4096) else 8
        with torch_device_fn.device(A.device):
            _bmm_nt_small_m_kernel[(triton.cdiv(N, block_n), M, batch)](
                A, B, out, M, N, K, BLOCK_N=block_n, BLOCK_K=256, num_warps=4
            )
        return out

    grid_fn = lambda meta: (
        triton.cdiv(meta["M"], meta["TILE_M"])
        * triton.cdiv(meta["N"], meta["TILE_N"])
        * batch,
    )
    with torch_device_fn.device(A.device):
        bmm_kernel[grid_fn](
            A,
            B,
            out,
            M,
            N,
            K,
            B_TRANSPOSED=b_transposed,
            IS_FP64=A.dtype == torch.float64,
        )
    return out


def _prune_bmm_sqmma_configs(configs, named_args, **kwargs):
    m, n, k = named_args["M"], named_args["N"], named_args["K"]
    b_transposed = kwargs.get("B_TRANSPOSED", named_args.get("B_TRANSPOSED", False))
    narrow_output = (m, n, k) in {
        (98, 512, 3584),
        (98, 1024, 4096),
        (256, 512, 3584),
    }
    return [
        config
        for config in configs
        if (narrow_output or config not in _SQMMA_NARROW_CONFIGS)
        and (
            config.kwargs["BLOCK_SIZE_N"] != 256
            or (
                n % 256 == 0
                and k % config.kwargs["BLOCK_SIZE_K"] == 0
                and (config.num_stages != 2 or (b_transposed and k >= 16384))
            )
        )
    ]


@libentry()
@libtuner(
    configs=[
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_M": 8,
            },
            num_stages=1,
            num_warps=4,
            pre_hook=bmm_sqmma_descriptor_pre_hook,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_M": 8,
            },
            num_stages=1,
            num_warps=4,
            pre_hook=bmm_sqmma_descriptor_pre_hook,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_M": 8,
            },
            num_stages=1,
            num_warps=4,
            pre_hook=bmm_sqmma_descriptor_pre_hook,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_M": 4,
            },
            num_stages=1,
            num_warps=4,
            pre_hook=bmm_sqmma_descriptor_pre_hook,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_M": 8,
            },
            num_stages=1,
            num_warps=4,
            pre_hook=bmm_sqmma_descriptor_pre_hook,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 256,
                "GROUP_M": 8,
            },
            num_stages=1,
            num_warps=4,
            pre_hook=bmm_sqmma_descriptor_pre_hook,
        ),
        *_SQMMA_NARROW_CONFIGS,
        *[
            triton.Config(
                {
                    "BLOCK_SIZE_M": 128,
                    "BLOCK_SIZE_N": 256,
                    "BLOCK_SIZE_K": block_k,
                    "GROUP_M": group_m,
                },
                num_stages=num_stages,
                num_warps=4,
                pre_hook=bmm_sqmma_descriptor_pre_hook,
            )
            for block_k, num_stages, group_m in (
                (64, 1, 8),
                (64, 1, 4),
                (64, 2, 4),
                (64, 2, 2),
                (32, 3, 8),
                (32, 3, 2),
                (32, 3, 4),
            )
        ],
    ],
    key=["M", "N", "K", "B_TRANSPOSED"],
    strategy=["default", "default", "default", "default"],
    prune_configs_by={"early_config_prune": _prune_bmm_sqmma_configs},
    warmup=5,
    rep=5,
    flagtune_op_name="bmm",
    flagtune_expand_op_name="bmm_sqmma",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
    flagtune_pre_hook=bmm_sqmma_descriptor_pre_hook,
)
@triton.jit
def bmm_sqmma_kernel(
    a_desc,
    b_desc,
    c_desc,
    c_ptr,
    batch,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NEEDS_M_MASK: tl.constexpr,
    B_TRANSPOSED: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    batch_index = tl.program_id(axis=1)
    grid_m = tl.cdiv(M, BLOCK_SIZE_M)
    grid_n = tl.cdiv(N, BLOCK_SIZE_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size
    # When M is not a multiple of BLOCK_SIZE_M the last tile of every batch
    # would run BLOCK_SIZE_M rows past its own slice.  The A/C descriptors are
    # flattened to (batch * M, .), so those rows belong to the *next* batch:
    # the load would mix in the next matrix and the store would overwrite its
    # first rows (and read/write past the buffer for the final batch).  Clamp
    # the tile start into the batch instead, so the edge tile overlaps the
    # previous one; the redundant rows recompute the exact same dot products,
    # which keeps the result correct for every M >= BLOCK_SIZE_M.
    offs_m = tl.minimum(pid_m * BLOCK_SIZE_M, tl.maximum(M - BLOCK_SIZE_M, 0))
    offs_am = (offs_m + batch_index * M).to(tl.int32)
    offs_bn = (pid_n * BLOCK_SIZE_N).to(tl.int32)
    offs_ak = 0
    offs_ak = offs_ak.to(tl.int32)
    if B_TRANSPOSED:
        offs_b_batch_n = (batch_index * N + offs_bn).to(tl.int32)
    else:
        offs_bk = (batch_index * K).to(tl.int32)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load_tensor_descriptor(a_desc, [offs_am, offs_ak])
        if B_TRANSPOSED:
            b = tl.load_tensor_descriptor(b_desc, [offs_b_batch_n, offs_ak]).T
        else:
            b = tl.load_tensor_descriptor(b_desc, [offs_bk, offs_bn])
            offs_bk += BLOCK_SIZE_K
        accumulator = tl.dot(a, b, acc=accumulator)
        offs_ak += BLOCK_SIZE_K
    if NEEDS_M_MASK and M < BLOCK_SIZE_M:
        # M is smaller than a single tile, so no clamped window of BLOCK_SIZE_M
        # rows fits inside the batch and the tile above still reaches into the
        # next matrix.  Those extra rows only exist to fill the tile, so keep
        # the loads as they are and mask the store down to the live rows rather
        # than writing them past the end of the batch.
        offs_cm = (batch_index * M + offs_m + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
        offs_cn = offs_bn + tl.arange(0, BLOCK_SIZE_N)
        mask = (offs_m + tl.arange(0, BLOCK_SIZE_M) < M)[:, None] & (offs_cn < N)[
            None, :
        ]
        tl.store(
            c_ptr + offs_cm[:, None] * N + offs_cn[None, :],
            accumulator.to(c_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.store_tensor_descriptor(
            c_desc, [offs_am, offs_bn], accumulator.to(c_desc.dtype)
        )


def bmm_sqmma(A, B, elem_type, batch, M, N, K, C=None):
    device = A.device
    if C is None:
        C = torch.empty((batch, M, N), dtype=elem_type, device=device)
    c_flat = C.reshape(batch * M, N)
    desc_a = TensorDescriptor.from_tensor(A.reshape(batch * M, K), [1, 1])
    b_transposed = not B.is_contiguous() and _is_batched_transpose(B)
    if b_transposed:
        b_flat = B.transpose(1, 2).view(batch * N, K)
    else:
        b_flat = B.reshape(batch * K, N)
    desc_b = TensorDescriptor.from_tensor(b_flat, [1, 1])
    desc_c = TensorDescriptor.from_tensor(c_flat, [1, 1])
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        batch,
        1,
    )
    bmm_sqmma_kernel[grid](
        desc_a,
        desc_b,
        desc_c,
        c_flat,
        batch,
        M,
        N,
        K,
        NEEDS_M_MASK=M < _SQMMA_MAX_BLOCK_M,
        B_TRANSPOSED=b_transposed,
    )
    return C


@triton.jit
def _ws_bmm_consumer(
    a_reader,
    b_reader,
    c_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    batch_index,
    pid_m,
    pid_n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    trans_b: tl.constexpr,
    unroll: tl.constexpr,
    use_single_pipe: tl.constexpr,
):
    offset_m = pid_m * block_m + tl.arange(0, block_m)
    offset_n = pid_n * block_n + tl.arange(0, block_n)
    mask = (offset_m[:, None] < M) & (offset_n[None, :] < N)
    k_tiles: tl.constexpr = tl.cdiv(K, block_k)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_iter in tl.range(
        0,
        k_tiles,
        num_stages=1,
        loop_unroll_factor=unroll or k_tiles,
    ):
        a_wait = a_reader.wait(k_iter)
        if use_single_pipe:
            b_slot = a_wait.slot.b
        else:
            b_wait = b_reader.wait(k_iter)
            b_slot = b_wait.slot.b
        if trans_b:
            acc = tle.gpu.wgmma(a_wait.slot.a, b_slot, acc, trans_b=True)
        else:
            acc = tle.gpu.wgmma(a_wait.slot.a, b_slot, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
        a_reader.release(k_iter)
        if not use_single_pipe:
            b_reader.release(k_iter)

    c_block_ptr = (
        c_ptr
        + batch_index.to(tl.int64) * (M * N)
        + N * offset_m[:, None]
        + offset_n[None, :]
    )
    tl.store(c_block_ptr, acc.to(c_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ws_bmm_producer(
    a_writer,
    b_writer,
    a_desc,
    b_desc,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    batch_index,
    pid_m,
    pid_n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    trans_b: tl.constexpr,
    unroll: tl.constexpr,
    use_single_pipe: tl.constexpr,
    b_cache_policy: tl.constexpr,
):
    # A/B descriptors are flattened over the batch axis, so the batch index is
    # just an extra row offset on top of the in-batch tile offset.
    offset_m = batch_index * M + pid_m * block_m
    offset_n = pid_n * block_n
    offset_bk = batch_index * K
    k_tiles: tl.constexpr = tl.cdiv(K, block_k)
    cache_policy: tl.constexpr = b_cache_policy if b_cache_policy != 0 else None
    for k_iter in tl.range(
        0,
        k_tiles,
        num_stages=1,
        loop_unroll_factor=unroll or k_tiles,
    ):
        offset_k = k_iter * block_k
        a_slot = a_writer.acquire(k_iter)
        if use_single_pipe:
            b_tile = a_slot.b
        else:
            b_slot = b_writer.acquire(k_iter)
            b_tile = b_slot.b
        tle.gpu.copy(
            a_desc,
            a_slot.a,
            (block_m, block_k),
            (offset_m, offset_k),
        )
        if trans_b:
            tle.gpu.copy(
                b_desc,
                b_tile,
                (block_n, block_k),
                (batch_index * N + offset_n, offset_k),
                cache_policy=cache_policy,
            )
        else:
            tle.gpu.copy(
                b_desc,
                b_tile,
                (block_k, block_n),
                (offset_bk + offset_k, offset_n),
                cache_policy=cache_policy,
            )
        a_writer.commit(k_iter)
        if not use_single_pipe:
            b_writer.commit(k_iter)


@triton.jit
def bmm_sqmma_ws_kernel(
    a_desc,
    b_desc,
    c_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    trans_b: tl.constexpr,
    unroll: tl.constexpr,
    use_single_pipe: tl.constexpr,
    panel_width: tl.constexpr,
    pipeline_stages: tl.constexpr,
    full_panel: tl.constexpr,
    tile_order: tl.constexpr = "default",
    b_cache_policy: tl.constexpr = 0,
):
    if tile_order == "default":
        raw_bx = tl.program_id(axis=0)
        raw_by = tl.program_id(axis=1)
        batch_index = tl.program_id(axis=2)
        grid_x = tl.num_programs(axis=0)
        grid_y = tl.num_programs(axis=1)
        block_idx = raw_bx + raw_by * grid_x
        pid_n, pid_m = _ws_rasterization_2d_column(
            block_idx,
            grid_x,
            grid_y,
            panel_width,
            full_panel,
        )
    else:
        n_tiles: tl.constexpr = tl.cdiv(N, block_n)
        tile = tl.program_id(0)
        pid_m = 0
        if tile_order == "batch_interleaved":
            batch_index = tile % 4
            pid_n = tile // 4
        else:
            batch_index = tile // n_tiles
            pid_n = tile % n_tiles
            if tile_order == "batch_xor":
                pid_n = pid_n ^ (batch_index * (n_tiles // 4))

    a_smem = tle.gpu.alloc(
        (pipeline_stages, block_m, block_k),
        dtype=c_ptr.dtype.element_ty,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    b_tile: tl.constexpr = (block_n, block_k) if trans_b else (block_k, block_n)
    b_smem = tle.gpu.alloc(
        (pipeline_stages, b_tile[0], b_tile[1]),
        dtype=c_ptr.dtype.element_ty,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    if use_single_pipe:
        a_pipe = tle.pipe(
            capacity=pipeline_stages, scope="cta", name="bmm_ab", a=a_smem, b=b_smem
        )
        b_reader = 0
        b_writer = 0
    else:
        a_pipe = tle.pipe(capacity=pipeline_stages, scope="cta", name="bmm_a", a=a_smem)
        b_pipe = tle.pipe(capacity=pipeline_stages, scope="cta", name="bmm_b", b=b_smem)
        b_reader = b_pipe.reader()
        b_writer = b_pipe.writer()

    tle.gpu.warp_specialize(
        [
            (
                _ws_bmm_consumer,
                (
                    a_pipe.reader(),
                    b_reader,
                    c_ptr,
                    M,
                    N,
                    K,
                    batch_index,
                    pid_m,
                    pid_n,
                    block_m,
                    block_n,
                    block_k,
                    trans_b,
                    unroll,
                    use_single_pipe,
                ),
            ),
            (
                _ws_bmm_producer,
                (
                    a_pipe.writer(),
                    b_writer,
                    a_desc,
                    b_desc,
                    M,
                    N,
                    K,
                    batch_index,
                    pid_m,
                    pid_n,
                    block_m,
                    block_n,
                    block_k,
                    trans_b,
                    unroll,
                    use_single_pipe,
                    b_cache_policy,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def _use_long_k_ws(a, b, M, N, K):
    return (
        TLE_WS_ON
        and (a.shape[0], M, N) == (8, 1848, 1536)
        and K in _WS_LONG_K_VALUES
        and a.is_contiguous()
        and (b.is_contiguous() or _is_batched_transpose(b))
        and is_sqmma_compatible(a, b, N, K, allow_transposed_b=True)
    )


def _use_square_bmm_ws(a, b, M, N, K):
    return (
        TLE_WS_ON
        and M == N == K
        and (a.shape[0], M) in ((16, 1024), (16, 2048), (2, 4096), (16, 4096))
        and a.is_contiguous()
        and (b.is_contiguous() or _is_batched_transpose(b))
        and is_sqmma_compatible(a, b, N, K, allow_transposed_b=True)
    )


def _use_small_m_bmm_ws(a, b, M, N, K):
    return (
        TLE_WS_ON
        and a.shape[0] == 4
        and M in (2, 3, 4, 8)
        and (N, K) == (512, 3584)
        and a.is_contiguous()
        and (b.is_contiguous() or _is_batched_transpose(b))
        and is_sqmma_compatible(a, b, N, K, allow_transposed_b=True)
    )


def _special_bmm_ws_config(a, b, M, N, K):
    if _use_small_m_bmm_ws(a, b, M, N, K):
        return 32, 32, 128, 4, 2, 4

    if _use_long_k_ws(a, b, M, N, K):
        return 256, 256, 64, 16, 2, 1

    if _use_square_bmm_ws(a, b, M, N, K):
        panel_width = 4 if a.shape[0] == 16 and M == 4096 else 2
        return 256, 256, 64, 16, panel_width, 0

    if (
        not TLE_WS_ON
        or a.shape[0] != 4
        or M not in (8, 98, 256, 8192)
        or (N, K) not in _WS_BATCH4_NK
        or not a.is_contiguous()
        or not (b.is_contiguous() or _is_batched_transpose(b))
        or not is_sqmma_compatible(a, b, N, K, allow_transposed_b=True)
    ):
        return None

    if M == 8:
        return (32, 64, 128, 4, 4, 4) if (N, K) == (3584, 3584) else None
    if M == 98:
        if (N, K) == (512, 3584):
            return 128, 64, 128, 8, 2, 0 if b.is_contiguous() else 4
        if N == 128256 and a.dtype == torch.bfloat16 and not b.is_contiguous():
            return 128, 128, 64, 8, 4, 0
        if N in (6144, 14336, 37888):
            return 128, 128, 64, 8, 4, 0
        return None

    if M == 8192:
        if b.is_contiguous() and K <= _WS_MAX_K:
            return None
        if N in (512, 14336, 18944):
            return 256, 256, 64, 16, 2, 4
        return 256, 256, 64, 16, 4, 8

    if (N, K) == (152064, 3584):
        block_k = 32 if b.is_contiguous() else 64
        return 256, 256, block_k, 16, 2, 4

    if N == 512:
        return 128, 128, 64, 8, 1, 28 if b.is_contiguous() else 14
    if N in (6144, 14336, 128256) or (N, K) == (3584, 18944):
        return 256, 256, 64, 16, 4, 4
    return 128, 256, 64, 8, 2, 1


def is_bmm_ws_compatible(a, b, M, N, K):
    """Check TLE support and whether the launch can use warp specialization."""
    if _special_bmm_ws_config(a, b, M, N, K) is not None:
        return True
    batch = a.shape[0]
    output_tiles = triton.cdiv(M, _WS_BLOCK_M) * triton.cdiv(N, _WS_BLOCK_N) * batch
    return (
        TLE_WS_ON
        and M >= 2 * _WS_BLOCK_M
        and N >= 2 * _WS_BLOCK_N
        and is_sqmma_compatible(a, b, N, K)
        and _WS_MIN_K <= K <= _WS_MAX_K
        and output_tiles >= _WS_MIN_OUTPUT_TILES
    )


def bmm_sqmma_ws(A, B, batch, M, N, K, C=None, *, config=None):
    logger.debug("GEMS_MTHREADS BMM_SQMMA_WS")
    device = A.device
    config = config or _special_bmm_ws_config(A, B, M, N, K)
    has_special_config = config is not None
    trans_b = has_special_config and not B.is_contiguous()
    if config is None:
        config = (
            _WS_BLOCK_M,
            _WS_BLOCK_N,
            _WS_BLOCK_K,
            _WS_NUM_WARPS,
            _WS_PANEL_WIDTH,
            0,
        )
    block_m, block_n, block_k, num_warps, panel_width, unroll = config
    if (
        C is not None
        and trans_b
        and A.dtype == torch.bfloat16
        and (batch, M, N, K) == (4, 8192, 128256, 4096)
    ):
        panel_width, unroll = 2, 4
    elif (
        C is not None
        and trans_b
        and A.dtype == torch.bfloat16
        and (batch, M, N, K) == (4, 8192, 152064, 3584)
    ):
        panel_width = 2
    tile_order = "default"
    stages = 4 if has_special_config and M == 256 and N == 512 else _WS_STAGES
    direct_descriptors = False
    max_registers = None
    if has_special_config and (batch, N, K) == (4, 512, 3584):
        if M == 98 and trans_b and A.dtype == torch.bfloat16:
            unroll = 14
            tile_order = "batch_major"
            max_registers = 48
            direct_descriptors = True
        elif M == 3 and not trans_b and A.dtype == torch.float16:
            stages = 2
            tile_order = "batch_major"
            direct_descriptors = True
        elif M == 4 and trans_b and A.dtype == torch.bfloat16:
            unroll = 14
            tile_order = "batch_major"
            direct_descriptors = True
        elif M == 98 and (not trans_b or A.dtype == torch.float16):
            unroll = 4
            tile_order = (
                "batch_xor"
                if not trans_b and A.dtype == torch.float16
                else "batch_major"
            )
        elif M == 4 and not trans_b and A.dtype == torch.float16:
            block_n = 64
            tile_order = "batch_interleaved"
    if not A.is_contiguous():
        A = A.contiguous()
    if not trans_b and not B.is_contiguous():
        B = B.contiguous()
    assert A.dtype == B.dtype, "Mat A and Mat B should have the same dtype"
    if C is None:
        C = torch.empty((batch, M, N), dtype=A.dtype, device=device)
    # The SQMMA consumer stores straight into a row-major buffer, so C must be
    # allocated at the *operand* dtype: bmm_sqmma used to round-trip bf16
    # through an fp16 scratch buffer, which silently downcast the output dtype.
    if direct_descriptors:
        desc_a = TensorDescriptor(A, [batch * M, K], [K, 1], [block_m, block_k])
        desc_b = TensorDescriptor(
            B,
            [batch * N, K] if trans_b else [batch * K, N],
            [K, 1] if trans_b else [N, 1],
            [block_n, block_k] if trans_b else [block_k, block_n],
        )
    else:
        desc_a = TensorDescriptor.from_tensor(
            A.reshape(batch * M, K), [block_m, block_k]
        )
        if trans_b:
            desc_b = TensorDescriptor.from_tensor(
                B.transpose(1, 2).view(batch * N, K), [block_n, block_k]
            )
        else:
            desc_b = TensorDescriptor.from_tensor(
                B.reshape(batch * K, N), [block_k, block_n]
            )
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m), batch)
    wide_rhs = (batch, M, N, K) == (4, 256, 152064, 3584)
    narrow_panel = (
        trans_b
        and A.dtype == torch.bfloat16
        and (batch, M, N, K) == (4, 256, 4096, 14336)
    )
    if narrow_panel:
        panel_width = 1
    if wide_rhs and trans_b:
        stages = 2
    single_pipe = (
        narrow_panel
        or tile_order != "default"
        or (has_special_config and M == 256 and N == 512 and not trans_b)
        or (has_special_config and M == 98 and N != 512)
        or _use_small_m_bmm_ws(A, B, M, N, K)
        or (wide_rhs and not trans_b)
    )
    launch_options = {}
    if single_pipe or wide_rhs or (M in (98, 256) and (batch, N, K) == (4, 512, 3584)):
        launch_options = {"enable_backend_opt": True, "disable_max_ilp_scheduler": True}
    if max_registers is not None:
        launch_options["maxnreg"] = max_registers
    if has_special_config and (
        (batch == 8 and M == 1848) or (N == 512 and M in (2, 3, 4, 8, 98, 256))
    ):
        launch_options["b_cache_policy"] = tle.gpu.mthreads.TMECachePolicy(
            inner="normal", outer="persist"
        )
    full_panel = grid[0] % panel_width == 0
    if tile_order != "default":
        grid = (grid[0] * batch,)
    bmm_sqmma_ws_kernel[grid](
        desc_a,
        desc_b,
        C,
        M,
        N,
        K,
        block_m,
        block_n,
        block_k,
        trans_b,
        unroll,
        single_pipe,
        panel_width,
        stages,
        full_panel,
        tile_order,
        num_warps=num_warps,
        num_stages=stages,
        **launch_options,
    )
    return C


def _square_small_path_eligible(a, b, out):
    return (
        (a.shape[0], a.shape[1], b.shape[2], a.shape[2])
        == _SQUARE_DIRECT_BM32_BN32_BK128_SHAPE
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.dtype == b.dtype
        and a.is_contiguous()
        and (b.is_contiguous() or _is_batched_transpose(b))
        and _fast_output_eligible(a, b, out)
    )


def _try_bmm_fast_path(a, b, out=None):
    """Run a specialized path or return ``None`` for vendor BMM."""

    direct_tiled_out = _try_direct_tiled_bmm(a, b, out)
    if direct_tiled_out is not None:
        return direct_tiled_out
    if not _BMM_TLE_ON:
        return None

    if _square_small_path_eligible(a, b, out):
        return bmm_bm32_bn32_bk128_tiled_ieee_out(a, b, _new_fast_output(a, b, out))
    if _square_fp32_path_eligible(a, b, out):
        out = _new_fast_output(a, b, out)
        return square_kernels.bmm_bm64_bn64_bk32_tiled_tf32x3_out(a, b, out)
    if _square_persistent_path_eligible(a, b, out):
        out = _new_fast_output(a, b, out)
        return square_kernels.bmm_bm256_bn256_bk64_s3_batch_persistent_ws_out(a, b, out)
    if _small_m_path_eligible(a, b, out):
        out = _new_fast_output(a, b, out)
        return small_m.bmm_bm64_bn64_bk64_s2_small_m_ws_out(a, b, out)
    if _contiguous_bf16_path_eligible(
        a, b, out, _PERSISTENT_BM256_BN256_BK64_S3_GROUP2_UNROLL2_SHAPE
    ):
        out = _new_fast_output(a, b, out)
        persistent_ws.bmm_bm256_bn256_bk64_s3_persistent_ws_out(
            a[0], b[0], out[0], group_m=2, unroll_k=2
        )
        return out
    if _contiguous_bf16_path_eligible(
        a, b, out, _PERSISTENT_BM256_BN256_BK64_S3_GROUP4_UNROLL1_SHAPE
    ):
        out = _new_fast_output(a, b, out)
        persistent_ws.bmm_bm256_bn256_bk64_s3_persistent_ws_out(
            a[0], b[0], out[0], group_m=4, unroll_k=1
        )
        return out
    if _contiguous_bf16_path_eligible(
        a, b, out, _EXPLICIT_BARRIER_BM256_BN256_BK64_S2_COOP_M4_SHAPE
    ):
        out = _new_fast_output(a, b, out)
        return explicit_barrier_ws.bmm_bm256_bn256_bk64_s2_coop_m4_out(a, b, out)
    if _contiguous_bf16_path_eligible(
        a, b, out, _SPLIT_M_BM384_BN256_BK32_S3_COOP_M2_SHAPE
    ):
        out = _new_fast_output(a, b, out)
        cooperative_split_m.bmm_bm384_bn256_bk32_s3_coop_m2_out(a[0], b[0], out[0])
        return out
    if _contiguous_bf16_path_eligible(
        a, b, out, _SPMC_BM256_BN320_BK64_S2_COOP_N2_SHAPE
    ):
        out = _new_fast_output(a, b, out)
        cooperative_split_n_spmc.bmm_bm256_bn320_bk64_s2_coop_n2_spmc_out(
            a[0], b[0], out[0]
        )
        return out
    return None


@triton.jit
def _pack_bmm_rhs_kernel(
    src, dst, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(2) * K * N
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tile = tl.load(src + offset + n[:, None] * K + k[None, :])
    tl.store(dst + offset + k[:, None] * N + n[None, :], tl.trans(tile))


def _maybe_pack_bmm_rhs(a, b, batch, M, N, K):
    block = 64
    if (
        TLE_WS_ON
        and (batch, M, N, K) in _BMM_PACK_NT_SHAPES
        and K % block == 0
        and N % block == 0
        and b.shape == (batch, K, N)
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.is_contiguous()
        and not b.is_contiguous()
        and _is_batched_transpose(b)
    ):
        try:
            packed = torch.empty(b.shape, dtype=b.dtype, device=b.device)
            grid = (K // block, N // block, batch)
            with torch_device_fn.device(b.device):
                _pack_bmm_rhs_kernel[grid](b, packed, K, N, block)
            return packed
        except torch.OutOfMemoryError:
            return b
    return b


@matrix_contract(3, out=True, contiguous_out=True, handle_empty=False)
def bmm_out(a, b, out):
    logger.debug("GEMS_MTHREADS BMM_OUT")
    batch, M, K = a.shape
    batch_b, K_b, N = b.shape
    assert batch == batch_b, "Batch dim mismatch"
    assert K == K_b, "K dim mismatch"
    assert (
        out.shape == (batch, M, N) and out.dtype == a.dtype
    ), "Incompatible output shape or dtype for bmm.out"
    if out.numel() == 0:
        return out
    if K == 0:
        return _zero_bmm_output(out)
    b = _maybe_pack_bmm_rhs(a, b, batch, M, N, K)
    config = _special_bmm_ws_config(a, b, M, N, K)
    if config is not None:
        with torch_device_fn.device(a.device):
            return bmm_sqmma_ws(a, b, batch, M, N, K, C=out, config=config)
    fast_out = _try_bmm_fast_path(a, b, out)
    if fast_out is not None:
        return fast_out
    # All three specialized kernels store straight into a row-major buffer of
    # the operand dtype, so a contiguous `out` can be the destination itself
    # instead of paying for a temporary result plus a full-tensor copy.
    if out.is_contiguous():
        with torch_device_fn.device(a.device):
            if is_bmm_ws_compatible(a, b, M, N, K):
                return bmm_sqmma_ws(a, b, batch, M, N, K, C=out)
            if _can_use_descriptor_sqmma(a, b, M, N, K):
                return bmm_sqmma(a, b, a.dtype, batch, M, N, K, C=out)
            return bmm_fma(a, b, C=out)
    out.copy_(_bmm_forward(a, b))
    return out


@triton.jit
def _bmm_direct_tiled_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    B_TRANSPOSED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    group_width = GROUP_M * grid_n
    group_id = pid // group_width
    first_m = group_id * GROUP_M
    group_size = tl.minimum(grid_m - first_m, GROUP_M)
    pid_in_group = pid % group_width
    pid_m = first_m + pid_in_group % group_size
    pid_n = pid_in_group // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
    stride_bk: tl.constexpr = 1 if B_TRANSPOSED else N
    stride_bn: tl.constexpr = K if B_TRANSPOSED else 1
    b_ptrs = (
        b_ptr
        + pid_b * K * N
        + offs_k[:, None] * stride_bk
        + offs_n[None, :] * stride_bn
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc=acc, input_precision=INPUT_PRECISION)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * stride_bk

    out_ptrs = out_ptr + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


def bmm_bm32_bn32_bk128_tiled_ieee_out(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    block_m = 32
    block_n = 32
    grid = (triton.cdiv(384, block_m) * triton.cdiv(384, block_n), 2)
    with torch_device_fn.device(a.device):
        _bmm_direct_tiled_kernel[grid](
            a,
            b,
            out,
            M=384,
            N=384,
            K=384,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=128,
            GROUP_M=1,
            INPUT_PRECISION="ieee",
            B_TRANSPOSED=not b.is_contiguous(),
            num_warps=4,
            num_stages=1,
            enable_backend_opt=True,
        )
    return out
