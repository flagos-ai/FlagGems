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

import contextlib
import logging
import os

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


# The 910B compiler reads the environment; keep compilation and launch aligned.
@contextlib.contextmanager
def _blockified():
    previous = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
    os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
        else:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


_BMM_CONFIGS = runtime.get_tuned_config("bmm")


def _prune_bmm_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    A = args["A"]
    M, N, K = args["M"], args["N"], args["K"]
    batch = args["BATCH"]
    # Keep one balanced tile for small aligned squares with enough programs
    # to occupy the cores; timing noise otherwise selects padded large tiles.
    square_programs = batch * (M // 128) * (N // 128)
    small_square = (
        A.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and M == N == K
        and 256 <= M <= 512
        and M % 128 == 0
        and 16 <= square_programs <= 64
    )
    short_k_fp16 = (
        A.dtype == torch.float16
        and batch == 1
        and 256 <= M <= 512
        and N >= 4096
        and K == 256
    )
    target = None
    if small_square:
        target = (128, 128, 128)
    elif short_k_fp16:
        target = (128, 256, 256)
    elif A.dtype == torch.bfloat16 and batch == 1 and M >= 256 and K >= 256:
        if N >= 4096:
            target = (128, 256, 256)
        elif N >= 1024 and K >= 4096:
            target = (256, 128, 256)
    if target is None:
        return configs

    selected = [
        config
        for config in configs
        if (
            config.kwargs["TILE_M"],
            config.kwargs["TILE_N"],
            config.kwargs["TILE_K"],
        )
        == target
    ]
    return selected or configs


# avoid
@libentry()
@triton.autotune(
    configs=_BMM_CONFIGS,
    key=["M", "N", "K", "BATCH", "DOT_PAD_ONLY_K"],
    prune_configs_by={"early_config_prune": _prune_bmm_configs},
)
@triton.heuristics(_hcu.HEURISTICS_CONFIGS["bmm"])
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    BATCH: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DOT_PAD_ONLY_K: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
):
    # batch offsets
    pid_b = ext.program_id(2)
    A += pid_b * M * K
    B += pid_b * K * N
    O += pid_b * M * N

    pidx = ext.program_id(0)
    pidy = ext.program_id(1)
    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        # reorder CTAs
        gridx = ext.num_programs(0)
        gridy = ext.num_programs(1)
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

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    num_iters = tl.cdiv(K, TILE_K)
    o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for i in range(num_iters):
        if DIVISIBLE_K:
            mask_a = None if DIVISIBLE_M else mask_m[:, None]
            mask_b = None if DIVISIBLE_N else mask_n[None, :]
        else:
            mask_k = offs_k < K - i * TILE_K
            mask_a = (
                mask_k[None, :] if DIVISIBLE_M else mask_m[:, None] & mask_k[None, :]
            )
            mask_b = (
                mask_k[:, None] if DIVISIBLE_N else mask_k[:, None] & mask_n[None, :]
            )
        if DIVISIBLE_K and DIVISIBLE_M:
            a = tl.load(a_ptrs)
        else:
            a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        if DIVISIBLE_K and DIVISIBLE_N:
            b = tl.load(b_ptrs)
        else:
            b = tl.load(b_ptrs, mask=mask_b, other=0.0)

        a_ptrs += TILE_K
        b_ptrs += TILE_K * N

        if DOT_PAD_ONLY_K:
            extension.compile_hint(a, "dot_pad_only_k")
            extension.compile_hint(b, "dot_pad_only_k")
        o += tl.dot(a, b, allow_tf32=False)

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = None
    elif DIVISIBLE_M:
        mask_c = mask_n[None, :]
    elif DIVISIBLE_N:
        mask_c = mask_m[:, None]
    else:
        mask_c = mask_m[:, None] & mask_n[None, :]
    if DIVISIBLE_M and DIVISIBLE_N:
        tl.store(o_ptrs, o)
    else:
        tl.store(o_ptrs, o, mask_c)


def bmm(A, B):
    logger.debug("GEMS_ASCEND BMM")
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    batch, M, K = A.shape
    _, _, N = B.shape
    if batch == 0 or M == 0 or N == 0:
        return torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    if K == 0:
        return torch.zeros((batch, M, N), dtype=A.dtype, device=A.device)

    A = A.contiguous()
    B = B.contiguous()
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    dot_pad_only_k = (
        A.dtype == torch.bfloat16
        and batch == 1
        and M >= 256
        and N >= 128
        and N % 16 == 0
        and K >= 128
    )

    grid_fn = lambda meta: (
        triton.cdiv(meta["M"], meta["TILE_M"]),
        triton.cdiv(meta["N"], meta["TILE_N"]),
        batch,
    )

    with torch_device_fn.device(A.device), _blockified():
        bmm_kernel[grid_fn](
            A,
            B,
            out,
            M,
            N,
            K,
            BATCH=batch,
            DOT_PAD_ONLY_K=dot_pad_only_k,
            enable_auto_blockify=True,
        )
    return out
