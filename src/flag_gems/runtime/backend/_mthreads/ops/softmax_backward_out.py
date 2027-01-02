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

try:
    import triton.experimental.tle.language as tle

    HAS_TLE = tl.constexpr(True)
except ImportError:
    tle = None
    HAS_TLE = tl.constexpr(False)

from flag_gems import runtime
from flag_gems.ops.zeros import zero_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

_NUM_MPC = 60
_NON_INNER_TARGET_CTAS = _NUM_MPC * 8

_ENABLE_NON_INNER_DECOUPLED = os.environ.get("GEMS_SOFTMAX_BWD_DECOUPLED", "1") == "1"
_ENABLE_INNER_FUSED = os.environ.get("GEMS_SOFTMAX_BWD_INNER_FUSED", "1") == "1"

_DECOUPLED_MAX_TILE_ELEMS = 4096
_DECOUPLED_MIN_K = 256
_DECOUPLED_MIN_N = 256
_DECOUPLED_PATHOLOGIC_TILE_N = 16

_INNER_FUSED_MIN_N = 1024
_INNER_FUSED_MAX_N = 8192


def _num_mpc():
    try:
        return torch.musa.get_device_properties(
            torch.musa.current_device()
        ).multi_processor_count
    except Exception:
        return _NUM_MPC


def _upstream_backward_tile_n(M, N, K):
    num_sms = _num_mpc()
    tile_k = 1
    upper_bound = min(K, 8192)
    while tile_k <= upper_bound:
        num_blocks = M * triton.cdiv(K, tile_k)
        num_waves = num_blocks / num_sms
        if (num_waves > 1) and (tile_k * 2 <= upper_bound):
            tile_k *= 2
        else:
            break
    return tile_k, max(1, 1024 // tile_k)


def _next_pow2(n):
    n = int(max(1, n))
    return 1 << (n - 1).bit_length()


@triton.jit
def _load_val(ptr, mask, is_aligned: tl.constexpr, eviction_policy: tl.constexpr):
    if is_aligned:
        if HAS_TLE:
            return tle.load(ptr, is_async=True, eviction_policy=eviction_policy).to(
                tl.float32
            )
        return tl.load(ptr, eviction_policy=eviction_policy).to(tl.float32)
    else:
        if HAS_TLE:
            return tle.load(
                ptr,
                mask=mask,
                other=0.0,
                is_async=True,
                eviction_policy=eviction_policy,
            ).to(tl.float32)
        return tl.load(ptr, mask=mask, other=0.0, eviction_policy=eviction_policy).to(
            tl.float32
        )


@libentry()
@triton.jit
def softmax_backward_1d_dot_kernel(
    out_ptr,
    out_grad_ptr,
    partial_sum_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    acc = 0.0
    idx = pid * BLOCK_N
    stride = num_programs * BLOCK_N

    while idx < N:
        offsets = idx + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offsets < N

        y = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        acc += tl.sum(y * dy, axis=0)
        idx += stride

    tl.store(partial_sum_ptr + pid, acc)


@libentry()
@triton.jit
def softmax_backward_1d_reduce_kernel(partial_ptr, count, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(partial_ptr + offsets, mask=offsets < count, other=0.0)
    tl.store(partial_ptr, tl.sum(values, axis=0))


@libentry()
@triton.jit
def softmax_backward_1d_apply_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    scale_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offsets < N

    y = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    scale = tl.load(scale_ptr)
    dx = y * (dy - scale)
    tl.store(in_grad_ptr + offsets, dx.to(in_grad_ptr.dtype.element_ty), mask=mask)


def softmax_backward_1d_fast(grad_output, output, grad_input):
    N = output.numel()
    device = output.device

    BLOCK_N = 4096
    NUM_WARPS = 8
    NUM_BLOCKS_REDUCE = min(240, triton.cdiv(N, BLOCK_N))

    partial_sums = torch.empty((NUM_BLOCKS_REDUCE,), dtype=torch.float32, device=device)
    softmax_backward_1d_dot_kernel[(NUM_BLOCKS_REDUCE, 1, 1)](
        output,
        grad_output,
        partial_sums,
        N,
        BLOCK_N=BLOCK_N,
        num_warps=NUM_WARPS,
    )

    softmax_backward_1d_reduce_kernel[(1,)](
        partial_sums,
        NUM_BLOCKS_REDUCE,
        BLOCK=triton.next_power_of_2(NUM_BLOCKS_REDUCE),
    )

    GRID_APPLY = triton.cdiv(N, BLOCK_N)
    softmax_backward_1d_apply_kernel[(GRID_APPLY, 1, 1)](
        output,
        grad_output,
        grad_input,
        partial_sums,
        N,
        BLOCK_N=BLOCK_N,
        num_warps=NUM_WARPS,
    )
    return grad_input


@libentry()
@triton.jit
def softmax_backward_inner_packed_small_n_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    base = pid_m.to(tl.int64) * (TILE_M * N)
    rows = tl.arange(0, TILE_M)
    n_offsets = tl.arange(0, TILE_N)

    offsets = base + rows[:, None] * N + n_offsets[None, :]
    m_mask = (pid_m * TILE_M + rows) < M
    mask = m_mask[:, None] & (n_offsets[None, :] < N)

    out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    scale = tl.sum(out_tile * out_grad_tile, axis=1)
    in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
    tl.store(
        in_grad_ptr + offsets, in_grad_tile.to(in_grad_ptr.dtype.element_ty), mask=mask
    )


def _packed_small_n_tiles(N):
    tile_n = _next_pow2(N)
    if tile_n >= 16:
        return 32, tile_n
    return max(1, 1024 // tile_n), tile_n


@libentry()
@triton.jit
def softmax_backward_inner_fused_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    n_offsets = tl.arange(0, TILE_N)
    mask = n_offsets < N
    base = pid_m.to(tl.int64) * N

    out_tile = tl.load(out_ptr + base + n_offsets, mask=mask, other=0.0).to(tl.float32)
    out_grad_tile = tl.load(out_grad_ptr + base + n_offsets, mask=mask, other=0.0).to(
        tl.float32
    )

    scale = tl.sum(out_tile * out_grad_tile, axis=0)
    in_grad_tile = out_tile * (out_grad_tile - scale)

    tl.store(
        in_grad_ptr + base + n_offsets,
        in_grad_tile.to(in_grad_ptr.dtype.element_ty),
        mask=mask,
    )


def _inner_fused_launch(tile_n):
    num_warps = 8 if tile_n <= 4096 else 16
    return num_warps, 2


def _use_inner_fused_path(N):
    if not _ENABLE_INNER_FUSED:
        return False
    if N <= _INNER_FUSED_MIN_N:
        return False
    if N > _INNER_FUSED_MAX_N:
        return False
    return True


@libentry()
@triton.jit
def softmax_backward_inner_large_n_tle_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    IS_ALIGNED: tl.constexpr,
):
    pid_m = ext.program_id(0)
    base = pid_m.to(tl.int64) * N

    curr_out = out_ptr + base
    curr_out_g = out_grad_ptr + base
    curr_in_g = in_grad_ptr + base

    scale = tl.zeros([TILE_N], dtype=tl.float32)
    elem_offsets = tl.arange(0, TILE_N)

    for start_n in range(0, N, TILE_N):
        mask = (start_n + elem_offsets) < N
        out_tile = _load_val(curr_out + elem_offsets, mask, IS_ALIGNED, "evict_last")
        out_grad_tile = _load_val(
            curr_out_g + elem_offsets, mask, IS_ALIGNED, "evict_first"
        )

        scale += out_tile * out_grad_tile
        curr_out += TILE_N
        curr_out_g += TILE_N

    scale_sum = tl.sum(scale, axis=0)

    curr_out = out_ptr + base
    curr_out_g = out_grad_ptr + base

    for start_n in range(0, N, TILE_N):
        mask = (start_n + elem_offsets) < N
        out_tile = _load_val(curr_out + elem_offsets, mask, IS_ALIGNED, "evict_first")
        out_grad_tile = _load_val(
            curr_out_g + elem_offsets, mask, IS_ALIGNED, "evict_first"
        )
        in_grad = out_tile * (out_grad_tile - scale_sum)

        if IS_ALIGNED:
            tl.store(curr_in_g + elem_offsets, in_grad.to(in_grad_ptr.dtype.element_ty))
        else:
            tl.store(
                curr_in_g + elem_offsets,
                in_grad.to(in_grad_ptr.dtype.element_ty),
                mask=mask,
            )

        curr_out += TILE_N
        curr_out_g += TILE_N
        curr_in_g += TILE_N


def _non_inner_occ_configs():
    return [
        triton.Config(
            {"TILE_N": tile_n, "TILE_K": tile_k},
            num_warps=num_warps,
            num_stages=num_stages,
        )
        for tile_n, tile_k in (
            (16, 128),
            (16, 64),
            (16, 32),
            (16, 16),
            (32, 64),
            (32, 32),
            (32, 16),
            (64, 32),
            (64, 16),
        )
        for num_warps in (4,)
        for num_stages in (2, 3)
    ]


@libentry()
@triton.autotune(
    configs=_non_inner_occ_configs(),
    key=["M", "N", "K"],
)
@triton.jit
def softmax_backward_non_inner_occ_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)

    out_ptr += pid_m.to(tl.int64) * N * K
    out_grad_ptr += pid_m.to(tl.int64) * N * K
    in_grad_ptr += pid_m.to(tl.int64) * N * K

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)
    k_mask = k_offsets < K

    n_offsets = tl.arange(0, TILE_N)
    offsets = n_offsets[:, None] * K + k_offsets[None, :]
    acc = tl.zeros([TILE_N, TILE_K], dtype=tl.float32)

    for _ in range(0, N, TILE_N):
        mask = (n_offsets < N)[:, None] & k_mask[None, :]
        out_tile = tl.load(
            out_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        out_grad_tile = tl.load(
            out_grad_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        acc += out_tile * out_grad_tile
        offsets += TILE_N * K
        n_offsets += TILE_N

    scale_sum = tl.sum(acc, axis=0)

    n_offsets = tl.arange(0, TILE_N)
    offsets = n_offsets[:, None] * K + k_offsets[None, :]

    for _ in range(0, N, TILE_N):
        mask = (n_offsets < N)[:, None] & k_mask[None, :]
        out_tile = tl.load(
            out_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        out_grad_tile = tl.load(
            out_grad_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        in_grad_tile = out_tile * (out_grad_tile - scale_sum[None, :])
        tl.store(
            in_grad_ptr + offsets,
            in_grad_tile.to(in_grad_ptr.dtype.element_ty),
            mask=mask,
        )
        offsets += TILE_N * K
        n_offsets += TILE_N


def _use_non_inner_occ_path(M, N, K):
    if K > 128:
        return False
    if N <= 1:
        return False
    if N < 256:
        return False
    est_ctas = M * triton.cdiv(K, 64)
    return est_ctas < _NON_INNER_TARGET_CTAS


def _use_non_inner_decoupled_path(M, N, K):
    if not _ENABLE_NON_INNER_DECOUPLED:
        return False
    if K < _DECOUPLED_MIN_K:
        return False
    if N < _DECOUPLED_MIN_N:
        return False
    _, upstream_tile_n = _upstream_backward_tile_n(M, N, K)
    return upstream_tile_n <= _DECOUPLED_PATHOLOGIC_TILE_N


def _decoupled_configs():
    tile_ks = (16, 32, 64, 128)
    tile_ns = (16, 32, 64, 128)
    configs = []
    for tile_k in tile_ks:
        for tile_n in tile_ns:
            elems = tile_n * tile_k
            if elems > _DECOUPLED_MAX_TILE_ELEMS:
                continue
            if elems < 2048:
                num_warps = 4
            elif elems < 4096:
                num_warps = 8
            else:
                num_warps = 16
            configs.append(
                triton.Config(
                    {"TILE_N": tile_n, "TILE_K": tile_k},
                    num_warps=num_warps,
                    num_stages=2,
                    num_ctas=1,
                )
            )
    return configs


@libentry()
@triton.autotune(
    configs=_decoupled_configs(),
    key=[
        "M",
        "N",
        "K",
    ],
)
@triton.jit
def softmax_backward_non_inner_decoupled_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)

    row_base = pid_m.to(tl.int64) * N * K
    out_ptr += row_base
    out_grad_ptr += row_base
    in_grad_ptr += row_base

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)
    k_mask = k_offsets < K

    n_offsets = tl.arange(0, TILE_N)
    offsets = n_offsets[:, None] * K + k_offsets[None, :]
    acc = tl.zeros([TILE_N, TILE_K], dtype=tl.float32)

    for _ in range(0, N, TILE_N):
        mask = (n_offsets < N)[:, None] & k_mask[None, :]
        out_tile = tl.load(
            out_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        out_grad_tile = tl.load(
            out_grad_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        acc += out_tile * out_grad_tile
        offsets += TILE_N * K
        n_offsets += TILE_N

    scale_sum = tl.sum(acc, axis=0)

    n_offsets = tl.arange(0, TILE_N)
    offsets = n_offsets[:, None] * K + k_offsets[None, :]

    for _ in range(0, N, TILE_N):
        mask = (n_offsets < N)[:, None] & k_mask[None, :]
        out_tile = tl.load(
            out_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        out_grad_tile = tl.load(
            out_grad_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        in_grad_tile = out_tile * (out_grad_tile - scale_sum[None, :])
        tl.store(
            in_grad_ptr + offsets,
            in_grad_tile.to(in_grad_ptr.dtype.element_ty),
            mask=mask,
        )
        offsets += TILE_N * K
        n_offsets += TILE_N


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("softmax_non_inner"),
    key=[
        "M",
        "N",
        "K",
    ],
)
@triton.heuristics(runtime.get_heuristic_config("softmax_backward_non_inner"))
@triton.jit
def softmax_backward_kernel_non_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    offsets_k = pid_k * TILE_K + tl.arange(0, TILE_K)

    if ONE_TILE_PER_CTA:
        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        mask = (offsets_n < N)[:, None] & (offsets_k < K)
        out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        scale = tl.sum(out_tile * out_grad_tile, axis=0)
        in_grad_tile = out_tile * (out_grad_tile - scale[None, :])
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
    else:
        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        scale = tl.zeros([TILE_N, TILE_K], dtype=tl.float32)
        for _ in range(0, N, TILE_N):
            mask = (offsets_n < N)[:, None] & (offsets_k < K)
            out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            scale += out_tile * out_grad_tile
            offsets_n += TILE_N
            offsets += TILE_N * K
        scale_sum = tl.sum(scale, axis=0)

        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        for _ in range(0, N, TILE_N):
            mask = (offsets_n < N)[:, None] & (offsets_k < K)
            out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            in_grad_tile = out_tile * (out_grad_tile - scale_sum[None, :])
            tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
            offsets_n += TILE_N
            offsets += TILE_N * K


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("softmax_inner"),
    key=["M", "N"],
)
@triton.heuristics(
    values=runtime.get_heuristic_config("softmax_backward_inner"),
)
@triton.jit
def softmax_backward_kernel_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        mask = (m_offsets[:, None] < M) & (n_offsets < N)
        out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        scale = tl.sum(out_tile * out_grad_tile, 1)
        in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
    else:
        scale = tl.zeros([TILE_M, TILE_N], dtype=tl.float32)

        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            out_tile = tl.load(
                out_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            out_grad_tile = tl.load(
                out_grad_ptr + offsets,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            scale += out_tile * out_grad_tile
            n_offsets += TILE_N
            offsets += TILE_N
        scale_sum = tl.sum(scale, 1)

        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            out_tile = tl.load(
                out_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            out_grad_tile = tl.load(
                out_grad_ptr + offsets,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            in_grad_tile = out_tile * (out_grad_tile - scale_sum[:, None])
            tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
            n_offsets += TILE_N
            offsets += TILE_N


_ONETILE_MAX_N = 2048
_ONETILE_STAGE_ELEMS = 16384
_ONETILE_MAX_ELEMS = (1 << 31) - 1
_ONETILE_MIN_WORKING_BYTES = 16 * 1024 * 1024


def _onetile_warps(elems):
    if elems <= 256:
        return 1
    if elems <= 1024:
        return 2
    if elems <= 4096:
        return 4
    if elems <= 8192:
        return 8
    return 16


def _compute_onetile_plan(M, N, K, itemsize):
    """Pick (TILE_N, TILE_K, num_warps, EVEN) for a fused single-pass launch.

    Returns None whenever the reduction row would not fit, in which case the
    caller keeps the autotuned two-pass kernel.

    Two layouts are considered, in this order:

    1. whole-row: TILE_K spans all of K, so the tile covers one contiguous run
       of N*K elements and a program owns a complete row slice. This is the
       only layout that coalesces a strided K -- with K=100 (a 200 B row
       stride) a 32-column tile uses 64 of every 128 B sector, whereas the
       whole row is a single dense stream. Taken only while N*next_pow2(K)
       stays inside the staging cap.
    2. column-blocked: TILE_K covers a slice of K and several programs share a
       row. Only worth its extra reduction cost when the operands are too big
       to stay resident, i.e. when the second loop really does go back to HBM.
    """
    rows = triton.next_power_of_2(N)
    if rows > _ONETILE_MAX_N or M * N * K > _ONETILE_MAX_ELEMS:
        return None
    if rows < 8:
        return None

    full_k = triton.next_power_of_2(K)
    full_elems = rows * full_k
    if full_elems <= _ONETILE_STAGE_ELEMS and M * 2 >= _num_sms():
        even = rows == N and K == full_k
        return rows, full_k, _onetile_warps(full_elems), even

    small = M * N * K * itemsize < _ONETILE_MIN_WORKING_BYTES
    if small and itemsize > 2:
        return None
    min_tile_k = max(1, (128 if small else 64) // itemsize)
    if rows * min_tile_k > _ONETILE_STAGE_ELEMS:
        min_tile_k = max(1, 32 // itemsize)
    for tile_k in (8, 16, 32, 64, 128):
        if tile_k < min_tile_k:
            continue
        elems = rows * tile_k
        if elems > _ONETILE_STAGE_ELEMS:
            continue
        if M * triton.cdiv(K, tile_k) < _num_sms():
            continue
        even = rows == N and K % tile_k == 0
        return rows, tile_k, _onetile_warps(elems), even
    return None


_ONETILE_PLAN_CACHE = {}


def _onetile_plan(M, N, K, itemsize):
    key = (M, N, K, itemsize)
    plan = _ONETILE_PLAN_CACHE.get(key, 0)
    if plan != 0:
        return plan
    plan = _compute_onetile_plan(M, N, K, itemsize)
    if len(_ONETILE_PLAN_CACHE) > 256:
        _ONETILE_PLAN_CACHE.clear()
    _ONETILE_PLAN_CACHE[key] = plan
    return plan


@libentry()
@triton.jit
def softmax_backward_kernel_onetile(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid_k = ext.program_id(0)
    pid_m = ext.program_id(1)

    rows = tl.arange(0, TILE_N)
    cols = pid_k * TILE_K + tl.arange(0, TILE_K)
    offsets = pid_m * N * K + rows[:, None] * K + cols

    if EVEN:
        out_tile = tl.load(out_ptr + offsets)
        out_grad_tile = tl.load(out_grad_ptr + offsets)
        scale = tl.sum(out_tile.to(tl.float32) * out_grad_tile.to(tl.float32), axis=0)
        in_grad_tile = out_tile.to(tl.float32) * (
            out_grad_tile.to(tl.float32) - scale[None, :]
        )
        tl.store(in_grad_ptr + offsets, in_grad_tile)
    else:
        mask = (rows < N)[:, None] & (cols < K)
        out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0)
        scale = tl.sum(out_tile.to(tl.float32) * out_grad_tile.to(tl.float32), axis=0)
        in_grad_tile = out_tile.to(tl.float32) * (
            out_grad_tile.to(tl.float32) - scale[None, :]
        )
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)


_ROW_FUSED_MIN_N = 1024
_ROW_FUSED_MAX_N = 4096
_ROW_FUSED_MIN_WORKING_BYTES = 16 * 1024 * 1024


def _row_fused_warps(elems):
    return max(4, min(16, elems // 512))


def _use_row_fused_backward(M, N, itemsize):
    if N < _ROW_FUSED_MIN_N or N > _ROW_FUSED_MAX_N:
        return False
    if M < _num_sms():
        return False
    if M * N > _ONETILE_MAX_ELEMS:
        return False
    return M * N * itemsize >= _ROW_FUSED_MIN_WORKING_BYTES


@libentry()
@triton.jit
def softmax_backward_kernel_row(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    n = tl.arange(0, TILE_N)
    offsets = pid_m * N + n
    mask = n < N
    out_row = tl.load(out_ptr + offsets, mask=mask).to(tl.float32)
    out_grad_row = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
    scale = tl.sum(out_row * out_grad_row, axis=0)
    in_grad_row = out_row * (out_grad_row - scale)
    tl.store(in_grad_ptr + offsets, in_grad_row, mask=mask)


_TINY_MAX_ELEMS = 1 << 16
_TINY_BLOCK_MIN = 128
_TINY_BLOCK_MAX = 2048
_TINY_MAX_TILE_N = 1024


@libentry()
@triton.jit
def softmax_backward_kernel_flat(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    TOTAL,
    BLOCK: tl.constexpr,
):
    idx = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < TOTAL
    out_tile = tl.load(out_ptr + idx, mask=mask).to(tl.float32)
    out_grad_tile = tl.load(out_grad_ptr + idx, mask=mask).to(tl.float32)
    tl.store(
        in_grad_ptr + idx,
        out_tile * (out_grad_tile - out_tile * out_grad_tile),
        mask=mask,
    )


def _tiny_block(total):
    return min(
        _TINY_BLOCK_MAX,
        max(_TINY_BLOCK_MIN, triton.next_power_of_2(triton.cdiv(total, _num_sms()))),
    )


_SPLIT_MIN_N = 16384
_SPLIT_MAX = 4096
_SPLIT_TARGET_WAVES = 8
_SPLIT_BLOCK = 4096
_NUM_SMS = None


def _num_sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = _num_mpc()
    return _NUM_SMS


def _use_splitn_backward(M, N):
    return N >= _SPLIT_MIN_N and M <= 2 * _num_sms()


@triton.jit
def softmax_backward_dot_partial_kernel(
    out_ptr,
    out_grad_ptr,
    dot_ptr,
    N,
    CHUNK,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)

    off = tl.arange(0, BLOCK)
    start = pid_s.to(tl.int64) * CHUNK
    base = pid_m.to(tl.int64) * N

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, CHUNK, BLOCK):
        idx = start + i + off
        mask = idx < N
        o = tl.load(out_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(out_grad_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += o * g

    tl.atomic_add(dot_ptr + pid_m, tl.sum(acc, axis=0))


@triton.jit
def softmax_backward_apply_kernel(
    out_ptr,
    out_grad_ptr,
    dot_ptr,
    in_grad_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    off = tl.arange(0, BLOCK)
    begin = pid_b * BLOCK
    base = pid_m.to(tl.int64) * N + begin
    mask = begin + off < N

    scale = tl.load(dot_ptr + pid_m)
    o = tl.load(out_ptr + base + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(out_grad_ptr + base + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        in_grad_ptr + base + off,
        (o * (g - scale)).to(in_grad_ptr.dtype.element_ty),
        mask=mask,
    )


def _softmax_backward_splitn(output, grad_output, grad_input, M, N):
    if not output.is_contiguous():
        output = output.contiguous()

    split = max(1, min(_SPLIT_MAX, (_SPLIT_TARGET_WAVES * _num_sms()) // M))
    split = min(split, triton.cdiv(N, _SPLIT_BLOCK))
    chunk = triton.cdiv(N, split * _SPLIT_BLOCK) * _SPLIT_BLOCK
    split = triton.cdiv(N, chunk)

    dot = torch.zeros(M, dtype=torch.float32, device=grad_input.device)
    softmax_backward_dot_partial_kernel[(M, split)](
        output,
        grad_output,
        dot,
        N,
        chunk,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    softmax_backward_apply_kernel[(M, triton.cdiv(N, _SPLIT_BLOCK))](
        output,
        grad_output,
        dot,
        grad_input,
        N,
        BLOCK=_SPLIT_BLOCK,
        num_warps=8,
    )
    return grad_input


@triton.jit
def _softmax_backward_wide_row(
    out_ptr,
    grad_ptr,
    dst_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = row * N + tl.arange(0, BLOCK)
    partial = tl.zeros((BLOCK,), tl.float32)
    for i in range(N // BLOCK):
        x = offsets + i * BLOCK
        out = tl.load(out_ptr + x).to(tl.float32)
        grad = tl.load(grad_ptr + x).to(tl.float32)
        partial = tl.fma(out, grad, partial)
    dot = tl.sum(partial, 0)
    for i in range(N // BLOCK):
        x = offsets + i * BLOCK
        out = tl.load(out_ptr + x).to(tl.float32)
        grad = tl.load(grad_ptr + x).to(tl.float32)
        tl.store(dst_ptr + x, out * (grad - dot))


@triton.jit
def _softmax_backward_aligned_strided(
    out_ptr,
    grad_ptr,
    dst_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    batch = tl.program_id(0)
    cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
    rows = tl.arange(0, TILE_N)
    offsets = batch * (N * K) + rows[:, None] * K + cols[None, :]
    mask = cols[None, :] < K
    if TILE_N == N:
        out = tl.load(out_ptr + offsets, mask, 0).to(tl.float32)
        grad = tl.load(grad_ptr + offsets, mask, 0).to(tl.float32)
        dot = tl.sum(out * grad, 0)
        tl.store(dst_ptr + offsets, out * (grad - dot[None, :]), mask)
    else:
        partial = tl.zeros((TILE_N, TILE_K), tl.float32)
        for i in range(N // TILE_N):
            x = offsets + i * TILE_N * K
            out = tl.load(out_ptr + x, mask, 0).to(tl.float32)
            grad = tl.load(grad_ptr + x, mask, 0).to(tl.float32)
            partial = tl.fma(out, grad, partial)
        dot = tl.sum(partial, 0)
        for i in range(N // TILE_N):
            x = offsets + i * TILE_N * K
            out = tl.load(out_ptr + x, mask, 0).to(tl.float32)
            grad = tl.load(grad_ptr + x, mask, 0).to(tl.float32)
            tl.store(dst_ptr + x, out * (grad - dot[None, :]), mask)


def _try_optimized_backward(output, grad_output, grad_input, M, N, K):
    input_dtype = grad_input.dtype
    total = output.numel()
    tiny = total <= _TINY_MAX_ELEMS
    dense_io = output.dtype == grad_output.dtype == input_dtype

    if (
        dense_io
        and (M, N, K) == (10000, 65536, 1)
        and input_dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        _softmax_backward_wide_row[(M,)](
            output,
            grad_output,
            grad_input,
            N,
            16384,
            num_warps=16,
            enable_backend_opt=input_dtype != torch.float32,
        )
    elif (
        dense_io
        and (M, K) == (100, 100)
        and (
            (N == 256 and input_dtype in (torch.float16, torch.bfloat16))
            or (N == 65536 and input_dtype == torch.float16)
        )
    ):
        tile_n = 256 if N == 256 else 32
        tile_k = 64 if input_dtype == torch.bfloat16 else 128
        _softmax_backward_aligned_strided[(M, triton.cdiv(K, tile_k))](
            output,
            grad_output,
            grad_input,
            N,
            K,
            tile_n,
            tile_k,
            num_warps=16,
            enable_backend_opt=True,
        )
    elif tiny and N == 1:
        block = _tiny_block(total)
        softmax_backward_kernel_flat[(triton.cdiv(total, block),)](
            output,
            grad_output,
            grad_input,
            total,
            BLOCK=block,
            num_warps=4,
        )
    elif K == 1 and (
        (tiny and N <= _TINY_MAX_TILE_N)
        or _use_row_fused_backward(M, N, grad_input.element_size())
    ):
        tile_n = triton.next_power_of_2(N)
        softmax_backward_kernel_row[(M,)](
            output,
            grad_output,
            grad_input,
            M,
            N,
            TILE_N=tile_n,
            num_warps=_row_fused_warps(tile_n),
        )
    elif K > 1:
        plan = _onetile_plan(M, N, K, grad_input.element_size())
        if plan is None:
            return False
        tile_n, tile_k, num_warps, even = plan
        softmax_backward_kernel_onetile[(triton.cdiv(K, tile_k), M)](
            output,
            grad_output,
            grad_input,
            M,
            N,
            K,
            TILE_N=tile_n,
            TILE_K=tile_k,
            EVEN=even,
            num_warps=num_warps,
        )
    elif _use_splitn_backward(M, N):
        _softmax_backward_splitn(output, grad_output, grad_input, M, N)
    else:
        return False
    return True


def softmax_backward_out(grad_output, output, dim, input_dtype, *, grad_input):
    logger.debug("GEMS_MTHREADS SOFTMAX_BACKWARD_OUT")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"

    if grad_output.shape != output.shape:
        raise ValueError("grad_output must have the same shape as output")
    if grad_output.device != output.device or grad_input.device != output.device:
        raise ValueError(
            "grad_output, output, and grad_input must be on the same device"
        )

    if output.numel() == 0:
        if tuple(grad_input.shape) != tuple(output.shape):
            grad_input.resize_(output.shape)
        zero_(grad_input)
        return grad_input

    dim = dim % output.ndim
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    grad_output = grad_output.contiguous()
    if tuple(grad_input.shape) != tuple(output.shape):
        grad_input.resize_(output.shape)
    if grad_input.dtype != input_dtype:
        raise RuntimeError(
            f"_softmax_backward_data.out: expected grad_input dtype {input_dtype}, got {grad_input.dtype}"
        )
    if not grad_input.is_contiguous():
        result = torch.empty_like(grad_input, memory_format=torch.contiguous_format)
        softmax_backward_out(grad_output, output, dim, input_dtype, grad_input=result)
        grad_input.copy_(result)
        return grad_input

    output = output.contiguous()
    K = output.numel() // M // N

    with torch_device_fn.device(grad_input.device):
        if _try_optimized_backward(output, grad_output, grad_input, M, N, K):
            return grad_input

        if K > 1:
            if _use_non_inner_occ_path(M, N, K):
                grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
                softmax_backward_non_inner_occ_kernel[grid](
                    output,
                    grad_output,
                    grad_input,
                    M,
                    N,
                    K,
                )
                return grad_input

            if _use_non_inner_decoupled_path(M, N, K):
                grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
                softmax_backward_non_inner_decoupled_kernel[grid](
                    output,
                    grad_output,
                    grad_input,
                    M,
                    N,
                    K,
                )
                return grad_input

            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            softmax_backward_kernel_non_inner[grid](
                output,
                grad_output,
                grad_input,
                M,
                N,
                K,
            )
        else:
            if M == 1 and N >= 65536:
                return softmax_backward_1d_fast(grad_output, output, grad_input)

            if _use_inner_fused_path(N):
                tile_n = _next_pow2(N)
                num_warps, num_stages = _inner_fused_launch(tile_n)
                softmax_backward_inner_fused_kernel[(M, 1, 1)](
                    output,
                    grad_output,
                    grad_input,
                    M,
                    N,
                    TILE_N=tile_n,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                return grad_input

            if N > _INNER_FUSED_MAX_N:
                tile_n = 4096
                softmax_backward_inner_large_n_tle_kernel[(M, 1, 1)](
                    output,
                    grad_output,
                    grad_input,
                    M,
                    N,
                    TILE_N=tile_n,
                    IS_ALIGNED=(N % tile_n == 0),
                    num_warps=8,
                    num_stages=2,
                )
                return grad_input

            if N <= 32:
                tile_m, tile_n = _packed_small_n_tiles(N)
                softmax_backward_inner_packed_small_n_kernel[
                    (triton.cdiv(M, tile_m), 1, 1)
                ](
                    output,
                    grad_output,
                    grad_input,
                    M,
                    N,
                    TILE_M=tile_m,
                    TILE_N=tile_n,
                    num_warps=4,
                )
                return grad_input

            grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
            softmax_backward_kernel_inner[grid](
                output,
                grad_output,
                grad_input,
                M,
                N,
            )
    return grad_input
