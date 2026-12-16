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

_INNER_CONFIGS = [
    triton.Config({"BLOCK_M": 1, "MAX_BLOCK_N": 4096}, num_warps=4),
    triton.Config({"BLOCK_M": 1, "MAX_BLOCK_N": 4096}, num_warps=8),
    triton.Config({"BLOCK_M": 1, "MAX_BLOCK_N": 2048}, num_warps=4),
    triton.Config({"BLOCK_M": 2, "MAX_BLOCK_N": 1024}, num_warps=4),
    triton.Config({"BLOCK_M": 4, "MAX_BLOCK_N": 512}, num_warps=2),
    triton.Config({"BLOCK_M": 8, "MAX_BLOCK_N": 256}, num_warps=4),
]


def heur_block_n(args):
    # MetaX C550 (warp_size=64, max 512 threads): cap BLOCK_M * BLOCK_N <= 4096
    # so per-thread tile elements stay <= 16 (at 4 warps) or <= 8 (at 8 warps),
    # well under the 4096 B hardware private-memory limit while allowing
    # single-pass ONE_TILE execution up to N=4096.
    n_pow2 = max(32, triton.next_power_of_2(args["N"]))
    return min(n_pow2, args["MAX_BLOCK_N"])


def heur_one_tile(args):
    return args["BLOCK_N"] >= args["N"]


def heur_even_n(args):
    return args["N"] % args["BLOCK_N"] == 0


def heur_use_int64_inner(args):
    return (args["M"] * args["N"]) >= (1 << 31)


def heur_tile_k_non_inner(args):
    # MetaX C550 has warp_size=64: TILE_K=128 gives 2 elements (4 B for fp16/bf16)
    # per lane, enabling full 256 B coalesced global memory transactions.
    return min(max(1, triton.next_power_of_2(args["K"])), 128)


def heur_tile_n_non_inner(args):
    max_tile_n = max(16, 4096 // args["TILE_K"])
    n_pow2 = max(16, triton.next_power_of_2(args["N"]))
    return min(n_pow2, max_tile_n)


def heur_one_tile_non_inner(args):
    return args["TILE_N"] >= args["N"]


def heur_even_n_non_inner(args):
    return args["N"] % args["TILE_N"] == 0


def heur_even_k_non_inner(args):
    return args["K"] % args["TILE_K"] == 0


def heur_num_warps_non_inner(args):
    tile_elems = args["TILE_N"] * args["TILE_K"]
    if tile_elems <= 256:
        return 1
    elif tile_elems <= 1024:
        return 4
    else:
        return 8


@libentry()
@triton.heuristics(
    {
        "TILE_K": heur_tile_k_non_inner,
        "TILE_N": heur_tile_n_non_inner,
        "ONE_TILE": heur_one_tile_non_inner,
        "EVEN_N": heur_even_n_non_inner,
        "EVEN_K": heur_even_k_non_inner,
        "num_warps": heur_num_warps_non_inner,
    }
)
@triton.jit
def log_softmax_kernel_non_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = ext.program_id(0).to(tl.int64)
    pid_k = ext.program_id(1).to(tl.int64)
    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K).to(tl.int64)
    k_mask = k_offsets < K
    base_in = input_ptr + pid_m * N * K
    base_out = output_ptr + pid_m * N * K

    if ONE_TILE:
        n_offsets = tl.arange(0, TILE_N).to(tl.int64)
        offsets = n_offsets[:, None] * K + k_offsets[None, :]
        if EVEN_N and EVEN_K:
            inp = tl.load(base_in + offsets).to(tl.float32)
        else:
            mask = (n_offsets[:, None] < N) & k_mask[None, :]
            inp = tl.load(base_in + offsets, mask=mask, other=-float("inf")).to(
                tl.float32
            )
        m = tl.max(inp, axis=0)[None, :]
        row_minus_max = inp - m
        z = tl.sum(tl.exp(row_minus_max), axis=0)[None, :]
        out = row_minus_max - tl.log(z)
        if EVEN_N and EVEN_K:
            tl.store(base_out + offsets, out)
        else:
            mask = (n_offsets[:, None] < N) & k_mask[None, :]
            tl.store(base_out + offsets, out, mask=mask)
    else:
        m_tile = tl.full([TILE_N, TILE_K], value=float("-inf"), dtype=tl.float32)
        z_tile = tl.full([TILE_N, TILE_K], value=0.0, dtype=tl.float32)
        for start_n in range(0, N, TILE_N):
            n_offsets = (start_n + tl.arange(0, TILE_N)).to(tl.int64)
            offsets = n_offsets[:, None] * K + k_offsets[None, :]
            if EVEN_N and EVEN_K:
                inp = tl.load(base_in + offsets).to(tl.float32)
            else:
                mask = (n_offsets[:, None] < N) & k_mask[None, :]
                inp = tl.load(base_in + offsets, mask=mask, other=-float("inf")).to(
                    tl.float32
                )
            new_m = tl.where(inp != inp, inp, tl.maximum(m_tile, inp))
            all_neg_inf = new_m == float("-inf")
            z_tile = tl.where(
                all_neg_inf,
                z_tile,
                z_tile * tl.exp(m_tile - new_m) + tl.exp(inp - new_m),
            )
            m_tile = new_m

        m = tl.max(m_tile, axis=0)[None, :]
        z = tl.sum(tl.where(z_tile == 0.0, 0.0, z_tile * tl.exp(m_tile - m)), axis=0)
        log_z = tl.log(z)[None, :]

        for start_n in range(0, N, TILE_N):
            n_offsets = (start_n + tl.arange(0, TILE_N)).to(tl.int64)
            offsets = n_offsets[:, None] * K + k_offsets[None, :]
            if EVEN_N and EVEN_K:
                inp = tl.load(base_in + offsets, eviction_policy="evict_first").to(
                    tl.float32
                )
                out = (inp - m) - log_z
                tl.store(base_out + offsets, out)
            else:
                mask = (n_offsets[:, None] < N) & k_mask[None, :]
                inp = tl.load(
                    base_in + offsets,
                    mask=mask,
                    other=-float("inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                out = (inp - m) - log_z
                tl.store(base_out + offsets, out, mask=mask)


@libentry()
@triton.autotune(configs=_INNER_CONFIGS, key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_N": heur_block_n,
        "ONE_TILE": heur_one_tile,
        "EVEN_N": heur_even_n,
        "USE_INT64": heur_use_int64_inner,
    }
)
@triton.jit
def log_softmax_kernel(
    output_ptr,
    input_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    MAX_BLOCK_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ONE_TILE: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    if BLOCK_M == 1:
        pid_m = ext.program_id(0).to(tl.int64) if USE_INT64 else ext.program_id(0)
        row_in = input_ptr + pid_m * N
        row_out = output_ptr + pid_m * N

        if ONE_TILE:
            cols = tl.arange(0, BLOCK_N)
            if EVEN_N:
                inp = tl.load(row_in + cols).to(tl.float32)
            else:
                mask = cols < N
                inp = tl.load(row_in + cols, mask=mask, other=-float("inf")).to(
                    tl.float32
                )
            row_minus_max = inp - tl.max(inp, axis=0)
            out = row_minus_max - tl.log(tl.sum(tl.exp(row_minus_max), axis=0))
            if EVEN_N:
                tl.store(row_out + cols, out)
            else:
                tl.store(row_out + cols, out, mask=cols < N)
        else:
            m_vec = tl.full([BLOCK_N], value=float("-inf"), dtype=tl.float32)
            z_vec = tl.full([BLOCK_N], value=0.0, dtype=tl.float32)
            if EVEN_N:
                for start_n in range(0, N, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    inp = tl.load(row_in + cols).to(tl.float32)
                    new_m = tl.where(inp != inp, inp, tl.maximum(m_vec, inp))
                    all_neg_inf = new_m == float("-inf")
                    z_vec = tl.where(
                        all_neg_inf,
                        z_vec,
                        z_vec * tl.exp(m_vec - new_m) + tl.exp(inp - new_m),
                    )
                    m_vec = new_m
            else:
                prev_mult = (N // BLOCK_N) * BLOCK_N
                for start_n in range(0, prev_mult, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    inp = tl.load(row_in + cols).to(tl.float32)
                    new_m = tl.where(inp != inp, inp, tl.maximum(m_vec, inp))
                    all_neg_inf = new_m == float("-inf")
                    z_vec = tl.where(
                        all_neg_inf,
                        z_vec,
                        z_vec * tl.exp(m_vec - new_m) + tl.exp(inp - new_m),
                    )
                    m_vec = new_m
                for start_n in range(prev_mult, N, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    mask = cols < N
                    inp = tl.load(row_in + cols, mask=mask, other=-float("inf")).to(
                        tl.float32
                    )
                    new_m = tl.where(inp != inp, inp, tl.maximum(m_vec, inp))
                    all_neg_inf = new_m == float("-inf")
                    z_vec = tl.where(
                        all_neg_inf,
                        z_vec,
                        z_vec * tl.exp(m_vec - new_m) + tl.exp(inp - new_m),
                    )
                    m_vec = new_m

            row_max = tl.max(m_vec, axis=0)
            row_sum = tl.sum(
                tl.where(z_vec == 0.0, 0.0, z_vec * tl.exp(m_vec - row_max)),
                axis=0,
            )
            log_sum = tl.log(row_sum)

            if EVEN_N:
                last_tile = N - BLOCK_N
                for step in range(0, N, BLOCK_N):
                    cols = (last_tile - step) + tl.arange(0, BLOCK_N)
                    inp = tl.load(row_in + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    tl.store(row_out + cols, (inp - row_max) - log_sum)
            else:
                prev_mult = (N // BLOCK_N) * BLOCK_N
                for start_n in range(prev_mult, N, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    mask = cols < N
                    inp = tl.load(
                        row_in + cols,
                        mask=mask,
                        other=-float("inf"),
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    tl.store(row_out + cols, (inp - row_max) - log_sum, mask=mask)
                for step in range(BLOCK_N, prev_mult + BLOCK_N, BLOCK_N):
                    cols = (prev_mult - step) + tl.arange(0, BLOCK_N)
                    inp = tl.load(row_in + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    tl.store(row_out + cols, (inp - row_max) - log_sum)
    else:
        pid_m = ext.program_id(0)
        m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        if USE_INT64:
            m_offset = m_offset.to(tl.int64)
        m_mask = m_offset < M

        if ONE_TILE:
            n_offset = tl.arange(0, BLOCK_N)
            if USE_INT64:
                n_offset = n_offset.to(tl.int64)
            offset = m_offset[:, None] * N + n_offset[None, :]
            mask = m_mask[:, None] & (n_offset[None, :] < N)
            inp = tl.load(input_ptr + offset, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            row_minus_max = inp - tl.max(inp, axis=1)[:, None]
            denominator = tl.sum(tl.exp(row_minus_max), axis=1)[:, None]
            softmax_output = row_minus_max - tl.log(denominator)
            tl.store(output_ptr + offset, softmax_output, mask=mask)
        else:
            m_tile = tl.full([BLOCK_M, BLOCK_N], value=float("-inf"), dtype=tl.float32)
            z_tile = tl.full([BLOCK_M, BLOCK_N], value=0.0, dtype=tl.float32)

            for start_n in range(0, N, BLOCK_N):
                n_offset = start_n + tl.arange(0, BLOCK_N)
                if USE_INT64:
                    n_offset = n_offset.to(tl.int64)
                offset = m_offset[:, None] * N + n_offset[None, :]
                mask = m_mask[:, None] & (n_offset[None, :] < N)
                inp = tl.load(input_ptr + offset, mask=mask, other=-float("inf")).to(
                    tl.float32
                )
                new_m = tl.where(inp != inp, inp, tl.maximum(m_tile, inp))
                all_neg_inf = new_m == float("-inf")
                z_tile = tl.where(
                    all_neg_inf,
                    z_tile,
                    z_tile * tl.exp(m_tile - new_m) + tl.exp(inp - new_m),
                )
                m_tile = new_m

            row_max = tl.max(m_tile, axis=1)[:, None]
            row_sum = tl.sum(
                tl.where(z_tile == 0.0, 0.0, z_tile * tl.exp(m_tile - row_max)),
                axis=1,
            )
            log_sum = tl.log(row_sum)[:, None]

            for start_n in range(0, N, BLOCK_N):
                n_offset = start_n + tl.arange(0, BLOCK_N)
                if USE_INT64:
                    n_offset = n_offset.to(tl.int64)
                offset = m_offset[:, None] * N + n_offset[None, :]
                mask = m_mask[:, None] & (n_offset[None, :] < N)
                inp = tl.load(input_ptr + offset, mask=mask, other=-float("inf")).to(
                    tl.float32
                )
                out = (inp - row_max) - log_sum
                tl.store(output_ptr + offset, out, mask=mask)


@libentry()
@triton.heuristics(
    {
        "TILE_K": heur_tile_k_non_inner,
        "TILE_N": heur_tile_n_non_inner,
        "ONE_TILE": heur_one_tile_non_inner,
        "EVEN_N": heur_even_n_non_inner,
        "EVEN_K": heur_even_k_non_inner,
        "num_warps": heur_num_warps_non_inner,
    }
)
@triton.jit
def log_softmax_backward_kernel_non_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = ext.program_id(0).to(tl.int64)
    pid_k = ext.program_id(1).to(tl.int64)
    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K).to(tl.int64)
    k_mask = k_offsets < K
    base_m = pid_m * N * K

    if ONE_TILE:
        n_offsets = tl.arange(0, TILE_N).to(tl.int64)
        offsets = base_m + n_offsets[:, None] * K + k_offsets[None, :]
        if EVEN_N and EVEN_K:
            out_grad = tl.load(out_grad_ptr + offsets).to(tl.float32)
            scale = tl.sum(out_grad, axis=0)[None, :]
            out = tl.load(out_ptr + offsets).to(tl.float32)
            in_grad = out_grad - tl.exp(out) * scale
            tl.store(in_grad_ptr + offsets, in_grad)
        else:
            mask = (n_offsets[:, None] < N) & k_mask[None, :]
            out_grad = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            scale = tl.sum(out_grad, axis=0)[None, :]
            out = tl.load(out_ptr + offsets, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            in_grad = out_grad - tl.exp(out) * scale
            tl.store(in_grad_ptr + offsets, in_grad, mask=mask)
    else:
        scale_tile = tl.zeros([TILE_N, TILE_K], dtype=tl.float32)
        for start_n in range(0, N, TILE_N):
            n_offsets = (start_n + tl.arange(0, TILE_N)).to(tl.int64)
            offsets = base_m + n_offsets[:, None] * K + k_offsets[None, :]
            if EVEN_N and EVEN_K:
                out_grad = tl.load(out_grad_ptr + offsets).to(tl.float32)
            else:
                mask = (n_offsets[:, None] < N) & k_mask[None, :]
                out_grad = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
                    tl.float32
                )
            scale_tile += out_grad

        scale = tl.sum(scale_tile, axis=0)[None, :]

        for start_n in range(0, N, TILE_N):
            n_offsets = (start_n + tl.arange(0, TILE_N)).to(tl.int64)
            offsets = base_m + n_offsets[:, None] * K + k_offsets[None, :]
            if EVEN_N and EVEN_K:
                out = tl.load(out_ptr + offsets, eviction_policy="evict_first").to(
                    tl.float32
                )
                out_grad = tl.load(
                    out_grad_ptr + offsets, eviction_policy="evict_first"
                ).to(tl.float32)
                in_grad = out_grad - tl.exp(out) * scale
                tl.store(in_grad_ptr + offsets, in_grad)
            else:
                mask = (n_offsets[:, None] < N) & k_mask[None, :]
                out = tl.load(
                    out_ptr + offsets,
                    mask=mask,
                    other=-float("inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                out_grad = tl.load(
                    out_grad_ptr + offsets,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                in_grad = out_grad - tl.exp(out) * scale
                tl.store(in_grad_ptr + offsets, in_grad, mask=mask)


@libentry()
@triton.autotune(configs=_INNER_CONFIGS, key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_N": heur_block_n,
        "ONE_TILE": heur_one_tile,
        "EVEN_N": heur_even_n,
        "USE_INT64": heur_use_int64_inner,
    }
)
@triton.jit
def log_softmax_backward_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    MAX_BLOCK_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ONE_TILE: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    if BLOCK_M == 1:
        pid_m = ext.program_id(0).to(tl.int64) if USE_INT64 else ext.program_id(0)
        row_y = out_ptr + pid_m * N
        row_dy = out_grad_ptr + pid_m * N
        row_dx = in_grad_ptr + pid_m * N

        if ONE_TILE:
            cols = tl.arange(0, BLOCK_N)
            if EVEN_N:
                dy = tl.load(row_dy + cols).to(tl.float32)
                y = tl.load(row_y + cols).to(tl.float32)
                scale = tl.sum(dy, axis=0)
                tl.store(row_dx + cols, dy - tl.exp(y) * scale)
            else:
                mask = cols < N
                dy = tl.load(row_dy + cols, mask=mask, other=0.0).to(tl.float32)
                y = tl.load(row_y + cols, mask=mask, other=-float("inf")).to(tl.float32)
                scale = tl.sum(dy, axis=0)
                tl.store(row_dx + cols, dy - tl.exp(y) * scale, mask=mask)
        else:
            scale_vec = tl.zeros([BLOCK_N], dtype=tl.float32)
            if EVEN_N:
                for start_n in range(0, N, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    dy = tl.load(row_dy + cols, eviction_policy="evict_last").to(
                        tl.float32
                    )
                    scale_vec += dy
                scale = tl.sum(scale_vec, axis=0)
                last_tile = N - BLOCK_N
                for step in range(0, N, BLOCK_N):
                    cols = (last_tile - step) + tl.arange(0, BLOCK_N)
                    dy = tl.load(row_dy + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    y = tl.load(row_y + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    tl.store(row_dx + cols, dy - tl.exp(y) * scale)
            else:
                prev_mult = (N // BLOCK_N) * BLOCK_N
                for start_n in range(0, prev_mult, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    dy = tl.load(row_dy + cols, eviction_policy="evict_last").to(
                        tl.float32
                    )
                    scale_vec += dy
                for start_n in range(prev_mult, N, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    mask = cols < N
                    dy = tl.load(
                        row_dy + cols,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                    scale_vec += dy
                scale = tl.sum(scale_vec, axis=0)

                for start_n in range(prev_mult, N, BLOCK_N):
                    cols = start_n + tl.arange(0, BLOCK_N)
                    mask = cols < N
                    dy = tl.load(
                        row_dy + cols,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    y = tl.load(
                        row_y + cols,
                        mask=mask,
                        other=-float("inf"),
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    tl.store(row_dx + cols, dy - tl.exp(y) * scale, mask=mask)
                for step in range(BLOCK_N, prev_mult + BLOCK_N, BLOCK_N):
                    cols = (prev_mult - step) + tl.arange(0, BLOCK_N)
                    dy = tl.load(row_dy + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    y = tl.load(row_y + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    tl.store(row_dx + cols, dy - tl.exp(y) * scale)
    else:
        pid_m = ext.program_id(0)
        m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        if USE_INT64:
            m_offset = m_offset.to(tl.int64)
        m_mask = m_offset < M

        if ONE_TILE:
            n_offset = tl.arange(0, BLOCK_N)
            if USE_INT64:
                n_offset = n_offset.to(tl.int64)
            offset = m_offset[:, None] * N + n_offset[None, :]
            mask = m_mask[:, None] & (n_offset[None, :] < N)
            out_grad = tl.load(out_grad_ptr + offset, mask=mask, other=0.0).to(
                tl.float32
            )
            scale = tl.sum(out_grad, axis=1)[:, None]
            out = tl.load(out_ptr + offset, mask=mask, other=-float("inf")).to(
                tl.float32
            )
            in_grad = out_grad - tl.exp(out) * scale
            tl.store(in_grad_ptr + offset, in_grad, mask=mask)
        else:
            scale_tile = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for start_n in range(0, N, BLOCK_N):
                n_offset = start_n + tl.arange(0, BLOCK_N)
                if USE_INT64:
                    n_offset = n_offset.to(tl.int64)
                offset = m_offset[:, None] * N + n_offset[None, :]
                mask = m_mask[:, None] & (n_offset[None, :] < N)
                out_grad = tl.load(out_grad_ptr + offset, mask=mask, other=0.0).to(
                    tl.float32
                )
                scale_tile += out_grad

            scale = tl.sum(scale_tile, axis=1)[:, None]

            for start_n in range(0, N, BLOCK_N):
                n_offset = start_n + tl.arange(0, BLOCK_N)
                if USE_INT64:
                    n_offset = n_offset.to(tl.int64)
                offset = m_offset[:, None] * N + n_offset[None, :]
                mask = m_mask[:, None] & (n_offset[None, :] < N)
                out = tl.load(out_ptr + offset, mask=mask, other=-float("inf")).to(
                    tl.float32
                )
                out_grad = tl.load(out_grad_ptr + offset, mask=mask, other=0.0).to(
                    tl.float32
                )
                in_grad = out_grad - tl.exp(out) * scale
                tl.store(in_grad_ptr + offset, in_grad, mask=mask)


def _check_same_device(ref_device, *tensors):
    for t in tensors:
        if t.device != ref_device:
            raise RuntimeError(
                "Expected all tensors to be on the same device, "
                f"but found at least two devices, {ref_device} and {t.device}!"
            )


def _may_alias(a, b):
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    lo_a = a.data_ptr()
    hi_a = lo_a + a.numel() * a.element_size()
    lo_b = b.data_ptr()
    hi_b = lo_b + b.numel() * b.element_size()
    return lo_a < hi_b and lo_b < hi_a


def _launch_log_softmax(inp, dim, target):
    shape = inp.shape
    M = 1
    for i in range(dim):
        M *= shape[i]
    N = shape[dim]
    K = inp.numel() // (M * N)

    with torch_device_fn.device(inp.device):
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            log_softmax_kernel_non_inner[grid](target, inp, M, N, K)
        else:
            grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), 1)
            log_softmax_kernel[grid](target, inp, M, N)


def log_softmax_out(self, dim, half_to_float=False, *, out):
    logger.debug("GEMS_METAX LOG_SOFTMAX_OUT")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    _check_same_device(self.device, out)
    dim = dim % self.ndim
    inp = self.contiguous()
    dtype = torch.float32 if half_to_float else self.dtype
    if out.shape != inp.shape:
        out.resize_(inp.shape)
    if out.dtype != dtype:
        raise RuntimeError(
            f"_log_softmax.out: expected out dtype {dtype}, got {out.dtype}"
        )
    if inp.numel() == 0:
        return out

    use_temp = (not out.is_contiguous()) or _may_alias(out, inp)
    target = torch.empty_like(inp, dtype=dtype) if use_temp else out
    _launch_log_softmax(inp, dim, target)
    if target is not out:
        out.copy_(target)
    return out


def log_softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_METAX LOG_SOFTMAX")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"
    dim = dim % self.ndim
    inp = self.contiguous()
    dtype = torch.float32 if half_to_float else self.dtype
    out = torch.empty_like(inp, dtype=dtype)
    if inp.numel() == 0:
        return out
    _launch_log_softmax(inp, dim, out)
    return out


def _launch_log_softmax_backward(grad_contig, out_contig, dim, target):
    shape = out_contig.shape
    M = 1
    for i in range(dim):
        M *= shape[i]
    N = shape[dim]
    K = out_contig.numel() // (M * N)

    with torch_device_fn.device(target.device):
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            log_softmax_backward_kernel_non_inner[grid](
                out_contig, grad_contig, target, M, N, K
            )
        else:
            grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), 1)
            log_softmax_backward_kernel[grid](out_contig, grad_contig, target, M, N)


def log_softmax_backward_out(grad_output, output, dim, input_dtype, *, out):
    logger.debug("GEMS_METAX LOG_SOFTMAX_BACKWARD_OUT")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    _check_same_device(output.device, grad_output, out)
    dim = dim % output.ndim
    if out.dtype != input_dtype:
        raise RuntimeError(
            f"_log_softmax_backward_data.out: expected out dtype {input_dtype}, "
            f"got {out.dtype}"
        )
    grad_contig = grad_output.contiguous()
    out_contig = output.contiguous()
    if out.shape != out_contig.shape:
        out.resize_(out_contig.shape)
    if out_contig.numel() == 0:
        return out

    use_temp = (
        (not out.is_contiguous())
        or _may_alias(out, out_contig)
        or _may_alias(out, grad_contig)
    )
    target = torch.empty_like(out_contig, dtype=input_dtype) if use_temp else out
    _launch_log_softmax_backward(grad_contig, out_contig, dim, target)
    if target is not out:
        out.copy_(target)
    return out


def log_softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS_METAX LOG_SOFTMAX_VJP")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    _check_same_device(output.device, grad_output)
    dim = dim % output.ndim
    out_contig = output.contiguous()
    in_grad = torch.empty_like(out_contig, dtype=input_dtype)
    if out_contig.numel() == 0:
        return in_grad
    grad_contig = grad_output.contiguous()
    _launch_log_softmax_backward(grad_contig, out_contig, dim, in_grad)
    return in_grad
