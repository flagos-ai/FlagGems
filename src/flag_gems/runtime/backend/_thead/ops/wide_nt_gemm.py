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

"""Single-launch GEMM for dense NT with more columns than one AIU descriptor."""

from subprocess import CalledProcessError

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from flag_gems.utils import libentry

from .gemm_utils import (
    _AIU_LOAD_A,
    _AIU_LOAD_B,
    HAS_PPU_TLE,
    _aiu_load_mask,
    _needs_wide_bias_offsets,
    tle,
)

_BLOCK_M = 64
_BLOCK_N = 256
_BLOCK_K = 64
_STAGES = 3
_INLINE_TILE_N = 128
_INLINE_MIN_M = 97
_inline_compile_failures = set()


if HAS_PPU_TLE:

    @libentry(cache_binding=True)
    @triton.jit(do_not_specialize=["alpha", "beta"])
    def _wide_nt_gemm(
        A,
        B,
        C,
        Bias,
        alpha,
        beta,
        stride_bias_m,
        stride_bias_n,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        STAGES: tl.constexpr,
        FUSE: tl.constexpr,
        READ_BIAS: tl.constexpr,
        WIDE_BIAS_OFFSETS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_tiles: tl.constexpr = (M + BM - 1) // BM
        # Keep the two row programs for each B tile adjacent so their
        # separate AIU requests have temporal cache locality.
        row = pid % row_tiles * BM
        col = pid // row_tiles * BN
        a = tl.make_block_ptr(A, (M, K), (K, 1), (row, 0), (BM, BK), (1, 0))
        # Rebase the descriptor by physical B rows. Its column extent is
        # bounded by BN even when the logical matrix exceeds the AIU limit.
        b = tl.make_block_ptr(
            B + col.to(tl.int64) * K,
            (K, tl.minimum(N - col, BN)),
            (1, K),
            (0, 0),
            (BK, BN),
            (0, 1),
        )
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in tl.range(K // BK, num_stages=STAGES):
            a_tile = tle.load(
                a, boundary_check=(0,), padding_option="zero", is_async=True
            )
            b_tile = tle.load(
                b, boundary_check=(1,), padding_option="zero", is_async=True
            )
            acc = tl.dot(a_tile, b_tile, acc)
            a = tl.advance(a, (0, BK))
            b = tl.advance(b, (BK, 0))
        rows = row + tl.arange(0, BM)
        cols = col + tl.arange(0, BN)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        if FUSE:
            acc *= alpha
        if READ_BIAS:
            if WIDE_BIAS_OFFSETS:
                bias_offsets = (
                    rows[:, None].to(tl.int64) * stride_bias_m
                    + cols[None, :].to(tl.int64) * stride_bias_n
                )
            else:
                bias_offsets = (
                    rows[:, None] * stride_bias_m + cols[None, :] * stride_bias_n
                )
            acc += beta * tl.load(Bias + bias_offsets, mask, 0).to(tl.float32)
        tl.store(C + rows[:, None] * N + cols[None, :], acc, mask)


def has_aligned_operands(a, b):
    return _aiu_load_mask(a, b) == (_AIU_LOAD_A | _AIU_LOAD_B)


def _inline_target(m, n, k, out):
    if not _INLINE_MIN_M <= m <= 128 or n % _INLINE_TILE_N or out.data_ptr() % 8:
        return None
    if k < 128 or k % 64:
        return None
    gpu = getattr(tle, "gpu", None)
    if not callable(getattr(gpu, "alloc", None)) or not callable(
        getattr(gpu, "local_ptr", None)
    ):
        return None
    target = triton.runtime.driver.active.get_current_target()
    # The stock PPU driver reports "cuda" as its target backend.
    if (
        target.backend in ("cuda", "ppu")
        and target.arch == 80
        and target.warp_size == 32
        and torch.cuda.get_device_name(out.device) == "PPU-ZW810E"
    ):
        return target
    return None


def run_wide_nt_gemm(a, b, out, *, bias, alpha, beta):
    m, k = a.shape
    n = b.shape[1]
    target = _inline_target(m, n, k, out) if bias is None else None
    failure_key = (out.device, a.dtype)
    if target is not None and failure_key not in _inline_compile_failures:
        from .wide_nt_inline import run_inline_wide_mm

        try:
            return run_inline_wide_mm(a, b, out)
        except (triton.CompilationError, OutOfResources):
            pass
        except RuntimeError as error:
            # Stock FlagTree wraps ppu-llc failures in RuntimeError. A
            # device/launch failure must still propagate to the caller.
            if not isinstance(error.__cause__, CalledProcessError):
                raise
        _inline_compile_failures.add(failure_key)
    read_bias = bias is not None and beta != 0
    bias_view = bias.broadcast_to((m, n)) if read_bias else out
    _wide_nt_gemm[(triton.cdiv(m, _BLOCK_M) * triton.cdiv(n, _BLOCK_N),)](
        a,
        b,
        out,
        bias_view,
        alpha,
        beta,
        *bias_view.stride(),
        m,
        n,
        k,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        _STAGES,
        bias is not None,
        read_bias,
        read_bias and _needs_wide_bias_offsets(bias_view),
        num_warps=8,
        num_stages=_STAGES,
    )
    return out
