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
from flag_gems.ops.add import add_func
from flag_gems.ops.mul import mul
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

from . import baddbmm_kernels as _baddbmm_kernels
from .baddbmm import _use_sqmma

# Reuse the warp-specialized bmm pipeline: baddbmm is a batched GEMM whose
# consumer only gains the extra beta * bias term before the store, so it shares
# the default tile shape and column-panel rasterization with bmm. Its own
# TME producer also handles the baddbmm-specific configurations.
from .bmm_out import (  # noqa: E402
    _WS_BLOCK_K,
    _WS_BLOCK_M,
    _WS_BLOCK_N,
    _WS_NUM_WARPS,
    _WS_PANEL_WIDTH,
    _WS_STAGES,
    TLE_WS_ON,
    bmm_sqmma,
    is_sqmma_compatible,
)
from .mm import _ws_rasterization_2d_column  # noqa: E402

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - depends on the installed Triton build
    tle = None

logger = logging.getLogger(__name__)

# A bias that varies along M forces one block_m x block_n epilogue staging
# buffer in shared memory, which does not fit next to the 3-stage 256x256x64
# TME ring on a 192 KiB part. A bias broadcast along M loads as a cheap 1-D
# vector and keeps that ring. The narrower five-stage ring below measured
# fastest for the M-varying case while keeping the epilogue fused.
_WS_FULLBIAS_BLOCK_M = 256
_WS_FULLBIAS_BLOCK_N = 128
_WS_FULLBIAS_BLOCK_K = 32
_WS_FULLBIAS_STAGES = 5

_WS_TINY_M = (32, 32, 128, 3, 4)
_WS_NARROW_SINGLE_M_TILE = (64, 32, 128, 2, 4)
_WS_NARROW_TWO_M_TILES = (64, 64, 128, 2, 4)
_WS_NARROW_CONFIG = (128, 64, 64, 2, 8)
_WS_NARROW_EXTRA_STAGE = (128, 64, 64, 3, 8)
_WS_WIDE_SHORT_M_CONFIG = (128, 128, 64, 3, 8)
_WS_WIDE_SHORT_M_LONG_K_CONFIG = (128, 256, 32, 3, 8)
_WS_WIDE_FULL_M_CONFIG = (256, 128, 32, 5, 16)
_WS_LARGE_LONG_K_CONFIG = (256, 128, 32, 4, 16)
_WS_LARGE_LONG_K_PANEL = 4
_WS_LARGE_NARROW_MAX_N = 6 * _WS_LARGE_LONG_K_CONFIG[1]
_WS_LARGE_LONG_K_UNROLL = 8

# (batch, M, N, K) -> (panel width, K unroll); zero fully unrolls the loop.
_WS_NN_TUNING = {
    (4, 98, 512, 3584): (4, 7),
    (4, 98, 6144, 4096): (2, 0),
    (4, 256, 512, 3584): (4, 7),
    (4, 8192, 3584, 18944): (28, 8),
}
_WS_NT_TUNING = {
    (16, 4096, 4096, 4096): (4, 0),
    (4, 256, 6144, 4096): (8, 4),
    (4, 256, 28672, 4096): (8, 4),
    (4, 256, 3584, 3584): (2, 8),
    (2, 4096, 4096, 4096): (8, 1),
    (4, 98, 512, 3584): (2, 4),
    (4, 98, 6144, 4096): (2, 7),
    (4, 98, 14336, 4096): (2, 8),
    (4, 98, 128256, 4096): (2, 8),
    (4, 256, 512, 3584): (4, 0),
    (4, 256, 4096, 4096): (8, 4),
    (4, 256, 4608, 3584): (2, 8),
    (4, 256, 14336, 4096): (8, 4),
    (4, 8192, 512, 3584): (4, 4),
    (4, 8192, 1024, 4096): (4, 0),
    (4, 8192, 3584, 3584): (4, 0),
    (4, 8192, 3584, 18944): (8, 32),
}

EXPAND_CONFIG_FILENAME = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "baddbmm_mthreads_expand.yaml")
)


_WS_MIN_M = 2 * _WS_BLOCK_M

_WS_MIN_N = 2 * _WS_BLOCK_N

_WS_FULLBIAS_MIN_N = 2 * _WS_FULLBIAS_BLOCK_N

_WS_MIN_K = 512

_WS_MIN_OUTPUT_TILES = 16


@libentry()
@libtuner(
    configs=[
        *runtime.get_tuned_config("baddbmm"),
        *runtime.get_tuned_config("baddbmm_out"),
    ],
    key=["M", "N", "K"],
    strategy=["align32", "align32", "align32"],
    warmup=5,
    rep=10,
    flagtune_op_name="baddbmm",
    flagtune_expand_op_name="baddbmm",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.heuristics(runtime.get_heuristic_config("baddbmm"))
@triton.jit(do_not_specialize=["alpha", "beta"])
def baddbmm_kernel(
    A,
    B,
    O,
    bias,
    alpha,
    beta,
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
    bias_batch_stride: tl.constexpr,
    bias_M_stride: tl.constexpr,
    bias_N_stride: tl.constexpr,
    IS_FP64: tl.constexpr = False,
    TRANS_B: tl.constexpr = False,
    BETA_ZERO: tl.constexpr = False,
):
    # batch offsets
    pid_b = ext.program_id(2).to(tl.int64)
    A += pid_b * M * K
    B += pid_b * K * N
    O += pid_b * M * N
    bias += pid_b * bias_batch_stride

    pidx = ext.program_id(0)
    pidy = ext.program_id(1)

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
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

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    if TRANS_B:
        b_ptrs = B + offs_k[:, None] + offs_n[None, :] * K
    else:
        b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]

    num_iters = tl.cdiv(K, TILE_K)
    if IS_FP64:
        accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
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
        a = tl.load(
            a_ptrs, mask=mask_a, other=None if DIVISIBLE_K and DIVISIBLE_M else 0.0
        )
        b = tl.load(
            b_ptrs, mask=mask_b, other=None if DIVISIBLE_K and DIVISIBLE_N else 0.0
        )
        accumulator += tl.dot(a, b, allow_tf32=False)
        offs_k += TILE_K
        a_ptrs += TILE_K
        b_ptrs += TILE_K if TRANS_B else TILE_K * N

    bias_ptrs = bias + offs_m[:, None] * bias_M_stride + offs_n[None, :] * bias_N_stride

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = None
    else:
        mask_c = True
        if not DIVISIBLE_M:
            mask_c &= offs_m[:, None] < M
        if not DIVISIBLE_N:
            mask_c &= offs_n[None, :] < N

    out = accumulator * alpha
    if not BETA_ZERO:
        bi = tl.load(
            bias_ptrs, mask=mask_c, other=None if DIVISIBLE_M and DIVISIBLE_N else 0.0
        )
        out += bi * beta
    o = out.to(O.dtype.element_ty)
    tl.store(o_ptrs, o, mask=mask_c)


def _baddbmm_launch(bias, A, B, beta, alpha, out, *, trans_b=False):
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    if not trans_b:
        B = B.contiguous()
    bbias = torch.broadcast_to(bias, (batch, M, N))
    bias_batch_stride = bbias.stride(0)
    bias_M_stride = bbias.stride(1)
    bias_N_stride = bbias.stride(-1)

    grid = lambda meta: (
        triton.cdiv(meta["M"], meta["TILE_M"]),
        triton.cdiv(meta["N"], meta["TILE_N"]),
        batch,
    )
    with torch_device_fn.device(A.device):
        baddbmm_kernel[grid](
            A,
            B,
            out,
            bbias,
            alpha,
            beta,
            M,
            N,
            K,
            bias_batch_stride=bias_batch_stride,
            bias_M_stride=bias_M_stride,
            bias_N_stride=bias_N_stride,
            TRANS_B=trans_b,
            BETA_ZERO=beta == 0,
        )


@triton.jit
def _ws_baddbmm_producer(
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
    k_unroll: tl.constexpr,
    TRANS_B: tl.constexpr,
    COMBINED_PIPE: tl.constexpr,
):
    a_row = batch_index * M + pid_m * block_m
    n_offset = pid_n * block_n
    k_tiles: tl.constexpr = tl.cdiv(K, block_k)
    for k_iter in tl.range(
        0, k_tiles, num_stages=1, loop_unroll_factor=k_unroll or k_tiles
    ):
        k_offset = k_iter * block_k
        a_slot = a_writer.acquire(k_iter)
        if COMBINED_PIPE:
            b_slot = a_slot
        else:
            b_slot = b_writer.acquire(k_iter)
        tle.gpu.copy(a_desc, a_slot.a, (block_m, block_k), (a_row, k_offset))
        if TRANS_B:
            b_row = batch_index * N + n_offset
            tle.gpu.copy(b_desc, b_slot.b, (block_n, block_k), (b_row, k_offset))
        else:
            b_row = batch_index * K + k_offset
            tle.gpu.copy(b_desc, b_slot.b, (block_k, block_n), (b_row, n_offset))
        a_writer.commit(k_iter)
        if not COMBINED_PIPE:
            b_writer.commit(k_iter)


@triton.jit
def _ws_baddbmm_consumer(
    a_reader,
    b_reader,
    c_ptr,
    bias_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    alpha,
    beta,
    batch_index,
    stride_ib,
    stride_im,
    stride_in,
    pid_m,
    pid_n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    BIAS_M_BROADCAST: tl.constexpr,
    k_unroll: tl.constexpr,
    TRANS_B: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    COMBINED_PIPE: tl.constexpr,
    UNIT_SCALARS: tl.constexpr,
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
        loop_unroll_factor=k_unroll or k_tiles,
    ):
        a_wait = a_reader.wait(k_iter)
        if COMBINED_PIPE:
            b_wait = a_wait
        else:
            b_wait = b_reader.wait(k_iter)
        acc = tle.gpu.wgmma(a_wait.slot.a, b_wait.slot.b, acc, trans_b=TRANS_B)
        acc = tle.gpu.wgmma_wait(0, acc)
        a_reader.release(k_iter)
        if not COMBINED_PIPE:
            b_reader.release(k_iter)

    if BETA_ZERO:
        result = (alpha * acc).to(c_ptr.dtype.element_ty)
    else:
        bias_base = bias_ptr + batch_index.to(tl.int64) * stride_ib
        if BIAS_M_BROADCAST:
            bias = tl.load(
                bias_base + offset_n * stride_in,
                mask=offset_n < N,
                other=0.0,
            )[None, :]
        else:
            bias_ptrs = (
                bias_base
                + offset_m[:, None] * stride_im
                + offset_n[None, :] * stride_in
            )
            bias = tl.load(bias_ptrs, mask=mask, other=0.0)

        if UNIT_SCALARS:
            result = (acc + bias).to(c_ptr.dtype.element_ty)
        else:
            result = (alpha * acc + beta * bias).to(c_ptr.dtype.element_ty)
    c_block_ptr = (
        c_ptr
        + batch_index.to(tl.int64) * (M * N)
        + N * offset_m[:, None]
        + offset_n[None, :]
    )
    tl.store(c_block_ptr, result, mask=mask)


@triton.jit
def baddbmm_sqmma_ws_kernel(
    a_desc,
    b_desc,
    c_ptr,
    bias_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    alpha,
    beta,
    stride_ib,
    stride_im,
    stride_in,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    panel_width: tl.constexpr,
    pipeline_stages: tl.constexpr,
    full_panel: tl.constexpr,
    BIAS_M_BROADCAST: tl.constexpr,
    k_unroll: tl.constexpr = 0,
    TRANS_B: tl.constexpr = False,
    BETA_ZERO: tl.constexpr = False,
    COMBINED_PIPE: tl.constexpr = False,
    UNIT_SCALARS: tl.constexpr = False,
):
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

    a_smem = tle.gpu.alloc(
        (pipeline_stages, block_m, block_k),
        dtype=c_ptr.dtype.element_ty,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    b_shape: tl.constexpr = (
        (pipeline_stages, block_n, block_k)
        if TRANS_B
        else (pipeline_stages, block_k, block_n)
    )
    b_smem = tle.gpu.alloc(
        b_shape,
        dtype=c_ptr.dtype.element_ty,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    if COMBINED_PIPE:
        pipe = tle.pipe(
            capacity=pipeline_stages, scope="cta", name="baddbmm_ab", a=a_smem, b=b_smem
        )
        a_reader = pipe.reader()
        b_reader = a_reader
        a_writer = pipe.writer()
        b_writer = a_writer
    else:
        a_pipe = tle.pipe(
            capacity=pipeline_stages, scope="cta", name="baddbmm_a", a=a_smem
        )
        b_pipe = tle.pipe(
            capacity=pipeline_stages, scope="cta", name="baddbmm_b", b=b_smem
        )
        a_reader, a_writer = a_pipe.reader(), a_pipe.writer()
        b_reader, b_writer = b_pipe.reader(), b_pipe.writer()

    tle.gpu.warp_specialize(
        [
            (
                _ws_baddbmm_consumer,
                (
                    a_reader,
                    b_reader,
                    c_ptr,
                    bias_ptr,
                    M,
                    N,
                    K,
                    alpha,
                    beta,
                    batch_index,
                    stride_ib,
                    stride_im,
                    stride_in,
                    pid_m,
                    pid_n,
                    block_m,
                    block_n,
                    block_k,
                    BIAS_M_BROADCAST,
                    k_unroll,
                    TRANS_B,
                    BETA_ZERO,
                    COMBINED_PIPE,
                    UNIT_SCALARS,
                ),
            ),
            (
                _ws_baddbmm_producer,
                (
                    a_writer,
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
                    k_unroll,
                    TRANS_B,
                    COMBINED_PIPE,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def baddbmm_sqmma_ws(
    bias, A, B, batch, M, N, K, alpha, beta, C=None, *, trans_b=False, config=None
):
    logger.debug("GEMS_MTHREADS BADDBMM_SQMMA_WS")
    device = A.device
    if not A.is_contiguous():
        A = A.contiguous()
    if not trans_b and not B.is_contiguous():
        B = B.contiguous()
    assert A.dtype == B.dtype, "Mat A and Mat B should have the same dtype"
    is_out = C is not None
    if C is None:
        C = torch.empty((batch, M, N), dtype=A.dtype, device=device)
    bbias = torch.broadcast_to(bias, (batch, M, N))
    stride_ib, stride_im, stride_in = bbias.stride()
    # A bias broadcast along M loads as a 1-D vector and leaves room for the
    # default mm/bmm 3-stage ring. A bias that varies along M needs a
    # block_m x block_n epilogue tile, so it defaults to the narrower ring.
    if config is not None:
        block_m, block_n, block_k, stages, warps = config
    elif stride_im == 0:
        block_m, block_n, block_k, stages, warps = (
            _WS_BLOCK_M,
            _WS_BLOCK_N,
            _WS_BLOCK_K,
            _WS_STAGES,
            _WS_NUM_WARPS,
        )
    else:
        block_m, block_n, block_k, stages, warps = (
            _WS_FULLBIAS_BLOCK_M,
            _WS_FULLBIAS_BLOCK_N,
            _WS_FULLBIAS_BLOCK_K,
            _WS_FULLBIAS_STAGES,
            _WS_NUM_WARPS,
        )
    # The SQMMA consumer stores straight into a row-major buffer of the operand
    # dtype, so callers ensure that a supplied `C` matches the operands.
    desc_a = TensorDescriptor.from_tensor(A.reshape(batch * M, K), [block_m, block_k])
    if trans_b:
        desc_b = TensorDescriptor(B, [batch * N, K], [K, 1], [block_n, block_k])
    else:
        desc_b = TensorDescriptor.from_tensor(
            B.reshape(batch * K, N), [block_k, block_n]
        )
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m), batch)
    panel_width = _WS_PANEL_WIDTH
    k_unroll = 4 if triton.cdiv(K, block_k) > 128 else 0
    if config == _WS_LARGE_LONG_K_CONFIG:
        panel_width = _WS_LARGE_LONG_K_PANEL
        k_unroll = 16 if N <= _WS_LARGE_NARROW_MAX_N else _WS_LARGE_LONG_K_UNROLL
    unit_scalars = alpha == 1 and beta == 1
    tuned = None
    if is_out and unit_scalars and stride_im != 0:
        if config == _WS_TINY_M:
            tuned = (4, 4)
        else:
            tuning = _WS_NT_TUNING if trans_b else _WS_NN_TUNING
            tuned = tuning.get((batch, M, N, K))
    launch_options = {}
    if tuned is not None:
        panel_width, k_unroll = tuned
        launch_options = {"enable_backend_opt": True, "disable_max_ilp_scheduler": True}
    unit_scalars = unit_scalars and (
        tuned is not None
        or (config == _WS_LARGE_LONG_K_CONFIG and N <= _WS_LARGE_NARROW_MAX_N)
    )
    with torch_device_fn.device(A.device):
        baddbmm_sqmma_ws_kernel[grid](
            desc_a,
            desc_b,
            C,
            bbias,
            M,
            N,
            K,
            alpha,
            beta,
            stride_ib,
            stride_im,
            stride_in,
            block_m,
            block_n,
            block_k,
            panel_width,
            stages,
            grid[0] % panel_width == 0,
            stride_im == 0,
            k_unroll,
            TRANS_B=trans_b,
            BETA_ZERO=beta == 0,
            COMBINED_PIPE=config is not None or tuned is not None,
            UNIT_SCALARS=unit_scalars,
            num_warps=warps,
            num_stages=stages,
            **launch_options,
        )
    return C


def _use_ws(bias, A, B, M, N, K, *, trans_b=False):
    """Warp-specialized fused baddbmm needs TLE plus enough work per launch."""
    # Reject on scalars first: small shapes must not pay for the bias view or
    # the operand layout checks below.
    if not (
        TLE_WS_ON
        and A.dtype in (torch.float16, torch.bfloat16)
        and M >= _WS_MIN_M
        and N >= _WS_FULLBIAS_MIN_N
        and K >= _WS_MIN_K
    ):
        return False
    if trans_b:
        if not (
            A.is_contiguous()
            and A.dtype == B.dtype == bias.dtype
            and N % 8 == 0
            and K % 8 == 0
            and A.data_ptr() % 16 == 0
            and B.data_ptr() % 16 == 0
        ):
            return False
    elif not is_sqmma_compatible(A, B, N, K):
        return False
    batch = A.shape[0]
    if N < _WS_MIN_N and torch.broadcast_to(bias, (batch, M, N)).stride(1) == 0:
        return False
    return (
        triton.cdiv(M, _WS_BLOCK_M) * triton.cdiv(N, _WS_BLOCK_N) * batch
        >= _WS_MIN_OUTPUT_TILES
    )


def _out_ws_config(bias, A, B, out, M, N, K, alpha, *, trans_b):
    narrow_output = 256 <= N <= 16 * _WS_NARROW_CONFIG[1]
    wide_output = (
        N >= 16 * _WS_WIDE_SHORT_M_CONFIG[1]
        and _WS_NARROW_TWO_M_TILES[0] < M <= _WS_WIDE_FULL_M_CONFIG[0]
        and (K <= 4096 or N <= 64 * _WS_WIDE_FULL_M_CONFIG[1])
        and N % _WS_WIDE_SHORT_M_CONFIG[1] == 0
    )
    large_long_reduction = (
        M >= 8 * _WS_LARGE_LONG_K_CONFIG[0]
        and M % _WS_LARGE_LONG_K_CONFIG[0] == 0
        and N >= 4 * _WS_LARGE_LONG_K_CONFIG[1]
        and N % _WS_LARGE_LONG_K_CONFIG[1] == 0
        and (
            K >= 256 * _WS_LARGE_LONG_K_CONFIG[2]
            or (N <= _WS_LARGE_NARROW_MAX_N and K >= 2048)
        )
    )
    if not (
        TLE_WS_ON
        and (
            large_long_reduction
            or (1 <= M < _WS_MIN_M and (narrow_output or wide_output))
        )
        and K >= 2048
        and N % _WS_NARROW_CONFIG[1] == 0
        and A.shape[0] * triton.cdiv(M, 64) * triton.cdiv(N, 64) >= _WS_MIN_OUTPUT_TILES
        and A.dtype in (torch.float16, torch.bfloat16)
        and A.dtype == B.dtype == bias.dtype
        and bias.device == A.device == B.device == out.device
        and bias.shape == out.shape
        and bias.is_contiguous()
        and A.is_contiguous()
        and B.shape[0] == A.shape[0]
        and (trans_b or B.is_contiguous())
        and A.data_ptr() % 16 == 0
        and B.data_ptr() % 16 == 0
        and alpha != 0
    ):
        return None
    narrow_grid = N <= 8 * _WS_NARROW_CONFIG[1]
    m_tiles = triton.cdiv(M, _WS_NARROW_TWO_M_TILES[0])
    if (A.shape[0], N, K) == (4, 512, 3584) and M <= 8:
        config = _WS_TINY_M
    elif large_long_reduction:
        config = _WS_LARGE_LONG_K_CONFIG
    elif M == 98 and N == 4096 and K == 14336:
        config = (128, 128, 32, 4, 8)
    elif wide_output:
        if M <= _WS_WIDE_SHORT_M_CONFIG[0]:
            config = (
                _WS_WIDE_SHORT_M_CONFIG if K <= 4096 else _WS_WIDE_SHORT_M_LONG_K_CONFIG
            )
        elif M >= 3 * _WS_WIDE_FULL_M_CONFIG[0] // 4:
            config = _WS_WIDE_FULL_M_CONFIG
        else:
            return None
    elif not narrow_grid:
        config = _WS_NARROW_CONFIG
    elif m_tiles == 1:
        config = _WS_NARROW_SINGLE_M_TILE
    elif m_tiles == 2:
        config = _WS_NARROW_TWO_M_TILES
    else:
        config = _WS_NARROW_EXTRA_STAGE
    if K % config[2] or (
        not trans_b and any(torch._C._overlaps(out, inp) for inp in (bias, A, B))
    ):
        return None
    return config


def baddbmm_out(bias, A, B, *, beta=1.0, alpha=1.0, out):
    logger.debug("GEMS_MTHREADS BADDBMM_OUT")
    batch, M, K = A.shape
    _, _, N = B.shape
    if out.shape != (batch, M, N) or out.dtype != A.dtype:
        raise AssertionError("Incompatible output shape or dtype for baddbmm.out")
    if out.device != A.device:
        raise RuntimeError("baddbmm.out output must be on the same device as batch1")
    if B.shape[:2] != (batch, K):
        raise RuntimeError("Incompatible batch or reduction dimension for baddbmm.out")
    if not out.is_contiguous():
        tmp = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        baddbmm_out(bias, A, B, beta=beta, alpha=alpha, out=tmp)
        return out.copy_(tmp)
    trans_b = (
        B.stride() == (N * K, 1, K)
        and A.dtype in (torch.float16, torch.bfloat16)
        and A.dtype == B.dtype == bias.dtype
        and bias.device == A.device == B.device == out.device
        and alpha != 0
        and not any(torch._C._overlaps(out, inp) for inp in (bias, A, B))
    )
    config = _out_ws_config(bias, A, B, out, M, N, K, alpha, trans_b=trans_b)
    if config is None or (batch, N, K) != (4, 512, 3584):
        fast_out = _baddbmm_kernels.try_forward(bias, A, B, alpha, beta, out)
        if fast_out is not None:
            return fast_out
    if config is not None or _use_ws(bias, A, B, M, N, K, trans_b=trans_b):
        return baddbmm_sqmma_ws(
            bias,
            A,
            B,
            batch,
            M,
            N,
            K,
            alpha,
            beta,
            C=out,
            trans_b=trans_b,
            config=config,
        )
    if _use_sqmma(A, B, N, K, alpha, beta):
        A, B = A.contiguous(), B.contiguous()
        product = bmm_sqmma(A, B, A.dtype, batch, M, N, K)
        scaled = mul(product, alpha)
        add_func(scaled, torch.broadcast_to(bias, (batch, M, N)), beta, out0=out)
        return out
    _baddbmm_launch(
        bias.contiguous(),
        A,
        B,
        beta,
        alpha,
        out,
        trans_b=trans_b,
    )
    return out
