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

"""Triton implementation of linear: out = input @ weight.T + bias.

Reference semantics (torch.nn.functional.linear):
  input:  (..., K)
  weight: (N, K)
  bias:   (N,)
  out:    (..., N)
"""

import ctypes
import logging
import math
import os
import threading

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.linear import _bias_row_stride, _prepare_linear_bias
from flag_gems.ops.linear import linear as default_linear
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.reduction_helpers import contiguous_cast

# Reuse the warp-specialized GEMM building blocks.  linear is the same GEMM as
# addmm, but the weight stays in its native [N, K] layout: the consumer asks
# wgmma for the transposed B operand, so no per-call weight transpose copy is
# needed.  Only the epilogue (vector bias) and the B ring shape differ.
from .addmm import is_sqmma_compatible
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
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - depends on the installed Triton build
    tle_api = None
    tle = None

logger = logging.getLogger(__name__)

_LINEAR_WS_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.copy",
    "gpu.warp_specialize",
    "gpu.wgmma",
    "gpu.wgmma_wait",
    "pipe",
    "pipe.reader",
    "pipe.reader.wait",
    "pipe.reader.release",
    "pipe.writer",
    "pipe.writer.acquire",
    "pipe.writer.commit",
)


def _detect_linear_tle_ws():
    if TLE_WS_ON:
        return True
    if tle is None or tle_api is None:
        return False
    try:
        if hasattr(tle_api, "is_primitive_supported"):
            return all(
                tle_api.is_primitive_supported("mthreads", name)
                for name in _LINEAR_WS_TLE_PRIMITIVES
            )
        if hasattr(tle_api, "is_tle_supported"):
            return bool(tle_api.is_tle_supported(_LINEAR_WS_TLE_PRIMITIVES))
    except Exception:
        return False
    return False


_LINEAR_TLE_WS_ON = _detect_linear_tle_ws()


@triton.jit
def _linear_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    stride_bm,
    stride_bn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    FP32_INPUT: tl.constexpr,
    USE_TF32: tl.constexpr,
    X_CG: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # weight is (N, K); load tile as (BLOCK_K, BLOCK_N) for tl.dot
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            if EVEN_M:
                if X_CG:
                    x = tl.load(x_ptrs, cache_modifier=".cg")
                else:
                    x = tl.load(x_ptrs)
            else:
                x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
            if EVEN_N:
                w = tl.load(w_ptrs)
            else:
                w = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        else:
            kmask = (k * BLOCK_K + offs_k) < K
            x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & kmask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & kmask[:, None], other=0.0)
        if FP32_INPUT:
            if USE_TF32:
                acc = tl.dot(x, w, acc, input_precision="tf32")
            else:
                acc = tl.dot(x, w, acc, input_precision="ieee")
        else:
            acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    if HAS_BIAS:
        bias_ptrs = b_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn
        bias_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)
        acc = acc + bias

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    if EVEN_M and EVEN_N:
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty))
    else:
        y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=y_mask)


# ---------------------------------------------------------------------------
# Warp-specialized SQMMA for linear.  A producer warp group drives TME copies
# into a pipelined shared-memory ring while a consumer runs SQMMA, so the next
# K tile is already in flight during the MMA.  The weight tile is staged as
# [block_n, block_k] and fed to wgmma with trans_b=True, which removes the
# O(NK) transpose copy that forwarding to addmm would otherwise pay.
# ---------------------------------------------------------------------------

# Warp-specialized SQMMA tile thresholds on MTT S5000 (32 SMs, 192 KiB SMEM).
# Shapes down to 128x128 benefit from TME + SQMMA trans_b; tile dimensions are
# chosen by _select_linear_ws_config to balance CTA wave occupancy and K depth.
_WS_LINEAR_MIN_M = 128
_WS_LINEAR_MIN_N = 128
_WS_LINEAR_LARGE_M = 4096
_WS_LINEAR_LARGE_N = 4096
_WS_LINEAR_MID_BLOCK_M = 256
_WS_LINEAR_MID_BLOCK_N = 128
_WS_LINEAR_MID_BLOCK_K = 32
_WS_LINEAR_MID_STAGES = 5
_WS_MAX_UNROLL_K_TILES = 144

_WS_RUNNER_LOCK = threading.Lock()
_WS_RUNNER_PID = None
_WS_RUNNER_CACHE = {}
_WS_TLS = threading.local()


def _cdiv(a, b):
    return (a + b - 1) // b


@triton.jit
def _ws_linear_producer(
    a_writer,
    b_writer,
    a_desc,
    b_desc,
    K: tl.constexpr,
    pid_m,
    pid_n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    UNROLL_K: tl.constexpr = True,
):
    offset_m = pid_m * block_m
    offset_n = pid_n * block_n
    k_tiles: tl.constexpr = tl.cdiv(K, block_k)

    for k_iter in tl.range(
        0,
        k_tiles,
        num_stages=1,
        loop_unroll_factor=k_tiles if UNROLL_K else 1,
    ):
        offset_k = k_iter * block_k
        a_slot = a_writer.acquire(k_iter)
        b_slot = b_writer.acquire(k_iter)
        tle.gpu.copy(
            a_desc,
            a_slot.a,
            (block_m, block_k),
            (offset_m, offset_k),
        )
        tle.gpu.copy(
            b_desc,
            b_slot.b,
            (block_n, block_k),
            (offset_n, offset_k),
        )
        a_writer.commit(k_iter)
        b_writer.commit(k_iter)


@triton.jit
def _ws_linear_consumer(
    a_reader,
    b_reader,
    c_ptr,
    bias_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    pid_m,
    pid_n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    UNROLL_K: tl.constexpr = True,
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
        loop_unroll_factor=k_tiles if UNROLL_K else 1,
    ):
        a_wait = a_reader.wait(k_iter)
        b_wait = b_reader.wait(k_iter)
        acc = tle.gpu.wgmma(
            a_wait.slot.a,
            b_wait.slot.b,
            acc,
            trans_b=True,
        )
        acc = tle.gpu.wgmma_wait(0, acc)
        a_reader.release(k_iter)
        b_reader.release(k_iter)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offset_n, mask=offset_n < N, other=0.0)
        acc = acc + bias[None, :]

    c_block_ptr = c_ptr + N * offset_m[:, None] + offset_n[None, :]
    tl.store(c_block_ptr, acc.to(c_ptr.dtype.element_ty), mask=mask)


@triton.jit
def linear_sqmma_ws_kernel(
    a_desc,
    b_desc,
    c_ptr,
    bias_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    panel_width: tl.constexpr,
    pipeline_stages: tl.constexpr,
    full_panel: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    UNROLL_K: tl.constexpr = True,
):
    raw_bx = tl.program_id(axis=0)
    raw_by = tl.program_id(axis=1)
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
    b_smem = tle.gpu.alloc(
        (pipeline_stages, block_n, block_k),
        dtype=c_ptr.dtype.element_ty,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    a_pipe = tle.pipe(capacity=pipeline_stages, scope="cta", name="linear_a", a=a_smem)
    b_pipe = tle.pipe(capacity=pipeline_stages, scope="cta", name="linear_b", b=b_smem)

    tle.gpu.warp_specialize(
        [
            (
                _ws_linear_consumer,
                (
                    a_pipe.reader(),
                    b_pipe.reader(),
                    c_ptr,
                    bias_ptr,
                    M,
                    N,
                    K,
                    pid_m,
                    pid_n,
                    block_m,
                    block_n,
                    block_k,
                    HAS_BIAS,
                    UNROLL_K,
                ),
            ),
            (
                _ws_linear_producer,
                (
                    a_pipe.writer(),
                    b_pipe.writer(),
                    a_desc,
                    b_desc,
                    K,
                    pid_m,
                    pid_n,
                    block_m,
                    block_n,
                    block_k,
                    UNROLL_K,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def _is_linear_ws_compatible(x, weight, bias, M, N, K):
    """Warp-specialized SQMMA needs the TLE frontend, 16-byte aligned row-major
    half-precision operands and a weight that wgmma can read with trans_b."""
    return (
        _LINEAR_TLE_WS_ON
        and M >= _WS_LINEAR_MIN_M
        and N >= _WS_LINEAR_MIN_N
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and is_sqmma_compatible(x, weight, N, K)
        and (
            bias is None
            or (
                bias.dim() == 1
                and bias.shape[0] == N
                and bias.dtype == x.dtype
                and bias.is_contiguous()
            )
        )
    )


def _select_linear_ws_config(M, N, K):
    """Select (block_m, block_n, block_k, stages, panel_width, unroll_k) for S5000."""
    if M >= _WS_LINEAR_LARGE_M and N >= _WS_LINEAR_LARGE_N:
        bm, bn, bk, stages, panel = (
            _WS_BLOCK_M,
            _WS_BLOCK_N,
            _WS_BLOCK_K,
            _WS_STAGES,
            _WS_PANEL_WIDTH,
        )
    elif M >= 1536:
        bm, bn, bk, stages, panel = (
            _WS_LINEAR_MID_BLOCK_M,
            _WS_LINEAR_MID_BLOCK_N,
            _WS_LINEAR_MID_BLOCK_K,
            _WS_LINEAR_MID_STAGES,
            _WS_PANEL_WIDTH,
        )
    elif M >= 512:
        if N >= 2048:
            if _cdiv(M, 256) * _cdiv(N, 256) <= 64:
                bm, bn, bk, stages, panel = (
                    _WS_BLOCK_M,
                    _WS_BLOCK_N,
                    _WS_BLOCK_K,
                    _WS_STAGES,
                    _WS_PANEL_WIDTH,
                )
            else:
                bm, bn, bk, stages, panel = (
                    _WS_LINEAR_MID_BLOCK_M,
                    _WS_LINEAR_MID_BLOCK_N,
                    _WS_LINEAR_MID_BLOCK_K,
                    _WS_LINEAR_MID_STAGES,
                    _WS_PANEL_WIDTH,
                )
        elif M >= 768:
            bm, bn, bk, stages, panel = 128, 256, 64, 3, 2
        else:
            bm, bn, bk, stages, panel = 128, 128, 64, 5, _WS_PANEL_WIDTH
    elif M >= 256 and N >= 2048:
        bm, bn, bk, stages, panel = 128, 256, 64, 3, 2
    else:
        bm, bn, bk, stages, panel = 128, 128, 64, 5, _WS_PANEL_WIDTH

    if _cdiv(K, bk) > _WS_MAX_UNROLL_K_TILES:
        if bk == 32 and _cdiv(K, 64) <= _WS_MAX_UNROLL_K_TILES:
            return bm, bn, 64, 3, panel, True
        # Keep block_m == 128 when dynamic K looping is required on S5000.
        if N >= 256:
            return 128, 256, 64, 3, 2, False
        return 128, 128, 64, 5, _WS_PANEL_WIDTH, False
    return bm, bn, bk, stages, panel, True


_LIBMUSA = None


def _bind_musa_primary_context(dev_idx):
    global _LIBMUSA
    try:
        if _LIBMUSA is None:
            _LIBMUSA = ctypes.CDLL("libmusa.so")
        ctx = ctypes.c_void_p()
        if _LIBMUSA.muCtxGetCurrent(ctypes.byref(ctx)) == 0 and not ctx.value:
            if (
                _LIBMUSA.muDevicePrimaryCtxRetain(
                    ctypes.byref(ctx), ctypes.c_int(int(dev_idx))
                )
                == 0
                and ctx.value
            ):
                _LIBMUSA.muCtxSetCurrent(ctx)
    except Exception:
        pass


def _ensure_thread_device_context(device):
    dev_idx = 0 if device.index is None else int(device.index)
    bound = getattr(_WS_TLS, "bound_devices", None)
    if bound is None:
        bound = set()
        _WS_TLS.bound_devices = bound
    cur_idx = torch_device_fn.current_device()
    if dev_idx not in bound:
        torch_device_fn.set_device(dev_idx)
        _bind_musa_primary_context(dev_idx)
        bound.add(dev_idx)
        if cur_idx != dev_idx:
            torch_device_fn.set_device(cur_idx)
            _bind_musa_primary_context(cur_idx)
    return cur_idx != dev_idx


def _get_tls_descriptors(x, weight, M, N, K, block_m, block_n, block_k):
    descs = getattr(_WS_TLS, "descs", None)
    if descs is None:
        descs = {}
        _WS_TLS.descs = descs
    dkey = (M, N, K, block_m, block_n, block_k)
    pair = descs.get(dkey)
    if pair is None:
        if len(descs) >= 64:
            descs.clear()
        desc_a = TensorDescriptor(x, [M, K], [K, 1], [block_m, block_k])
        desc_b = TensorDescriptor(weight, [N, K], [K, 1], [block_n, block_k])
        descs[dkey] = (desc_a, desc_b)
        return desc_a, desc_b
    desc_a, desc_b = pair
    desc_a.base = x
    desc_b.base = weight
    return desc_a, desc_b


def _linear_sqmma_ws(x, weight, bias, y, M, N, K):
    global _WS_RUNNER_PID
    logger.debug("GEMS_MTHREADS LINEAR_SQMMA_WS")
    block_m, block_n, block_k, stages, panel_width, unroll_k = _select_linear_ws_config(
        M, N, K
    )
    has_bias = bias is not None
    # The consumer only dereferences bias_ptr when HAS_BIAS is set; reuse the
    # output pointer to avoid materializing a zeros(N) bias.
    bias_ptr = bias if has_bias else y
    grid_x = _cdiv(N, block_n)
    grid = (grid_x, _cdiv(M, block_m), 1)
    full_panel = grid_x % panel_width == 0

    need_ctx = _ensure_thread_device_context(x.device)
    pid = os.getpid()
    key = (
        x.device.index,
        x.dtype,
        M,
        N,
        K,
        block_m,
        block_n,
        block_k,
        panel_width,
        stages,
        has_bias,
        unroll_k,
        y.data_ptr() % 16 == 0,
        bias_ptr.data_ptr() % 16 == 0,
    )
    runner = _WS_RUNNER_CACHE.get(key) if _WS_RUNNER_PID == pid else None
    desc_a, desc_b = _get_tls_descriptors(x, weight, M, N, K, block_m, block_n, block_k)
    try:
        if runner is not None and not need_ctx:
            runner(
                desc_a,
                desc_b,
                y,
                bias_ptr,
                M,
                N,
                K,
                block_m,
                block_n,
                block_k,
                panel_width,
                stages,
                full_panel,
                has_bias,
                unroll_k,
            )
            return
        with torch_device_fn.device(x.device):
            if runner is None:
                with _WS_RUNNER_LOCK:
                    if _WS_RUNNER_PID != pid:
                        _WS_RUNNER_CACHE.clear()
                        _WS_RUNNER_PID = pid
                    runner = _WS_RUNNER_CACHE.get(key)
                    if runner is None:
                        compiled = linear_sqmma_ws_kernel[grid](
                            desc_a,
                            desc_b,
                            y,
                            bias_ptr,
                            M,
                            N,
                            K,
                            block_m,
                            block_n,
                            block_k,
                            panel_width,
                            stages,
                            full_panel,
                            has_bias,
                            unroll_k,
                            num_warps=_WS_NUM_WARPS,
                            num_stages=1,
                            enable_backend_opt=True,
                        )
                        _WS_RUNNER_CACHE[key] = compiled[grid]
                        return
            runner(
                desc_a,
                desc_b,
                y,
                bias_ptr,
                M,
                N,
                K,
                block_m,
                block_n,
                block_k,
                panel_width,
                stages,
                full_panel,
                has_bias,
                unroll_k,
            )
    finally:
        desc_a.base = None
        desc_b.base = None


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def linear(input, weight, bias=None):
    logger.debug("GEMS_MTHREADS LINEAR")
    if (
        not isinstance(input, torch.Tensor)
        or input.device.type != "musa"
        or input.dtype not in _SUPPORTED_DTYPES
        or weight.dtype != input.dtype
        or weight.dim() != 2
        or input.dim() < 1
    ):
        return default_linear(input, weight, bias)

    if weight.device != input.device:
        raise RuntimeError("linear input and weight must be on the same device")
    if bias is not None and (bias.device != input.device or bias.dtype != input.dtype):
        raise RuntimeError("linear bias must have the input dtype and device")
    in_shape = input.shape
    orig_dim = input.dim()
    M, K = math.prod(in_shape[:-1]), in_shape[-1]
    N = weight.shape[0]
    if K != weight.shape[1]:
        raise RuntimeError("linear input and weight have incompatible dimensions")
    if M == 0 or N == 0 or K == 0:
        return default_linear(input, weight, bias)
    bias = _prepare_linear_bias(bias, input, N)
    x = input
    if orig_dim == 1:
        x = x.reshape(1, K)
    elif orig_dim > 2:
        x = contiguous_cast(x).view(M, K)

    # Warp-specialized SQMMA fast path.  Keeping the weight in [N, K] layout
    # and using wgmma's trans_b operand avoids the per-call transpose copy.
    if _is_linear_ws_compatible(x, weight, bias, M, N, K):
        out_shape = in_shape[:-1] + (N,)
        out = torch.empty(out_shape, device=input.device, dtype=input.dtype)
        y = out if orig_dim == 2 else out.reshape(M, N)
        _linear_sqmma_ws(x, weight, bias, y, M, N, K)
        return out

    # Tile dispatch on MTT S5000 (microbenchmark-verified):
    #  - large fp32 (tf32) squares: 256x128x32/w8/ns2/g4 (4096^3: 6.44->3.24ms)
    #  - fp16/bf16 M>=2048: 64x64x32/w4/g4 + .cg x-loads (4096^3: 1.68->1.48ms)
    #  - fp16/bf16 M=1024: 64x32x64/w4/g4 (0.0487->0.0357ms)
    #  - fp32 1024: 64x64x32/w4/g8 (unchanged)
    #  - M<1024 shapes (384s + correctness): 32x32x32 (fp32) / 32x32x64 (fp16/bf16)
    #    raise CTA count from 36 to 144, ~2x faster on the 384 half workloads.
    if input.dtype == torch.float32:
        if M >= 2048 and N >= 2048:
            bm, bn, bk, nw, ns, gm, xcg = 256, 128, 32, 8, 2, 4, False
        elif M >= 1024:
            bm, bn, bk, nw, ns, gm, xcg = 64, 64, 32, 4, 1, 8, False
        else:
            bm, bn, bk, nw, ns, gm, xcg = 32, 32, 32, 4, 1, 8, False
    else:
        if M >= 2048:
            bm, bn, bk, nw, ns, gm, xcg = 64, 64, 32, 4, 1, 4, True
        elif M >= 1024:
            bm, bn, bk, nw, ns, gm, xcg = 64, 32, 64, 4, 1, 4, False
        else:
            bm, bn, bk, nw, ns, gm, xcg = 32, 32, 64, 4, 1, 8, False

    # Keep the reduced-precision TF32 path limited to the large FP32 GEMM
    # configuration above.  The small-M configurations are accuracy-sensitive
    # and therefore use the IEEE dot product.
    use_tf32 = input.dtype == torch.float32 and M >= 2048 and N >= 2048

    out_shape = in_shape[:-1] + (N,)
    out = torch.empty(out_shape, device=input.device, dtype=input.dtype)
    if orig_dim == 1:
        y = out.reshape(1, N)
    elif orig_dim > 2:
        y = out.reshape(M, N)
    else:
        y = out

    b = weight if bias is None else bias

    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _linear_kernel[grid](
        x,
        weight,
        b,
        y,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        y.stride(0),
        y.stride(1),
        _bias_row_stride(bias),
        0 if bias is None else bias.stride(-1),
        HAS_BIAS=bias is not None,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=gm,
        EVEN_M=(M % bm == 0),
        EVEN_N=(N % bn == 0),
        EVEN_K=(K % bk == 0),
        FP32_INPUT=(input.dtype == torch.float32),
        USE_TF32=use_tf32,
        X_CG=xcg,
        num_warps=nw,
        num_stages=ns,
    )
    return out
