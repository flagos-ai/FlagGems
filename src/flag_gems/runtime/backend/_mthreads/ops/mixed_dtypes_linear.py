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

from flag_gems.ops.mixed_dtypes_linear import mixed_dtypes_linear as _fallback
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _mixed_split(
    X,
    W,
    S,
    T,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PACK: tl.constexpr,
    BF: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STEP: tl.constexpr,
):
    pid = tl.program_id(0)
    part = tl.program_id(1)
    m = pid // (N // BN) * BM + tl.arange(0, BM)
    n = pid % (N // BN) * BN + tl.arange(0, BN)
    if BF:
        scale = tl.load(S + n).to(tl.float32)
    acc = tl.zeros((BM, BN), tl.float32)
    blocks = STEP // 64
    if K % STEP != 0:
        blocks = tl.minimum(blocks, (K - part * STEP) // 64)
    for i in range(blocks):
        k = part * STEP + i * 64 + tl.arange(0, 64)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        if PACK:
            raw = tl.load(W + k[:, None] * (N // 2) + n[None, :] // 2).to(tl.int32)
            v = ((raw >> ((n[None, :] % 2) * 4)) & 15) - 8
        else:
            v = tl.load(W + k[:, None] * N + n[None, :]).to(tl.int32) - 128
        if BF:
            wt = (v.to(tl.float32) * scale[None, :]).to(tl.bfloat16)
        else:
            wt = v.to(tl.float16)
        acc = tl.dot(x, wt, acc)
    tl.store(T + (part * M + m[:, None]) * N + n[None, :], acc, m[:, None] < M)


@triton.jit
def _mixed_finish(
    T,
    S,
    B,
    Y,
    N: tl.constexpr,
    P: tl.constexpr,
    BF: tl.constexpr,
    ACT: tl.constexpr,
    PAD: tl.constexpr,
):
    idx = tl.program_id(0) * 64 + tl.arange(0, 64)
    p = tl.arange(0, PAD)
    a = tl.load(
        T + p[:, None] * tl.num_programs(0) * 64 + idx[None, :], p[:, None] < P, 0.0
    )
    y = tl.sum(a, 0)
    if not BF:
        y *= tl.load(S + idx % N).to(tl.float32)
    if B is not None:
        y += tl.load(B + idx % N).to(tl.float32)
    if ACT == 1:
        y = tl.maximum(y, 0.0, propagate_nan=tl.PropagateNan.ALL)
    elif ACT == 2:
        y *= tl.sigmoid(y)
    tl.store(Y + idx, y)


_MAX_PARTIAL_BYTES = 64 * 1024 * 1024


def _can_use_split_k(x, weight, scale, bias, activation):
    if x.ndim != 2 or scale.ndim != 1 or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    m, k = x.shape
    n = scale.numel()
    return (
        0 < m <= 128
        and 0 < k <= 16384
        and k % 64 == 0
        and 0 < n <= 16384
        and n % 64 == 0
        and scale.dtype == x.dtype
        and weight.dtype == torch.uint8
        and weight.shape in ((k, n), (k, n // 2))
        and (bias is None or (bias.shape == (n,) and bias.dtype == x.dtype))
        and all(
            t is None or (t.device == x.device and t.is_contiguous())
            for t in (x, weight, scale, bias)
        )
        and activation in (None, "none", "relu", "silu")
    )


def mixed_dtypes_linear(input, weight, scale, bias=None, activation=None):
    logger.debug("GEMS_MTHREADS MIXED_DTYPES_LINEAR")
    if not _can_use_split_k(input, weight, scale, bias, activation):
        return _fallback(input, weight, scale, bias, activation)
    m, k = input.shape
    bf = input.dtype == torch.bfloat16
    bm = 16 if m <= 16 else 32
    n = scale.numel()
    max_parts = _MAX_PARTIAL_BYTES // (4 * m * n)
    step = max(256, 64 * triton.cdiv(k // 64, max_parts))
    parts = triton.cdiv(k, step)
    tmp = input.new_empty((parts, m, n), dtype=torch.float32)
    out = input.new_empty((m, n))
    act = 1 if activation == "relu" else 2 if activation == "silu" else 0
    with torch_device_fn.device(input.device):
        _mixed_split[(triton.cdiv(m, bm) * (n // 64), parts)](
            input,
            weight,
            scale,
            tmp,
            m,
            n,
            k,
            weight.shape[1] != n,
            bf,
            bm,
            64,
            step,
            num_warps=4,
            num_stages=1,
        )
        _mixed_finish[(m * n // 64,)](
            tmp, scale, bias, out, n, parts, bf, act, triton.next_power_of_2(parts)
        )
    return out
