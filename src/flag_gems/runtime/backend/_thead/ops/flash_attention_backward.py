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

"""Deterministic dense flash backward with bounded dS reuse on PPU."""

import logging
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.ops.flash_attention_backward import flash_attention_backward as _generic
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)
# Reuse one head-group workspace, including when the complete S x S
# intermediate for all heads would consume several GiB.
_DS_WORKSPACE_BYTES = 1 << 30


@triton.jit
def _delta(
    O,
    DO,
    DEL,
    H: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    OB: tl.constexpr,
    OS: tl.constexpr,
    OH: tl.constexpr,
    BM: tl.constexpr,
):
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    i = ((b * S + m[:, None]) * H + h) * D + d[None, :]
    o = tl.load(O + b * OB + h * OH + m[:, None] * OS + d[None, :]).to(tl.float32)
    g = tl.load(DO + i).to(tl.float32)
    tl.store(DEL + bh * S + m, tl.sum(o * g, 1))


@triton.jit
def _dkv(
    K,
    V,
    Q,
    DO,
    L,
    DEL,
    DK,
    DV,
    DS,
    START,
    H: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    LB: tl.constexpr,
    LH: tl.constexpr,
    LT: tl.constexpr,
    SC,
    SC2,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    bid = tl.program_id(0)
    bh = tl.program_id(1) + START
    head = bh % H
    batch = bh // H
    base = (batch.to(tl.int64) * S * H + head) * D
    n = bid * BN + tl.arange(0, BN)
    m = tl.arange(0, BM)
    d = tl.arange(0, D)
    ki = n[:, None] * (H * D) + d[None, :]
    qi = m[:, None] * (H * D) + d[None, :]
    k = tl.load(K + base + ki)
    v = tl.load(V + base + ki)
    ak = tl.full((BN, D), 0, tl.float32)
    av = tl.full((BN, D), 0, tl.float32)
    lo = 0
    if CAUSAL:
        lo = bid * BN // BM * BM
    for row in range(lo, S, BM):
        q = tl.load(Q + base + row * (H * D) + qi)
        do = tl.load(DO + base + row * (H * D) + qi)
        lse = tl.load(L + batch * LB + head * LH + (row + m) * LT)
        valid_lse = (lse != float("inf")) & (lse != -float("inf"))
        lse = (
            tl.where(tl.abs(lse) == float("inf"), float("inf"), lse)
            * 1.4426950408889634
        )
        delta = tl.load(DEL + bh * S + row + m)
        p = tl.exp2(tl.dot(k, tl.trans(q)) * SC2 - lse[None, :])
        # Sentinel rows stay empty even when finite Q/K overflow the dot.
        p = tl.where(valid_lse[None, :], p, 0.0)
        if CAUSAL:
            p = tl.where(n[:, None] <= row + m[None, :], p, 0.0)
        ds = (p * (tl.dot(v, tl.trans(do)) - delta[None, :])).to(k.dtype)
        tl.store(DS + tl.program_id(1) * S * S + n[:, None] * S + row + m[None, :], ds)
        ak = tl.dot(ds, q, ak)
        av = tl.dot(p.to(k.dtype), do, av)
    tl.store(DK + base + ki, ak * SC)
    tl.store(DV + base + ki, av)


@triton.jit
def _dq(
    DS,
    K,
    DQ,
    START,
    H: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    SC,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    bh = tl.program_id(1) + START
    h = bh % H
    b = (bh // H).to(tl.int64)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    r = tl.arange(0, BK)
    base = (b.to(tl.int64) * S * H + h) * D
    acc = tl.full((BM, D), 0, tl.float32)
    hi = S
    if CAUSAL:
        hi = (tl.program_id(0) + 1) * BM
    for t in range(0, hi, BK):
        a = tl.load(DS + tl.program_id(1) * S * S + m[:, None] + (t + r[None, :]) * S)
        # The dKV loop does not write tiles strictly above the diagonal.
        # All addresses remain inside DS; discard those values before dot.
        if CAUSAL:
            a = tl.where(m[:, None] >= t + r[None, :], a, 0.0)
        k = tl.load(K + base + (t + r[:, None]) * H * D + d[None, :])
        acc = tl.dot(a, k, acc)
    tl.store(DQ + base + m[:, None] * H * D + d[None, :], acc * SC)


def flash_attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    rng_state,
    unused,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
):
    logger.debug("GEMS_THEAD FLASH_ATTENTION_BACKWARD PPU")
    shape = query.shape
    dense = (
        query.ndim == 4
        and shape[0] > 0
        and shape[1] >= 256
        and shape[1] % 128 == 0
        and shape[2] > 0
        and shape[3] in (64, 128)
        and 2 * shape[1] * shape[1] <= _DS_WORKSPACE_BYTES
        # Relative element offsets are int32 in the pipelined tile loops.
        and query.numel() <= 2**31 - 1
        # PPU uses CUDA-compatible grid dimensions; delta spans all heads.
        and shape[0] * shape[2] <= 65535
        and query.dtype in (torch.float16, torch.bfloat16)
        and all(
            t.shape == shape
            and t.dtype == query.dtype
            and t.device == query.device
            and t.is_contiguous()
            for t in (query, key, value, grad_out)
        )
        and out.shape == shape
        and out.dtype == query.dtype
        and out.device == query.device
        and out.stride(-1) == 1
        and logsumexp.shape == (shape[0], shape[2], shape[1])
        and logsumexp.dtype == torch.float32
        and logsumexp.device == query.device
        and all(
            sum((extent - 1) * stride for extent, stride in zip(t.shape, t.stride()))
            <= 2**31 - 1
            for t in (out, logsumexp)
        )
        and cum_seq_q is None
        and cum_seq_k is None
        and dropout_p == 0
        and max_q >= 0
        and max_k >= 0
        and (
            window_size_left is None
            or window_size_left < 0
            or window_size_left >= shape[1]
        )
        and (
            is_causal
            or window_size_right is None
            or window_size_right < 0
            or window_size_right >= shape[1]
        )
        and (
            scale is None
            or isinstance(scale, (int, float))
            and math.isfinite(scale)
            and 0 < scale <= 3.4028234663852886e38 / math.log2(math.e)
        )
    )
    if dense:
        batch, seqlen, heads, dim = shape
        group = min(batch * heads, _DS_WORKSPACE_BYTES // (2 * seqlen * seqlen))
        # Allocate the normal outputs first, so workspace admission accounts
        # for the memory they require. OOM must not disable the generic path.
        outputs = tuple(torch.empty_like(query) for _ in range(3))
        delta = torch.empty(
            (batch * heads, seqlen), dtype=torch.float32, device=query.device
        )
        while group:
            try:
                ds = torch.empty(
                    (group, seqlen, seqlen), dtype=query.dtype, device=query.device
                )
                break
            except torch.OutOfMemoryError:
                group //= 2
        if not group:
            del outputs, delta
            dense = False
    if not dense:
        return _generic(
            grad_out,
            query,
            key,
            value,
            out,
            logsumexp,
            cum_seq_q,
            cum_seq_k,
            max_q,
            max_k,
            dropout_p,
            is_causal,
            rng_state,
            unused,
            scale=scale,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
        )
    softmax_scale = dim**-0.5 if scale is None else scale
    # Match the native float32 scale and its separate multiply/subtract.
    scale32 = struct.unpack("f", struct.pack("f", softmax_scale))[0]
    scale_log2 = struct.unpack("f", struct.pack("f", scale32 * math.log2(math.e)))[0]
    dq, dk, dv = outputs
    bm, bn = (32, 32) if dim == 128 else (32, 64)
    with torch_device_fn.device(query.device):
        _delta[(seqlen // 32, batch * heads)](
            out, grad_out, delta, heads, seqlen, dim, *out.stride()[:3], 32
        )
        for start in range(0, batch * heads, group):
            active = min(group, batch * heads - start)
            _dkv[(seqlen // bn, active)](
                key,
                value,
                query,
                grad_out,
                logsumexp,
                delta,
                dk,
                dv,
                ds,
                start,
                heads,
                seqlen,
                dim,
                *logsumexp.stride(),
                softmax_scale,
                scale_log2,
                is_causal,
                bm,
                bn,
                num_warps=4,
                num_stages=3,
                enable_fp_fusion=False,
            )
            _dq[(seqlen // 128, active)](
                ds,
                key,
                dq,
                start,
                heads,
                seqlen,
                dim,
                softmax_scale,
                is_causal,
                128,
                64,
                num_warps=8,
                num_stages=3,
                enable_fp_fusion=False,
            )
    return dq, dk, dv
