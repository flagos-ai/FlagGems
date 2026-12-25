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

"""Dense, square, dropout-free attention for the Hygon backend."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._mm_epilogue import transpose_batch


def supports_dense(q, k, v):
    return (
        q.ndim == 4
        and q.shape == k.shape == v.shape
        and 0 < q.shape[0] * q.shape[1] <= 65535
        and 128 <= q.shape[2] <= 16384
        and q.shape[2] % 128 == 0
        and q.shape[3] in (64, 128)
        and q.numel() < 2**31
        and q.dtype in (torch.float16, torch.bfloat16)
        and all(
            t.device == q.device and t.dtype == q.dtype and t.is_contiguous()
            for t in (q, k, v)
        )
    )


@libentry()
@triton.jit
def _dense_attention(
    Q,
    K,
    V,
    O,
    LSE,
    SCALE,
    T: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    NATURAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    UNROLL: tl.constexpr,
    LATE_SCALE: tl.constexpr,
    PACKED_V: tl.constexpr,
):
    if PACKED_V:
        pid = tl.program_id(0)
        block = pid % (T // BM)
        bh = pid // (T // BM)
    else:
        block = tl.program_id(0)
        bh = tl.program_id(1)
    row = block * BM + tl.arange(0, BM)
    col = tl.arange(0, BN)
    d = tl.arange(0, D)
    # Hoist the head offset for packed V and for the original FP16
    # schedule. Preserve the other schedules used by the SDPA entry.
    HOIST: tl.constexpr = LATE_SCALE and UNROLL == 1
    base = bh * T * D
    if HOIST or PACKED_V:
        q_offsets = base + row[:, None] * D + d[None, :]
    else:
        q_offsets = (bh * T + row[:, None]) * D + d[None, :]
    q = tl.load(Q + q_offsets)
    max_q = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    # Only the diagonal tile needs a causal predicate. All fast-path
    # dimensions are aligned, including the last tile of each sequence.
    end = (block + 1) * BM if CAUSAL else T
    scale2 = SCALE * 1.4426950408889634
    if PACKED_V:
        # K already has contiguous features. V was transposed to make the
        # reduction axis contiguous for the second matrix product.
        pk = K + base + d[:, None] + col[None, :] * D
        pv = V + base + col[:, None] + d[None, :] * BN
    for pos in tl.range(0, end, BN, loop_unroll_factor=UNROLL):
        if PACKED_V:
            kt = tl.load(pk)
            pk += BN * D
        else:
            if HOIST:
                kpos = base + (pos + col[:, None]) * D + d[None, :]
            else:
                kpos = (bh * T + pos + col[:, None]) * D + d[None, :]
            kt = tl.trans(tl.load(K + kpos))
            if LATE_SCALE:
                v = tl.load(V + kpos)
        score = tl.dot(q, kt)
        if PACKED_V:
            v = tl.load(pv)
            pv += BN * D
        if not LATE_SCALE:
            score *= scale2
        if CAUSAL:
            if pos + BN > block * BM:
                score = tl.where(
                    row[:, None] >= pos + col[None, :], score, -float("inf")
                )
        m = tl.maximum(max_q, tl.max(score, 1))
        if LATE_SCALE:
            # Positive scales preserve the ordering of the unscaled maxima.
            p = tl.exp2(score * scale2 - m[:, None] * scale2)
            alpha = tl.exp2((max_q - m) * scale2)
        else:
            p = tl.exp2(score - m[:, None])
            alpha = tl.exp2(max_q - m)
        if PACKED_V:
            denom = tl.fma(denom, alpha, tl.sum(p, 1))
        else:
            denom = denom * alpha + tl.sum(p, 1)
            if not LATE_SCALE:
                v = tl.load(V + kpos)
        if PACKED_V and V.dtype.element_ty == tl.bfloat16:
            # Finite softmax weights are in [0, 1]. Round their FP32 bits
            # to nearest BF16, breaking ties with the retained low bit.
            # Keep the denominator in FP32, including for nonfinite rows.
            bits = p.to(tl.uint32, bitcast=True)
            rounded = bits + 0x7FFF + ((bits >> 16) & 1)
            prob = (rounded >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            prob = p.to(v.dtype)
        acc = tl.dot(prob, v, acc=acc * alpha[:, None])
        max_q = m
    if PACKED_V:
        # Share one FP32 reciprocal across the features of each row.
        tl.store(O + q_offsets, acc * (1.0 / denom)[:, None])
    else:
        tl.store(O + q_offsets, acc / denom[:, None])
    if LATE_SCALE:
        max_q *= scale2
    logsum = max_q + tl.log2(denom)
    if NATURAL:
        logsum *= 0.6931471805599453
    tl.store(LSE + bh * T + row, logsum)


def dense_forward(q, k, v, causal, scale, natural, schedule=None):
    b, h, t, d = q.shape
    sm_scale = d**-0.5 if scale is None else float(scale)
    # Limit the extra workspace to 256 MiB and only stage V when it is
    # reused across many query tiles. Keep strided and causal paths intact.
    packed_v = (
        schedule is None
        and natural
        and not causal
        and t >= 1024
        and v.numel() * v.element_size() <= 256 * 1024**2
    )
    unroll = 1
    if schedule is None:
        if d == 64 and sm_scale > 0 and t <= 512:
            schedule = (16, 128, 2 if causal else 1, 1)
            unroll = 2
        elif d == 64 and sm_scale > 0 and t <= 1024 and b * h < 64 and causal:
            schedule = (32, 32, 1, 1)
            unroll = 4
        elif causal:
            schedule = (64, 64, 4, 1)
        elif d == 128:
            schedule = (128, 64, 4, 1)
        elif t <= 512:
            schedule = (16, 64, 1, 1)
        elif b * h >= 64:
            schedule = (128, 64, 4, 1)
        else:
            schedule = (64, 64, 2, 1)
    bm, bn, warps, stages = schedule
    out = torch.empty_like(q)
    stats = torch.empty((b, h, t), device=q.device, dtype=torch.float32)
    with torch_device_fn.device(q.device):
        if packed_v:
            # Store a whole V tile contiguously, avoiding long strides in
            # the inner loop. Each tile is reused by all query blocks.
            v = transpose_batch(v.view(-1, bn, d), num_warps=8)
        grid = (b * h * (t // bm),) if packed_v else (t // bm, b * h)
        _dense_attention[grid](
            q,
            k,
            v,
            out,
            stats,
            sm_scale,
            t,
            d,
            causal,
            natural,
            bm,
            bn,
            unroll,
            unroll > 1
            or (
                not packed_v
                and natural
                and not causal
                and sm_scale > 0
                and q.dtype == torch.float16
                and t >= 1024
            ),
            packed_v,
            num_warps=warps,
            num_stages=stages,
            # Use paired K loads for the two contiguous reduction axes.
            kpack=2 if packed_v and d == 128 else 1,
        )
    return out, stats
