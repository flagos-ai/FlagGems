# Copyright 2026, The FlagOS Contributors.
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

from flag_gems.ops._native_multi_head_attention import (
    _native_multi_head_attention as _generic_mha,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _projection(
    X,
    K,
    V,
    W,
    BIAS,
    OUTPUT,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    LAST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    plane = ROWS * D
    if LAST:
        src = X + 3 * plane
    else:
        if part == 0:
            src = X
        elif part == 1:
            src = K
        else:
            src = V
    acc = tl.zeros((BM, BN), tl.float32)
    for step in tl.static_range(D // BK):
        k = step * BK + tl.arange(0, BK)
        x = tl.load(src + row[:, None] * D + k[None, :], row[:, None] < ROWS, other=0.0)
        w = tl.load(W + part * D * D + col[:, None] * D + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc=acc, input_precision="ieee")
    acc += tl.load(BIAS + part * D + col)[None, :]
    tl.store(
        OUTPUT + part * plane + row[:, None] * D + col[None, :],
        acc,
        row[:, None] < ROWS,
    )


@triton.jit
def _average_attention(
    QKV,
    WEIGHTS,
    SCALE,
    T: tl.constexpr,
    D: tl.constexpr,
    NH: tl.constexpr,
    PLANE: tl.constexpr,
    WIDTH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    lanes = tl.arange(0, 16)
    weights = tl.zeros((BM, BN), tl.float32)
    # Each workgroup owns a slice of the final, head-averaged weights.
    # Accumulate it on chip instead of materializing B*NH*T*T elements.
    for head in tl.range(NH, loop_unroll_factor=2):
        channel = head * WIDTH + lanes
        qpos = (b * T + rows[:, None]) * D + channel[None, :]
        kpos = (b * T + cols[:, None]) * D + channel[None, :]
        qmask = (rows[:, None] < T) & (lanes[None, :] < WIDTH)
        kmask = (cols[:, None] < T) & (lanes[None, :] < WIDTH)
        q = tl.load(QKV + qpos, qmask, other=0.0)
        k = tl.load(QKV + PLANE + kpos, kmask, other=0.0)
        v = tl.load(QKV + 2 * PLANE + kpos, kmask, other=0.0)
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        logits = tl.where(cols[None, :] < T, logits, -float("inf"))
        prob = tl.exp(logits - tl.max(logits, 1)[:, None])
        prob = prob / tl.sum(prob, 1)[:, None]
        weights += prob
        value = tl.dot(prob.to(v.dtype), v, input_precision="ieee")
        tl.store(QKV + 3 * PLANE + qpos, value, qmask)
    tl.store(
        WEIGHTS + (b * T + rows[:, None]) * T + cols[None, :],
        weights / NH,
        (rows[:, None] < T) & (cols[None, :] < T),
    )


def _native_multi_head_attention(
    query,
    key,
    value,
    embed_dim,
    num_head,
    qkv_weight,
    qkv_bias,
    proj_weight,
    proj_bias,
    mask=None,
    need_weights=True,
    average_attn_weights=True,
    mask_type=None,
):
    if not (
        query.ndim == 3
        and key.shape == value.shape == query.shape
        and query.shape[2] == embed_dim
        and 1 <= num_head <= 16
        and embed_dim in (num_head * 8, num_head * 16)
        and embed_dim in (64, 128)
        and qkv_weight.shape == (3 * embed_dim, embed_dim)
        and proj_weight.shape == (embed_dim, embed_dim)
        and qkv_bias is not None
        and proj_bias is not None
        and qkv_bias.shape == (3 * embed_dim,)
        and proj_bias.shape == (embed_dim,)
        and mask is None
        and need_weights
        and average_attn_weights
        and 0 < query.shape[0] <= 65535
        and 32 <= query.shape[1] <= 256
        and query.numel() < 2**29
        and query.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and all(
            t.is_contiguous() and t.device == query.device and t.dtype == query.dtype
            for t in (query, key, value, qkv_weight, qkv_bias, proj_weight, proj_bias)
        )
    ):
        return _generic_mha(
            query,
            key,
            value,
            embed_dim,
            num_head,
            qkv_weight,
            qkv_bias,
            proj_weight,
            proj_bias,
            mask,
            need_weights,
            average_attn_weights,
            mask_type,
        )
    logger.debug("GEMS_HYGON _NATIVE_MULTI_HEAD_ATTENTION")
    b, t, d = query.shape
    rows = b * t
    width = d // num_head
    bm, bn, bk, nw = 32, 32, 32, 2
    am = 16 if t <= 128 and query.dtype != torch.float32 else 32
    aw = 2 if t <= 128 or (query.dtype == torch.float32 and width == 16) else 4
    # The fourth plane holds the attended values until the output projection.
    buf = query.new_empty((4, rows, d))
    output = torch.empty_like(query)
    weights = query.new_empty((b, t, t))
    with torch_device_fn.device(query.device):
        grid = (triton.cdiv(rows, bm), d // bn)
        _projection[(*grid, 3)](
            query,
            key,
            value,
            qkv_weight,
            qkv_bias,
            buf,
            rows,
            d,
            False,
            bm,
            bn,
            bk,
            num_warps=nw,
            num_stages=1,
        )
        _average_attention[(triton.cdiv(t, am), b)](
            buf,
            weights,
            width**-0.5,
            t,
            d,
            num_head,
            rows * d,
            width,
            am,
            triton.next_power_of_2(t),
            num_warps=aw,
            num_stages=1,
        )
        _projection[(*grid, 1)](
            buf,
            None,
            None,
            proj_weight,
            proj_bias,
            output,
            rows,
            d,
            True,
            bm,
            bn,
            bk,
            num_warps=nw,
            num_stages=1,
        )
    return output, weights
