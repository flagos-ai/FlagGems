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

"""Optional FP32 LayerNorm arithmetic for cross-device regression replay."""

import functools
import gzip
import hashlib

import numpy as np
import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=8)
def _table(path, device):
    with gzip.open(path, "rb") as f:
        data = f.read((1 << 22) + 1)
    if len(data) != 1 << 22:
        raise ValueError("Expected exactly 4 MiB of packed rsqrt corrections")
    expected = "002e5ef8ce6e36e6beec010a9e941a82c6a8ba997f273b3ab05fbe5d1eb86ba2"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Incompatible FP32 reciprocal square root calibration")
    values = np.frombuffer(bytearray(data), dtype=np.uint8)
    return torch.from_numpy(values).to(device)


@triton.jit
def _rsqrt(value, table):
    # A power of four rescales rsqrt by an exact power of two.
    bits = value.to(tl.int32, bitcast=True)
    index = (bits - 0x3F800000) & 0xFFFFFF
    byte = tl.load(table + (index >> 2)).to(tl.int32)
    offset = ((byte >> ((index & 3) * 2)) & 3) - 2
    exact = (1.0 / tl.sqrt(value.to(tl.float64))).to(tl.float32)
    adjusted = (exact.to(tl.int32, bitcast=True) + offset).to(tl.float32, bitcast=True)
    return tl.where(
        (bits >= 0x800000) & (bits < 0x7F800000), adjusted, tl.math.rsqrt(value)
    )


@triton.jit
def _warp_sum(x):
    # Four virtual 32-lane groups. Reduce higher lane bits first.
    for i in tl.static_range(5):
        x = tl.sum(tl.reshape(x, (4, 2, 16 >> i)), 1)
    partials = tl.sum(tl.reshape(x, (2, 2)), 0)
    return tl.sum(partials, 0)


@triton.jit
def replay_layer_norm_kernel(
    X, Y, W, B, Mean, Rstd, Table, N: tl.constexpr, eps, TILE: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, 128)
    addr = X + row * N
    # Model four adjacent elements per lane and a stride of 512 per group.
    total = tl.zeros((128,), tl.float32)
    for i in tl.static_range(TILE // 128):
        col = 4 * lane + (i // 4) * 512 + i % 4
        total += tl.load(addr + col, col < N, 0.0)
    mean = _warp_sum(total) * (1.0 / N)
    col = lane * 4
    d0 = tl.where(col < N, tl.load(addr + col, col < N, 0.0) - mean, 0.0)
    d1 = tl.where(col + 1 < N, tl.load(addr + col + 1, col + 1 < N, 0.0) - mean, 0.0)
    squares = tl.fma(d0, d0, d1 * d1)
    for i in tl.static_range(2, TILE // 128):
        j = col + (i // 4) * 512 + i % 4
        d = tl.where(j < N, tl.load(addr + j, j < N, 0.0) - mean, 0.0)
        if i < 4:
            squares = tl.fma(d, d, squares)
        else:
            squares += d * d
    v = tl.fma(_warp_sum(squares), 1.0 / N, eps)
    rs = _rsqrt(v, Table)
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rs)
    idx = tl.arange(0, TILE)
    values = tl.load(addr + idx, idx < N, 0.0)
    w = tl.load(W + idx, idx < N, 0.0)
    b = tl.load(B + idx, idx < N, 0.0)
    tl.store(Y + row * N + idx, tl.fma((values - mean) * rs, w, b), idx < N)


def replay_layer_norm(x, y, w, b, mean, rstd, n, eps, path):
    if not (512 <= n <= 4096 and n % 4 == 0 and x.numel()):
        return False
    if any(t is None or t.dtype != torch.float32 for t in (x, w, b)):
        return False
    table = _table(path, x.device)
    replay_layer_norm_kernel[(x.numel() // n,)](
        x,
        y,
        w,
        b,
        mean,
        rstd,
        table,
        n,
        eps,
        triton.next_power_of_2(n),
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return True
