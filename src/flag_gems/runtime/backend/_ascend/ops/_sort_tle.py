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

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.experimental.tle.language.dsa.ascend import custom_ops

# Some FlagTree builds expose TLE without all three packed-sort operations.
if not all(
    hasattr(custom_ops, op)
    for op in ("sort_1d_pack", "merge_exhaust_sort4", "unpack_sort")
):
    raise ImportError("Missing Ascend TLE packed-sort operations")


@triton.jit
def _sort_runs(X, Packed, N, TILES, B: tl.constexpr, DESC: tl.constexpr):
    task = tl.program_id(0)
    start = (task % TILES) * B
    lane = tl.arange(0, B)
    off = task // TILES * N + start
    valid = start + lane < N
    value = tl.load(X + off + lane, valid, other=0).to(tl.float32)
    # Use canonical keys for ties. The last merge restores the source bits.
    bits = value.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    bits = tl.where(mag == 0, 0, bits)
    value = tl.where(mag > 0x7F800000, 0x7FC00000, bits).to(tl.float32, bitcast=True)
    # The merge primitive orders descending. Flip the sign for ascending,
    # including NaNs. Pad with the last key so valid equal keys come first.
    if not DESC:
        value = (value.to(tl.int32, bitcast=True) ^ (-2147483648)).to(
            tl.float32, bitcast=True
        )
    value = tl.where(
        valid, value.to(tl.int32, bitcast=True), -0x00800000 if DESC else -0x00400000
    ).to(tl.float32, bitcast=True)
    scratch = tl.full((4 * B,), 0.0, tl.float32)
    packed = tle.dsa.alloc([2 * B], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle_raw.call(
        "ascend_sort_1d_pack",
        value,
        scratch,
        True,
        B,
        start,
        0,
        out=tle.dsa.to_tensor(packed),
    )
    words = tl.arange(0, 2 * B)
    tl.store(
        Packed + off * 2 + words, tle.dsa.to_tensor(packed), words < (N - start) * 2
    )


@triton.jit
def _sort_stream(
    X,
    Src,
    Dst,
    Y,
    I,
    N,
    RUN,
    GROUPS,
    W: tl.constexpr,
    FINAL: tl.constexpr,
    DESC: tl.constexpr,
):
    task = tl.program_id(0)
    start = task % GROUPS * 4 * RUN
    row = task // GROUPS * N
    count = tl.minimum(4 * RUN, N - start)
    buf = tle.dsa.alloc([8 * W], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    merged = tle.dsa.alloc([8 * W], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    # Use an explicit UB output for per-run consumption across iterations.
    counts = tle.dsa.alloc([4], dtype=tl.int32, mem_addr_space=tle.dsa.ascend.UB)
    p0 = 0
    p1 = RUN
    p2 = 2 * RUN
    p3 = 3 * RUN
    pos = 0
    # The merge stops once one input window is exhausted. Advance by the
    # actual counts rather than discarding the unconsumed window suffixes.
    while pos < count:
        n0 = tl.minimum(W, tl.minimum(RUN, count) - p0)
        n1 = tl.maximum(0, tl.minimum(W, tl.minimum(2 * RUN, count) - p1))
        n2 = tl.maximum(0, tl.minimum(W, tl.minimum(3 * RUN, count) - p2))
        n3 = tl.maximum(0, tl.minimum(W, count - p3))
        base = row + start
        words = tl.arange(0, 2 * W)
        if n0 > 0:
            tle.dsa.copy(
                Src + (base + p0) * 2 + words,
                tle.dsa.subview(buf, [0 * W], [2 * W], [1]),
                [2 * n0],
            )
        if n1 > 0:
            tle.dsa.copy(
                Src + (base + p1) * 2 + words,
                tle.dsa.subview(buf, [2 * W], [2 * W], [1]),
                [2 * n1],
            )
        if n2 > 0:
            tle.dsa.copy(
                Src + (base + p2) * 2 + words,
                tle.dsa.subview(buf, [4 * W], [2 * W], [1]),
                [2 * n2],
            )
        if n3 > 0:
            tle.dsa.copy(
                Src + (base + p3) * 2 + words,
                tle.dsa.subview(buf, [6 * W], [2 * W], [1]),
                [2 * n3],
            )
        ways = (
            (n0 > 0).to(tl.int32)
            + (n1 > 0).to(tl.int32)
            + (n2 > 0).to(tl.int32)
            + (n3 > 0).to(tl.int32)
        )
        _, consumed = tle_raw.call(
            "ascend_merge_exhaust_sort4",
            tle.dsa.to_tensor(buf),
            ways,
            0,
            W,
            2 * W,
            3 * W,
            n0,
            n1,
            n2,
            n3,
            out=[tle.dsa.to_tensor(merged), tle.dsa.to_tensor(counts)],
        )
        p0 += al.get_element(consumed, (0,))
        p1 += al.get_element(consumed, (1,))
        p2 += al.get_element(consumed, (2,))
        p3 += al.get_element(consumed, (3,))
        # Each cursor includes its initial offset of 0, RUN, 2*RUN or 3*RUN.
        end = p0 + p1 + p2 + p3 - 6 * RUN
        if FINAL:
            for i in range(0, end - pos, W):
                size = tl.minimum(W, end - pos - i)
                part = tle.dsa.subview(merged, [i * 2], [2 * W], [1])
                val, idx = tle_raw.call(
                    "ascend_unpack_sort",
                    tle.dsa.to_tensor(part),
                    size,
                    out=[tl.zeros([W], tl.float32), tl.zeros([W], tl.int32)],
                )
                lane = tl.arange(0, W)
                dst = base + pos + i + lane
                if not DESC:
                    val = (val.to(tl.int32, bitcast=True) ^ (-2147483648)).to(
                        tl.float32, bitcast=True
                    )
                unusual = ((val != val) | (val == 0)) & (lane < size)
                converted = val.to(X.dtype.element_ty).to(
                    Y.dtype.element_ty, bitcast=True
                )
                if tl.sum(unusual.to(tl.int32), 0) > 0:
                    original = tl.load(X + row + idx, unusual, other=0)
                    converted = tl.where(
                        unusual,
                        original.to(Y.dtype.element_ty, bitcast=True),
                        converted,
                    )
                tl.store(Y + dst, converted, lane < size)
                tl.store(I + dst, idx.to(tl.int64), lane < size)
        else:
            offsets = tl.arange(0, 8 * W)
            tl.store(
                Dst + 2 * (base + pos) + offsets,
                tle.dsa.to_tensor(merged),
                offsets < (end - pos) * 2,
            )
        pos = end


def sort_long_rows(x, descending):
    block = 4096
    window = 1024
    n = x.shape[-1]
    rows = x.numel() // n
    tiles = triton.cdiv(n, block)
    y = torch.empty_like(x)
    indices = torch.empty_like(x, dtype=torch.int64)
    # Each proposal holds one FP32 key and one INT32 index. Limit scratch
    # to 64 MiB, and reuse the INT64 output for the alternate merge passes.
    batch = min(rows, 120, (1 << 23) // n)
    work = torch.empty((2 * batch * n,), device=x.device, dtype=torch.float32)
    # ceil(log4(tiles)). The last merge must read from scratch, not indices.
    passes = ((tiles - 1).bit_length() + 1) // 2
    raw_type = torch.int16 if x.element_size() == 2 else torch.int32
    for first in range(0, rows, batch):
        size = min(batch, rows - first)
        values = x.view(-1, n)[first : first + size]
        out_indices = indices.view(-1, n)[first : first + size]
        output = y.view(-1, n)[first : first + size].view(raw_type)
        packed = out_indices.view(torch.float32).view(-1)
        src, dst = (work, packed) if passes % 2 else (packed, work)
        _sort_runs[(size * tiles,)](
            values, src, n, tiles, block, descending, num_warps=4, num_stages=1
        )
        run = block
        while run < n:
            groups = triton.cdiv(n, 4 * run)
            _sort_stream[(size * groups,)](
                values,
                src,
                dst,
                output,
                out_indices,
                n,
                run,
                groups,
                window,
                groups == 1,
                descending,
                num_warps=4,
                num_stages=1,
            )
            run *= 4
            src, dst = dst, src
    return y, indices
