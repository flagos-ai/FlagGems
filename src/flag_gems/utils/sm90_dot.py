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

import triton
import triton.language as tl


@triton.jit
def _aligned_group(left, right, acc):
    # SM90 aligns each group before normalizing the product significands.
    ea = tl.abs(left).to(tl.int32, bitcast=True) >> 23
    eb = tl.abs(right).to(tl.int32, bitcast=True) >> 23
    ec = tl.abs(acc).to(tl.int32, bitcast=True) >> 23
    products = left[:, None, :] * right[None, :, :]
    ep = ea[:, None, :] + eb[None, :, :] - 127
    exponent = tl.maximum(ec, tl.max(tl.where(products == 0.0, 0, ep), 2))
    # Retain two guard bits and truncate the group result toward zero.
    unit = ((tl.maximum(26, tl.minimum(exponent, 254)) - 25) << 23).to(
        tl.float32, bitcast=True
    )
    scale = 1.0 / unit
    total = tl.sum((products * scale[:, :, None]).to(tl.int32), 2)
    total += (acc * scale).to(tl.int32)
    rounded = total.to(tl.float32)
    overshoot = tl.abs(rounded.to(tl.int32)) > tl.abs(total)
    bits = rounded.to(tl.int32, bitcast=True) - overshoot.to(tl.int32)
    result = bits.to(tl.float32, bitcast=True) * unit
    ordinary = acc + tl.sum(products, 2)
    return tl.where(
        (exponent >= 26) & (exponent < 254) & (tl.abs(ordinary) < float("inf")),
        result,
        ordinary,
    )


@triton.jit
def _aligned_dot(
    left, right, acc, ROWS: tl.constexpr, COLS: tl.constexpr, K: tl.constexpr
):
    # Process small output slices to bound the temporary product tile.
    cols = tl.arange(0, COLS)
    for start in range(0, COLS, 16):
        column = start + tl.arange(0, 16)
        result = tl.gather(acc, tl.broadcast_to(column[None, :], (ROWS, 16)), 1)
        rhs = tl.gather(right, tl.broadcast_to(column[:, None], (16, K)), 0)
        for group in range(K // 16):
            kk = group * 16 + tl.arange(0, 16)
            a = tl.gather(left, tl.broadcast_to(kk[None, :], (ROWS, 16)), 1)
            b = tl.gather(rhs, tl.broadcast_to(kk[None, :], (16, 16)), 1)
            result = _aligned_group(a.to(tl.float32), b.to(tl.float32), result)
        expanded = tl.reshape(
            tl.broadcast_to(result[:, None, :], (ROWS, COLS // 16, 16)),
            (ROWS, COLS),
        )
        acc = tl.where(
            (cols[None, :] >= start) & (cols[None, :] < start + 16), expanded, acc
        )
    return acc
