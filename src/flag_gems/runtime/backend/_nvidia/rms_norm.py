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

import triton
import triton.language as tl

from flag_gems.utils import libentry


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _rms_norm_rows(
    Y,
    Inv,
    X,
    Weight,
    stride,
    M,
    N,
    eps,
    ROUND_BEFORE_WEIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    x = tl.load(X + rows[:, None] * stride + cols[None, :], mask, 0.0).to(tl.float32)
    inv = 1 / tl.sqrt(tl.sum(x * x, axis=1) / N + eps)
    y = x * inv[:, None]
    if Weight is not None:
        w = tl.load(Weight + cols, cols < N, 0.0)
        if ROUND_BEFORE_WEIGHT:
            y = y.to(X.dtype.element_ty)
        y = y * w[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], y, mask)
    tl.store(Inv + rows, inv, rows < M)


def rms_norm_rows(y, inv, x, weight, stride, rows, width, eps, *, round_before_weight):
    # Keep at least one row per warp and cap the tile at 16 rows for narrow inputs.
    block_n = triton.next_power_of_2(width)
    block_m = min(16, max(4, 1024 // block_n))
    _rms_norm_rows[(triton.cdiv(rows, block_m),)](
        y,
        inv,
        x,
        weight,
        stride,
        rows,
        width,
        eps,
        round_before_weight,
        block_m,
        block_n,
        num_warps=4,
    )
