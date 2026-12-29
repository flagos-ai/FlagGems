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
def _add_rms_rows(
    x,
    residual,
    weight,
    out,
    M,
    N,
    eps,
    WRITE_SUM: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, WIDTH)
    offsets = rows[:, None].to(tl.int64) * N + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    a = tl.load(x + offsets, valid, 0.0).to(tl.float32)
    b = tl.load(residual + offsets, valid, 0.0).to(tl.float32)
    w = tl.load(weight + cols, cols < N, 0.0)
    s = a + b
    # Keep the order of scaling and reduction used by each public operator.
    if WRITE_SUM:
        tl.store(residual + offsets, s, mask=valid)
        variance = tl.sum(s * s / N, axis=1)
    else:
        variance = tl.sum(s * s, axis=1) / N
    rrms = 1.0 / tl.sqrt(variance + eps)
    tl.store(out + offsets, s * rrms[:, None] * w[None, :], mask=valid)


def add_rms_rows(x, residual, weight, out, m, n, eps, *, write_sum):
    width = triton.next_power_of_2(n)
    rows = min(16, 2048 // width)
    _add_rms_rows[(triton.cdiv(m, rows),)](
        x,
        residual,
        weight,
        out,
        m,
        n,
        eps,
        write_sum,
        rows,
        width,
        num_warps=4,
    )
