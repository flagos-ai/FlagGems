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

from flag_gems.ops.prod import linear_offset, reduce_mul


@triton.jit
def _product_gradient_short_row(
    X,
    G,
    Y,
    ZEROS,
    OUT,
    N: tl.constexpr,
    RSH: tl.constexpr,
    XRS: tl.constexpr,
    ORS: tl.constexpr,
    GLOBAL: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    # For short single rows, independent exclusive products avoid the
    # cross-lane scan and its scratch handoff. Bound the quadratic work
    # via the host's short-row geometry, not a particular input value.
    out_col = tl.program_id(0) * OUT_BLOCK + tl.arange(0, OUT_BLOCK)
    safe_out = tl.minimum(out_col, N - 1)
    out_offset = linear_offset(safe_out, RSH, ORS)
    out_mask = out_col < N
    dtype: tl.constexpr = X.dtype.element_ty
    zeros = tl.load(ZEROS)
    g = tl.load(G).to(tl.float32)
    if zeros == 0:
        y = tl.load(Y).to(tl.float32)
        x = tl.load(X + linear_offset(safe_out, RSH, XRS)).to(tl.float32)
        ratio = (y / x).to(dtype).to(tl.float32)
        tl.store(OUT + out_offset, g * ratio, out_mask)
    elif GLOBAL and zeros > 1:
        tl.store(OUT + out_offset, 0, out_mask)
    else:
        col = tl.arange(0, REDUCE_BLOCK)
        safe_col = tl.minimum(col, N - 1)
        x = tl.load(X + linear_offset(safe_col, RSH, XRS)).to(tl.float32)
        valid = col < N
        left_values = tl.where(
            valid[None, :] & (col[None, :] < out_col[:, None]), x[None, :], 1.0
        )
        right_values = tl.where(
            valid[None, :] & (col[None, :] > out_col[:, None]), x[None, :], 1.0
        )
        left = tl.reduce(left_values, 1, reduce_mul).to(dtype).to(tl.float32)
        right = tl.reduce(right_values, 1, reduce_mul).to(dtype).to(tl.float32)
        derivative = (left * right).to(dtype).to(tl.float32)
        tl.store(OUT + out_offset, g * derivative, out_mask)
