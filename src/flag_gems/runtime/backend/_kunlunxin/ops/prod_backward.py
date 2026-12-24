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
):
    # One program owns one output. A scalar pointer/store and 1-D reductions
    # avoid the XPU layout conversion between a reducing 2-D tile and a
    # non-reducing output vector. There is no inter-program scratch.
    out_col = tl.program_id(0).to(tl.int64)
    out_offset = linear_offset(out_col, RSH, ORS)
    dtype: tl.constexpr = X.dtype.element_ty
    zeros = tl.load(ZEROS)
    g = tl.load(G).to(tl.float32)
    # XPU lowers the vector reductions in the top-level program body.
    # A runtime if around tt.reduce is unsupported by this backend.
    col = tl.arange(0, REDUCE_BLOCK).to(tl.int64)
    safe_col = tl.minimum(col, N - 1)
    x = tl.load(X + linear_offset(safe_col, RSH, XRS)).to(tl.float32)
    valid = col < N
    left_values = tl.where(valid & (col < out_col), x, 1.0)
    right_values = tl.where(valid & (col > out_col), x, 1.0)
    left = tl.reduce(left_values, 0, reduce_mul).to(dtype).to(tl.float32)
    right = tl.reduce(right_values, 0, reduce_mul).to(dtype).to(tl.float32)
    derivative = (left * right).to(dtype).to(tl.float32)
    zero_result = g * derivative
    if GLOBAL:
        zero_result = tl.where(zeros > 1, 0.0, zero_result)

    y = tl.load(Y).to(tl.float32)
    value = tl.load(X + linear_offset(out_col, RSH, XRS)).to(tl.float32)
    denominator = tl.where(zeros == 0, value, 1.0)
    ratio = (y / denominator).to(dtype).to(tl.float32)
    result = tl.where(zeros == 0, g * ratio, zero_result)
    tl.store(OUT + out_offset, result)
