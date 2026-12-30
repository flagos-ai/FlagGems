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

# Kunlunxin (XPU) override of special_log1p / special_log1p.out.
#
# The generic codegen emits no XPU launch tuning and leaves the memory-bound
# log1p kernel slow; this override moves the op onto the vendor
# pointwise_dynamic with tuned CodeGenConfigs (unroll_num=16,
# kunlunAutoGrid=True). Two wrappers are kept:
#   * closed vectorization (isCloseVectorization=True) for bf16 and the
#     remaining dtypes: with vectorization open the typed-bf16 load + tl.log
#     miscompiles (~1.6% of elements off by exactly +ln(2) on some tile
#     geometries), and closing it is required for correctness.
#   * open vectorization for fp16 (out stays fp16): the vectorized fp16 log
#     matches the CPU reference on the shape/value-range matrix and cuts the
#     16.7M-element kernel from ~196us to ~155us (P800).
# kunlunAutoGrid=True picks 1 CTA for small tensors (<=131072 elements): the
# 64x64 core case drops from ~7.3us (12 CTAs of tile 512) to ~5.5us, while
# above the threshold it still launches the 12-CTA geometry.
import logging
import math

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_closed_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=16,
)

config_open_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=16,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_closed_)
@triton.jit
def special_log1p_func(x):
    # No trailing .to(x.dtype): INT_TO_FLOAT promotes only the *output* tensor,
    # while the loaded x keeps the input dtype. Casting back to x.dtype would
    # truncate the fp32 result to int8/uint8 before the store widens it to the
    # promoted float output (log1p(44) -> 3.0 instead of 3.8067). For float
    # inputs the store performs the same final rounding as an explicit cast.
    return tl.log(1.0 + x.to(tl.float32))


# Distinct name/source keeps the generated code-cache keys separate from
# special_log1p_func inside one process.
@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_open_)
@triton.jit
def special_log1p_func_fp16(x):
    return tl.log(1.0 + x.to(tl.float32))


def special_log1p(A):
    logger.debug("GEMS_KUNLUNXIN SPECIAL_LOG1P")
    if isinstance(A, torch.Tensor):
        if A.dtype == torch.float16:
            return special_log1p_func_fp16(A)
        return special_log1p_func(A)
    # aten::special_log1p has no scalar overload (a float raises TypeError), but the
    # flag_gems Python API does accept one, and the generic implementation returns a
    # 0-dim CPU fp32 tensor (`torch.log(torch.tensor(A + 1.0))`). Returning a bare
    # float here breaks every tensor-style caller (`.to()`, `.item()`, assert_close).
    try:
        value = math.log1p(A)
    except ValueError:
        # math.log1p(-1) / math.log1p(x < -1) raise; aten returns -inf / nan there.
        value = float("-inf") if A == -1 else float("nan")
    return torch.tensor(value, dtype=torch.float32)


def special_log1p_out(A, out):
    logger.debug("GEMS_KUNLUNXIN SPECIAL_LOG1P_OUT")
    if (
        isinstance(A, torch.Tensor)
        and A.dtype == torch.float16
        and out.dtype == torch.float16
    ):
        return special_log1p_func_fp16(A, out0=out)
    return special_log1p_func(A, out0=out)
