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

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.utils import tl_extra_shim

from ..utils.codegen_config_utils import CodeGenConfig
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
_isinf = tl_extra_shim.isinf

# Fallback path for inputs the fast path does not cover (non-contiguous,
# float64, integer/other dtypes).  Keeps the libdevice isinf library call.
_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseMemoryAsync=False,
    kunlunAutoGrid=True,
    unroll_num=16,
)


@pointwise_dynamic(promotion_methods=[(0, "ALWAYS_BOOL")], config=_config)
@triton.jit
def isinf_func(x):
    return _isinf(x.to(tl.float32))


# ---------------------------------------------------------------------------
# Fast path for contiguous fp16/fp32/bf16 inputs.
#
# `isinf(x)` is exactly `abs(x) == +inf` for every float bit pattern:
# +-inf -> True, NaN -> False (unordered compare), finite incl. +-0 and
# subnormals -> False.  The compare (instead of the libdevice `xpu::isinf`
# extern) is what lets the XPU backend lower the whole
# cmp -> int8 -> store chain into one fused vector compare-store
# (`llvm.xpu.vveq_f_mr1` / `vveq_hf_mr1` + `vstore_mask64_mz`) when
# TRITONXPU_COMPARE_FUSION=1: 64 elements per vector iteration (16-lane f32
# or 32-lane f16 compares).  fp16 compares directly in f16; bf16 has no ALU
# on XPU3 so it widens to f32 first (exact: only the exponent/sign matter and
# +-inf / NaN survive the widening unchanged).
#
# Unmasked tiles are launched when the element count is an exact multiple of
# the tile.  The tail path uses a masked load/store (zero-fill handled by the
# compiler) which stays vectorized; clamping the load address instead breaks
# the vectorizer and scalarizes the loop on this backend.
#
# The kernel binary depends on TRITONXPU_COMPARE_FUSION at compile time while
# the Triton cache key does not include it; every launch below sets it before
# the first launch so the compiled artifact always matches.
_FAST_TILE_SMALL = 1024
_FAST_SMALL_MAX = 2048
_FAST_TILE_MID = 4096
_FAST_MID_MAX = 16384
_FAST_TILE_MED = 8192
_FAST_MED_MAX = 262144
# 64K (f32) / 128K (half) measured fastest on the big shapes (4M-67M) on XPU.
_FAST_TILE_F32 = 65536
_FAST_TILE_HALF = 131072
_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_FAST_LAUNCH_OPTS = dict(
    buffer_size_limit=8192,
    unroll_num=16,
    isCloseMemoryAsync=False,
)


@triton.jit
def isinf_fast_kernel(x_ptr, out_ptr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid)
    if x.dtype.is_fp16():
        # 0-d tl.full keeps the compare in f16 (32-lane vveq_hf_mr1); a Python
        # float literal would promote the value to f32 first.
        r = (tl.abs(x) == tl.full((), float("inf"), x.dtype)).to(tl.int8)
    else:
        r = (tl.abs(x.to(tl.float32)) == float("inf")).to(tl.int8)
    tl.store(out_ptr + tid, r)


@triton.jit
def isinf_fast_masked_kernel(x_ptr, out_ptr, numel, TILE: tl.constexpr):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    mask = tid < numel
    x = tl.load(x_ptr + tid, mask=mask, other=0.0)
    if x.dtype.is_fp16():
        r = (tl.abs(x) == tl.full((), float("inf"), x.dtype)).to(tl.int8)
    else:
        r = (tl.abs(x.to(tl.float32)) == float("inf")).to(tl.int8)
    tl.store(out_ptr + tid, r, mask=mask)


def _pick_tile(numel, dtype):
    if numel <= _FAST_SMALL_MAX:
        return _FAST_TILE_SMALL, 2
    if numel <= _FAST_MID_MAX:
        # Two short half-width tiles reduce first-wave latency on P800.
        return (_FAST_TILE_MID if dtype == torch.float32 else _FAST_TILE_MID // 2), 4
    if numel <= _FAST_MED_MAX:
        return _FAST_TILE_MED, 8
    if dtype == torch.float32:
        return _FAST_TILE_F32, 8
    return _FAST_TILE_HALF, 8


def _isinf_fast(A, out, numel):
    tile, warps = _pick_tile(numel, A.dtype)
    prev = os.environ.get("TRITONXPU_COMPARE_FUSION")
    prev_fp16 = os.environ.get("TRITONXPU_FP16_FAST")
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    # Keep the bf16 -> f32 widening path compilable if a global "1" is set.
    os.environ["TRITONXPU_FP16_FAST"] = "0"
    try:
        if numel % tile == 0:
            isinf_fast_kernel[(numel // tile,)](
                A, out, TILE=tile, num_warps=warps, **_FAST_LAUNCH_OPTS
            )
        else:
            isinf_fast_masked_kernel[(triton.cdiv(numel, tile),)](
                A,
                out,
                numel,
                TILE=tile,
                num_warps=warps,
                **_FAST_LAUNCH_OPTS,
            )
    finally:
        if prev is None:
            os.environ.pop("TRITONXPU_COMPARE_FUSION", None)
        else:
            os.environ["TRITONXPU_COMPARE_FUSION"] = prev
        if prev_fp16 is None:
            os.environ.pop("TRITONXPU_FP16_FAST", None)
        else:
            os.environ["TRITONXPU_FP16_FAST"] = prev_fp16
    return out


def isinf(A):
    logger.debug("GEMS_KUNLUNXIN ISINF")
    numel = A.numel()
    if numel == 0:
        return torch.empty_like(A, dtype=torch.bool)
    # Flat offsets are signed 32-bit; preserve the generic wide-index path.
    if A.is_contiguous() and A.dtype in _FAST_DTYPES and numel < 1 << 31:
        out = torch.empty_like(A, dtype=torch.bool)
        return _isinf_fast(A, out, numel)
    return isinf_func(A)
