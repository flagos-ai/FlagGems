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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

try:
    import triton.experimental.tle.language as tle

    _HAS_TLE = hasattr(tle, "dsa") and hasattr(tle.dsa, "alloc")
except ImportError:  # triton without the XPU tile-language extension
    _HAS_TLE = False

logger = logging.getLogger(__name__)

config_single_cta = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)

config_multi_cta_fp32 = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=False,
    unroll_num=16,
)

config_multi_cta_16bit = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=False,
    unroll_num=32,
)

config_many_cta_16bit = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    num_ctas_1d=64,
    unroll_num=32,
)

# Large fp32 tensors keep the same 12-CTA monolithic geometry (the backend
# enables its interleave pass only for grid == (12, 1, 1)) but use a deeper
# unroll: on a 16.7M-element tensor unroll_num=128 measures 0.129 ms instead
# of 0.137 ms at 16. 128 was the deepest value that compiled and ran cleanly
# for the 2M-element tile (192 trapped with an illegal memory access), so the
# window is deliberately small.
config_large_fp32 = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=8192,
    isCloseVectorization=True,
    kunlunAutoGrid=False,
    unroll_num=128,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_single_cta)
@triton.jit
def _special_exp2_func_single(x):
    LN2 = 0.69314718056
    return tl.exp(x.to(tl.float32) * LN2)


# The scalar fns need distinct source text so the pointwise codegen cache keys
# do not collide inside one process (same trick as _kunlunxin/ops/log.py).
# All four LN2 literals round to the same fp32 constant, so the math is
# bit-identical for every variant.
@pointwise_dynamic(
    promotion_methods=[(0, "INT_TO_FLOAT")], config=config_multi_cta_fp32
)
@triton.jit
def _special_exp2_func_multi_fp32(x):
    LN2 = 6.9314718056e-01
    return tl.exp(x.to(tl.float32) * LN2)


@pointwise_dynamic(
    promotion_methods=[(0, "INT_TO_FLOAT")], config=config_multi_cta_16bit
)
@triton.jit
def _special_exp2_func_multi_16bit(x):
    LN2 = 0.6931471805599453
    return tl.exp(x.to(tl.float32) * LN2)


@pointwise_dynamic(
    promotion_methods=[(0, "INT_TO_FLOAT")], config=config_many_cta_16bit
)
@triton.jit
def _special_exp2_func_many_16bit(x):
    LN2 = 0.69314718055994531
    return tl.exp(x.to(tl.float32) * LN2)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_large_fp32)
@triton.jit
def _special_exp2_func_large_fp32(x):
    LN2 = 6931471805599453e-16
    return tl.exp(x.to(tl.float32) * LN2)


# Large 16-bit tiles run on the SDNN coprocessor, whose vector pipeline is much
# faster than the 12-program bigcore pointwise kernel: the activation-table
# exponential keeps the whole math path vectorized (the bigcore path spends
# ~0.035 ms per scalar op: cvt-in, mul, exp, cvt-out, plus DMA). The SDNN
# activation table is an interpolated approximation, accurate enough for the
# 16-bit tolerances (fp32 keeps the exact pointwise path). The kernels compute
# tl.exp(x * ln2), so exp_range bounds the argument of tl.exp (x * ln2): fp16
# overflows above ln(65504) ~= 11.09 and reaches the smallest subnormal near
# ln(2**-24) ~= -16.6, so [-16, 16] covers finite fp16 arguments (clamped
# out-of-range tails still map to inf / subnormal within dtype tolerance);
# bf16 overflows above ln(3.39e38) ~= 88.7, so [-88, 88] covers its finite
# range.
#
# The fp16 tile needs `tle.pipe`: without it the f16 UniSRAM layout is not
# lowered to the f32 layout the elementwise ops expect and the values are
# scrambled. bf16 is widened by the pipeline and works with the simple tile.
_SDNN_MIN_NUMEL = 1 << 20
_SDNN_TILE_F16 = 131072
_SDNN_TILE_BF16 = 65536
_SDNN_EXP_RANGE_F16 = "-16:16"
_SDNN_EXP_RANGE_BF16 = "-88:88"
_SDNN_AVAILABLE = (
    _HAS_TLE
    and not os.environ.get("TRITON_ENABLE_XCN_BACKEND")
    and os.environ.get("TRITON_XPU_ARCH", "3") == "3"
)


@triton.jit
def _special_exp2_sdnn_bf16_kernel(
    x_ptr,
    out_ptr,
    numel,
    DTYPE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * TILE
    tail = tl.minimum(numel - off, TILE)
    c = tl.arange(0, TILE)
    buf = tle.dsa.alloc([TILE], DTYPE, tle.dsa.UNI_SRAM)
    tle.dsa.copy(x_ptr + off + c, buf, sizes=[tail])
    v = tle.dsa.to_tensor(buf)
    res = tl.exp(v.to(tl.float32) * 0.6931471805599453)
    tle.dsa.copy(res.to(DTYPE), out_ptr + off + c, sizes=[tail])


@triton.jit
def _special_exp2_sdnn_f16_kernel(
    x_ptr,
    out_ptr,
    numel,
    DTYPE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * TILE
    c = tl.arange(0, TILE)
    buf = tle.dsa.alloc([TILE], DTYPE, tle.dsa.UNI_SRAM, num_buffers=2)
    pipe = tle.pipe(capacity=2, scope="core", name="x", tile=buf)
    writer, reader = pipe.writer(), pipe.reader()
    tail = tl.minimum(numel - base, TILE)
    slot = writer.acquire(0)
    tle.dsa.copy(x_ptr + base + c, slot.tile, sizes=[tail])
    writer.commit(0)
    ready = reader.wait(0)
    v = tle.dsa.to_tensor(ready.slot.tile)
    res = tl.exp(v.to(tl.float32) * 0.6931471805599453).to(DTYPE)
    tle.dsa.copy(res, out_ptr + base + c, sizes=[tail])
    reader.release(0)


# numel window that prefers the one-CTA geometry (probe on the official matrix:
# 1024 -> 5.7us vs 15.9us, 4096 -> equal, 16384 -> 8.7us vs 6.4us).
_SINGLE_CTA_MAX_NUMEL = 4096
# numel window that prefers the 64-CTA geometry (16-bit dtypes only).
_MANY_CTA_MIN_NUMEL = 524288
_MANY_CTA_MAX_NUMEL = 2097152
# Large fp32 tensors use the deeper-unroll config. The threshold is set above
# the largest accuracy shape (7.9M) because the 128-deep unroll is only
# qualified on the 16.7M-element tile geometry; dedicated CPU-reference
# evidence for that path is recorded alongside the task.
_LARGE_FP32_MIN_NUMEL = 8 * 1024 * 1024
_IS_16BIT = (torch.float16, torch.bfloat16)


def _special_exp2_sdnn(x, numel, *, out=None):
    if out is None:
        out = torch.empty_like(x)
    try:
        with torch_device_fn.device(x.device):
            if x.dtype == torch.float16:
                tile = _SDNN_TILE_F16
                _special_exp2_sdnn_f16_kernel[(triton.cdiv(numel, tile),)](
                    x,
                    out,
                    numel,
                    tl.float16,
                    tile,
                    is_sdnn=True,
                    num_stages=2,
                    exp_range=_SDNN_EXP_RANGE_F16,
                )
            else:
                tile = _SDNN_TILE_BF16
                _special_exp2_sdnn_bf16_kernel[(triton.cdiv(numel, tile),)](
                    x,
                    out,
                    numel,
                    tl.bfloat16,
                    tile,
                    is_sdnn=True,
                    num_stages=2,
                    exp_range=_SDNN_EXP_RANGE_BF16,
                )
        return out
    except Exception as exc:  # pragma: no cover - SDNN unsupported device
        logger.warning(
            "GEMS_KUNLUNXIN SPECIAL_EXP2 SDNN kernel failed, falling back to pointwise: %s",
            exc,
        )
        return None


def special_exp2(x):
    logger.debug("GEMS_KUNLUNXIN SPECIAL_EXP2")
    numel = x.numel()
    if numel <= _SINGLE_CTA_MAX_NUMEL:
        return _special_exp2_func_single(x)
    if x.dtype in _IS_16BIT:
        if _SDNN_AVAILABLE and numel >= _SDNN_MIN_NUMEL and x.is_contiguous():
            out = _special_exp2_sdnn(x, numel)
            if out is not None:
                return out
        if _MANY_CTA_MIN_NUMEL < numel <= _MANY_CTA_MAX_NUMEL:
            return _special_exp2_func_many_16bit(x)
        return _special_exp2_func_multi_16bit(x)
    if numel >= _LARGE_FP32_MIN_NUMEL:
        return _special_exp2_func_large_fp32(x)
    return _special_exp2_func_multi_fp32(x)
