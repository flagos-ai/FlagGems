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
import math
import operator
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# SIMD store-only arange fast path for large fp32/fp16: a float32x16 ramp
# generates 16/32 values per instruction and a contiguous LM2GM writes each
# tile, hitting ~bandwidth (fp32 ~0.92x, fp16 ~1.05x of torch at 16M). The
# kernels are loaded from the precompiled device library arange_simd.o in the
# payload/obj directory; the two stubs below just bind to its entry symbols.
# Optional: only usable where the xpu3 cluster tle.raw pipeline is available.
try:
    import triton.experimental.tle as tle

    _PAY_OBJ = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "payload", "obj"
    )
    _ARANGE_OBJ = os.path.join(_PAY_OBJ, "arange_simd.o")

    @tle.raw.dialect("xpu3", object=_ARANGE_OBJ, arch=3)
    def arange_f32(out, n, start, step, pid, npid): ...

    @tle.raw.dialect("xpu3", object=_ARANGE_OBJ, arch=3)
    def arange_f16(out, n, start, step, pid, npid): ...

    @triton.jit(do_not_specialize=["n", "npid"])
    def _arange_f32_raw(out, n, start, step, npid):
        tle.raw.call(arange_f32, (out, n, start, step, tl.program_id(0), npid))

    @triton.jit(do_not_specialize=["n", "npid"])
    def _arange_f16_raw(out, n, start, step, npid):
        tle.raw.call(arange_f16, (out, n, start, step, tl.program_id(0), npid))

    _HAS_ARANGE_RAW = True
except Exception:  # pragma: no cover - tle.raw not available on this build
    _HAS_ARANGE_RAW = False

# Below this element count the ~30us raw launch floor is not worth it, so the
# Triton path (which is ~1x for small shapes) is kept. npid=12 is the measured
# sweet spot on this part.
_ARANGE_RAW_MIN = 1 << 20
_ARANGE_RAW_NPID = 12


def _is_integral_scalar(x):
    """True for scalars that behave as integers (int/bool/numpy ints)."""
    if isinstance(x, (int, bool)):
        return True
    try:
        operator.index(x)
        return True
    except TypeError:
        return False


@libentry()
@triton.jit
def arange_func(
    y_ptr,
    start,
    end,
    step,
    size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE
    step_offset = offset * step

    cols = tl.arange(0, BLOCK_SIZE)
    arange_val = cols * step + step_offset + start
    mask = cols + offset < size
    tl.store(y_ptr + offset + cols, arange_val, mask=mask)


@libentry()
@triton.jit
def arange_func_float(
    y_ptr,
    start,
    step,
    size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE
    cols = tl.arange(0, BLOCK_SIZE)
    idx = offset + cols
    # The scalar arguments arrive as float32; evaluate the multiply-add in
    # float64 and round once to the output dtype, which is the rounding the
    # reference arange applies for float32 (and is exact for the half types).
    arange_val = idx.to(tl.float64) * step + start
    tl.store(y_ptr + idx, arange_val.to(y_ptr.dtype.element_ty), mask=idx < size)


@libentry()
@triton.jit
def arange_func_index(
    y_ptr,
    size,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # start == 0 and step == 1: the value equals the global element index, so
    # the per-lane float multiply-add of the general path is unnecessary.
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Go through f32 so half/bf16 rounding matches torch (int -> f16 truncates).
    val = idx.to(tl.float32).to(y_ptr.dtype.element_ty)
    if NEED_MASK:
        tl.store(y_ptr + idx, val, mask=idx < size)
    else:
        tl.store(y_ptr + idx, val)


# ---------------------------------------------------------------------------
# Constant-run fast paths for `arange(0, size, 1, dtype=...)`, size >= 2^19.
#
# With these arguments the value equals the element index, and above a
# dtype dependent point the result stops varying: the buffer is a sequence of
# long constant runs.  A uniform store runs several times faster than a store
# of a per-lane computed value, so the large shapes are written as a per-lane
# prefix (the unchanged index kernel) plus uniform fills for the rest.
#
#   float16    float16 saturates at +inf from index 65520 on, so everything
#              past 65536 is one constant run.
#   bfloat16   8 significant bits: inside [2^b, 2^(b+1)) the value is a run of
#              length 2^(b-7) and runs change at odd multiples of 2^(b-8).
#   float32    no constant runs; the bit-pattern ramp is not faster than the
#              index kernel's conversion, so float32 keeps the plain path.
#
# The fills write the destination through a same-width integer view: a 16-bit
# uniform store keeps full throughput where a bfloat16-typed store does not.
# ---------------------------------------------------------------------------

_F16_VARY = 1 << 16  # float16 is constant (+inf) from index 65520 on
_F16_FILL_MIN = 1 << 19
_BF16_START = 1 << 20  # per-lane prefix, reused from arange_func_index
_BF16_SEG0 = 20  # first segment whose runs are long enough for a 4096 block
_BF16_FILL_MIN = 1 << 21
_FILL_BLOCK = 1 << 15
_HEAD_BLOCK = 1 << 13


@triton.jit
def arange_fill16(y_ptr, off, value, end, BLOCK: tl.constexpr):
    """Constant 16-bit pattern over [off, end) of a half/bfloat16 buffer."""
    pid = tl.program_id(0)
    idx = off + pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        y_ptr + idx, (tl.zeros([BLOCK], tl.int32) + value).to(tl.int16), mask=idx < end
    )


@triton.jit
def _bf16_bits(x):
    """bfloat16 bit pattern of x, rounded like int -> f32 -> bfloat16."""
    b32 = x.to(tl.float32).to(tl.int32, bitcast=True)
    hi = b32 >> 16
    lo = b32 & 0xFFFF
    inc = (lo > 0x8000).to(tl.int32) | (((lo == 0x8000) & ((hi & 1) == 1)).to(tl.int32))
    return (hi + inc).to(tl.int16)


@triton.jit
def arange_bf16_fill(y_ptr, off, BLOCK: tl.constexpr):
    # BLOCK never exceeds 2^(b-8), so a block aligned to it stays inside one
    # run of [2^b, 2^(b+1)): the value at the block centre is the value of
    # every lane but possibly the first one, which sits exactly on a tie and is
    # rewritten by arange_bf16_tie.
    pid = tl.program_id(0)
    i0 = off + pid * BLOCK
    v = _bf16_bits(i0 + BLOCK // 2)
    tl.store(y_ptr + i0 + tl.arange(0, BLOCK), tl.zeros([BLOCK], tl.int16) + v)


@triton.jit
def arange_bf16_fill_tail(y_ptr, off, end, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i0 = off + pid * BLOCK
    g = i0 + tl.arange(0, BLOCK)
    v = _bf16_bits(i0 + BLOCK // 2)
    tl.store(y_ptr + g, tl.zeros([BLOCK], tl.int16) + v, mask=g < end)


@triton.jit
def arange_bf16_tie(y_ptr, end, SEG0: tl.constexpr, NSEG: tl.constexpr):
    # One program rewrites the run-boundary element of every filled run (128
    # per segment) with the round-half-to-even value.
    j = tl.arange(0, 128)
    for k in tl.static_range(0, NSEG):
        s = SEG0 + k
        b = (1 << s) >> 8
        idx = (1 << s) + (2 * j + 1) * b
        tl.store(y_ptr + idx, _bf16_bits(idx), mask=idx < end)


def _arange_index(y_ptr, size, block_size, num_warps):
    need_mask = (size % block_size) != 0
    arange_func_index[(triton.cdiv(size, block_size),)](
        y_ptr, size, block_size, need_mask, num_warps=num_warps
    )


def _arange_const_runs(result, size, dtype):
    """Write arange(0, size, 1) with uniform-run fills; False if not applicable."""
    if dtype is torch.float16:
        if size < _F16_FILL_MIN:
            return False
        _arange_index(result, _F16_VARY, _HEAD_BLOCK, 8)
        view = result.view(torch.int16)
        end = size
        n = size - _F16_VARY
        arange_fill16[(triton.cdiv(n, _FILL_BLOCK),)](
            view, _F16_VARY, 0x7C00, end, _FILL_BLOCK, num_warps=8
        )
        return True
    if dtype is torch.bfloat16:
        if size < _BF16_FILL_MIN or size > (1 << 24):
            return False
        _arange_index(result, _BF16_START, _HEAD_BLOCK, 8)
        view = result.view(torch.int16)
        mid = min(size, 1 << 21)
        arange_bf16_fill[(triton.cdiv(mid - _BF16_START, 1 << 12),)](
            view, _BF16_START, 1 << 12
        )
        if size > (1 << 21):
            n = size - (1 << 21)
            if n % (1 << 13):
                arange_bf16_fill_tail[(triton.cdiv(n, 1 << 13),)](
                    view, 1 << 21, size, 1 << 13
                )
            else:
                arange_bf16_fill[(n // (1 << 13),)](view, 1 << 21, 1 << 13)
        b = _BF16_SEG0
        while (1 << b) < size:
            b += 1
        arange_bf16_tie[(1,)](view, size, _BF16_SEG0, b - _BF16_SEG0)
        return True
    return False


def arange_start(
    start, end, step=1, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS_KUNLUNXIN ARANGE")
    if dtype is None:
        if all(_is_integral_scalar(x) for x in (start, end, step)):
            dtype = torch.int64
        else:
            dtype = torch.float32
    if dtype is torch.int64:
        start = int(start)
        end = int(end)
        step = int(step)
        if step == 0:
            raise RuntimeError("step must be nonzero")
        sgn = (step > 0) - (step < 0)
        size = (end - start + step - sgn) // step
    else:
        size = math.ceil((end - start) / step)
    size = int(size)

    if pin_memory is None:
        pin_memory = False

    if device is None:
        device = runtime.device.name

    # Size-based heuristic for BLOCK_SIZE and num_warps
    if size <= 1024:
        BLOCK_SIZE = 256
        num_warps = 2
    elif size <= 8192:
        BLOCK_SIZE = 1024
        num_warps = 4
    elif size <= 65536:
        BLOCK_SIZE = 4096
        num_warps = 8
    else:
        BLOCK_SIZE = 16384
        num_warps = 8

    grid = triton.cdiv(size, BLOCK_SIZE)

    result = torch.empty((size,), device=device, dtype=dtype, pin_memory=pin_memory)

    # Large fp32/fp16 store-only arange -> hand-written SIMD tle.raw (near-BW).
    if (
        _HAS_ARANGE_RAW
        and size >= _ARANGE_RAW_MIN
        and dtype in (torch.float32, torch.float16)
    ):
        npid = _ARANGE_RAW_NPID
        raw = _arange_f32_raw if dtype is torch.float32 else _arange_f16_raw
        raw[(npid,)](result, size, float(start), float(step), npid)
        return result

    if dtype in (torch.float16, torch.float32, torch.bfloat16):
        if start == 0 and step == 1:
            # start == 0, step == 1: value == global index. Avoids a per-lane
            # runtime float multiply-add (measured much faster on this part).
            # Large size: the output is a sequence of long constant runs, write
            # them as uniform fills instead of per-lane computed values.
            if size >= _F16_FILL_MIN and _arange_const_runs(result, size, dtype):
                return result
            if size <= 1024:
                iblock, iwarps = 256, 2
            elif size <= 8192:
                iblock, iwarps = 1024, 4
            elif size <= 65536:
                iblock, iwarps = 8192, 8
            else:
                iblock, iwarps = 32768, 8
            need_mask = (size % iblock) != 0
            igrid = triton.cdiv(size, iblock)
            arange_func_index[igrid,](result, size, iblock, need_mask, num_warps=iwarps)
        else:
            # fp32-base fast path (avoids slow large-int -> float conversion)
            arange_func_float[grid,](
                result, start, step, size, BLOCK_SIZE, num_warps=num_warps
            )
    else:
        arange_func[grid,](
            result, start, end, step, size, BLOCK_SIZE, num_warps=num_warps
        )
    return result


def arange(end, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_KUNLUNXIN ARANGE")
    return arange_start(
        0, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
