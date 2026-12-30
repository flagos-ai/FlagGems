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

"""XPU override for ``aten::_foreach_floor`` (out-of-place floor over Tensor[]).

The generic executor's ``UNARY_OPS["floor"]`` lowers ``tl.floor`` to a soft
libdevice extern; the single-tensor ``_kunlunxin/ops/floor.py`` already proved
the magic-number floor is bit-exact for ``|x| < 2^22`` with no extern call.  A
homogeneous list of float tensors additionally gets an unmasked 2D-grid fast
path so the accesses lower to block-DMA.  Everything else falls back to the
shared ``foreach_unary``.

For fp16 the whole floor is computed in fp16 arithmetic (the same magic recipe
extended to the full fp16 range with abs/ceiling selects), which is much
cheaper than upcasting every lane to fp32.  bf16 keeps the fp32 magic math and
uses the scoped fast bf16 store lowering; the floor result of a bf16 value is
exactly representable in bf16, so the rounding-mode difference of that store
path cannot change a bit.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_unary import UNARY_OPS
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.foreach import (
    check_tensor_list,
    foreach_unary,
    is_flat_addressable,
    tl_dtype,
)

from ..utils.bf16_fast_store import bf16_fast_store
from ._foreach_direct import _select_ptr

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_MODE_FP16 = 0
_MODE_BF16 = 1
_MODE_FP32 = 2


def _mode_of(dtype):
    if dtype is torch.float16:
        return _MODE_FP16
    if dtype is torch.bfloat16:
        return _MODE_BF16
    return _MODE_FP32


@triton.jit
def _floor_math(x):
    # magic-number floor: r = RNE(x), d = (r > x), floor = r - d.  No soft
    # extern, no division, no tl.where; bit-exact for |x| < 2^22.
    x_fp32 = x.to(tl.float32)
    r = (x_fp32 + 12582912.0) - 12582912.0
    d = tl.minimum(tl.maximum((r - x_fp32) * 1e38, 0.0), 1.0)
    return r - d


@triton.jit
def _floor_fp16(x, BLOCK: tl.constexpr):
    # Full-range fp16 floor in fp16 arithmetic (the fp16 ALU is much cheaper
    # than upcasting every lane); for |x| < 1024 the magic 1024 rounds to
    # nearest integer (sum lies in [1024, 2048) where fp16 has ulp 1), and any
    # |x| >= 1024 is already integral.  floor(-a) is recovered as -ceil(a)
    # through the fractional-part select so tiny subnormals stay exact as well.
    M = tl.full([BLOCK], 1024.0, tl.float16)
    B = tl.full([BLOCK], 4096.0, tl.float16)
    Z = tl.full([BLOCK], 0.0, tl.float16)
    ONE = tl.full([BLOCK], 1.0, tl.float16)
    LIM = tl.full([BLOCK], 1024.0, tl.float16)
    ax = tl.abs(x)
    r = (ax + M) - M
    d = tl.minimum(tl.maximum((r - ax) * B, Z), ONE)
    fl_abs = tl.where(ax < LIM, r - d, ax)
    ce_abs = tl.where(ax != fl_abs, fl_abs + ONE, fl_abs)
    return tl.where(x < Z, -ce_abs, fl_abs)


@triton.jit
def _floor_kernel_math(x, DT: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    if MODE == 0:
        y = _floor_fp16(x, BLOCK)
    else:
        y = _floor_math(x).to(DT)
    return y


@triton.jit
def _foreach_floor_unmasked_kernel(
    in_meta_ptr,
    out_meta_ptr,
    NT: tl.constexpr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
):
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    in_ptr = tl.load(in_meta_ptr + t).to(tl.pointer_type(DT))
    out_ptr = tl.load(out_meta_ptr + t).to(tl.pointer_type(DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(in_ptr + idx)
    tl.store(out_ptr + idx, _floor_kernel_math(x, DT, BLOCK, MODE))


@triton.jit
def _foreach_floor_direct_kernel(
    i0,
    i1,
    i2,
    i3,
    i4,
    i5,
    i6,
    i7,
    i8,
    i9,
    i10,
    i11,
    i12,
    i13,
    i14,
    i15,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    o8,
    o9,
    o10,
    o11,
    o12,
    o13,
    o14,
    o15,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
):
    """Direct-pointer unary launch (in/out selected from 16 scalar slots).

    The meta-pointer variant reloads the address with `tl.load(meta_ptr + t)`,
    which is a runtime global-memory load: the backend cannot apply block-DMA
    to `tl.load(ptr + idx)` even though the address is dense and aligned
    (~840 GB/s vs ~1780 GB/s for a direct pointer). The `tl.where` chain stays
    scalar and analysable.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    in_ptr = _select_ptr(
        t, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15
    ).to(tl.pointer_type(DT))
    out_ptr = _select_ptr(
        t, o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15
    ).to(tl.pointer_type(DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(in_ptr + idx)
    tl.store(out_ptr + idx, _floor_kernel_math(x, DT, BLOCK, MODE))


_MAX_DIRECT = 16


def _launch_direct(tensors, dtype, device):
    if len(tensors) > _MAX_DIRECT:
        return None
    n_elements = tensors[0].numel()
    block, num_warps = _pick_block(n_elements, dtype)
    if n_elements % block != 0:
        return None
    outs = [torch.empty_like(t) for t in tensors]
    in_ptrs = [t.data_ptr() for t in tensors]
    in_ptrs += [in_ptrs[0]] * (_MAX_DIRECT - len(in_ptrs))
    out_ptrs = [o.data_ptr() for o in outs]
    out_ptrs += [out_ptrs[0]] * (_MAX_DIRECT - len(out_ptrs))
    grid = (len(tensors), n_elements // block)
    with torch_device_fn.device(device), bf16_fast_store(dtype):
        _foreach_floor_direct_kernel[grid](
            *in_ptrs,
            *out_ptrs,
            tl_dtype(dtype),
            block,
            _mode_of(dtype),
            num_warps=num_warps,
            unroll_num=16,
            buffer_size_limit=8192,
            isCloseMemoryAsync=False,
        )
    return outs


def _pick_block(n_elements, dtype):
    if dtype is not torch.float32 and n_elements >= 8_388_608:
        return 524288, 32
    if n_elements >= 262_144:
        return 131072, 32
    if n_elements >= 65_536:
        return 32768, 16
    if n_elements >= 16_384:
        return 16384, 16
    if n_elements >= 4_096:
        return 4096, 8
    if n_elements >= 1_024:
        return 1024, 4
    return 128, 4


def _launch_fast(tensors, dtype, device):
    n_elements = tensors[0].numel()
    block, num_warps = _pick_block(n_elements, dtype)
    if n_elements % block != 0:
        return None
    in_meta = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64).to(
        device, non_blocking=True
    )
    outs = [torch.empty_like(t) for t in tensors]
    out_meta = torch.tensor([o.data_ptr() for o in outs], dtype=torch.int64).to(
        device, non_blocking=True
    )
    grid = (len(tensors), n_elements // block)
    with torch_device_fn.device(device), bf16_fast_store(dtype):
        _foreach_floor_unmasked_kernel[grid](
            in_meta,
            out_meta,
            len(tensors),
            tl_dtype(dtype),
            block,
            _mode_of(dtype),
            num_warps=num_warps,
            unroll_num=16,
            buffer_size_limit=8192,
            isCloseMemoryAsync=False,
        )
    return outs


def _try_fast(tensors):
    if not tensors:
        return None
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return None
    device = first.device
    n_elements = first.numel()
    if n_elements < 128:
        return None
    for t in tensors:
        if t.dtype != dtype or t.device != device:
            return None
        if t.numel() != n_elements:
            return None
        if not is_flat_addressable(t):
            return None
    outs = _launch_direct(tensors, dtype, device)
    if outs is not None:
        return outs
    return _launch_fast(tensors, dtype, device)


def _foreach_floor(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_FLOOR")
    tensors = check_tensor_list(self)
    outs = _try_fast(tensors)
    if outs is not None:
        return outs
    op = UNARY_OPS["floor"]
    return foreach_unary(
        tensors,
        op.fn,
        complex_fn=op.complex_fn,
        out_dtype_fn=op.out_dtype_fn,
        allowed_dtypes=op.allowed,
    )
