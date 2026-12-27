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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name

_MAX_RANK = 8
_MAX_GRID = 65535
_INT32_LIMIT = 0x7FFFFFFF

_DTYPE_CODE = {
    torch.float32: 1,
    torch.float64: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.float16: 5,
    torch.bfloat16: 6,
    torch.int16: 7,
    torch.int8: 8,
    torch.uint8: 9,
    torch.float8_e4m3fn: 1,
    torch.float8_e5m2: 1,
}
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


@triton.jit
def _ne_cmp(a, b, CAST: tl.constexpr):
    if CAST == 1:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    elif CAST == 2:
        a = a.to(tl.float64)
        b = b.to(tl.float64)
    elif CAST == 3:
        a = a.to(tl.int32)
        b = b.to(tl.int32)
    elif CAST == 4:
        a = a.to(tl.int64)
        b = b.to(tl.int64)
    elif CAST == 5:
        a = a.to(tl.float16)
        b = b.to(tl.float16)
    elif CAST == 6:
        a = a.to(tl.bfloat16)
        b = b.to(tl.bfloat16)
    elif CAST == 7:
        a = a.to(tl.int16)
        b = b.to(tl.int16)
    elif CAST == 8:
        a = a.to(tl.int8)
        b = b.to(tl.int8)
    elif CAST == 9:
        a = a.to(tl.uint8)
        b = b.to(tl.uint8)
    return a != b


@triton.jit(do_not_specialize=["n"])
def _not_equal_strided_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n,
    sa0,
    sa1,
    sa2,
    sa3,
    sa4,
    sa5,
    sa6,
    sa7,
    sb0,
    sb1,
    sb2,
    sb3,
    sb4,
    sb5,
    sb6,
    sb7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    BLOCK: tl.constexpr,
    CAST: tl.constexpr,
):
    pid = tl.program_id(0)
    ncta = tl.num_programs(0)
    step = ncta * BLOCK
    start0 = pid * BLOCK
    for start in tl.range(start0, n, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        idx = offs
        oa = tl.zeros((BLOCK,), dtype=tl.int32)
        ob = tl.zeros((BLOCK,), dtype=tl.int32)
        i7 = idx % s7
        idx = idx // s7
        oa += i7 * sa7
        ob += i7 * sb7
        i6 = idx % s6
        idx = idx // s6
        oa += i6 * sa6
        ob += i6 * sb6
        i5 = idx % s5
        idx = idx // s5
        oa += i5 * sa5
        ob += i5 * sb5
        i4 = idx % s4
        idx = idx // s4
        oa += i4 * sa4
        ob += i4 * sb4
        i3 = idx % s3
        idx = idx // s3
        oa += i3 * sa3
        ob += i3 * sb3
        i2 = idx % s2
        idx = idx // s2
        oa += i2 * sa2
        ob += i2 * sb2
        i1 = idx % s1
        idx = idx // s1
        oa += i1 * sa1
        ob += i1 * sb1
        i0 = idx % s0
        oa += i0 * sa0
        ob += i0 * sb0
        a = tl.load(a_ptr + oa, mask=mask, other=0.0)
        b = tl.load(b_ptr + ob, mask=mask, other=0.0)
        tl.store(o_ptr + offs, _ne_cmp(a, b, CAST), mask=mask)


def _broadcast_strides(t, out_shape):
    nd = len(out_shape)
    res = [0] * nd
    off = nd - t.dim()
    for i in range(t.dim()):
        if t.shape[i] == 1 and out_shape[off + i] != 1:
            res[off + i] = 0
        else:
            res[off + i] = t.stride(i)
    return res


def not_equal_broadcast(A, B):
    out_shape = torch.broadcast_shapes(A.shape, B.shape)
    n = 1
    for dim in out_shape:
        n *= dim
    if n == 0:
        return torch.empty(out_shape, dtype=torch.bool, device=A.device)
    if n >= _INT32_LIMIT or A.numel() >= _INT32_LIMIT or B.numel() >= _INT32_LIMIT:
        return not_equal_func(A, B)
    out = torch.empty(out_shape, dtype=torch.bool, device=A.device)
    if len(out_shape) > _MAX_RANK:
        raise NotImplementedError("not_equal: rank above 8 is not supported")
    pad = _MAX_RANK - len(out_shape)
    sa = [0] * pad + _broadcast_strides(A, out_shape)
    sb = [0] * pad + _broadcast_strides(B, out_shape)
    shp = [1] * pad + list(out_shape)
    cast = (
        0
        if A.dtype is B.dtype and A.dtype not in _FP8_DTYPES
        else _DTYPE_CODE.get(torch.promote_types(A.dtype, B.dtype), 1)
    )
    block = 1024
    grid = (min(triton.cdiv(n, block), _MAX_GRID),)
    _not_equal_strided_kernel[grid](
        A,
        B,
        out,
        n,
        sa[0],
        sa[1],
        sa[2],
        sa[3],
        sa[4],
        sa[5],
        sa[6],
        sa[7],
        sb[0],
        sb[1],
        sb[2],
        sb[3],
        sb[4],
        sb[5],
        sb[6],
        sb[7],
        shp[0],
        shp[1],
        shp[2],
        shp[3],
        shp[4],
        shp[5],
        shp[6],
        shp[7],
        BLOCK=block,
        CAST=cast,
        num_warps=4,
    )
    return out


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def not_equal_func(x, y):  # b2
    # Compare in the operand class: fp32 rounds integers above 2**24.
    if x.dtype.is_fp64() or y.dtype.is_fp64():
        result = x.to(tl.float64) != y.to(tl.float64)
    elif x.dtype.is_floating() or y.dtype.is_floating():
        result = x.to(tl.float32) != y.to(tl.float32)
    else:
        result = x.to(tl.int64) != y.to(tl.int64)
    return result


def not_equal(A, B):
    if A.device != B.device:
        if A.device.type == device:
            B = B.to(A.device)
        else:
            A = A.to(B.device)
    logger.debug("GEMS_ENFLAME_GCU400 NOT_EQUAL")
    return not_equal_func(A, B)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def not_equal_func_scalar(x, y):
    return x.to(tl.float32) != y.to(tl.float32)


def not_equal_scalar(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 NOT_EQUAL_SCALAR")
    return not_equal_func_scalar(A, B)
