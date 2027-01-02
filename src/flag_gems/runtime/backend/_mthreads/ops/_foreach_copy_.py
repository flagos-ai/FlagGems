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


"""Moore Threads tile selection and strided kernels for aten::_foreach_copy_."""

import logging

import torch
import triton
import triton.language as tl
from torch.autograd.graph import increment_version

from flag_gems.ops._foreach_binary import (
    _copy_validated_pairs,
    _has_inter_pair_alias,
    _launch_group,
    _try_dense_copy,
    _validate_pairs,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

# Moore Threads hardware does not support fp64.
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

_SLOTS = 16
_BLOCK = 1024
_BLOCK_WIDE = 2048
# Above this many elements per tensor the launch is bandwidth bound and the
# wider tile streams better; below it the call is dispatch bound and the
# narrower tile keeps more programs in flight.
_WIDE_NUMEL = 1 << 18
_NUM_WARPS = 4
_MAX_RANK = 8


@libentry()
@triton.jit(
    do_not_specialize=[
        "n",
        "d0",
        "d1",
        "d2",
        "d3",
        "d4",
        "d5",
        "d6",
        "d7",
        "b0",
        "b1",
        "b2",
        "b3",
        "b4",
        "b5",
        "b6",
        "b7",
        "c0",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "c6",
        "c7",
    ]
)
def _strided(
    y_ptr,
    o_ptr,
    n,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n
    rem = offs
    b_off = offs * 0
    c_off = offs * 0
    if RANK >= 8:
        q = rem % d7
        b_off += q * b7
        c_off += q * c7
        rem = rem // d7
    if RANK >= 7:
        q = rem % d6
        b_off += q * b6
        c_off += q * c6
        rem = rem // d6
    if RANK >= 6:
        q = rem % d5
        b_off += q * b5
        c_off += q * c5
        rem = rem // d5
    if RANK >= 5:
        q = rem % d4
        b_off += q * b4
        c_off += q * c4
        rem = rem // d4
    if RANK >= 4:
        q = rem % d3
        b_off += q * b3
        c_off += q * c3
        rem = rem // d3
    if RANK >= 3:
        q = rem % d2
        b_off += q * b2
        c_off += q * c2
        rem = rem // d2
    if RANK >= 2:
        q = rem % d1
        b_off += q * b1
        c_off += q * c1
        rem = rem // d1
    b_off += rem * b0
    c_off += rem * c0
    y = tl.load(y_ptr + b_off, mask=mask, other=0.0)
    tl.store(o_ptr + c_off, y, mask=mask)


def _config(numel):
    return _BLOCK_WIDE if numel >= _WIDE_NUMEL else _BLOCK


def _squeeze_dims(shape):
    """Logical dims with the size-1 axes dropped, plus the kept axis indices.

    Size-1 axes contribute no elements and any stride, so dropping them is
    always safe; adjacent axes are *not* merged, because a merge is only valid
    when every operand of the call agrees on it and the operands here may carry
    different strides for the same shape.
    """
    dims = []
    keep = []
    for i, size in enumerate(shape):
        if size != 1:
            dims.append(size)
            keep.append(i)
    if not dims:
        dims = [1]
        keep = [len(shape) - 1 if shape else 0]
    return dims[::-1], keep[::-1]


def _pad_strides(t, dims, keep):
    """``t``'s strides for the kept axes, padded out to ``_MAX_RANK``."""
    st = t.stride()
    out = [st[i] if i < len(st) else 0 for i in keep]
    return out + [0] * (_MAX_RANK - len(out))


def _launch_strided(o, out, numel):
    dims, keep = _squeeze_dims(tuple(o.shape))
    rank = len(dims)
    if rank > _MAX_RANK:
        raise RuntimeError("foreach _foreach_copy_: unsupported tensor rank")
    pd = dims + [1] * (_MAX_RANK - rank)
    st_b = _pad_strides(o, dims, keep)
    st_c = _pad_strides(out, dims, keep)
    _strided[((numel + _BLOCK - 1) // _BLOCK,)](
        o,
        out,
        numel,
        pd[0],
        pd[1],
        pd[2],
        pd[3],
        pd[4],
        pd[5],
        pd[6],
        pd[7],
        st_b[0],
        st_b[1],
        st_b[2],
        st_b[3],
        st_b[4],
        st_b[5],
        st_b[6],
        st_b[7],
        st_c[0],
        st_c[1],
        st_c[2],
        st_c[3],
        st_c[4],
        st_c[5],
        st_c[6],
        st_c[7],
        RANK=rank,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )


def _use_triton_kernel(t):
    return (
        t.device.type == "musa"
        and t.dtype in _SUPPORTED_DTYPES
        and 0 < t.numel() < 2**31
        and (
            t.is_contiguous()
            or (
                sum(size != 1 for size in t.shape) <= _MAX_RANK
                and all(abs(stride) < 2**31 for stride in t.stride())
            )
        )
    )


def _foreach_copy_(self, src, non_blocking=False):
    logger.debug("GEMS_MTHREADS _FOREACH_COPY_")
    if _try_dense_copy(self, src, block_for_size=_config):
        return None
    pairs = _validate_pairs(self, src)
    if _has_inter_pair_alias(pairs) or any(
        torch._C._is_alias_of(t, o) for t, o in pairs
    ):
        return _copy_validated_pairs(pairs, non_blocking)

    tensors, others = zip(*pairs)
    device = tensors[0].device
    for t, o in pairs:
        if (
            t.device != device
            or o.device != device
            or not _use_triton_kernel(t)
            or not _use_triton_kernel(o)
            or t.shape != o.shape
            or t.is_conj()
            or o.is_conj()
            or t.is_neg()
            or o.is_neg()
            or t._is_zerotensor()
            or o._is_zerotensor()
        ):
            return _copy_validated_pairs(pairs, non_blocking)

    outs = tensors

    chunk = []
    dtype = None
    with torch_device_fn.device(device):
        for t, o, out in zip(tensors, others, outs):
            numel = t.numel()
            if numel == 0:
                continue
            if not (o.is_contiguous() and out.is_contiguous()):
                if chunk:
                    _launch_group(chunk, _config)
                    chunk = []
                _launch_strided(o, out, numel)
                increment_version(out)
                continue
            if dtype is not None and (t.dtype, o.dtype) != dtype:
                if chunk:
                    _launch_group(chunk, _config)
                    chunk = []
            dtype = (t.dtype, o.dtype)
            chunk.append((out, o, numel))
            if len(chunk) == _SLOTS:
                _launch_group(chunk, _config)
                chunk = []
        if chunk:
            _launch_group(chunk, _config)

    return None
