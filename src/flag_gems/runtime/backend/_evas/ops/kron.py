"""Kronecker products with static coordinates and no device-side batch map."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _kron_kernel(
    a,
    b,
    out,
    a_shape: tl.constexpr,
    b_shape: tl.constexpr,
    a_strides: tl.constexpr,
    b_strides: tl.constexpr,
    shape: tl.constexpr,
    numel: tl.constexpr,
    IS_BOOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    remaining = offsets
    a_offset = tl.full((BLOCK,), 0, tl.int32)
    b_offset = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        remaining //= shape[axis]
        a_offset += (coordinate // b_shape[axis]) * a_strides[axis]
        b_offset += (coordinate % b_shape[axis]) * b_strides[axis]
    av = tl.load(a + a_offset, valid, other=0)
    bv = tl.load(b + b_offset, valid, other=0)
    if IS_BOOL:
        result = av & bv
    else:
        result = av * bv
    tl.store(out + offsets, result, valid)


def kron(a, b):
    logger.debug("GEMS_EVAS KRON")
    if a.device != b.device:
        raise RuntimeError("kron expects tensors on the same device")
    dtype = torch.promote_types(a.dtype, b.dtype)
    if dtype in (
        torch.int64,
        torch.float64,
        torch.complex32,
        torch.complex64,
        torch.complex128,
    ):
        raise NotImplementedError(
            "EVAS kron supports real floating types up to float32 and integers up to int32"
        )
    rank = max(a.ndim, b.ndim)
    a_shape = (1,) * (rank - a.ndim) + tuple(a.shape)
    b_shape = (1,) * (rank - b.ndim) + tuple(b.shape)
    a_strides = (0,) * (rank - a.ndim) + tuple(a.stride())
    b_strides = (0,) * (rank - b.ndim) + tuple(b.stride())
    shape = tuple(x * y for x, y in zip(a_shape, b_shape))
    out = torch.empty(shape, dtype=dtype, device=a.device)
    if out.numel():
        _kron_kernel[(triton.cdiv(out.numel(), 512),)](
            a,
            b,
            out,
            a_shape,
            b_shape,
            a_strides,
            b_strides,
            shape,
            out.numel(),
            IS_BOOL=dtype == torch.bool,
            BLOCK=512,
            num_warps=1,
            num_stages=1,
        )
    return out
