"""Exact integer GCD using the EVAS unsigned 32-bit remainder primitive."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.gcd import gcd as _generic_gcd
from flag_gems.runtime import torch_device_fn

from .wide_arithmetic import _expand_contiguous, _validate_out

logger = logging.getLogger(__name__)


@triton.jit
def _gcd(source_a, source_b, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    a = tl.load(source_a + offsets, mask, 0).to(tl.int32)
    b = tl.load(source_b + offsets, mask, 0).to(tl.int32)
    ua, ub = a.to(tl.uint32), b.to(tl.uint32)
    minimum: tl.constexpr = (
        -32768 if source_a.dtype.element_ty == tl.int16 else -2147483648
    )
    # ATen retains a negative abs(INT_MIN) and uses signed remainders for
    # that case. Track its sign separately from the unsigned magnitude.
    sign_a = (a == minimum).to(tl.int32)
    sign_b = (b == minimum).to(tl.int32)
    a = tl.where(a < 0, 0 - ua, ua)
    b = tl.where(b < 0, 0 - ub, ub)
    # Consecutive Fibonacci numbers maximize Euclid's iterations. 46 rounds
    # cover every u32 pair, including the magnitude of signed INT_MIN.
    for _ in range(46):
        active = b != 0
        remainder = a % tl.where(active, b, 1)
        next_sign_a = tl.where(active, sign_b, sign_a)
        sign_b = tl.where(active & (remainder != 0), sign_a, 0)
        sign_a = next_sign_a
        a = tl.where(active, b, a)
        b = tl.where(active, remainder, 0)
    a = tl.where(sign_a != 0, 0 - a, a)
    tl.store(out + offsets, a.to(out.dtype.element_ty), mask)


def gcd(self, other, *, out=None):
    logger.debug("GEMS_EVAS GCD")
    dtype = torch.result_type(self, other)
    if dtype not in (torch.int16, torch.int32):
        return _generic_gcd(self, other, out=out)
    device = next((x.device for x in (self, other) if x.device.type == "lpu"), None)
    if device is None:
        return _generic_gcd(self, other, out=out)
    for tensor in (self, other):
        if tensor.device != device and not (
            tensor.device.type == "cpu" and tensor.ndim == 0
        ):
            raise RuntimeError("Expected all tensors to be on the same device")
    shape = torch.broadcast_shapes(self.shape, other.shape)
    if out is not None:
        _validate_out(out, shape, dtype, device)
    direct = out is not None and out.dtype == dtype and out.is_contiguous()
    result = out if direct else torch.empty(shape, dtype=dtype, device=device)
    if result.numel():
        a = _expand_contiguous(self.to(device=device, dtype=dtype), shape)
        b = _expand_contiguous(other.to(device=device, dtype=dtype), shape)
        with torch_device_fn.device(device):
            _gcd[(triton.cdiv(result.numel(), 512),)](
                a, b, result, result.numel(), BLOCK=512
            )
    if out is not None and not direct:
        out.copy_(result)
        return out
    return result


def gcd_out(self, other, *, out=None):
    logger.debug("GEMS_EVAS GCD_OUT")
    return gcd(self, other, out=out)
