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

"""In-place ldexp: self = self * 2**other  (aten::ldexp_ semantics).

Target measurements showed torch's in-place kernel is
    self <- self * exp2(other.to(self.dtype))
with the power of two evaluated in `self`'s dtype, so the exponent saturates in
that dtype (fp16: 2**16 -> inf, 2**-30 -> 0; bf16/fp32 analogous; fp64 in fp64).
Reproducing that structure gives bit-exact agreement for fp16/bf16/fp32 and
<=1 ulp for fp64 (torch uses pow there).

The literal multiply turns the saturating cases 0*inf and inf*0 into NaN, which
IEEE ldexp does not do, so `_scale` restores signed zero / signed infinity for
those two combinations (a NaN operand still propagates).

Two kernels:
  * _ldexp_flat : fast path, contiguous self, exponent either flat or scalar
  * _ldexp_gen  : correctness path for non-contiguous self / broadcast exponent
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAX_DIMS = 8

_N_FLAT = 0  # exponent offset == flat offset
_N_ZERO = 1  # exponent has a single value

_INT_DTYPE_NAMES = {
    torch.uint8: "Byte",
    torch.int8: "Char",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.bool: "Bool",
}


@triton.jit
def _scale(x, p):
    """x * 2**p with IEEE-ldexp handling of the saturation cases.

    The power of two is saturated in the operand dtype (2**n -> inf / 0), so a
    literal multiply turns 0*inf and inf*0 into NaN.  ldexp keeps signed zero and
    signed infinity; only a NaN operand (input or exponent) propagates.
    """
    y = x * p
    keep = ((x == 0.0) | (tl.abs(x) == float("inf"))) & (p == p)
    return tl.where(keep, x, y)


@triton.jit
def _ldexp_flat(
    X, N, numel, NMODE: tl.constexpr, IS_FP64: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    if NMODE == 0:
        nn = tl.load(N + offs, mask=mask)
    else:
        nn = tl.load(N)
    if IS_FP64:
        y = _scale(x, tl.exp2(nn.to(tl.float64)))
    else:
        p = tl.exp2(nn.to(tl.float32)).to(x.dtype)
        y = _scale(x, p)
    tl.store(X + offs, y.to(x.dtype), mask=mask)


@triton.jit
def _ldexp_gen(
    X,
    N,
    numel,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    XS0,
    XS1,
    XS2,
    XS3,
    XS4,
    XS5,
    XS6,
    XS7,
    NS0,
    NS1,
    NS2,
    NS3,
    NS4,
    NS5,
    NS6,
    NS7,
    RANK: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    rem = offs
    x_off = tl.zeros((BLOCK,), dtype=tl.int32)
    n_off = tl.zeros((BLOCK,), dtype=tl.int32)

    if RANK >= 1:
        idx = rem % S0
        rem = rem // S0
        x_off += idx * XS0
        n_off += idx * NS0
    if RANK >= 2:
        idx = rem % S1
        rem = rem // S1
        x_off += idx * XS1
        n_off += idx * NS1
    if RANK >= 3:
        idx = rem % S2
        rem = rem // S2
        x_off += idx * XS2
        n_off += idx * NS2
    if RANK >= 4:
        idx = rem % S3
        rem = rem // S3
        x_off += idx * XS3
        n_off += idx * NS3
    if RANK >= 5:
        idx = rem % S4
        rem = rem // S4
        x_off += idx * XS4
        n_off += idx * NS4
    if RANK >= 6:
        idx = rem % S5
        rem = rem // S5
        x_off += idx * XS5
        n_off += idx * NS5
    if RANK >= 7:
        idx = rem % S6
        rem = rem // S6
        x_off += idx * XS6
        n_off += idx * NS6
    if RANK >= 8:
        idx = rem % S7
        rem = rem // S7
        x_off += idx * XS7
        n_off += idx * NS7

    x = tl.load(X + x_off, mask=mask)
    nn = tl.load(N + n_off, mask=mask)
    if IS_FP64:
        y = _scale(x, tl.exp2(nn.to(tl.float64)))
    else:
        p = tl.exp2(nn.to(tl.float32)).to(x.dtype)
        y = _scale(x, p)
    tl.store(X + x_off, y.to(x.dtype), mask=mask)


def _broadcast_shape(a, b):
    nd = max(len(a), len(b))
    out = []
    for i in range(nd):
        da = a[len(a) - 1 - i] if i < len(a) else 1
        db = b[len(b) - 1 - i] if i < len(b) else 1
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            raise RuntimeError(
                "The size of tensor a ({}) must match the size of tensor b ({}) "
                "at non-singleton dimension {}".format(da, db, nd - 1 - i)
            )
    out.reverse()
    return tuple(out)


def _launch_config(numel):
    if numel <= 1024:
        return 256, 2
    if numel <= 1 << 18:
        return 1024, 4
    return 2048, 4


def ldexp_(self, other):
    logger.debug("GEMS_METAX LDEXP_")
    if not isinstance(self, torch.Tensor):
        raise TypeError("ldexp_(): argument 'self' must be Tensor")
    if not isinstance(other, torch.Tensor):
        raise TypeError("ldexp_(): argument 'other' must be Tensor")
    if not (self.is_floating_point() or self.is_complex()):
        raise RuntimeError(
            "result type Float can't be cast to the desired output type "
            + _INT_DTYPE_NAMES.get(self.dtype, "Int")
        )

    # torch refuses to write through a view whose elements alias each other
    for size, stride in zip(self.shape, self.stride()):
        if size > 1 and stride == 0:
            raise RuntimeError(
                "unsupported operation: more than one element of the written-to "
                "tensor refers to a single memory location. Please clone() the "
                "tensor before performing the operation."
            )

    self_shape = tuple(self.shape)
    bshape = _broadcast_shape(self_shape, tuple(other.shape))
    if bshape != self_shape:
        raise RuntimeError(
            "output with shape {} doesn't match the broadcast shape {}".format(
                list(self_shape), list(bshape)
            )
        )

    numel = self.numel()
    if numel == 0:
        return self

    # torch validates the promoted result dtype against the in-place destination
    # before computing (e.g. a complex exponent cannot be written into a real
    # self). flag_gems.copy_ would otherwise coerce it.
    from flag_gems.ops.ldexp import _copy_result, _ldexp_impl, _result_dtype

    result_dtype = _result_dtype(self, other)
    if not torch.can_cast(result_dtype, self.dtype):
        raise RuntimeError(
            f"result type {result_dtype} can't be cast to the desired output "
            f"type {self.dtype}"
        )

    # The kernels in this module approximate ldexp as `x * 2**e` saturated in
    # the operand dtype: 2**e overflows for e beyond the dtype's exponent range
    # even when x*2**e is finite, and ldexp(0, inf) becomes 0 instead of NaN.
    # Evaluate the functional implementation instead (true exponent adjustment,
    # complex operands supported) and copy the result back. Its out= overload is
    # deliberately not used: it rejects the partial self/other overlap that
    # in-place ldexp permits, and the zero-stride check above already enforces
    # torch's in-place aliasing rule.
    if (
        self.is_floating_point()
        and other.is_floating_point()
        and not self.is_complex()
        and not other.is_complex()
        and (self.dtype != result_dtype or other.dtype != result_dtype)
    ):
        # Mixed float dtypes make the promoted pointwise kernel hit a MACA
        # compiler failure (PassManager). Evaluate the same arithmetic with
        # both operands in the promoted dtype instead, and round the result
        # back on the source side: the metax pointwise copy kernel also fails
        # to compile for a mixed-precision cast.
        result = _ldexp_impl(self.to(result_dtype), other.to(result_dtype))
        result = result.to(self.dtype)
    else:
        result = _ldexp_impl(self, other)
    return _copy_result(self, result)
