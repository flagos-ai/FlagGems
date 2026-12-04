"""Small Triton language helpers used by the retained unary operators."""

import triton
import triton.language as tl


@triton.jit
def program_id(axis: tl.constexpr):
    return tl.program_id(axis).to(tl.int64)


@triton.jit
def num_programs(axis: tl.constexpr):
    return tl.num_programs(axis).to(tl.int64)


@triton.jit
def div_rn(x, y):
    return x / y
