"""The tensor-tensor multiply operator generated from its scalar definition."""

import triton

from flag_gems.utils import pointwise_dynamic


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def mul_func(x, y):
    return x * y


def mul(x, y):
    return mul_func(x, y)
