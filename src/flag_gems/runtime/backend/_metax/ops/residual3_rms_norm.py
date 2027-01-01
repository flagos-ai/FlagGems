# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice


@triton.jit
def retained(A, B, C, W, P, Y):
    i = tl.program_id(0)
    k = tl.arange(0, 2048)[None, :]
    lower = i * 4096 + k
    upper = lower + 2048
    a = tl.load(A + lower).to(tl.float32)
    b = tl.load(B + lower).to(tl.float32)
    c = tl.load(C + lower).to(tl.float32)
    d = tl.load(A + upper).to(tl.float32)
    e = tl.load(B + upper).to(tl.float32)
    f = tl.load(C + upper).to(tl.float32)
    x = a + (b + c)
    u = d + (e + f)
    tl.store(P + lower, x)
    tl.store(P + upper, u)
    # Reduce corresponding elements from both halves before the row sum.
    t = tl.full((1, 2048), 0.0, tl.float32)
    t = t + x * x
    t = t + u * u
    r = libdevice.rsqrt(tl.sum(t, 1)[:, None] / 4096.0 + 1.0e-6)
    y = x * r * tl.load(W + k).to(tl.float32)
    z = u * r * tl.load(W + k + 2048).to(tl.float32)
    tl.store(Y + lower, y)
    tl.store(Y + upper, z)
