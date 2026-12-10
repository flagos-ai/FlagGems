"""Dense reductions that keep the input's original dimension order."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.boolean_fast import boolean_outer_reduce
from flag_gems.utils.libentry import libentry


@triton.jit
def reduce_product(a, b):
    return a * b


@libentry()
@triton.jit
def dense_inner_reduce(
    inp,
    out,
    aux,
    M: tl.constexpr,
    N: tl.constexpr,
    OP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if OP == "any" or OP == "all":
        identity = 1 if OP == "all" else 0
        x = tl.load(inp + rows[:, None] * N + cols[None, :], mask, other=identity)
        truth = (x != 0).to(tl.int32)
        lo = tl.min(truth, axis=1) if OP == "all" else tl.max(truth, axis=1)
    elif OP == "prod":
        x = tl.load(inp + rows[:, None] * N + cols[None, :], mask, other=1).to(
            tl.float32
        )
        lo = tl.reduce(x, axis=1, combine_fn=reduce_product)
    elif OP == "min" or OP == "aminmax":
        x = tl.load(
            inp + rows[:, None] * N + cols[None, :], mask, other=float("inf")
        ).to(tl.float32)
        lo, ix = tl.min(x, axis=1, return_indices=True)
    else:
        x = tl.load(
            inp + rows[:, None] * N + cols[None, :], mask, other=-float("inf")
        ).to(tl.float32)
        lo, ix = tl.max(x, axis=1, return_indices=True)
    if OP != "prod" and OP != "any" and OP != "all":
        first_nan = tl.min(tl.where(x != x, cols[None, :], 2147483647), axis=1)
        lo = tl.where(first_nan < N, float("nan"), lo)
        if OP == "min":
            ix = tl.where(first_nan < N, first_nan, ix)
    tl.store(out + rows, lo, rows < M)
    if OP == "aminmax":
        x = tl.where(cols[None, :] < N, x, -float("inf"))
        hi = tl.max(x, axis=1)
        hi = tl.where(first_nan < N, float("nan"), hi)
        tl.store(aux + rows, hi, rows < M)
    elif OP == "min":
        tl.store(aux + rows, ix.to(tl.int64), rows < M)


@libentry()
@triton.jit
def dense_outer_reduce(
    inp,
    out,
    aux,
    N: tl.constexpr,
    K: tl.constexpr,
    OP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    outer = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    ns = tl.arange(0, BLOCK_N)
    if OP == "all":
        value = tl.full((BLOCK_K,), 1, tl.int32)
    elif OP == "any":
        value = tl.full((BLOCK_K,), 0, tl.int32)
    elif OP == "prod":
        value = tl.full((BLOCK_K,), 1, tl.float32)
    elif OP == "min" or OP == "aminmax":
        value = tl.full((BLOCK_K,), float("inf"), tl.float32)
    else:
        value = tl.full((BLOCK_K,), -float("inf"), tl.float32)
    index = tl.zeros((BLOCK_K,), tl.int32)
    if OP == "aminmax":
        high = tl.full((BLOCK_K,), -float("inf"), tl.float32)
    for start in range(tl.cdiv(N, BLOCK_N)):
        n = start * BLOCK_N + ns
        mask = (n[:, None] < N) & (cols[None, :] < K)
        if OP == "any" or OP == "all":
            identity = 1 if OP == "all" else 0
            x = tl.load(
                inp + (outer * N + n[:, None]) * K + cols[None, :],
                mask,
                other=identity,
            )
            truth = (x != 0).to(tl.int32)
            current = tl.min(truth, axis=0) if OP == "all" else tl.max(truth, axis=0)
        elif OP == "prod":
            x = tl.load(
                inp + (outer * N + n[:, None]) * K + cols[None, :], mask, other=1
            ).to(tl.float32)
            current = tl.reduce(x, axis=0, combine_fn=reduce_product)
        elif OP == "min" or OP == "aminmax":
            x = tl.load(
                inp + (outer * N + n[:, None]) * K + cols[None, :],
                mask,
                other=float("inf"),
            ).to(tl.float32)
            current, local_index = tl.min(x, axis=0, return_indices=True)
            update = (current < value) | ((current != current) & (value == value))
        else:
            x = tl.load(
                inp + (outer * N + n[:, None]) * K + cols[None, :],
                mask,
                other=-float("inf"),
            ).to(tl.float32)
            current, local_index = tl.max(x, axis=0, return_indices=True)
            update = (current > value) | ((current != current) & (value == value))
        if OP == "all":
            value &= current
        elif OP == "any":
            value |= current
        elif OP == "prod":
            value *= current
        else:
            first_nan = tl.min(tl.where(x != x, ns[:, None], 2147483647), axis=0)
            current = tl.where(first_nan < BLOCK_N, float("nan"), current)
            local_index = tl.where(first_nan < BLOCK_N, first_nan, local_index)
            if OP == "min" or OP == "aminmax":
                update = (current < value) | ((current != current) & (value == value))
            else:
                update = (current > value) | ((current != current) & (value == value))
            value = tl.where(update, current, value)
            index = tl.where(update, start * BLOCK_N + local_index, index)
        if OP == "aminmax":
            x = tl.where(n[:, None] < N, x, -float("inf"))
            current_high = tl.max(x, axis=0)
            current_high = tl.where(first_nan < BLOCK_N, float("nan"), current_high)
            high = tl.maximum(high, current_high)
    offset = outer * K + cols
    tl.store(out + offset, value, cols < K)
    if OP == "aminmax":
        tl.store(aux + offset, high, cols < K)
    elif OP == "min":
        tl.store(aux + offset, index.to(tl.int64), cols < K)


def fast_reduce_dim(inp, dim, keepdim, op):
    """Return None when the generic strided/large-dimension path is needed."""
    if op not in ("all", "any", "amax", "min", "aminmax", "prod"):
        return None
    if inp.ndim == 0 or not -inp.ndim <= dim < inp.ndim:
        return None
    if not inp.is_contiguous() or inp.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return None
    dim %= inp.ndim
    n = inp.shape[dim]
    m = math.prod(inp.shape[:dim])
    k = math.prod(inp.shape[dim + 1 :])
    if n == 0 or m == 0 or k == 0 or n > 8192 or inp.numel() >= 2**31:
        return None
    shape = list(inp.shape)
    shape[dim] = 1
    output_dtype = torch.bool if op in ("all", "any") else inp.dtype
    out = torch.empty(shape, dtype=output_dtype, device=inp.device)
    if op == "min":
        aux = torch.empty(shape, dtype=torch.int64, device=inp.device)
    elif op == "aminmax":
        aux = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    else:
        aux = out
    with torch_device_fn.device(inp.device):
        if k == 1:
            block_n = triton.next_power_of_2(n)
            block_m = max(1, min(4, 1024 // block_n))
            dense_inner_reduce[(triton.cdiv(m, block_m),)](
                inp,
                out,
                aux,
                m,
                n,
                op,
                block_m,
                block_n,
                num_warps=4 if block_n <= 2048 else 8,
            )
        elif op in ("all", "any"):
            boolean_outer_reduce[(m * triton.cdiv(k, 128),)](
                inp,
                out,
                n,
                k,
                op == "all",
                min(32, triton.next_power_of_2(n)),
                128,
                num_warps=4,
            )
        else:
            dense_outer_reduce[(m, triton.cdiv(k, 128))](
                inp,
                out,
                aux,
                n,
                k,
                op,
                min(32, triton.next_power_of_2(n)),
                128,
                num_warps=4,
            )
    if not keepdim:
        out = out.squeeze(dim)
        aux = aux.squeeze(dim)
    return (out, aux) if op in ("min", "aminmax") else out
