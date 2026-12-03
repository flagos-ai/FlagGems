"""Standalone PointwiseDynamic implementation for upstream Triton 3.6.

The dispatch rule mirrors the production design: tensors with the same shape
and stride collapse to one physical rank-1 traversal; all other calls use a
rank-specialized strided traversal.  The module intentionally has no FlagGems
or FlagTree dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import triton
import triton.language as tl


MAX_RANK = 6


@dataclass(frozen=True)
class Policy:
    max_tile_size: int = 512
    max_num_warps: int = 8
    max_grid_size: int = 65536


NVIDIA_H100_POLICY = Policy()


@triton.jit
def _apply_unary(x, OP: tl.constexpr):
    compute = x.to(tl.float32)
    if OP == 0:  # gelu, exact form used by torch.nn.functional.gelu
        return 0.5 * compute * (1.0 + tl.erf(compute * 0.7071067811865476))
    return compute * tl.sigmoid(compute)  # silu


@triton.jit
def _apply_binary(x, y, OP: tl.constexpr):
    if OP == 0:
        return x + y
    return x * y


@triton.jit
def _unary_flat(x, out, n, BLOCK: tl.constexpr, OP: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, _apply_unary(tl.load(x + offsets, mask=mask), OP), mask=mask)


@triton.jit
def _binary_flat(x, y, out, n, BLOCK: tl.constexpr, OP: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    xv = tl.load(x + offsets, mask=mask)
    yv = tl.load(y + offsets, mask=mask)
    tl.store(out + offsets, _apply_binary(xv, yv, OP), mask=mask)


@triton.jit
def _unary_strided(
    x, out, n,
    d0, d1, d2, d3, d4, d5,
    xs0, xs1, xs2, xs3, xs4, xs5,
    os0, os1, os2, os3, os4, os5,
    BLOCK: tl.constexpr, RANK: tl.constexpr, OP: tl.constexpr,
):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < n
    rem = linear
    xo = linear * 0
    oo = linear * 0
    if RANK >= 1:
        i = rem % d5; rem //= d5; xo += i * xs5; oo += i * os5
    if RANK >= 2:
        i = rem % d4; rem //= d4; xo += i * xs4; oo += i * os4
    if RANK >= 3:
        i = rem % d3; rem //= d3; xo += i * xs3; oo += i * os3
    if RANK >= 4:
        i = rem % d2; rem //= d2; xo += i * xs2; oo += i * os2
    if RANK >= 5:
        i = rem % d1; rem //= d1; xo += i * xs1; oo += i * os1
    if RANK >= 6:
        i = rem % d0; xo += i * xs0; oo += i * os0
    tl.store(out + oo, _apply_unary(tl.load(x + xo, mask=mask), OP), mask=mask)


@triton.jit
def _binary_strided(
    x, y, out, n,
    d0, d1, d2, d3, d4, d5,
    xs0, xs1, xs2, xs3, xs4, xs5,
    ys0, ys1, ys2, ys3, ys4, ys5,
    os0, os1, os2, os3, os4, os5,
    BLOCK: tl.constexpr, RANK: tl.constexpr, OP: tl.constexpr,
):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < n
    rem = linear
    xo = linear * 0
    yo = linear * 0
    oo = linear * 0
    if RANK >= 1:
        i = rem % d5; rem //= d5; xo += i * xs5; yo += i * ys5; oo += i * os5
    if RANK >= 2:
        i = rem % d4; rem //= d4; xo += i * xs4; yo += i * ys4; oo += i * os4
    if RANK >= 3:
        i = rem % d3; rem //= d3; xo += i * xs3; yo += i * ys3; oo += i * os3
    if RANK >= 4:
        i = rem % d2; rem //= d2; xo += i * xs2; yo += i * ys2; oo += i * os2
    if RANK >= 5:
        i = rem % d1; rem //= d1; xo += i * xs1; yo += i * ys1; oo += i * os1
    if RANK >= 6:
        i = rem % d0; xo += i * xs0; yo += i * ys0; oo += i * os0
    xv = tl.load(x + xo, mask=mask)
    yv = tl.load(y + yo, mask=mask)
    tl.store(out + oo, _apply_binary(xv, yv, OP), mask=mask)


def _pad(values: Sequence[int], fill: int) -> tuple[int, ...]:
    values = tuple(int(x) for x in values)
    if len(values) > MAX_RANK:
        raise ValueError(f"rank {len(values)} exceeds demo limit {MAX_RANK}")
    return (fill,) * (MAX_RANK - len(values)) + values


def _expanded_stride(tensor: torch.Tensor, shape: Sequence[int]) -> tuple[int, ...]:
    return _pad(torch.broadcast_to(tensor, tuple(shape)).stride(), 0)


def _same_layout(tensors: Sequence[torch.Tensor]) -> bool:
    first = tensors[0]
    return all(t.shape == first.shape and t.stride() == first.stride() for t in tensors[1:])


def _launch(grid_elements: int, policy: Policy) -> tuple[tuple[int], int, int]:
    block = min(policy.max_tile_size, triton.next_power_of_2(max(1, grid_elements)))
    grid = min(policy.max_grid_size, triton.cdiv(grid_elements, block))
    # Kernels use a grid-stride-free launch, so the cap is valid only when it
    # does not truncate work. H100 paper sizes stay below this threshold with
    # the rank-1 physical traversal only after using a sufficiently large grid.
    grid = triton.cdiv(grid_elements, block)
    warps = min(policy.max_num_warps, 8 if block >= 2048 else 4)
    return (grid,), block, warps


def unary(x: torch.Tensor, op: str, *, out: torch.Tensor | None = None,
          force_generic: bool = False, policy: Policy = NVIDIA_H100_POLICY) -> torch.Tensor:
    if op not in ("gelu", "silu"):
        raise ValueError(f"unsupported unary op: {op}")
    out = torch.empty_like(x) if out is None else out
    if out.shape != x.shape:
        raise ValueError("out shape does not match input")
    n = x.numel()
    grid, block, warps = _launch(n, policy)
    op_id = 0 if op == "gelu" else 1
    if not force_generic and _same_layout((x, out)):
        _unary_flat[grid](x, out, n, BLOCK=block, OP=op_id, num_warps=warps)
    else:
        shape = _pad(x.shape, 1)
        _unary_strided[grid](x, out, n, *shape, *_pad(x.stride(), 0),
                             *_pad(out.stride(), 0), BLOCK=block, RANK=x.ndim,
                             OP=op_id, num_warps=warps)
    return out


def binary(x: torch.Tensor, y: torch.Tensor, op: str, *, out: torch.Tensor | None = None,
           force_generic: bool = False, policy: Policy = NVIDIA_H100_POLICY) -> torch.Tensor:
    if op not in ("add", "mul"):
        raise ValueError(f"unsupported binary op: {op}")
    shape = torch.broadcast_shapes(x.shape, y.shape)
    if out is None:
        if x.shape == y.shape and x.stride() == y.stride():
            out = torch.empty_like(x)
        else:
            out = torch.empty(shape, device=x.device, dtype=torch.result_type(x, y))
    if tuple(out.shape) != tuple(shape):
        raise ValueError("out shape does not match broadcast result")
    xb, yb = torch.broadcast_to(x, shape), torch.broadcast_to(y, shape)
    n = out.numel()
    grid, block, warps = _launch(n, policy)
    op_id = 0 if op == "add" else 1
    if not force_generic and _same_layout((xb, yb, out)):
        _binary_flat[grid](xb, yb, out, n, BLOCK=block, OP=op_id, num_warps=warps)
    else:
        padded_shape = _pad(shape, 1)
        _binary_strided[grid](xb, yb, out, n, *padded_shape,
                              *_pad(xb.stride(), 0), *_pad(yb.stride(), 0),
                              *_pad(out.stride(), 0), BLOCK=block, RANK=len(shape),
                              OP=op_id, num_warps=warps)
    return out


def add(x: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
    return binary(x, y, "add", **kwargs)


def mul(x: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
    return binary(x, y, "mul", **kwargs)


def gelu(x: torch.Tensor, **kwargs) -> torch.Tensor:
    return unary(x, "gelu", **kwargs)


def silu(x: torch.Tensor, **kwargs) -> torch.Tensor:
    return unary(x, "silu", **kwargs)


OPERATORS: dict[str, Callable] = {"add": add, "mul": mul, "gelu": gelu, "silu": silu}
