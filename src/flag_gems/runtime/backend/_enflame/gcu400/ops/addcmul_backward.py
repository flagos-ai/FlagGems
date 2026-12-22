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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

# Flat-kernel hyperparameters (mirror the addcmul forward fast path tiers).
_GRID_CAP = 48  # Fixed grid cap matching the GCU400 SIP topology
_TINY_ELEMS = 4096  # Below this the shape fits one program; pick block from n
_BLOCK_MID = 4096
_BLOCK_WIDE_FP32 = 32768
_BLOCK_WIDE_16BIT = 65536
_EXACT_TRIP_THRESHOLD = 512


@pointwise_dynamic(
    is_tensor=[True, True, True, False],
    promotion_methods=[
        (0, 1, 2, "DEFAULT"),
        (0, 1, 2, "DEFAULT"),
        (0, 1, 2, "DEFAULT"),
    ],
    num_outputs=3,
)
@triton.jit
def addcmul_backward_kernel(grad_output, tensor1, tensor2, value):
    grad_self = grad_output
    scaled_tensor2 = (tensor2.to(tl.float32) * value).to(tensor2.dtype)
    scaled_tensor1 = (tensor1.to(tl.float32) * value).to(tensor1.dtype)
    grad_tensor1 = grad_output * scaled_tensor2
    grad_tensor2 = grad_output * scaled_tensor1
    return grad_self, grad_tensor1, grad_tensor2


@triton.jit
def _addcmul_backward_flat_single(
    GO,
    T1,
    T2,
    G1,
    G2,
    VALUE,
    BLOCK: tl.constexpr,
    HP: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    go = tl.load(GO + off)
    t1 = tl.load(T1 + off)
    t2 = tl.load(T2 + off)
    if HP:
        t2s = (t2.to(tl.float32) * VALUE).to(G1.dtype.element_ty)
        t1s = (t1.to(tl.float32) * VALUE).to(G2.dtype.element_ty)
    else:
        t2s = t2 * VALUE
        t1s = t1 * VALUE
    tl.store(G1 + off, go * t2s)
    tl.store(G2 + off, go * t1s)


@triton.jit
def _addcmul_backward_flat_masked(
    GO,
    T1,
    T2,
    G1,
    G2,
    N,
    VALUE,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
    HP: tl.constexpr,
):
    pid = tl.program_id(0)
    num_tile = (N + BLOCK - 1) // BLOCK
    for tile in tl.range(pid, num_tile, GRID):
        off = tile * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        go = tl.load(GO + off, mask=mask, other=0)
        t1 = tl.load(T1 + off, mask=mask, other=0)
        t2 = tl.load(T2 + off, mask=mask, other=0)
        if HP:
            t2s = (t2.to(tl.float32) * VALUE).to(G1.dtype.element_ty)
            t1s = (t1.to(tl.float32) * VALUE).to(G2.dtype.element_ty)
        else:
            t2s = t2 * VALUE
            t1s = t1 * VALUE
        tl.store(G1 + off, go * t2s, mask=mask)
        tl.store(G2 + off, go * t1s, mask=mask)


@triton.jit
def _addcmul_backward_flat_dyn(
    GO,
    T1,
    T2,
    G1,
    G2,
    VALUE,
    NUM_TILE,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
    HP: tl.constexpr,
):
    pid = tl.program_id(0)
    for tile in tl.range(pid, NUM_TILE, GRID):
        off = tile * BLOCK + tl.arange(0, BLOCK)
        go = tl.load(GO + off)
        t1 = tl.load(T1 + off)
        t2 = tl.load(T2 + off)
        if HP:
            t2s = (t2.to(tl.float32) * VALUE).to(G1.dtype.element_ty)
            t1s = (t1.to(tl.float32) * VALUE).to(G2.dtype.element_ty)
        else:
            t2s = t2 * VALUE
            t1s = t1 * VALUE
        tl.store(G1 + off, go * t2s)
        tl.store(G2 + off, go * t1s)


@triton.jit
def _addcmul_backward_flat_exact(
    GO,
    T1,
    T2,
    G1,
    G2,
    VALUE,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
    HP: tl.constexpr,
    NUM_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    for tile in tl.range(pid, NUM_TILE, GRID):
        off = tile * BLOCK + tl.arange(0, BLOCK)
        go = tl.load(GO + off)
        t1 = tl.load(T1 + off)
        t2 = tl.load(T2 + off)
        if HP:
            t2s = (t2.to(tl.float32) * VALUE).to(G1.dtype.element_ty)
            t1s = (t1.to(tl.float32) * VALUE).to(G2.dtype.element_ty)
        else:
            t2s = t2 * VALUE
            t1s = t1 * VALUE
        tl.store(G1 + off, go * t2s)
        tl.store(G2 + off, go * t1s)


def _flat_block_and_warps(n, element_size):
    if n <= _TINY_ELEMS:
        return max(1024, triton.next_power_of_2(n)), 8
    cap = _BLOCK_WIDE_FP32 if element_size == 4 else _BLOCK_WIDE_16BIT
    block = max(_BLOCK_MID, triton.next_power_of_2(triton.cdiv(n, 2 * _GRID_CAP)))
    return min(cap, block), 4


def try_addcmul_backward_flat(grad_output, tensor1, tensor2, value):
    """Runs the flat 1D fused backward when shapes/dtypes match and inputs are contiguous.

    Returns the (grad_self, grad_tensor1, grad_tensor2) tuple when handled, or None so the
    caller falls back to the broadcast-capable pointwise_dynamic kernel.
    """
    if not isinstance(value, (int, float)):
        return None
    shape = grad_output.shape
    if tensor1.shape != shape or tensor2.shape != shape:
        return None
    if grad_output.dtype != tensor1.dtype or grad_output.dtype != tensor2.dtype:
        return None
    if not (
        grad_output.is_contiguous()
        and tensor1.is_contiguous()
        and tensor2.is_contiguous()
    ):
        return None

    n = grad_output.numel()
    if n == 0:
        return (
            grad_output,
            torch.empty_like(grad_output),
            torch.empty_like(grad_output),
        )

    g1 = torch.empty_like(grad_output)
    g2 = torch.empty_like(grad_output)
    block, num_warps = _flat_block_and_warps(n, grad_output.element_size())
    num_tile = triton.cdiv(n, block)
    grid = min(_GRID_CAP, num_tile)
    high_precision = grad_output.dtype in (torch.float16, torch.bfloat16)
    if num_tile == 1 and n == block:
        _addcmul_backward_flat_single[(1,)](
            grad_output,
            tensor1,
            tensor2,
            g1,
            g2,
            value,
            block,
            high_precision,
            num_warps=num_warps,
        )
    elif num_tile == 1 or n % block:
        _addcmul_backward_flat_masked[(grid,)](
            grad_output,
            tensor1,
            tensor2,
            g1,
            g2,
            n,
            value,
            block,
            _GRID_CAP,
            high_precision,
            num_warps=num_warps,
        )
    elif n // block >= _EXACT_TRIP_THRESHOLD:
        _addcmul_backward_flat_exact[(grid,)](
            grad_output,
            tensor1,
            tensor2,
            g1,
            g2,
            value,
            block,
            _GRID_CAP,
            high_precision,
            n // block,
            num_warps=num_warps,
        )
    else:
        _addcmul_backward_flat_dyn[(grid,)](
            grad_output,
            tensor1,
            tensor2,
            g1,
            g2,
            value,
            n // block,
            block,
            _GRID_CAP,
            high_precision,
            num_warps=num_warps,
        )
    return grad_output, g1, g2


def addcmul_backward(grad_output, tensor1, tensor2, value=1.0):
    """Return all three addcmul gradients from one fused Triton launch."""
    logger.debug("GEMS_ENFLAME_GCU400 ADDCMUL_BACKWARD")
    flat = try_addcmul_backward_flat(grad_output, tensor1, tensor2, value)
    if flat is not None:
        return flat
    grad_self = torch.empty_like(grad_output)
    grad_tensor1 = torch.empty_like(grad_output)
    grad_tensor2 = torch.empty_like(grad_output)
    addcmul_backward_kernel(
        grad_output,
        tensor1,
        tensor2,
        value,
        out0=grad_self,
        out1=grad_tensor1,
        out2=grad_tensor2,
    )
    return grad_self, grad_tensor1, grad_tensor2
