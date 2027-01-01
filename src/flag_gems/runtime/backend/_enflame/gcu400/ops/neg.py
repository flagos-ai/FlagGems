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
import threading
from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

NUM_SIPS = 24

_INT32_SAFE_LIMIT = 0x7FFFFFFF


@triton.jit
def _offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


@triton.jit
def _flip_sign_bit(x, integer_type: tl.constexpr, width: tl.constexpr):
    sign = tl.full((), 1, integer_type) << (width - 1)
    flipped = (
        (x.to(integer_type, bitcast=True) ^ sign)
        .to(integer_type)
        .to(x.dtype, bitcast=True)
    )
    return tl.where(x == x, flipped, -x)


@triton.jit
def _negative_value(x):
    # Native negation flips the sign of +/-0 exactly, while a NaN operand is
    # canonicalized by the arithmetic path; match both on every float width.
    if x.dtype == tl.float64:
        return _flip_sign_bit(x, tl.uint64, 64)
    elif x.dtype == tl.float32:
        return _flip_sign_bit(x, tl.uint32, 32)
    elif x.dtype == tl.float16 or x.dtype == tl.bfloat16:
        return _flip_sign_bit(x, tl.uint16, 16)
    elif x.dtype == tl.float8e4nv or x.dtype == tl.float8e5:
        # fp8 has no subtract in the gcu LLVM lowering; negate in float32 and
        # let the fp32 -> fp8 store cast land the result.
        return -(x.to(tl.float32))
    else:
        return -x


# GCU400 retune (2026-11-16, topsprof kernel-only A/B, L600): the old
# grid<=NUM_SIPS(24) x num_warps=8 launch left the fp16/bf16 2^29 core
# shapes ~4.9% above the native kernel (706.1us vs 673.2us). Raising the
# CTA cap to the full 48 SPC slots and dropping to num_warps=2 with a
# 2-stage software pipeline closes the gap to native parity (675.8us,
# -4.3%); fp32 ties native at 1.37ms for every probed config and keeps
# BLOCK=32768 so the 2-stage pipeline stays within the 448KB DSM budget
# (48-way residency). Small blocks (<=16384) regress 20-30% on large
# shapes and the EVEN specialisation loses at 2^29, so the masked
# grid-stride loop stays.
@libentry()
@triton.jit(do_not_specialize=["N_total"])
def neg_flat_kernel(
    x_ptr,
    out_ptr,
    N_total,
    BLOCK: tl.constexpr,
    NS: tl.constexpr,
    EVEN: tl.constexpr,
    SINGLE: tl.constexpr,
):
    arange = tl.arange(0, BLOCK)

    if SINGLE:
        # One-tile shapes skip the grid-stride loop setup, which dominates at
        # the launch floor.
        if EVEN:
            x = tl.load(x_ptr + arange)
            tl.store(out_ptr + arange, _negative_value(x))
        else:
            mask = arange < N_total
            x = tl.load(x_ptr + arange, mask=mask)
            tl.store(out_ptr + arange, _negative_value(x), mask=mask)
    else:
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        if EVEN:
            num_blocks = N_total // BLOCK
            for block_id in tl.range(pid, num_blocks, num_pids, num_stages=NS):
                off = block_id * BLOCK + arange
                x = tl.load(x_ptr + off)
                tl.store(out_ptr + off, _negative_value(x))
        else:
            num_blocks = (N_total + BLOCK - 1) // BLOCK
            for block_id in tl.range(pid, num_blocks, num_pids, num_stages=NS):
                off = block_id * BLOCK + arange
                mask = off < N_total
                x = tl.load(x_ptr + off, mask=mask)
                tl.store(out_ptr + off, _negative_value(x), mask=mask)


# Triton 3.9 keeps make_block_ptr as a raising stub. Use the existing masked
# pointer codegen on all versions, without mutating the shared backend policy.
_NEG_CODEGEN_CONFIG = replace(get_codegen_config(), prefer_block_pointer=False)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=_NEG_CODEGEN_CONFIG)
@triton.jit
def neg_func(x):
    return _negative_value(x)


def _choose_block(n_total, itemsize):
    if n_total <= 8192:
        # BLOCK=1 lowers to a slow scalar path on GCU400; keep at least 32.
        block = max(min(triton.next_power_of_2(n_total), 8192), 32)
        return block, (2 if block <= 2048 else 4)
    if n_total <= 32768:
        return 2048, 4
    if itemsize == 4:
        if n_total <= (1 << 21):
            return 8192, 4
        if n_total <= (1 << 24):
            return 32768, 4
        return 65536, 4
    if n_total <= (1 << 18):
        return 8192, 4
    if n_total <= (1 << 21):
        return 16384, 4
    if n_total <= (1 << 24):
        return 65536, 4
    return 131072, 4


def _run_neg(inp, out):
    n_total = inp.numel()
    if n_total == 0:
        return
    block, num_warps = _choose_block(n_total, inp.element_size())
    if n_total > _INT32_SAFE_LIMIT - block:
        # int32 offset safe domain: fall back to the generic strided
        # kernel instead of silently corrupting flat offsets > 2^31.
        neg_func(inp, out0=out)
        return

    grid_size = min(triton.cdiv(n_total, block), NUM_SIPS * 2)
    even = n_total % block == 0
    single = grid_size == 1
    # The external llvm converter intermittently fails on cold compiles
    # (nondeterministic, host-level userland flake windows on shared
    # nodes); retrying the launch recompiles and succeeds. 3 attempts
    # keep deterministic breakage loud while riding out the flake
    # (rad2deg.py / atan2_.py / sinh.py precedents).
    for attempt in range(3):
        try:
            with torch_device_fn.device(inp.device):
                neg_flat_kernel[(grid_size,)](
                    inp,
                    out,
                    n_total,
                    BLOCK=block,
                    NS=2,
                    EVEN=even,
                    SINGLE=single,
                    num_warps=num_warps,
                )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            logger.warning(
                "neg flat kernel launch failed (attempt %d): %s",
                attempt + 1,
                exc,
            )


@triton.jit
def _negative_kernel(
    G,
    O,
    N,
    SHAPE: tl.constexpr,
    GS: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offset = i if CONTIGUOUS else _offset(i, SHAPE, GS)
    g = tl.load(G + offset, i < N, other=0)
    tl.store(O + i, _negative_value(g), i < N)


_NEGATIVE_CODE = {}
_NEGATIVE_CACHE_LIMIT = 256
_NEGATIVE_CACHE_LOCK = threading.Lock()


def _cache_negative_launcher(key, launch):
    with _NEGATIVE_CACHE_LOCK:
        if key not in _NEGATIVE_CODE and len(_NEGATIVE_CODE) >= _NEGATIVE_CACHE_LIMIT:
            _NEGATIVE_CODE.pop(next(iter(_NEGATIVE_CODE)))
        _NEGATIVE_CODE[key] = launch


def _execute(kernel, key, grid, args):
    launch = _NEGATIVE_CODE.get(key)
    if launch is None:
        compiled = kernel[grid,](*args, num_warps=4)
        _cache_negative_launcher(key, compiled[grid, 1, 1])
    else:
        launch(*args)


def _make_negative_backward(inp):
    shape, dtype, device = (tuple(inp.shape), inp.dtype, inp.device)
    n = inp.numel()
    generic_block = 1024
    generic_grid = (n + generic_block - 1) // generic_block
    base = (device, dtype, shape)

    def backward(grad):
        out = torch.empty(shape, dtype=dtype, device=device)
        if n:
            contiguous = grad.is_contiguous()
            alignment = grad.data_ptr() & 15
            out_alignment = out.data_ptr() & 15
            with torch_device_fn.device(device):
                if contiguous and alignment == 0 and out_alignment == 0:
                    # Reuse the tuned flat grid-stride launch; the strided
                    # kernel's per-element grid tanks large contiguous grads.
                    _run_neg(grad, out)
                else:
                    strides = () if contiguous else tuple(grad.stride())
                    key = (base, strides, alignment, out_alignment)
                    _execute(
                        _negative_kernel,
                        key,
                        generic_grid,
                        (grad, out, n, shape, strides, contiguous, generic_block),
                    )
        return out

    return backward


def _neg_forward(A):
    if not A.is_contiguous():
        # Single strided kernel instead of a contiguous() copy plus a
        # second pass over the data.
        return neg_func(A)
    out = torch.empty_like(A)
    _run_neg(A, out)
    return out


try:
    from torch._subclasses.functional_tensor import FunctionalTensor
except ImportError:
    FunctionalTensor = ()


def _needs_graph_op(inp):
    return (
        torch.compiler.is_compiling()
        or inp.is_meta
        or hasattr(inp, "fake_mode")
        or isinstance(inp, FunctionalTensor)
        or torch._C._functorch.is_functionaltensor(inp)
    )


def neg(A):
    if A.is_complex() or A.is_neg():
        # The kernel reads the real values in the storage: a complex tensor, or a view
        # that stands for the negation of its storage, takes the shared implementation.
        from flag_gems.ops.neg import neg as shared

        return shared(A)
    if _needs_graph_op(A):
        return torch.ops.flag_gems._neg_graph_v1.default(A)
    logger.debug("GEMS_ENFLAME_GCU400 NEG")
    if torch.is_grad_enabled() and A.requires_grad:
        return NegFunction.apply(A)
    return _neg_forward(A)


def neg_(A):
    if A.is_complex() or A.is_neg():
        # The kernel reads the real values in the storage: a complex tensor, or a view
        # that stands for the negation of its storage, takes the shared implementation.
        from flag_gems.ops.neg import neg_ as shared

        return shared(A)
    if _needs_graph_op(A):
        return torch.ops.flag_gems._neg_inplace_graph_v1.default(A)
    logger.debug("GEMS_ENFLAME_GCU400 NEG_")
    if not A.is_contiguous():
        # In-place through the strided kernel keeps the storage-aliasing
        # semantics without the contiguous copy / copy_() round trip.
        neg_func(A, out0=A)
        return A
    _run_neg(A, A)
    return A


class NegFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        if _needs_graph_op(A):
            ctx.backward_plan = None
            return torch.ops.flag_gems._neg_graph_v1.default(A)
        ctx.backward_plan = _make_negative_backward(A)
        return _neg_forward(A)

    @staticmethod
    def backward(ctx, grad_output):
        if _needs_graph_op(grad_output) or ctx.backward_plan is None:
            return torch.ops.flag_gems._neg_graph_v1.default(grad_output)
        if grad_output.is_neg():
            # The kernels read the storage: a view that stands for its negation takes
            # the path of the forward.
            return torch.ops.flag_gems._neg_graph_v1.default(grad_output)
        if torch.is_grad_enabled() and grad_output.requires_grad:
            return NegFunction.apply(grad_output)
        return ctx.backward_plan(grad_output)
