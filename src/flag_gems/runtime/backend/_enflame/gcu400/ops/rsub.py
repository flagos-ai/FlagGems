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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def rsub_func(x, y, alpha):
    return y - x * alpha


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def rsub_func_tensor_scalar(x, y, alpha):
    return y - x * alpha


def rsub_scalar(A, B, alpha=1):
    logger.debug("GEMS_ENFLAME_GCU400 RSUB_SCALAR")
    return rsub_func_tensor_scalar(A, B, alpha)


# ---- flat fast path: same-shape contiguous tensors, one pass over data ----
# Tile policy measured on GCU400 (2026-11-18):
#   * a large BLOCK amortizes per-tile address setup and lifts effective
#     bandwidth from ~1.2 TB/s to ~1.75 TB/s for fp32;
#   * 2-byte dtypes need the full 24-SIP fan-out at large sizes, otherwise the
#     write path stays ~13% below the torch reference;
#   * mid/small tensors prefer a small 8K tile: 16K+ tiles under-fill the
#     pipeline and lose up to 25% in the launch-bound regime.
_LARGE_NUMEL = 8 * 1024 * 1024
_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


def _select_tile(numel, element_size):
    """Pick (BLOCK, grid cap) from the element count and element width."""
    if numel >= _LARGE_NUMEL:
        return 65536, (24 if element_size == 2 else 12)
    return 8192, 24


@libentry()
@triton.jit(do_not_specialize=["numel"])
def _rsub_flat_kernel(X, Y, Out, numel, alpha, BLOCK: tl.constexpr):
    # Grid-stride loop keeps the grid bounded while every program walks
    # consecutive BLOCK-sized tiles; arithmetic stays in the tensor dtype.
    for tile_index in tl.range(
        tl.program_id(0),
        tl.cdiv(numel, BLOCK),
        tl.num_programs(0),
        num_stages=2,
    ):
        offsets = tile_index * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < numel
        lhs = tl.load(X + offsets, mask=mask, other=0.0)
        rhs = tl.load(Y + offsets, mask=mask, other=0.0)
        tl.store(Out + offsets, rhs - lhs * alpha.to(lhs.dtype), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["num_tiles"])
def _rsub_flat_kernel_exact(X, Y, Out, num_tiles, alpha, BLOCK: tl.constexpr):
    # BLOCK-divisible sizes: dropping the bounds check lets the backend emit
    # unmasked vector loads/stores, worth up to 13% on 2-byte dtypes.
    for tile_index in tl.range(
        tl.program_id(0), num_tiles, tl.num_programs(0), num_stages=2
    ):
        offsets = tile_index * BLOCK + tl.arange(0, BLOCK)
        lhs = tl.load(X + offsets)
        rhs = tl.load(Y + offsets)
        tl.store(Out + offsets, rhs - lhs * alpha.to(lhs.dtype))


def rsub_tensor(A, B, *, alpha=1):
    logger.debug("GEMS_ENFLAME_GCU400 RSUB_TENSOR_FLAT")
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        # Kernels have no autograd formula; grad inputs use the shared Function.
        return RsubTensorAutogradFunction.apply(A, B, alpha)
    if (
        A.is_contiguous()
        and B.is_contiguous()
        and A.shape == B.shape
        and A.dtype == B.dtype
        and A.dtype in _FAST_DTYPES
        and A.numel() > 0
    ):
        out = torch.empty_like(A)
        numel = A.numel()
        block, sips = _select_tile(numel, A.element_size())
        alpha_f = float(alpha)
        with torch_device_fn.device(A.device):
            if numel % block == 0:
                num_tiles = numel // block
                grid = (min(num_tiles, sips),)
                _rsub_flat_kernel_exact[grid](
                    A.view(-1),
                    B.view(-1),
                    out.view(-1),
                    num_tiles,
                    alpha_f,
                    BLOCK=block,
                    num_warps=4,
                )
            else:
                grid = (min(triton.cdiv(numel, block), sips),)
                _rsub_flat_kernel[grid](
                    A.view(-1),
                    B.view(-1),
                    out.view(-1),
                    numel,
                    alpha_f,
                    BLOCK=block,
                    num_warps=4,
                )
        return out
    return rsub_func(A, B, alpha)


_INT32_SAFE_LIMIT = (1 << 31) - (1 << 17)
_BACKWARD_GRID_CAP = 48
_BACKWARD_PLANS = {}
_BACKWARD_PLANS_MAX = 256
_EMPTY_LIKE = torch._C._VariableFunctions.empty_like

_DTYPE_MANTISSA = {
    torch.float16: (65504.0, 6.103515625e-05, 11),
    torch.bfloat16: (3.3895313892515355e38, 1.1754943508222875e-38, 8),
}


def _scalar_exact_in_dtype(alpha, dtype):
    if dtype == torch.float32:
        return True
    max_value, min_normal, bits = _DTYPE_MANTISSA[dtype]
    value = abs(float(alpha))
    if not math.isfinite(value):
        return False
    if value == 0.0:
        return True
    if value < min_normal or value > max_value:
        return False
    mantissa = math.frexp(value)[0]
    return (mantissa * (1 << bits)).is_integer()


def _choose_backward_launch(numel, itemsize):
    if numel <= 8192:
        return max(triton.next_power_of_2(numel), 64), 4
    if numel <= 65536:
        return 8192, 4
    if numel <= 524288:
        return 32768, 4
    if itemsize == 4:
        return 32768, 4
    return 65536, 4


@libentry()
@triton.jit(do_not_specialize=["n_elements", "alpha"])
def _rsub_backward_flat_kernel(
    G,
    Out,
    n_elements,
    alpha,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    UPCAST: tl.constexpr,
    SINGLE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    if SINGLE:
        if EVEN:
            g = tl.load(G + arange)
            if UPCAST:
                tl.store(
                    Out + arange, (-g.to(tl.float32) * alpha).to(Out.dtype.element_ty)
                )
            else:
                tl.store(Out + arange, -(g * alpha.to(g.dtype)))
        else:
            mask = arange < n_elements
            g = tl.load(G + arange, mask=mask, other=0.0)
            if UPCAST:
                tl.store(
                    Out + arange,
                    (-g.to(tl.float32) * alpha).to(Out.dtype.element_ty),
                    mask=mask,
                )
            else:
                tl.store(Out + arange, -(g * alpha.to(g.dtype)), mask=mask)
    elif EVEN:
        num_blocks = n_elements // BLOCK
        for block_id in tl.range(pid, num_blocks, num_pids, num_stages=2):
            off = block_id * BLOCK + arange
            g = tl.load(G + off)
            if UPCAST:
                tl.store(
                    Out + off, (-g.to(tl.float32) * alpha).to(Out.dtype.element_ty)
                )
            else:
                tl.store(Out + off, -(g * alpha.to(g.dtype)))
    else:
        num_blocks = (n_elements + BLOCK - 1) // BLOCK
        for block_id in tl.range(pid, num_blocks, num_pids, num_stages=2):
            off = block_id * BLOCK + arange
            mask = off < n_elements
            g = tl.load(G + off, mask=mask, other=0.0)
            if UPCAST:
                tl.store(
                    Out + off,
                    (-g.to(tl.float32) * alpha).to(Out.dtype.element_ty),
                    mask=mask,
                )
            else:
                tl.store(Out + off, -(g * alpha.to(g.dtype)), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n_words", "mask_value"])
def _rsub_backward_neg_word_kernel(
    I, OUT, n_words, mask_value, BLOCK: tl.constexpr, UNROLL: tl.constexpr
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    if UNROLL == 2:
        n_pairs = n_words // (2 * BLOCK)
        for pair_id in tl.range(pid, n_pairs, num_pids, num_stages=2):
            off0 = (pair_id * 2) * BLOCK + arange
            off1 = (pair_id * 2 + 1) * BLOCK + arange
            v0 = tl.load(I + off0)
            v1 = tl.load(I + off1)
            tl.store(OUT + off0, v0 ^ mask_value)
            tl.store(OUT + off1, v1 ^ mask_value)
    else:
        for block_id in tl.range(pid, n_words // BLOCK, num_pids, num_stages=2):
            off = block_id * BLOCK + arange
            v = tl.load(I + off)
            tl.store(OUT + off, v ^ mask_value)


def _launch_hooks_active():
    runtime_knobs = triton.knobs.runtime
    return bool(runtime_knobs.launch_enter_hook.calls) or bool(
        runtime_knobs.launch_exit_hook.calls
    )


def _store_plan(key, compiled, grid, tail):
    if len(_BACKWARD_PLANS) >= _BACKWARD_PLANS_MAX:
        _BACKWARD_PLANS.pop(next(iter(_BACKWARD_PLANS)))
    launch = compiled.run.launch
    function = compiled.function
    packed_metadata = compiled.packed_metadata
    get_stream = triton.runtime.driver.active.get_current_stream

    def _run(grad_output):
        stream = get_stream(grad_output.device.index or 0)
        out = _EMPTY_LIKE(grad_output)
        launch(
            grid,
            1,
            1,
            stream,
            function,
            packed_metadata,
            None,
            None,
            None,
            grad_output.data_ptr(),
            out.data_ptr(),
            *tail,
        )
        return out

    _BACKWARD_PLANS[key] = _run
    return _run


def _neg_word_plan_args(grad_output, out, n):
    dtype = grad_output.dtype
    if dtype == torch.float32:
        if grad_output.data_ptr() % 4 or out.data_ptr() % 4:
            return None
        n_words = n
        block = 32768
        mask_value = -2147483648
        unroll = 1
    else:
        if (
            n % 2
            or grad_output.storage_offset() % 2
            or grad_output.data_ptr() % 4
            or out.data_ptr() % 4
        ):
            return None
        n_words = n // 2
        block = 8192
        mask_value = -2147450880
        unroll = 2 if n_words >= (1 << 20) else 1
    if n_words == 0 or n_words % (block * unroll):
        return None
    grid = min(n_words // (block * unroll), _BACKWARD_GRID_CAP)
    return n_words, block, mask_value, unroll, grid


def _build_backward_plan(grad_output, out, n, alpha):
    cand = _neg_word_plan_args(grad_output, out, n) if alpha == 1.0 else None
    if cand is not None:
        n_words, block, mask_value, unroll, grid = cand
        gi = grad_output.view(-1).view(torch.int32)
        oi = out.view(-1).view(torch.int32)
        with torch_device_fn.device(grad_output.device):
            compiled = _rsub_backward_neg_word_kernel.fn.run(
                gi,
                oi,
                n_words,
                mask_value,
                grid=(grid,),
                warmup=True,
                BLOCK=block,
                UNROLL=unroll,
                num_warps=4,
            )
        if compiled is not None:
            return compiled, grid, (n_words, mask_value, block, unroll)
    block, num_warps = _choose_backward_launch(n, grad_output.element_size())
    grid = min(triton.cdiv(n, block), _BACKWARD_GRID_CAP)
    even = n % block == 0
    upcast = not _scalar_exact_in_dtype(alpha, grad_output.dtype)
    single = n <= block
    with torch_device_fn.device(grad_output.device):
        compiled = _rsub_backward_flat_kernel.fn.run(
            grad_output,
            out,
            n,
            alpha,
            grid=(grid,),
            warmup=True,
            BLOCK=block,
            EVEN=even,
            UPCAST=upcast,
            SINGLE=single,
            num_warps=num_warps,
        )
    if compiled is None:
        return None
    return compiled, grid, (n, alpha, block, even, upcast, single)


def _launch_backward_eager(grad_output, out, n, alpha):
    dtype = grad_output.dtype
    if alpha == 1.0:
        cand = _neg_word_plan_args(grad_output, out, n)
        if cand is not None:
            n_words, block, mask_value, unroll, grid = cand
            with torch_device_fn.device(grad_output.device):
                _rsub_backward_neg_word_kernel[(grid,)](
                    grad_output.view(-1).view(torch.int32),
                    out.view(-1).view(torch.int32),
                    n_words,
                    mask_value,
                    BLOCK=block,
                    UNROLL=unroll,
                    num_warps=4,
                )
            return
    block, num_warps = _choose_backward_launch(n, grad_output.element_size())
    grid = min(triton.cdiv(n, block), _BACKWARD_GRID_CAP)
    with torch_device_fn.device(grad_output.device):
        _rsub_backward_flat_kernel[(grid,)](
            grad_output,
            out,
            n,
            alpha,
            BLOCK=block,
            EVEN=(n % block == 0),
            UPCAST=(not _scalar_exact_in_dtype(alpha, dtype)),
            SINGLE=(n <= block),
            num_warps=num_warps,
        )


def rsub_backward(grad_output, alpha=1, *, self_dtype=None, other_dtype=None):
    logger.debug("GEMS_ENFLAME_GCU400 RSUB_BACKWARD")
    dtype = grad_output.dtype
    n = grad_output.numel()
    if (
        grad_output.is_contiguous()
        and dtype in _FAST_DTYPES
        and 0 < n < _INT32_SAFE_LIMIT
        and (self_dtype is None or self_dtype == dtype)
        and (other_dtype is None or other_dtype == dtype)
    ):
        alpha_f = float(alpha)
        if not _launch_hooks_active():
            key = (
                dtype,
                n,
                alpha_f,
                grad_output.data_ptr() & 15,
            )
            plan = _BACKWARD_PLANS.get(key)
            if plan is not None:
                out = plan(grad_output)
                return out, grad_output
            out = _EMPTY_LIKE(grad_output)
            built = _build_backward_plan(grad_output, out, n, alpha_f)
            if built is not None:
                compiled, grid, tail = built
                plan = _store_plan(key, compiled, grid, tail)
                out = plan(grad_output)
                return out, grad_output
            _launch_backward_eager(grad_output, out, n, alpha_f)
            return out, grad_output
        out = _EMPTY_LIKE(grad_output)
        _launch_backward_eager(grad_output, out, n, alpha_f)
        return out, grad_output
    from flag_gems.ops.rsub import rsub_backward as _common_backward

    return _common_backward(
        grad_output, alpha, self_dtype=self_dtype, other_dtype=other_dtype
    )


class RsubTensorAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, alpha):
        ctx.alpha = alpha
        result = rsub_func(A, B, alpha)
        ctx.self_dtype = (
            A.dtype if A.requires_grad and A.shape == result.shape else None
        )
        ctx.other_dtype = (
            B.dtype if B.requires_grad and B.shape == result.shape else None
        )
        return result

    @staticmethod
    def backward(ctx, grad_output):
        grad_self, grad_other = rsub_backward(
            grad_output,
            ctx.alpha,
            self_dtype=ctx.self_dtype,
            other_dtype=ctx.other_dtype,
        )
        return grad_self, grad_other, None
