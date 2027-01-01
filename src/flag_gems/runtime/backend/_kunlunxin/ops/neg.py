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

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)

_LAUNCH_OPTS = dict(
    buffer_size_limit=config_.buffer_size_limit,
    isCloseMemoryAsync=config_.isCloseMemoryAsync,
    unroll_num=config_.unroll_num,
)

# Sign bit of one int32 word, and of both 16-bit halves of an int32 word.
_SIGN32 = -2147483648  # 0x80000000
_SIGN32X2 = -2147450880  # 0x80008000

# Unmasked int32-word tile used by the sign-flip kernel. A masked launch never
# vectorizes here (measured 1.8x slower), so the fast path is split into an
# unmasked body plus a small masked tail.
_FAST_TILE = 65536

# Fallback gather block (non-contiguous / unaligned gradients).
_GATHER_BLOCK = 1024

_CACHE_LIMIT = 256
_CACHE = {}
_CACHE_LOCK = threading.Lock()


@triton.jit
def _flip_sign_bit(x, IT: tl.constexpr, W: tl.constexpr):
    sign = tl.full((), 1, IT) << (W - 1)
    return (x.to(IT, bitcast=True) ^ sign).to(IT).to(x.dtype, bitcast=True)


@triton.jit
def _neg_value(x):
    # Native aten::neg flips the sign bit, so the result keeps the sign of
    # +0.0/-0.0 and the exact NaN payload. Arithmetic `-x` does not on this
    # backend: it returns +0.0 for +0.0 and rewrites bf16 NaN payloads. bf16 is
    # held in 32-bit lanes here (a 16-bit bitcast is rejected with "Cannot
    # bitcast data-type of size 32 to data-type of size 16"), so flip its sign
    # in fp32, which is exact for every bf16 value.
    if x.dtype == tl.float64:
        return _flip_sign_bit(x, tl.uint64, 64)
    elif x.dtype == tl.float32:
        return _flip_sign_bit(x, tl.uint32, 32)
    elif x.dtype == tl.float16:
        return _flip_sign_bit(x, tl.uint16, 16)
    elif x.dtype == tl.bfloat16:
        return _flip_sign_bit(x.to(tl.float32), tl.uint32, 32).to(tl.bfloat16)
    else:
        return -x


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def neg_func(x):
    return _neg_value(x)


@triton.jit
def _neg_xor_kernel(G, Out, TILE: tl.constexpr, SIGN: tl.constexpr):
    pid = ext.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    gi = G.to(tl.pointer_type(tl.int32))
    oi = Out.to(tl.pointer_type(tl.int32))
    tl.store(oi + tid, tl.load(gi + tid) ^ SIGN)


@triton.jit
def _neg_xor_tail_kernel(
    G,
    Out,
    num_tasks: tl.constexpr,
    tile_size: tl.constexpr,
    SIGN: tl.constexpr,
    OFFSET: tl.constexpr,
):
    pid = ext.program_id(0)
    tid = OFFSET + pid * tile_size + tl.arange(0, tile_size)
    mask = tid < OFFSET + num_tasks
    gi = G.to(tl.pointer_type(tl.int32))
    oi = Out.to(tl.pointer_type(tl.int32))
    tl.store(oi + tid, tl.load(gi + tid, mask=mask, other=0) ^ SIGN, mask=mask)


@triton.jit
def _offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


@triton.jit
def _neg_value_kernel(
    G,
    Out,
    N,
    OFFSET: tl.constexpr,
    SHAPE: tl.constexpr,
    GS: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    src = OFFSET + (i if CONTIGUOUS else _offset(i, SHAPE, GS))
    g = tl.load(G + src, mask=mask, other=0)
    tl.store(Out + OFFSET + i, _neg_value(g), mask=mask)


def _num_warps(tile_size):
    if tile_size < 2048:
        return 4
    elif tile_size < 4096:
        return 8
    return 16


def _step(kernel, grid, args, num_warps):
    """One cached launch: compile on first use, then reuse the runner."""
    state = {"launch": None}

    def run(src, dst):
        cur = (src, dst) + args
        launch = state["launch"]
        if launch is None:
            compiled = kernel[grid](*cur, num_warps=num_warps, **_LAUNCH_OPTS)
            state["launch"] = compiled[grid]
        else:
            launch(*cur)

    return run


def _make_contiguous_plan(dtype, n):
    """Sign-flip plan for a contiguous, 16-byte aligned buffer of ``n`` items."""
    if n == 0:
        return []
    if not dtype.is_floating_point or dtype.itemsize not in (2, 4):
        # Generic masked path for fp64 / integer inputs.
        return [
            _step(
                _neg_value_kernel,
                (triton.cdiv(n, _GATHER_BLOCK), 1, 1),
                (n, 0, (), (), True, _GATHER_BLOCK),
                4,
            )
        ]
    unit = 2 if dtype.itemsize == 2 else 1
    sign = _SIGN32X2 if unit == 2 else _SIGN32
    count = n // unit
    odd = n - count * unit
    main = (count // _FAST_TILE) * _FAST_TILE
    if main == 0:
        if odd == 0:
            tile = triton.next_power_of_2(count)
            return [
                _step(
                    _neg_xor_tail_kernel,
                    (triton.cdiv(count, tile), 1, 1),
                    (count, tile, sign, 0),
                    _num_warps(tile),
                )
            ]
        # A lone trailing 16-bit element would need a second launch; below one
        # tile the value kernel covers everything in a single launch instead.
        return [
            _step(
                _neg_value_kernel,
                (triton.cdiv(n, _GATHER_BLOCK), 1, 1),
                (n, 0, (), (), True, _GATHER_BLOCK),
                4,
            )
        ]
    steps = [
        _step(
            _neg_xor_kernel,
            (main // _FAST_TILE, 1, 1),
            (_FAST_TILE, sign),
            _num_warps(_FAST_TILE),
        )
    ]
    rem = count - main
    if rem:
        tile = triton.next_power_of_2(rem)
        steps.append(
            _step(
                _neg_xor_tail_kernel,
                (triton.cdiv(rem, tile), 1, 1),
                (rem, tile, sign, main),
                _num_warps(tile),
            )
        )
    if odd:
        steps.append(
            _step(
                _neg_value_kernel,
                (1, 1, 1),
                (odd, count * unit, (), (), True, 1),
                4,
            )
        )
    return steps


def _run_linear_value(src, dst, n, key):
    """Masked value-kernel path over a contiguous buffer (unaligned or fp64)."""
    plan = _CACHE.get(key)
    if plan is None:
        plan = [
            _step(
                _neg_value_kernel,
                (triton.cdiv(n, _GATHER_BLOCK), 1, 1),
                (n, 0, (), (), True, _GATHER_BLOCK),
                4,
            )
        ]
        _store_plan(key, plan)
    for step in plan:
        step(src, dst)


def _run_strided(src, dst, n, shape, strides, key):
    plan = _CACHE.get(key)
    if plan is None:
        plan = [
            _step(
                _neg_value_kernel,
                (triton.cdiv(n, _GATHER_BLOCK), 1, 1),
                (n, 0, shape, strides, False, _GATHER_BLOCK),
                4,
            )
        ]
        _store_plan(key, plan)
    for step in plan:
        step(src, dst)


def _store_plan(key, plan):
    with _CACHE_LOCK:
        if key not in _CACHE and len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = plan


def _contiguous(src, dst, n, device, dtype):
    key = (device, dtype, n, "c")
    plan = _CACHE.get(key)
    if plan is None:
        plan = _make_contiguous_plan(dtype, n)
        _store_plan(key, plan)
    for step in plan:
        step(src, dst)


def _neg_into(src, dst, shape, contiguous):
    """dst = -src, where dst already has the final shape/device/dtype."""
    n = src.numel()
    if not n:
        return dst
    device = src.device
    aligned = (src.data_ptr() & 15) == 0 and (dst.data_ptr() & 15) == 0
    with torch_device_fn.device(device):
        if contiguous and aligned:
            _contiguous(src, dst, n, device, src.dtype)
        elif contiguous:
            _run_linear_value(src, dst, n, (device, src.dtype, n, "u"))
        else:
            strides = tuple(src.stride())
            _run_strided(
                src,
                dst,
                n,
                tuple(shape),
                strides,
                (device, src.dtype, n, tuple(shape), strides, "s"),
            )
    return dst


def _neg_forward(A):
    """Exact -A for the forward pass; keeps the autograd-free fast path."""
    if A.is_floating_point() and A.is_contiguous():
        out = torch.empty_like(A)
        return _neg_into(A, out, tuple(A.shape), True)
    return neg_func(A)


def _make_negative_backward(inp):
    shape = tuple(inp.shape)
    dtype = inp.dtype
    device = inp.device

    def backward(grad):
        out = torch.empty(shape, dtype=dtype, device=device)
        return _neg_into(grad, out, shape, grad.is_contiguous())

    return backward


try:
    from torch._subclasses.functional_tensor import FunctionalTensor
except ImportError:
    FunctionalTensor = ()


def _needs_graph_op(inp):
    """Tensors whose kernels cannot be launched from eager Python metadata."""
    return (
        torch.compiler.is_compiling()
        or inp.is_meta
        or hasattr(inp, "fake_mode")
        or isinstance(inp, FunctionalTensor)
        or torch._C._functorch.is_functionaltensor(inp)
    )


def _neg_graph_impl(inp: torch.Tensor) -> torch.Tensor:
    return _neg_forward(inp)


def _neg_inplace_graph_impl(inp):
    if inp.is_floating_point() and inp.is_contiguous():
        return _neg_into(inp, inp, tuple(inp.shape), True)
    neg_func(inp, out0=inp)
    return inp


if not hasattr(torch.ops.flag_gems, "_kunlunxin_neg_graph_v1"):
    _neg_graph = torch.library.custom_op(
        "flag_gems::_kunlunxin_neg_graph_v1", mutates_args=()
    )(_neg_graph_impl)

    @_neg_graph.register_fake
    def _neg_graph_fake(inp):
        return torch.empty_like(inp)

    def _neg_graph_backward(ctx, grad):
        return _neg_graph(grad)

    _neg_graph.register_autograd(_neg_graph_backward)
else:
    _neg_graph = torch.ops.flag_gems._kunlunxin_neg_graph_v1.default


def _neg_inplace_graph_fake(inp):
    return inp


def _neg_inplace_functionalize(inp):
    from torch._subclasses.functional_tensor import CppFunctionalizeAPI

    # Let functionalization see the mutation through an opaque tensor update.
    api = CppFunctionalizeAPI()
    api.sync(inp)
    unwrapped = api.unwrap_tensors(inp)
    with api.redispatch_to_next():
        result = _neg_graph(unwrapped)
    api.replace(inp, result)
    api.commit_update(inp)
    return inp


class NegInplaceFunction(torch.autograd.Function):
    @staticmethod
    def forward(A):
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.flag_gems._kunlunxin_neg_inplace_graph_v1.default(A)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_dirty(inputs[0])

    @staticmethod
    def backward(ctx, grad_output):
        return _neg_graph(grad_output)


def _neg_inplace_graph_autograd(inp):
    if torch.is_grad_enabled() and inp.requires_grad:
        if inp.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        return NegInplaceFunction.apply(inp)
    with torch._C._AutoDispatchBelowAutograd():
        return torch.ops.flag_gems._kunlunxin_neg_inplace_graph_v1.default(inp)


if not hasattr(torch.ops.flag_gems, "_kunlunxin_neg_inplace_graph_v1"):
    _NEG_GRAPH_LIBRARY = torch.library.Library("flag_gems", "FRAGMENT")
    _NEG_GRAPH_LIBRARY.define(
        "_kunlunxin_neg_inplace_graph_v1(Tensor(a!) inp) -> Tensor(a!)",
        tags=(torch.Tag.pt2_compliant_tag,),
    )
    _NEG_GRAPH_LIBRARY.impl(
        "_kunlunxin_neg_inplace_graph_v1",
        _neg_inplace_graph_impl,
        "CompositeExplicitAutograd",
    )
    _NEG_GRAPH_LIBRARY.impl(
        "_kunlunxin_neg_inplace_graph_v1", _neg_inplace_graph_fake, "Meta"
    )
    _NEG_GRAPH_LIBRARY.impl(
        "_kunlunxin_neg_inplace_graph_v1", _neg_inplace_graph_autograd, "Autograd"
    )
    _NEG_GRAPH_LIBRARY.impl(
        "_kunlunxin_neg_inplace_graph_v1",
        _neg_inplace_functionalize,
        "Functionalize",
    )


class NegFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        if _needs_graph_op(A):
            ctx.backward_plan = None
            return _neg_graph(A)
        ctx.backward_plan = _make_negative_backward(A)
        return _neg_forward(A)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.backward_plan is None:
            return _neg_graph(grad_output)
        if torch.is_grad_enabled() and grad_output.requires_grad:
            return NegFunction.apply(grad_output)
        return ctx.backward_plan(grad_output)


def neg(A):
    if _needs_graph_op(A):
        return _neg_graph(A)
    logger.debug("GEMS_KUNLUNXIN NEG")
    if torch.is_grad_enabled() and A.requires_grad:
        return NegFunction.apply(A)
    return _neg_forward(A)


def neg_(A):
    if _needs_graph_op(A) or (torch.is_grad_enabled() and A.requires_grad):
        return torch.ops.flag_gems._kunlunxin_neg_inplace_graph_v1.default(A)
    logger.debug("GEMS_KUNLUNXIN NEG_")
    if A.is_floating_point() and A.is_contiguous():
        result = _neg_into(A, A, tuple(A.shape), True)
    else:
        result = neg_func(A, out0=A)
    torch.autograd.graph.increment_version(A)
    return result
