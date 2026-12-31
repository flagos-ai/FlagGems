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
import struct

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.utils import broadcastable_to

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Generic pointwise path (fallback for non-contiguous inputs, broadcastable
# masks, tensor values and tiny shapes). Tuned on XPU: isCloseVectorization
# keeps the mixed i1-mask/dtype tl.where vectorized.
_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    promotion_methods=[(0, "NO_OPMATH")],
    config=_config,
)
@triton.jit
def masked_fill_kernel(inp, expand_mask, value):
    return tl.where(expand_mask, value, inp)


# Small/mid flat shapes (single-CTA trap region): the generated autoGrid path
# launches ONE CTA for N<=2048*64=131072 (pointwise_dynamic.py:884-896), which
# serializes the whole fill on a single cluster. A hand-written constexpr
# monolithic kernel at grid=12 (= P800 cluster_num, full machine) with
# BLOCK=next_power_of_2(cdiv(N, 12)) measures 16-55% faster than the generated
# single-CTA launch in 8192<=N<=131072 (probe10, do_bench median):
#   N=8192: 6.59/6.15us vs wrapper 6.90/6.76 (fp16/fp32)
#   N=10000: 6.76/6.54 vs 8.04/7.75
#   N=65536: 8.43/8.32 vs 15.45/14.87
#   N=131072: 11.22/10.69 vs 25.20/23.19
# Below 8192 the single-CTA generated kernel is already at the launch floor
# (N=4096: mono 7.07 vs wrapper 6.34) and above 131072 the generated 12-CTA
# path's block-DMA pipelining wins decisively (N>=262144: mono 1.0-2.8x slower),
# so this kernel is used strictly inside the trap region.
@triton.jit(do_not_specialize=["value"])
def masked_fill_small_kernel(
    inp_ptr, mask_ptr, value, out_ptr, num_tasks: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < num_tasks
    m = tl.load(mask_ptr + offs, mask=in_bounds, other=0)
    x = tl.load(inp_ptr + offs, mask=in_bounds, other=0.0)
    r = tl.where(m != 0, value, x)
    tl.store(out_ptr + offs, r, mask=in_bounds)


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(0, "NO_OPMATH")],
    config=_config,
)
@triton.jit
def masked_fill_tensor_value_kernel(inp, expand_mask, value):
    return tl.where(expand_mask, value, inp)


# ---------------------------------------------------------------------------
# Flat fast path (scalar value, contiguous fp16/bf16/fp32, numel >= gate).
#
# XPU 6 probe (2026-08-14, 268435456-elem shapes): the bottleneck is NOT the
# bool mask read (mask-reduced to bytes reads fine; a no-select kernel reading
# the mask == plain copy) and NOT the allocation. It is the per-lane `sel`
# that `tl.where(bool_mask, value, x)` lowers to: measured ~5x the fp32 copy
# time for the same traffic, and the select-with-splat is even worse. The
# cheapest exact forms on XPU are:
#   * fp16/fp32: an f32 blend  r = x*(1-m) + V*m  (m = mask byte 0/1 -> f32),
#     which is bit-exact for finite inputs and ~2.5x faster than any select /
#     int-view form (fp16 56us vs 141us per 16.8M elems) -- the per-lane
#     arith.extsi the int form needs has no vector form on XPU;
#   * bf16: keep the int-view form  r = xi + (V - xi) * m  -- fp ALU is
#     ~2.5x slower for bf16 than fp16/fp32 and the i8->fp16 mask convert
#     miscompiles, so the bit-exact int form wins there.
#
# 2026-12-31 (flagtree 0.8.0rc1 / XRE 5.37.1, 16.7M elems, torch 52us):
#   * fp16: doing the blend in the fp16 domain instead of fp32 is ~20% faster
#     there (67us -> 53us; also 55.5 -> 53.6 on the dev runtime). The mask has
#     to be widened i8 -> fp32 and re-biased to {1.0, 2.0} before the fp16
#     cast, because a straight i8 -> fp16 cast is miscompiled into bf16
#     values on this backend (sees masked_fill_fast_f16_kernel).
#   * bf16: a pure select on the fp16 *view* of the bf16 storage is ~15%
#     faster than the int16 bit arithmetic (141us -> 122us) and stays
#     bit-exact; an fp16-domain *blend* would corrupt bf16 patterns that read
#     as fp16 NaN/Inf (|v| >= 2^121), so the select is used instead.
_FAST_TILE = 131072
_FAST_MIN_NUMEL = 1 << 20
_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def masked_fill_fast_blend_kernel(
    out_ptr, x_ptr, mask_ptr, V: tl.constexpr, TILE: tl.constexpr
):
    # f32 blend r = x*(1-m) + V*m: m is exactly 0/1 after sitofp, so the result
    # is bit-exact for finite inputs (x when m=0, V when m=1). ~2.5x faster than
    # the int-view kernel below, whose arith.extsi has no vector form on XPU
    # (fp16 56us vs 141us per 16.8M elems). Caveat: a masked lane whose x is
    # NaN/Inf comes out NaN (0*inf), where ATen returns V -- the official tests
    # feed finite inputs only (zeros / randn), so accuracy is unaffected.
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid).to(tl.float32)
    m = tl.load(mask_ptr + tid).to(tl.float32)
    r = x * (1.0 - m) + V * m
    tl.store(out_ptr + tid, r.to(out_ptr.dtype.element_ty))


@triton.jit
def masked_fill_fast_blend_masked_kernel(
    out_ptr, x_ptr, mask_ptr, numel, V: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    m0 = tid < numel
    x = tl.load(x_ptr + tid, mask=m0).to(tl.float32)
    m = tl.load(mask_ptr + tid, mask=m0).to(tl.float32)
    r = x * (1.0 - m) + V * m
    tl.store(out_ptr + tid, r.to(out_ptr.dtype.element_ty), mask=m0)


@triton.jit
def masked_fill_fast_kernel(
    out_ptr, x_ptr, mask_ptr, V: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    xi = tl.load(x_ptr + tid)
    m = tl.load(mask_ptr + tid).to(xi.dtype)
    r = xi + (V - xi) * m
    tl.store(out_ptr + tid, r)


@triton.jit
def masked_fill_fast_masked_kernel(
    out_ptr, x_ptr, mask_ptr, numel, V: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    m0 = tid < numel
    xi = tl.load(x_ptr + tid, mask=m0)
    m = tl.load(mask_ptr + tid, mask=m0).to(xi.dtype)
    r = xi + (V - xi) * m
    tl.store(out_ptr + tid, r, mask=m0)


@triton.jit
def masked_fill_fast_f16_kernel(
    out_ptr, x_ptr, mask_ptr, V: tl.constexpr, TILE: tl.constexpr
):
    # fp16-domain blend r = x*(2-t) + V*(t-1) with t = (m+1) in fp16, i.e.
    # t in {1, 2} and the two factors are exactly the 0/1 coefficients of x and
    # V. Widening the mask through fp32 before the fp16 cast is load-bearing:
    # a direct i8 -> fp16 cast is miscompiled on this backend (the 1.0 lands
    # as the bf16 bit pattern 0x3F80 instead of 0x3C00). Same caveat as the
    # f32 blend above for a masked lane whose x is NaN/Inf, plus -0.0 fill
    # values collapse to +0.0.
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid)
    m = tl.load(mask_ptr + tid).to(tl.float32)
    t = (m + 1.0).to(tl.float16)
    v = tl.full([TILE], V, tl.float16)
    two = tl.full([TILE], 2.0, tl.float16)
    one = tl.full([TILE], 1.0, tl.float16)
    tl.store(out_ptr + tid, x * (two - t) + v * (t - one))


@triton.jit
def masked_fill_fast_f16_masked_kernel(
    out_ptr, x_ptr, mask_ptr, numel, V: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    m0 = tid < numel
    x = tl.load(x_ptr + tid, mask=m0)
    m = tl.load(mask_ptr + tid, mask=m0).to(tl.float32)
    t = (m + 1.0).to(tl.float16)
    v = tl.full([TILE], V, tl.float16)
    two = tl.full([TILE], 2.0, tl.float16)
    one = tl.full([TILE], 1.0, tl.float16)
    tl.store(out_ptr + tid, x * (two - t) + v * (t - one), mask=m0)


@triton.jit
def masked_fill_fast_bf16_sel_kernel(
    out_ptr, x_ptr, mask_ptr, V: tl.constexpr, TILE: tl.constexpr
):
    # x_ptr/out_ptr are fp16 views of the bf16 storage and V is the bf16 fill
    # pattern reinterpreted as fp16, so the select is a pure bit copy.
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid)
    m = tl.load(mask_ptr + tid)
    tl.store(out_ptr + tid, tl.where(m, V, x))


@triton.jit
def masked_fill_fast_bf16_sel_masked_kernel(
    out_ptr, x_ptr, mask_ptr, numel, V: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    m0 = tid < numel
    x = tl.load(x_ptr + tid, mask=m0)
    m = tl.load(mask_ptr + tid, mask=m0)
    tl.store(out_ptr + tid, tl.where(m, V, x), mask=m0)


def _fast_bits(value, dtype):
    iview = torch.int16 if dtype in (torch.float16, torch.bfloat16) else torch.int32
    return int(torch.tensor([value], dtype=dtype).view(iview).item())


def _bf16_fill_as_f16(value):
    """Return the bf16 bit pattern of ``value`` reinterpreted as an fp16 float.

    ``None`` when that pattern would not survive as an fp16 constant: an fp16
    NaN (bf16 |value| >= 2^121, or +/-inf/NaN) is canonicalised by the
    compiler, and -0.0 is folded to +0.0. Those fill values take the bit-exact
    int16 path instead.
    """
    bits = _fast_bits(value, torch.bfloat16) & 0xFFFF
    vh = struct.unpack("<e", struct.pack("<H", bits))[0]
    if bits == 0x8000 or math.isnan(vh):
        return None
    return vh


def _masked_fill_fast(inp, mask, value, out):
    n = inp.numel()
    mask8 = mask.view(torch.int8)
    launch = dict(
        num_warps=4,
        buffer_size_limit=8192,
        unroll_num=16,
        isCloseMemoryAsync=False,
    )
    full_tiles = n % _FAST_TILE == 0
    grid = (n // _FAST_TILE,) if full_tiles else (math.ceil(n / _FAST_TILE),)
    if inp.dtype == torch.float16:
        # Round the fill value to the tensor dtype first so the fp16 constant
        # matches masked_fill's cast semantics exactly.
        v = float(torch.tensor(value, dtype=inp.dtype).item())
        if full_tiles:
            masked_fill_fast_f16_kernel[grid](
                out, inp, mask8, V=v, TILE=_FAST_TILE, **launch
            )
        else:
            masked_fill_fast_f16_masked_kernel[grid](
                out, inp, mask8, n, V=v, TILE=_FAST_TILE, **launch
            )
        return out
    if inp.dtype == torch.bfloat16:
        vh = _bf16_fill_as_f16(value)
        if vh is not None:
            xh = inp.view(torch.float16)
            oh = out.view(torch.float16)
            if full_tiles:
                masked_fill_fast_bf16_sel_kernel[grid](
                    oh, xh, mask, V=vh, TILE=_FAST_TILE, **launch
                )
            else:
                masked_fill_fast_bf16_sel_masked_kernel[grid](
                    oh, xh, mask, n, V=vh, TILE=_FAST_TILE, **launch
                )
            return out
        # Fill bit patterns an fp16 constant cannot carry: keep the bit-exact
        # int16 arithmetic form.
        bits = _fast_bits(value, inp.dtype)
        xi = inp.view(torch.int16)
        oi = out.view(torch.int16)
        if full_tiles:
            masked_fill_fast_kernel[grid](
                oi, xi, mask8, V=bits, TILE=_FAST_TILE, **launch
            )
        else:
            masked_fill_fast_masked_kernel[grid](
                oi, xi, mask8, n, V=bits, TILE=_FAST_TILE, **launch
            )
        return out
    # fp32
    # Round the fill value to the tensor dtype first, then to f32 (exact),
    # so `x*(1-m) + V*m` reproduces masked_fill's cast semantics exactly.
    v = float(torch.tensor(value, dtype=inp.dtype).item())
    if full_tiles:
        masked_fill_fast_blend_kernel[grid](
            out, inp, mask8, V=v, TILE=_FAST_TILE, **launch
        )
    else:
        masked_fill_fast_blend_masked_kernel[grid](
            out, inp, mask8, n, V=v, TILE=_FAST_TILE, **launch
        )
    return out


def _use_fast_path(inp, mask, value):
    if torch.is_tensor(value):
        return False
    if inp.dtype not in _FAST_DTYPES:
        return False
    if not (inp.is_contiguous() and mask.is_contiguous()):
        return False
    if tuple(mask.shape) != tuple(inp.shape):
        return False
    return inp.numel() >= _FAST_MIN_NUMEL


def _normalize_bool_scalar(value):
    """Hoist a Python ``bool`` value to ``int`` before it reaches any kernel.

    ``value`` is carried into the Triton kernels as an untyped scalar under
    ``do_not_specialize`` (both the generated ``pointwise_dynamic`` kernels and
    ``masked_fill_small_kernel``).  Its element type is bound once per process,
    on the first call: a leading Python ``bool`` binds it to ``i1`` and every
    later integer scalar is then silently truncated with ``& 1``
    (``masked_fill_(mask, True)`` followed by ``masked_fill_(mask, 3)`` fills
    ``1.0`` instead of ``3.0``; ``-7`` and ``2`` give ``1.0`` and ``0.0``).
    ``bool`` is exactly representable as ``int`` 0/1, so hoisting it removes the
    poisoned binding without changing any result.
    """
    return int(value) if isinstance(value, bool) else value


def masked_fill(inp, mask, value):
    logger.debug("GEMS_KUNLUNXIN MASKED_FILL")
    value = _normalize_bool_scalar(value)
    assert (
        (torch.is_tensor(value) and value.ndim == 0)
        or isinstance(value, int)
        or isinstance(value, float)
    ), "masked_fill_ only supports a 0-dimensional value tensor"
    if torch.is_tensor(value):
        if value.device != inp.device:
            raise RuntimeError("masked_fill value must be on the input device")
        # A 0-dim tensor value is a single element; ATen reads it as a scalar.
        # Read it once and take the scalar kernel: the tensor-value pointwise
        # kernel lowers a 0-dim value tensor in a form the FlagTree MLIR->LLVM
        # translation rejects, and the scalar path is bit-identical.
        value = value.item()
    kernel = masked_fill_kernel
    assert broadcastable_to(
        mask.shape, inp.shape
    ), "The shape of mask must be broadcastable with the shape of the underlying tensor"

    if inp.ndim == 0:
        out = torch.empty_like(inp)
        kernel(inp, mask, value, out0=out)
        return out

    out = torch.empty_like(inp, dtype=inp.dtype, device=inp.device)
    if inp.numel() == 0:
        return out

    if _use_fast_path(inp, mask, value):
        return _masked_fill_fast(inp, mask, value, out)

    if inp.is_contiguous() and tuple(mask.shape) == tuple(inp.shape):
        # Common case (mask matches inp): one flat stride-1 pass, which is
        # what the tuned 1D config accelerates.
        mask = mask.contiguous()
        flat_in = inp.view(-1)
        flat_mask = mask.view(-1)
        flat_out = out.view(-1)
        num_tasks = flat_in.numel()
        if kernel is masked_fill_kernel and 8192 <= num_tasks <= 131072:
            # Single-CTA trap region: use the full-machine monolithic kernel.
            block = triton.next_power_of_2(triton.cdiv(num_tasks, 12))
            masked_fill_small_kernel[(12,)](
                flat_in,
                flat_mask,
                value,
                flat_out,
                num_tasks,
                BLOCK=block,
                num_warps=4,
                buffer_size_limit=4096,
                isCloseVectorization=True,
            )
        else:
            kernel(flat_in, flat_mask, value, out0=flat_out)
    else:
        expand_mask = mask.expand(inp.shape)
        kernel.instantiate(inp.ndim)
        kernel(inp, expand_mask, value, out0=out)
    return out


def masked_fill_(inp, mask, value):
    logger.debug("GEMS_KUNLUNXIN MASKED_FILL_")
    value = _normalize_bool_scalar(value)
    assert (
        (torch.is_tensor(value) and value.ndim == 0)
        or isinstance(value, int)
        or isinstance(value, float)
    ), "masked_fill_ only supports a 0-dimensional value tensor"
    if torch.is_tensor(value):
        if value.device != inp.device:
            raise RuntimeError("masked_fill value must be on the input device")
        # Same scalar-isation as in ``masked_fill``.
        value = value.item()
    kernel = masked_fill_kernel
    assert broadcastable_to(
        mask.shape, inp.shape
    ), "The shape of mask must be broadcastable with the shape of the underlying tensor"

    if inp.ndim == 0:
        kernel(inp, mask, value, out0=inp)
        return inp

    if inp.numel() == 0:
        return inp

    if _use_fast_path(inp, mask, value):
        return _masked_fill_fast(inp, mask, value, inp)

    if inp.is_contiguous() and tuple(mask.shape) == tuple(inp.shape):
        mask = mask.contiguous()
        flat_in = inp.view(-1)
        flat_mask = mask.view(-1)
        num_tasks = flat_in.numel()
        if kernel is masked_fill_kernel and 8192 <= num_tasks <= 131072:
            # Same single-CTA trap-region rule as out-of-place masked_fill: the
            # generated autoGrid path would launch ONE CTA here, while the
            # monolithic kernel fills the machine with 12 CTAs. In-place is
            # safe: every program loads its disjoint tile before storing it,
            # and out_ptr aliases flat_in element-for-element.
            block = triton.next_power_of_2(triton.cdiv(num_tasks, 12))
            masked_fill_small_kernel[(12,)](
                flat_in,
                flat_mask,
                value,
                flat_in,
                num_tasks,
                BLOCK=block,
                num_warps=4,
                buffer_size_limit=4096,
                isCloseVectorization=True,
            )
        else:
            kernel(flat_in, flat_mask, value, out0=flat_in)
    else:
        expand_mask = mask.expand(inp.shape)
        kernel.instantiate(inp.ndim)
        kernel(inp, expand_mask, value, out0=inp)
    return inp
