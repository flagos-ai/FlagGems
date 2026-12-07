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

"""Kunlunxin (XPU, Triton 3.6) implementation of ``_nested_sum_backward``.

The operator broadcasts ``grad[outer, inner]`` back over the reduced ``dim``,
so the output holds ``dim_size`` identical copies of every input value.  The
generic kernel walks the flat output, recovers ``(outer, inner)`` with a
runtime ``//`` / ``%`` pair per element and issues a fresh gather load per
output element.  On this backend:

* XPU has no hardware integer divider, so a runtime div/mod pair is paid per
  lane;
* the same ``grad`` value is fetched ``dim_size`` times;
* per-element addressing keeps the stores as narrow as one lane.

The override keeps every divisor constexpr and routes each shape family to
the fastest form (benchmark ``test_nested_sum_backward.py --level core``;
every form below is bit-exact against the reference):

1. ``inner == 1`` (``out[o*dim + d] = grad[o]``): the load address is
   ``off // dim`` -- stride 0 across a whole run of lanes -- so it lowers to
   one gather per lane.  Two levers against it:
   * a wide tile (16-bit data; 32-bit saturates earlier) widens each core's
     contiguous store.
   * when ``dim`` is a multiple of 4 (fp16/bf16) or 2 (fp32) and large enough,
     pack the gathered half-word into one int32/int64 lane with shifts -- one
     gather per 2/4 outputs, bit-exact.
   bf16 additionally pays a gather-only penalty on this backend, which a plain
   int16 relabel (bit-exact copy) removes for the small-``dim`` family.  The
   scalar-select chain (``tl.where(lane//dim == r, s_r, w)``) is slower than
   the per-lane gather (runtime scalar broadcast hits the slow splat path),
   and ``tl.gather`` does not lower at all (``tt.gather`` fails to legalize in
   ConvertTritonToTritonXPU).
2. ``1 < inner < 1024`` without a repeat window: pack two elements of the
   inner axis into one int32 lane (16-bit dtypes) / int64 lane (fp32) --
   halving lanes and letting each core's slice stay inside one period.
3. ``inner >= 1024`` power of two: the DMA descriptor path wins everywhere,
   with WINDOW = the whole period up to 32768 lanes and UNROLL 4 (16-bit) /
   8 (fp32).  bf16 has no uni_sram buffer type, so its descriptors run on an
   int16 relabel (bit-exact).  The bf16 Triton repeat kernel is much slower
   here, so bf16 never takes it.

Delegating to the tuned ``expand_copy`` was rejected: its dispatch falls back
to a 6-D gather for a middle-axis broadcast, which is far slower than this
kernel on ``(64, 512, 512) dim=1``.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    import triton.experimental.tle.language as tle
except ImportError:  # triton without the XPU tile-language extension
    tle = None

from ..utils.tle_copy import tle_dma_available

# Periods above this are served by the DMA path with a sub-period window: the
# descriptor only pays off from 1024 lanes per window, but a period wider than
# the window still wins over the Triton repeat kernel once the window is wide
# enough.
_DMA_MIN_PERIOD = 1024
_DMA_MAX_WINDOW = 32768
# dsa moves bytes of 1/2/4 bytes; bf16 has no uni_sram buffer type on this
# backend ("element types do not match" on bufferization.to_tensor) and
# int16 + bitcast is rejected by TritonConvertType, so bf16 runs its
# descriptors on an int16 relabel (bit-exact copy) instead.
_DMA_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.int16,
}


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


@libentry()
@triton.jit
def _nested_sum_bwd_dma_kernel(
    grad_ptr,
    out_ptr,
    INNER: tl.constexpr,
    ROW: tl.constexpr,
    WINDOW: tl.constexpr,
    UNROLL: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """One GM2LM of the period (window), then ``UNROLL`` LM2GM writes of it.

    Pure movement -- no arithmetic touches the buffer, which is the only thing
    `tle.dsa` can do on this backend (an add on a `to_tensor` result comes back
    as inf, while copy/cast/`tl.trans` are exact).
    """
    j = tl.program_id(0)
    o = tl.program_id(1)
    g = tl.program_id(2)
    c = tl.arange(0, WINDOW)
    buf = tle.dsa.alloc([1, WINDOW], DTYPE, tle.dsa.UNI_SRAM)
    tle.dsa.copy(
        grad_ptr + o * INNER + j * WINDOW + c[None, :], buf, sizes=[1, WINDOW]
    )
    base = out_ptr + o * ROW + (g * UNROLL) * INNER + j * WINDOW
    for m in tl.static_range(UNROLL):
        tle.dsa.copy(buf, base + m * INNER + c[None, :], sizes=[1, WINDOW])


@libentry()
@triton.jit
def _nested_sum_bwd_repeat_kernel(
    grad_ptr,
    out_ptr,
    ROW: tl.constexpr,
    INNER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Read one period window, write it ``UNROLL`` times along the reduced axis.
    # Valid when ``BLOCK_SIZE`` divides ``INNER``: the window's phase repeats
    # every ``INNER`` elements, so shifting the destination by a multiple of
    # ``INNER`` reproduces the same window.  This cuts the read traffic by
    # ``UNROLL`` - the case that matters here, where the source is re-read once
    # per output element.
    j = tl.program_id(0)  # window inside one period
    o = tl.program_id(1)  # outer slice
    g = tl.program_id(2)  # group of UNROLL consecutive ``dim`` positions
    off = tl.arange(0, BLOCK_SIZE)
    v = tl.load(grad_ptr + o * INNER + j * BLOCK_SIZE + off)
    base = out_ptr + o * ROW + (g * UNROLL) * INNER + j * BLOCK_SIZE + off
    for m in tl.static_range(UNROLL):
        tl.store(base + m * INNER, v)


@libentry()
@triton.jit
def _nested_sum_bwd_kernel(
    grad_ptr,
    out_ptr,
    n_elements,
    ROW: tl.constexpr,
    INNER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # ``ROW`` is one outer slice of the output (``dim_size * inner``) and
    # ``INNER`` the stride of the broadcast value.  Both are constexpr so the
    # two divisions become cheap even though XPU has no integer divider.
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = off < n_elements
        src = (off // ROW) * INNER + (off % ROW) % INNER
        v = tl.load(grad_ptr + src, mask=mask)
        tl.store(out_ptr + off, v, mask=mask)
    else:
        src = (off // ROW) * INNER + (off % ROW) % INNER
        v = tl.load(grad_ptr + src)
        tl.store(out_ptr + off, v)


@libentry()
@triton.jit
def _nested_sum_bwd_pack16_kernel(
    grad_ptr,
    out_ptr,
    n_rows,
    LANES_PER_ROW: tl.constexpr,
    PACK: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # ``inner == 1`` for 16-bit dtypes: each lane gathers the row's half-word
    # ONCE and replicates it 2x/4x into a wider lane with shifts -- a pure
    # bit-level copy, so it is exact for every 16-bit dtype.  The per-lane
    # gather count drops by ``PACK``; multiplying by 0x10001/0x100000001 is
    # cheaper than the shift|or chain.
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    off = pid * BLOCK + lane
    row = off // LANES_PER_ROW
    if NEED_MASK:
        g = tl.load(grad_ptr + row, mask=row < n_rows, other=0)
    else:
        g = tl.load(grad_ptr + row)
    # replicate with multiply-by-constant: faster than the shift|or chain on
    # this backend -- the backend lowers x * 0x10001 to fewer vector ops than
    # (x << 16) | x.
    u = g.to(tl.uint16, bitcast=True).to(tl.uint32)
    w = u * 0x10001
    if PACK == 4:
        val = (w.to(tl.uint64) * 0x100000001).to(tl.int64, bitcast=True)
    else:
        val = w.to(tl.int32, bitcast=True)
    if NEED_MASK:
        tl.store(out_ptr + off, val, mask=off < n_rows * LANES_PER_ROW)
    else:
        tl.store(out_ptr + off, val)


@libentry()
@triton.jit
def _nested_sum_bwd_pack32_kernel(
    grad_ptr,
    out_ptr,
    n_rows,
    LANES_PER_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # ``inner == 1`` for fp32: pack two copies of the gathered word into one
    # int64 lane.
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    off = pid * BLOCK + lane
    row = off // LANES_PER_ROW
    if NEED_MASK:
        g = tl.load(grad_ptr + row, mask=row < n_rows, other=0)
    else:
        g = tl.load(grad_ptr + row)
    # multiply-by-constant replication, faster than the shift|or chain
    z = g.to(tl.uint32, bitcast=True).to(tl.uint64)
    val = (z * 0x100000001).to(tl.int64, bitcast=True)
    if NEED_MASK:
        tl.store(out_ptr + off, val, mask=off < n_rows * LANES_PER_ROW)
    else:
        tl.store(out_ptr + off, val)


@libentry()
@triton.jit
def _nested_sum_bwd_broadcast_kernel(
    src_ptr,
    out_ptr,
    n_elements,
    RUN: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """``out[i] = src[(i // TAIL) % RUN]`` -- pure-Triton broadcast.

    Used by the ``dim is None`` (full-reduction) branch, which the generic
    implementation served with ``torch.broadcast_to(...).contiguous()``.  A full
    reduction only ever receives a 0-d / all-ones gradient, i.e.
    ``RUN == TAIL == 1``, so that real case degenerates to a fill; the general
    form also covers any hand-written partial gradient whose non-unit source dims
    form ONE contiguous run (suffix, middle or prefix).  Both divisors are
    constexpr, so the pair lowers to shifts and masks.
    """
    off = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = off < n_elements
        tl.store(
            out_ptr + off,
            tl.load(src_ptr + ((off // TAIL) % RUN), mask=mask),
            mask=mask,
        )
    else:
        tl.store(out_ptr + off, tl.load(src_ptr + ((off // TAIL) % RUN)))


def _broadcast_run(grad, target_shape):
    """``(RUN, TAIL)`` such that ``out[i] == grad[(i // TAIL) % RUN]``, else None.

    ``grad`` is right-aligned against ``target_shape`` (the usual broadcast
    rule).  The non-unit dims of ``grad`` have to form one *contiguous* run; the
    contiguous-run requirement is what makes the single ``// TAIL`` / ``% RUN``
    pair sufficient -- no per-dimension div/mod chain.
    """
    gshape = list(grad.shape)
    if grad.numel() == 1:
        # 0-d or all-ones: every output element reads the single source element.
        return (1, 1)
    ndim = len(target_shape)
    if len(gshape) > ndim or not grad.is_contiguous():
        return None
    sizes = [1] * (ndim - len(gshape)) + gshape
    for d in range(ndim):
        if sizes[d] != 1 and sizes[d] != target_shape[d]:
            return None
    dims = [d for d in range(ndim) if sizes[d] != 1]
    if not dims:
        return (1, 1)
    lo, hi = dims[0], dims[-1]
    if hi - lo + 1 != len(dims):
        return None  # non-unit dims are interleaved with broadcast dims
    tail = 1
    for s in target_shape[hi + 1 :]:
        tail *= s
    run = 1
    for s in target_shape[lo : hi + 1]:
        run *= s
    return (run, tail)


def _pick_block(n, cap):
    b = triton.next_power_of_2(max(1, min(n, cap)))
    return max(1024, min(b, cap))


def _flat_block(n, itemsize):
    """Tile width for the flat kernel, in lanes of the working dtype.

    16-bit data vectorises best at 16384 lanes, 32-bit data saturates at 8192.
    int32/int64 *packed* lanes (two or four source elements per lane) also want
    16384.
    """
    cap = 16384 if itemsize <= 2 else 8192
    return _pick_block(n, cap)


def _packed_flat_block(n, itemsize):
    # Packed lanes carry 2+ source elements, so the lane count is lower and
    # the wider tile pays; 32768+ lanes blow up.
    return _pick_block(n, 16384)


def _pick_unroll(inner, dim, outer, block):
    """How many ``dim`` positions one repeat-kernel program may write.

    More unrolling means fewer reads, but fewer programs.  Keep at least ~64
    programs so the 64 cores stay busy.

    When the period spans **more than one window** a large unroll is better;
    when the period *is* one window the opposite holds, so the order is picked
    by that split rather than globally.
    """
    windows = inner // block
    order = (32, 16, 8, 4, 2) if windows > 1 else (8, 4, 2)
    for unroll in order:
        if dim % unroll == 0 and windows * outer * (dim // unroll) >= 64:
            return unroll
    return 1


def _pick_dma_unroll(inner, window, dim, outer, itemsize):
    """UNROLL for the DMA path, by preference per lane width.

    16-bit descriptors prefer UNROLL=4, 32-bit prefer 8 -- but 16 once the
    period spans more than one window.
    """
    windows = inner // window
    if itemsize <= 2:
        order = (4, 2, 1)
    else:
        order = (16, 8, 4, 2, 1) if windows > 1 else (8, 4, 2, 1)
    for unroll in order:
        if dim % unroll == 0 and windows * outer * (dim // unroll) >= 64:
            return unroll
    return 1


def _pick_window(inner_size):
    """Largest power-of-two block (<= _DMA_MAX_WINDOW) that divides ``inner_size``.

    The floor is 1024: a 512-element window is *slower*, because a 1 KB read
    plus a 1 KB-per-iteration store falls below the block-DMA granularity this
    backend needs.
    """
    block = _DMA_MAX_WINDOW
    while block >= 1024:
        if inner_size % block == 0:
            return block
        block //= 2
    return 0


def _nested_sum_backward(grad, self, dim=None, keepdim=False):
    """Backward of the (nested) tensor ``sum`` over a single dimension."""
    shape = list(self.shape)
    ndim = self.dim()

    if dim is None:
        # Full reduction: ``grad`` is 0-d or an all-ones keepdim shape, so the
        # backward is a pure broadcast FILL -- one flat Triton kernel, no aten
        # op on any branch (the generic implementation used
        # ``torch.broadcast_to(grad, shape).contiguous()`` here).
        plan = _broadcast_run(grad, shape)
        if plan is None:
            raise RuntimeError(
                "nested_sum_backward(dim=None): the gradient of shape "
                f"{tuple(grad.shape)} cannot be broadcast to {tuple(shape)} by "
                "the Triton kernel -- the non-unit source dims must form one "
                "contiguous run (and the source must be contiguous). Call "
                "grad.contiguous() / reshape it before this operator."
            )
        run, tail = plan
        out = torch.empty(shape, dtype=grad.dtype, device=grad.device)
        n = out.numel()
        if n:
            block = _pick_block(n, 8192)
            with torch_device_fn.device(grad.device):
                _nested_sum_bwd_broadcast_kernel[(triton.cdiv(n, block),)](
                    grad,
                    out,
                    n,
                    RUN=run,
                    TAIL=tail,
                    BLOCK_SIZE=block,
                    NEED_MASK=n % block != 0,
                )
        return out

    if isinstance(dim, (list, tuple)):
        d = int(dim[0])
    else:
        d = int(dim)
    if d < 0:
        d += ndim

    inner_size = 1
    for s in shape[d + 1 :]:
        inner_size *= s
    dim_size = shape[d]
    outer = 1
    for s in shape[:d]:
        outer *= s

    grad = grad.contiguous()
    out = torch.empty(shape, dtype=grad.dtype, device=grad.device)

    numel = out.numel()
    if numel == 0:
        return out

    dtype = grad.dtype
    with torch_device_fn.device(grad.device):
        # ---- inner == 1: out[o * dim + d] = grad[o] --------------------
        if inner_size == 1:
            if dtype in (torch.float16, torch.bfloat16) and dim_size % 4 == 0:
                # one 16-bit gather per 4 outputs (bit-exact replication).
                # Only pays once one packed row still covers >= 2 core
                # slices; narrower rows lose to the native flat kernel.
                laned = dim_size // 4
                if laned >= 512:
                    block = _pick_block(outer * laned, 32768)
                    _nested_sum_bwd_pack16_kernel[(triton.cdiv(outer * laned, block),)](
                        grad.view(torch.int16),
                        out.view(-1).view(torch.int64),
                        outer,
                        LANES_PER_ROW=laned,
                        PACK=4,
                        BLOCK=block,
                        NEED_MASK=outer * laned % block != 0,
                    )
                    return out
            if dtype == torch.float32 and dim_size % 2 == 0:
                # one 32-bit gather per 2 outputs; same core-slice gate as
                # the 16-bit path above.
                laned = dim_size // 2
                if laned >= 1024:
                    block = _pick_block(outer * laned, 65536)
                    _nested_sum_bwd_pack32_kernel[(triton.cdiv(outer * laned, block),)](
                        grad.view(torch.int32),
                        out.view(-1).view(torch.int64),
                        outer,
                        LANES_PER_ROW=laned,
                        BLOCK=block,
                        NEED_MASK=outer * laned % block != 0,
                    )
                    return out
            if dtype == torch.bfloat16:
                # bf16 pays a gather-only penalty; an int16 relabel removes it
                grad_k, out_k = grad.view(torch.int16), out.view(torch.int16)
            else:
                grad_k, out_k = grad, out
            block = _flat_block(numel, grad_k.element_size())
            _nested_sum_bwd_kernel[(triton.cdiv(numel, block),)](
                grad_k,
                out_k,
                numel,
                ROW=dim_size,
                INNER=1,
                BLOCK_SIZE=block,
                NEED_MASK=numel % block != 0,
            )
            return out

        # ---- inner >= 1024 power of two: DMA descriptors ---------------
        dma_dtype = _DMA_DTYPE.get(dtype)
        if (
            dma_dtype is not None
            and tle is not None
            and tle_dma_available()
            and _is_pow2(inner_size)
            and inner_size >= _DMA_MIN_PERIOD
        ):
            window = min(inner_size, _DMA_MAX_WINDOW)
            if dtype == torch.bfloat16:
                grad_k, out_k = grad.view(torch.int16), out.view(torch.int16)
            else:
                grad_k, out_k = grad, out
            unroll = _pick_dma_unroll(
                inner_size, window, dim_size, outer, grad_k.element_size()
            )
            _nested_sum_bwd_dma_kernel[
                (inner_size // window, outer, dim_size // unroll)
            ](
                grad_k,
                out_k,
                INNER=inner_size,
                ROW=dim_size * inner_size,
                WINDOW=window,
                UNROLL=unroll,
                DTYPE=dma_dtype,
                is_sdnn=True,
                num_stages=2,
            )
            return out

        window = _pick_window(inner_size)
        # ---- non-power-of-two period with a repeat window: read once,
        # write UNROLL times (16/32-bit only; the bf16 repeat kernel is
        # catastrophically slow on this backend) --------------------------
        if window and dtype != torch.bfloat16:
            unroll = _pick_unroll(inner_size, dim_size, outer, window)
            grid = (inner_size // window, outer, dim_size // unroll)
            _nested_sum_bwd_repeat_kernel[grid](
                grad,
                out,
                ROW=dim_size * inner_size,
                INNER=inner_size,
                BLOCK_SIZE=window,
                UNROLL=unroll,
            )
            return out

        # ---- flat kernel, in a packed lane domain when the inner axis is
        # even (two elements per int32/int64 lane halves the lanes and
        # keeps each core's slice inside one period).  The dtype view needs
        # the *last* axis even, so flatten first -- contiguous tensors make
        # both views pure metadata. --------------------------------------
        if dtype in (torch.float16, torch.bfloat16) and inner_size % 2 == 0:
            grad_k = grad.view(-1).view(torch.int32)
            out_k = out.view(-1).view(torch.int32)
            inner = inner_size // 2
        elif dtype == torch.float32 and inner_size % 2 == 0:
            grad_k = grad.view(-1).view(torch.int64)
            out_k = out.view(-1).view(torch.int64)
            inner = inner_size // 2
        else:
            grad_k, out_k, inner = grad, out, inner_size
        n = outer * dim_size * inner
        block = (
            _packed_flat_block(n, grad_k.element_size())
            if grad_k is not grad
            else _flat_block(n, grad_k.element_size())
        )
        _nested_sum_bwd_kernel[(triton.cdiv(n, block),)](
            grad_k,
            out_k,
            n,
            ROW=dim_size * inner,
            INNER=inner,
            BLOCK_SIZE=block,
            NEED_MASK=n % block != 0,
        )
    return out
