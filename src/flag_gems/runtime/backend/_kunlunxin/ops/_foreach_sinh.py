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

"""XPU override for ``aten::_foreach_sinh``.

The shared executor packs the list pointers into a metadata buffer that the
kernel reloads on device.  On this backend a pointer loaded from that buffer
carries no alignment information, so the compiler emits one 16-bit access per
lane and the operator measured 0.02-0.23 of the P800 eager latency from
256^2 upwards.  A homogeneous contiguous list of at most sixteen members is
instead run by one fused launch with the pointers as direct kernel arguments:
``program_id(1)`` selects the member, the load/store are vectorized, and the
whole list costs a single launch.  A single bulk allocation replaces the
per-member allocator round trips.

The element math is the same pre-halved two-exponential form as the in-place
override (``_foreach_sinh_``): ``exp(x - ln2) - exp(-x - ln2)`` is exactly
``0.5*exp(x) - 0.5*exp(-x)`` but never materializes ``exp(|x|)`` first, so
``sinh(-88)`` stays the finite -8.26e37 instead of overflowing through a
reciprocal.  The vendor ``sinh`` entry point is faster (465 vs 602 us at
1024^2 x 16 fp16) but it takes ``1/exp(x)``; wrapping it in ``|x|`` plus a
restored sign makes the backend abandon the vectorized extern and costs more
than the two exponentials, so the explicit formula is what ships.

Longer lists, non-contiguous members, fp64 and non-float inputs fall back to
the shared ``_foreach_unary`` executor, which keeps the family's dtype
promotion, layout handling (including gappy views) and launch count contract.
"""

import logging

import torch
import triton
import triton.language as tl

from ..utils.foreach import _STATS, check_tensor_list
from ._foreach_sinh_ import _sinh_f32
from ._foreach_unary import apply_unary

logger = logging.getLogger(__name__)

_FAST_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})

# members per fused launch; longer uniform lists are chunked
_MAX_FUSED = 16

# Compiled kernels keyed by launch signature.  Re-launching a cached
# CompiledKernel skips the JIT signature binding and key construction that
# otherwise dominate a 5-6 us single-member call.
_LAUNCH_CACHE = {}
_NOOP_HOOK = lambda *args, **kwargs: None


# Tile geometry for the mask-free path, one entry per output dtype.  The
# widest tile the element body fits into is not the same across dtypes: the
# two exponentials of the body stay live while the tile is in flight, so the
# store width decides where the CTA runs out of SRAM.  Measured on the formal
# benchmark shapes (256^2 / 512^2 / 1024^2 x 16 members):
#
#   fp16 16384  52.6 / 142.4 / 490.3 us   (8192: 68.0 / 227.8 / 867.5)
#   fp32  4096  40.9 / 143.6 / 551.1 us   (8192: 43.4 / 144.9 / 566.1)
#   bf16 16384  59.6 / 161.5 / 585.8 us   (8192: 76.4 / 246.9 / 923.8)
#
# A masked tail takes the small tile: the mask keeps a per-element predicate
# live across the body, and the wide tiles then fail the same SRAM limit.
_UNMASKED_GEOMETRY = {
    torch.float16: (16384, 8),
    torch.float32: (4096, 4),
    torch.bfloat16: (16384, 8),
}
_MASKED_GEOMETRY = (4096, 4)


def _flat_geometry(n, dtype):
    """(BLOCK, num_warps, needs_mask) for a flat run of n elements."""
    block, warps = _UNMASKED_GEOMETRY.get(dtype, _MASKED_GEOMETRY)
    if n % block:
        return _MASKED_GEOMETRY[0], _MASKED_GEOMETRY[1], True
    return block, warps, False


@triton.jit
def _sinh_elem(x_ptr, y_ptr, offs, mask, MASKED: tl.constexpr):
    if MASKED:
        x = tl.load(x_ptr + offs, mask=mask, other=0)
    else:
        x = tl.load(x_ptr + offs)
    y = _sinh_f32(x.to(tl.float32)).to(y_ptr.dtype.element_ty)
    if MASKED:
        tl.store(y_ptr + offs, y, mask=mask)
    else:
        tl.store(y_ptr + offs, y)


@triton.jit
def _sinh_flat(x_ptr, y_ptr, n, MASKED: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    _sinh_elem(x_ptr, y_ptr, offs, offs < n, MASKED)


@triton.jit
def _sinh_fused(
    x0,
    y0,
    x1,
    y1,
    x2,
    y2,
    x3,
    y3,
    x4,
    y4,
    x5,
    y5,
    x6,
    y6,
    x7,
    y7,
    x8,
    y8,
    x9,
    y9,
    x10,
    y10,
    x11,
    y11,
    x12,
    y12,
    x13,
    y13,
    x14,
    y14,
    x15,
    y15,
    n,
    NM: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """All members share numel n; program_id(1) selects the member."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    m = tl.program_id(1)
    if NM > 1:
        if m == 0:
            _sinh_elem(x0, y0, offs, mask, MASKED)
        elif m == 1:
            _sinh_elem(x1, y1, offs, mask, MASKED)
        elif m == 2:
            _sinh_elem(x2, y2, offs, mask, MASKED)
        elif m == 3:
            _sinh_elem(x3, y3, offs, mask, MASKED)
        elif m == 4:
            _sinh_elem(x4, y4, offs, mask, MASKED)
        elif m == 5:
            _sinh_elem(x5, y5, offs, mask, MASKED)
        elif m == 6:
            _sinh_elem(x6, y6, offs, mask, MASKED)
        elif m == 7:
            _sinh_elem(x7, y7, offs, mask, MASKED)
        elif m == 8:
            _sinh_elem(x8, y8, offs, mask, MASKED)
        elif m == 9:
            _sinh_elem(x9, y9, offs, mask, MASKED)
        elif m == 10:
            _sinh_elem(x10, y10, offs, mask, MASKED)
        elif m == 11:
            _sinh_elem(x11, y11, offs, mask, MASKED)
        elif m == 12:
            _sinh_elem(x12, y12, offs, mask, MASKED)
        elif m == 13:
            _sinh_elem(x13, y13, offs, mask, MASKED)
        elif m == 14:
            _sinh_elem(x14, y14, offs, mask, MASKED)
        else:
            _sinh_elem(x15, y15, offs, mask, MASKED)
    else:
        _sinh_elem(x0, y0, offs, mask, MASKED)


def run(tensors):
    """Apply sinh to a validated, fast-path-eligible tensor list."""
    count = len(tensors)
    first = tensors[0]
    uniform = True
    for t in tensors:
        if (
            t.dtype is not first.dtype
            or t.device != first.device
            or t.shape != first.shape
        ):
            uniform = False
            break

    stream = None
    if uniform and count > 1:
        # One bulk allocation plus unbind gives every member its own disjoint
        # output view, which removes count-1 allocator round trips per call.
        outs = list(
            torch.empty(
                (count,) + tuple(first.shape),
                dtype=first.dtype,
                device=first.device,
            ).unbind(0)
        )
        n = first.numel()
        if n == 0:
            _STATS.groups += 1
            return outs
        block, warps, masked = _flat_geometry(n, first.dtype)
        blocks = (n + block - 1) // block
        stream = torch.cuda.current_stream().cuda_stream
        x0, y0 = tensors[0], outs[0]
        for start in range(0, count, _MAX_FUSED):
            stop = min(start + _MAX_FUSED, count)
            members = stop - start
            args = []
            for i in range(start, stop):
                args.append(tensors[i])
                args.append(outs[i])
            for _ in range(_MAX_FUSED - members):
                args.append(x0)
                args.append(y0)
            lkey = (
                1,
                first.device.index,
                first.dtype,
                n,
                block,
                warps,
                masked,
                members,
            )
            ck = _LAUNCH_CACHE.get(lkey)
            if ck is None:
                ck = _sinh_fused.run(
                    *args,
                    n,
                    NM=members,
                    MASKED=masked,
                    BLOCK=block,
                    num_warps=warps,
                    grid=(blocks, members),
                    warmup=True,
                )
                _LAUNCH_CACHE[lkey] = ck
            if ck is None:
                _sinh_fused[(blocks, members)](
                    *args,
                    n,
                    NM=members,
                    MASKED=masked,
                    BLOCK=block,
                    num_warps=warps,
                )
            else:
                ck.run(
                    blocks,
                    members,
                    1,
                    stream,
                    ck.function,
                    ck.packed_metadata,
                    None,
                    _NOOP_HOOK,
                    _NOOP_HOOK,
                    *args,
                    n,
                )
            _STATS.executor_launches += 1
        _STATS.groups += 1
        return outs

    outs = []
    for t in tensors:
        out = torch.empty_like(t)
        outs.append(out)
        n = t.numel()
        if n == 0:
            continue
        block, warps, masked = _flat_geometry(n, t.dtype)
        blocks = (n + block - 1) // block
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        lkey = (0, t.device.index, t.dtype, n, block, warps, masked)
        ck = _LAUNCH_CACHE.get(lkey)
        if ck is None:
            ck = _sinh_flat.run(
                t,
                out,
                n,
                MASKED=masked,
                BLOCK=block,
                num_warps=warps,
                grid=(blocks,),
                warmup=True,
            )
            _LAUNCH_CACHE[lkey] = ck
        if ck is None:
            _sinh_flat[(blocks,)](
                t,
                out,
                n,
                MASKED=masked,
                BLOCK=block,
                num_warps=warps,
            )
        else:
            ck.run(
                blocks,
                1,
                1,
                stream,
                ck.function,
                ck.packed_metadata,
                None,
                _NOOP_HOOK,
                _NOOP_HOOK,
                t,
                out,
                n,
            )
        _STATS.executor_launches += 1
    _STATS.groups += 1
    return outs


def _foreach_sinh(self):
    """Functional ``aten::_foreach_sinh``."""
    logger.debug("GEMS _FOREACH_SINH")
    tensors = check_tensor_list(self)
    if len(tensors) > _MAX_FUSED or any(
        t.dtype not in _FAST_DTYPES or not t.is_contiguous() for t in tensors
    ):
        return apply_unary("sinh", tensors, inplace=False)
    _STATS.reset()
    return run(tensors)
