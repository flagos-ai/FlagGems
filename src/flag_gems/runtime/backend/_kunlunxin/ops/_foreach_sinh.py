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

A homogeneous contiguous list of at most sixteen members is processed by one
fused launch: ``program_id(1)`` selects the member, so the whole list costs a
single launch, and the pointers are direct kernel arguments so the backend can
vectorize the loads and stores.  A single bulk output allocation replaces the
per-member allocator round trips.

The element body is the pre-halved two-exponential form shared with the
in-place override (``_foreach_sinh_``): ``exp(x - ln2) - exp(-x - ln2)`` is
exactly ``0.5*exp(x) - 0.5*exp(-x)`` and keeps ``sinh(-88)`` finite instead of
overflowing through a reciprocal.

Longer lists, non-contiguous members, fp64 and non-float inputs fall back to
the shared ``_foreach_unary`` executor, which keeps the family's dtype
promotion, layout handling (including gappy views) and launch-count contract.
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

# Tile geometry for the mask-free path, one entry per output dtype.  The two
# exponentials of the body stay live while the tile is in flight, so the store
# width decides where the CTA runs out of SRAM.  Measured on the benchmark
# shapes (256^2 / 512^2 / 1024^2 x 16 members):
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


def _next_pow2(value):
    p = 1
    while p < value:
        p *= 2
    return p


def _flat_geometry(n, dtype):
    """(BLOCK, num_warps, needs_mask) for a flat run of n elements."""
    block, warps = _UNMASKED_GEOMETRY.get(dtype, _MASKED_GEOMETRY)
    if n % block == 0:
        return block, warps, False
    mblock, mwarps = _MASKED_GEOMETRY
    if n % mblock == 0:
        return mblock, mwarps, False
    return min(mblock, _next_pow2(max(n, 1))), mwarps, True


def _flat_opts(block):
    if block >= 16384:
        return {"buffer_size_limit": 4096, "unroll_num": 8}
    return {}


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


def _stream_for(tensor):
    return torch._C._cuda_getCurrentRawStream(tensor.device.index or 0)


def _launch_flat(xarg, out, n, dtype, device_index, stream):
    block, warps, masked = _flat_geometry(n, dtype)
    blocks = (n + block - 1) // block
    opts = _flat_opts(block)
    lkey = (0, device_index, dtype, n, block, warps, masked)
    entry = _LAUNCH_CACHE.get(lkey)
    if entry is None:
        ck = _sinh_flat.run(
            xarg,
            out,
            n,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            grid=(blocks,),
            warmup=True,
            **opts,
        )
        if ck is not None:
            launch = ck.run
            n_const = launch._signature.get("n") == "constexpr"
            entry = (launch.launch, ck.function, ck.packed_metadata, n_const)
            _LAUNCH_CACHE[lkey] = entry
    if entry is None:
        _sinh_flat[(blocks,)](
            xarg,
            out,
            n,
            MASKED=masked,
            BLOCK=block,
            num_warps=warps,
            **opts,
        )
    else:
        launch, function, metadata, n_const = entry
        launch(
            blocks,
            1,
            1,
            stream,
            function,
            metadata,
            None,
            None,
            None,
            *((xarg, out) if n_const else (xarg, out, n)),
        )


def run(tensors):
    """Apply sinh to a validated, fast-path-eligible tensor list."""
    count = len(tensors)
    first = tensors[0]
    uniform = count > 1
    if uniform:
        for t in tensors:
            if (
                t.dtype is not first.dtype
                or t.device != first.device
                or t.shape != first.shape
            ):
                uniform = False
                break

    if uniform:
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
        opts = _flat_opts(block)
        blocks = (n + block - 1) // block
        stream = _stream_for(first)
        x0, y0 = first, outs[0]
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
            entry = _LAUNCH_CACHE.get(lkey)
            if entry is None:
                ck = _sinh_fused.run(
                    *args,
                    n,
                    NM=members,
                    MASKED=masked,
                    BLOCK=block,
                    num_warps=warps,
                    grid=(blocks, members),
                    warmup=True,
                    **opts,
                )
                if ck is not None:
                    launch = ck.run
                    n_const = launch._signature.get("n") == "constexpr"
                    entry = (
                        launch.launch,
                        ck.function,
                        ck.packed_metadata,
                        n_const,
                    )
                    _LAUNCH_CACHE[lkey] = entry
            if entry is None:
                _sinh_fused[(blocks, members)](
                    *args,
                    n,
                    NM=members,
                    MASKED=masked,
                    BLOCK=block,
                    num_warps=warps,
                    **opts,
                )
            else:
                launch, function, metadata, n_const = entry
                launch(
                    blocks,
                    members,
                    1,
                    stream,
                    function,
                    metadata,
                    None,
                    None,
                    None,
                    *(args if n_const else args + [n]),
                )
            _STATS.executor_launches += 1
        _STATS.groups += 1
        return outs

    outs = []
    stream = None
    for t in tensors:
        out = torch.empty_like(t)
        outs.append(out)
        n = t.numel()
        if n == 0:
            continue
        if stream is None:
            stream = _stream_for(t)
        _launch_flat(t, out, n, t.dtype, t.device.index, stream)
        _STATS.executor_launches += 1
    _STATS.groups += 1
    return outs


def _foreach_sinh(self):
    """Functional ``aten::_foreach_sinh``."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_SINH")
    tensors = check_tensor_list(self)
    if len(tensors) > _MAX_FUSED or any(
        t.dtype not in _FAST_DTYPES or not t.is_contiguous() for t in tensors
    ):
        return apply_unary("sinh", tensors, inplace=False)
    _STATS.reset()
    return run(tensors)
