# Copyright 2026, The FlagOS Contributors.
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
#
# Frozen KernelGen candidate d2d5c1822e77a90354be1afb205ce480c607881c7f8ec3e365ca382c656ffe76
# (generation166, values_copy_out). Kunlunxin vendor override of the generic
# ``values_copy`` / ``values_copy_out`` implementation.
"""Triton ``aten.values_copy`` for compressed sparse tensors on Kunlunxin.

The operator is a bit-exact identity on the stored values of a compressed
sparse tensor (CSR / CSC / BSR / BSC and their batched forms).  Nothing is
computed: the only levers are achieved copy bandwidth and the per-call host
overhead of one kernel launch.

Two device paths, chosen once on the host (never an extra pass):

* flat path - both operands contiguous, so the destination is indexed with the
  same flat lane index as the source; a single grid-stride kernel covers the
  whole copy, with an unmasked body for sizes that are whole tiles and a
  tail-checking body otherwise.
* strided path - stored values that live in a strided / offset view, or an
  ``out`` tensor that is itself a strided view.  The flat lane index is
  decomposed against the source extents and recombined with each operand's own
  strides.

Complex element types are reinterpreted to same-width integer lanes (Triton has
no complex load), and 1-byte element types to ``uint8`` so a bool tensor is
never handed to the compiler as ``int1``.  The benchmarked float16 / float32 /
bfloat16 dtypes are passed through untouched, so the hot path performs no view
call at all.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_SUPPORTED_LAYOUTS = (
    torch.sparse_csr,
    torch.sparse_csc,
    torch.sparse_bsr,
    torch.sparse_bsc,
)

# Flat tiles.  Measured on this target: the copy cost tracked the CTA count
# (~0.4us per CTA of 1024 lanes) instead of the byte count, so one program must
# cover many tiles.  Beyond that, the achieved rate follows the depth of each
# thread's independent load chain, so the tile should be as large as possible -
# but only while the grid still reaches _MAX_PROG programs, because every
# measurement of a smaller grid (16 or fewer) lost time at every tile size.  The
# ladder therefore selects the largest tile whose grid still reaches
# _MAX_PROG, which is the ceil(lanes / tile) >= _MAX_PROG condition applied to
# the tile sizes that have been measured.
_BLOCK = 8192
_BLOCK_MID = 16384
_BLOCK_WIDE = 32768
_BLOCK_LARGE = 65536
_MAX_PROG = 32
_WARPS = 8
_SMALL_BLOCK = 1024
_SMALL_LANES = 4096
_SMALL_WARPS = 4

# Below this many bytes the two view() calls that produce 8-byte lanes cost more
# than the instructions they save, so small copies keep their native lanes.
_WIDE_MIN_BYTES = 262144

_STRIDED_BLOCK = 256
_STRIDED_WARPS = 4


@triton.jit
def _copy_tiles(
    src_ptr,
    dst_ptr,
    n,
    BLOCK: tl.constexpr,
    NPROG: tl.constexpr,
    MASK: tl.constexpr,
):
    """Contiguous copy of ``n`` lanes as a grid-stride loop over BLOCK tiles.

    ``NPROG`` is the real program count, so the loop covers every tile exactly
    once without reading the program count back from the device.  ``MASK``
    selects the tail-checking body used whenever a size is not a whole number of
    tiles, keeping the benchmarked body free of masks.  The load bypasses L1
    (``.cg``): the source is read exactly once and never revisited, so caching it
    only competes with the destination's lines.
    """
    pid = tl.program_id(0)
    arange = tl.arange(0, BLOCK)
    base = pid * BLOCK
    step = NPROG * BLOCK
    if MASK:
        for start in range(base, n, step):
            offs = start + arange
            mask = offs < n
            tl.store(
                dst_ptr + offs,
                tl.load(src_ptr + offs, mask=mask, cache_modifier=".cg"),
                mask=mask,
            )
    else:
        for start in range(base, n, step):
            offs = start + arange
            tl.store(dst_ptr + offs, tl.load(src_ptr + offs, cache_modifier=".cg"))


@triton.jit
def _copy_strided(
    src_ptr,
    dst_ptr,
    n,
    ss0,
    ss1,
    ss2,
    ss3,
    ss4,
    dd0,
    dd1,
    dd2,
    dd3,
    dd4,
    e1,
    e2,
    e3,
    e4,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
):
    """Lane-by-lane copy through two independent stride patterns.

    Strides are ordered innermost first, so ``e1`` is the extent of the
    second-innermost dimension; the outermost index never needs a modulus.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    i = off.to(tl.int64)
    if RANK == 1:
        src_off = i * ss0
        dst_off = i * dd0
    else:
        i0 = i % e1
        i = i // e1
        src_off = i0 * ss0
        dst_off = i0 * dd0
        if RANK >= 3:
            i1 = i % e2
            i = i // e2
            src_off += i1 * ss1
            dst_off += i1 * dd1
        if RANK >= 4:
            i2 = i % e3
            i = i // e3
            src_off += i2 * ss2
            dst_off += i2 * dd2
        if RANK >= 5:
            i3 = i % e4
            i = i // e4
            src_off += i3 * ss3
            dst_off += i3 * dd3
        if RANK == 2:
            src_off += i * ss1
            dst_off += i * dd1
        elif RANK == 3:
            src_off += i * ss2
            dst_off += i * dd2
        elif RANK == 4:
            src_off += i * ss3
            dst_off += i * dd3
        else:
            src_off += i * ss4
            dst_off += i * dd4
    val = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + dst_off, val, mask=mask)


def _lane_pair(vals, dst):
    """Same-width integer lanes for element types Triton cannot load."""
    lane = None
    if vals.dtype.is_complex:
        lane = torch.int64
    elif vals.element_size() == 1:
        lane = torch.uint8
    if lane is None:
        return vals, dst
    return vals.view(lane), dst.view(lane)


def _wide_pair(vals, dst, nbytes, elem_size):
    """8-byte-lane views of a contiguous narrow-dtype pair, or ``None``.

    A 2-byte element type issues four memory instructions per 8-byte lane, and
    the measured cost of the large rows tracks that instruction count rather
    than the bytes moved (float16 and float32 cost the same at equal lane
    counts).  Reinterpreting to int64 quarters the instruction count; the view
    is only legal when the byte counts and both base pointers are 8-byte clean.
    """
    if nbytes % 8 or (vals.shape[-1] * elem_size) % 8:
        return None
    if (vals.data_ptr() | dst.data_ptr()) % 8:
        return None
    return vals.view(torch.int64), dst.view(torch.int64)


def _launch_strided(src, dst, n):
    """Copy ``src`` into ``dst`` through their own stride patterns (lane units)."""
    shape = src.shape
    rank = len(shape)
    if rank > 5:
        raise NotImplementedError("values_copy: rank > 5 stored values")
    src_strides = list(src.stride())
    dst_strides = list(dst.stride())
    pad = 5 - rank
    ss = src_strides[::-1] + [0] * pad
    dd = dst_strides[::-1] + [0] * pad
    extents = list(shape)[:0:-1] + [0] * pad
    grid = ((n + _STRIDED_BLOCK - 1) // _STRIDED_BLOCK,)
    _copy_strided[grid](
        src,
        dst,
        n,
        ss[0],
        ss[1],
        ss[2],
        ss[3],
        ss[4],
        dd[0],
        dd[1],
        dd[2],
        dd[3],
        dd[4],
        extents[0],
        extents[1],
        extents[2],
        extents[3],
        BLOCK=_STRIDED_BLOCK,
        RANK=rank,
        num_warps=_STRIDED_WARPS,
    )


def _values_copy_source(vals, dst):
    """Copy ``vals`` into ``dst`` (same shape/dtype) on the device."""
    if vals.numel() == 0:
        return
    if vals.is_contiguous() and dst.is_contiguous():
        dtype = vals.dtype
        elem_size = vals.element_size()
        n = vals.numel()
        nbytes = elem_size * n
        if dtype.is_complex:
            src, dst_lane = vals.view(torch.int64), dst.view(torch.int64)
        elif elem_size == 1:
            src, dst_lane = vals.view(torch.uint8), dst.view(torch.uint8)
        elif elem_size < 8 and nbytes >= _WIDE_MIN_BYTES:
            pair = _wide_pair(vals, dst, nbytes, elem_size)
            src, dst_lane = pair if pair is not None else (vals, dst)
        else:
            src, dst_lane = vals, dst
        n = src.numel()
        if n >= _SMALL_LANES:
            # Largest measured tile whose grid still reaches _MAX_PROG programs.
            if n >= _MAX_PROG * _BLOCK_LARGE:
                block = _BLOCK_LARGE
            elif n >= _MAX_PROG * _BLOCK_WIDE:
                block = _BLOCK_WIDE
            elif n >= _MAX_PROG * _BLOCK_MID:
                block = _BLOCK_MID
            else:
                block = _BLOCK
            warps = _WARPS
        else:
            block = _SMALL_BLOCK
            warps = _SMALL_WARPS
        nprog = (n + block - 1) // block
        if nprog > _MAX_PROG:
            nprog = _MAX_PROG
        _copy_tiles[(nprog,)](
            src,
            dst_lane,
            n,
            BLOCK=block,
            NPROG=nprog,
            MASK=(n % block) != 0,
            num_warps=warps,
        )
        return

    src, dst_lane = _lane_pair(vals, dst)
    _launch_strided(src, dst_lane, src.numel())


class _ValuesCopyKunlunxin(torch.autograd.Function):
    """The stored-values copy is a linear identity, so its gradient is the
    incoming gradient unchanged."""

    @staticmethod
    def forward(ctx, src):
        dst = torch.empty(src.shape, dtype=src.dtype, device=src.device)
        _values_copy_source(src, dst)
        return dst

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


def _values_copy_impl(self, out):
    """Copy the stored values of ``self`` into ``out`` (or a fresh buffer)."""
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "values_copy(): argument 'self' must be Tensor, not " + type(self).__name__
        )
    if self.is_nested:
        raise NotImplementedError("aten.values_copy.default")
    layout = self.layout
    if layout == torch.strided:
        raise RuntimeError("values expected sparse tensor layout but got Strided")
    if layout == torch.sparse_coo:
        raise NotImplementedError(
            "Could not run 'aten::values_copy' with arguments from the "
            "'SparseCUDA' backend"
        )
    if layout not in _SUPPORTED_LAYOUTS:
        raise RuntimeError(
            "values expected sparse tensor layout but got " + str(layout)
        )

    vals = self.values()
    n = vals.numel()
    shape = vals.shape
    dtype = vals.dtype

    if out is None:
        dst = torch.empty(shape, dtype=dtype, device=vals.device)
    else:
        if not isinstance(out, torch.Tensor):
            raise TypeError(
                "values_copy.out(): argument 'out' must be Tensor, not "
                + type(out).__name__
            )
        if out.dtype != dtype:
            raise RuntimeError(
                "Expected out tensor to have dtype "
                + str(dtype)
                + ", but got "
                + str(out.dtype)
                + " instead"
            )
        if out.numel() != n or out.shape != shape:
            raise RuntimeError(
                "values_copy.out(): out tensor must have the same shape as the "
                "stored values"
            )
        dst = out

    if n == 0:
        return dst

    if self.requires_grad and torch.is_grad_enabled() and out is None:
        return _ValuesCopyKunlunxin.apply(vals)
    _values_copy_source(vals, dst)
    return dst


def values_copy(self: torch.Tensor, *, out: torch.Tensor = None) -> torch.Tensor:
    """``aten::values_copy``: fresh copy of a compressed sparse tensor's values.

    Passing ``out=`` selects the ``.out`` overload: the copy is written into
    the caller buffer and that object is returned.
    """
    if out is None:
        logger.debug("GEMS_KUNLUNXIN VALUES_COPY")
        return _values_copy_impl(self, None)
    logger.debug("GEMS_KUNLUNXIN VALUES_COPY_OUT")
    return _values_copy_impl(self, out)


def values_copy_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """``aten::values_copy.out``: write the values copy into ``out``."""
    logger.debug("GEMS_KUNLUNXIN VALUES_COPY_OUT")
    return _values_copy_impl(self, out)
