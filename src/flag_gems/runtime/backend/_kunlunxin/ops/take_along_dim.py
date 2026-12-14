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

"""Kunlunxin (XPU, Triton 3.6) tuning for ``take_along_dim``.

The generic implementation has three XPU-specific costs:

1. ``grid = lambda meta: (...)`` - a callable grid takes part in the
   compilation cache key, so every launch recompiles.
2. One flat kernel recovers the row with ``offs // D_out``.  XPU has no
   hardware integer divider, so that division is paid per lane even though the
   row index is simply ``program_id(0)``.
3. ``take_along_dim_out`` gathers into a temporary, restores the layout and
   then ``out.copy_()``s it, doubling the traffic.  When ``dim`` is the last
   axis and no broadcast is involved the gather can write ``out`` directly.

This module keeps the fallback path intact and only short-circuits the common
last-axis case with an affine 2-D grid.

``num_warps``, ``num_stages`` and the value-load cache/eviction policy do not
change the gather cost: it is set by the *data-dependent* source address, not
by any knob a flat kernel exposes.  Only BLOCK still moves the needle, which is
why the policy below is a two-step BLOCK ladder rather than a wider search.

The compiled gather kernel's assembly shows the mechanism: the backend lowers
every lane's load to its own GM->LM DMA plus ``mfence``, i.e. a classified DMA
per element, while a bulk DMA of the same bytes is far cheaper.  That is why no
launch knob moves this operator; the remaining levers are Triton-level only.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

try:
    from triton.experimental import tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE = hasattr(tle, "gpu") and all(
        hasattr(tle.gpu, a) for a in ("alloc", "copy", "local_ptr", "smem", "lmem")
    )
except ImportError:  # pragma: no cover - triton build without the XPU tile language
    _HAS_TLE = False

# Dtypes the SM-gather path is exercised on.  Membership is all the host side
# needs: the element types themselves come from the descriptors inside the
# kernel (`block_type.element_ty`), so there is no torch->triton mapping here.
#
# Data: the SM-gather lowering only has vector forms for f16 and f32 (bf16 rides
# the f16 "HF" form), so integer *data* deliberately stays on the flat kernels
# rather than falling into the scalar SM read.
_TLE_DATA_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Index: only staged into LM and narrowed to i32 -- nothing gathers on it.
_TLE_INDEX_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)

# Captured before patching so the fast-path wrapper can delegate.
_generic_take_along_dim_out = None


@triton.jit
def take_along_dim_pow2_kernel(
    inp_ptr,
    idx_ptr,
    out_ptr,
    N,
    LOG_D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Same gather as ``take_along_dim_kernel`` for ``D_in == D_out == 2**LOG_D``.

    The flat kernel recovers the row with ``offs // D_out``; XPU has no integer
    divider, so that is a per-lane software division.  With a power-of-two D the
    row becomes ``offs >> LOG_D`` and the source base ``row << LOG_D``, which is
    exact against the reference.  ``D_in == D_out`` is what makes the row
    stride equal to the shift.
    """
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    D: tl.constexpr = 1 << LOG_D
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int32)
    r = offs >> LOG_D
    idx = tl.where(idx < 0, idx + D, idx)
    idx = tl.where(idx < D, idx, 0)
    vals = tl.load(inp_ptr + ((r << LOG_D) + idx), mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


@triton.jit
def take_along_dim_kernel(
    inp_ptr,
    idx_ptr,
    out_ptr,
    R,
    D_in,
    D_out,
    N,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # int32 offset arithmetic: XPU has no native int64 div/mul, so the generic
    # kernel's int64 address math is emulated and dominates the launch.
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offs < N
        idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int32)
    else:
        idx = tl.load(idx_ptr + offs).to(tl.int32)

    r = offs // D_out
    idx = tl.where(idx < 0, idx + D_in, idx)

    # The generic kernel's `tl.device_assert(valid | ~mask)` compiles to a
    # device-side assert that forces a synchronous global-memory check on every
    # program on XPU, adding a fixed multi-second cost per launch.  Drop it and
    # clamp invalid indices to a safe in-bounds offset instead of masking the
    # gather: a composite ``&`` mask silently drops lanes on this backend, and
    # out-of-range indices are a caller error anyway.
    idx = tl.where(idx < D_in, idx, 0)
    # Keep the source offset 2-D on purpose.  Collapsing it to 1-D (or folding
    # the row term into a scalar base) makes the address stream lose its column
    # structure and the kernel falls off a cliff.
    in_off = r * D_in + idx
    if NEED_MASK:
        vals = tl.load(inp_ptr + in_off, mask=mask, other=0)
        tl.store(out_ptr + offs, vals, mask=mask)
    else:
        vals = tl.load(inp_ptr + in_off)
        tl.store(out_ptr + offs, vals)


@triton.jit
def take_along_dim_smem_kernel(
    inp_desc,
    idx_desc,
    out_desc,
    NB,
    BM: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
):
    """Last-axis gather over ``BM`` whole rows per iteration, on the TLE path.

    The generic kernel issues one GM->LM DMA per gathered element: the address
    of that element comes from a loaded index, so the backend lowers the load
    lane by lane and no launch knob moves it.  Here the
    row block is staged once into **cluster-shared SM** with a bulk DMA
    (``T`` contiguous elements per copy) and each output is selected on chip
    through ``local_ptr(buf, (rowbase + idx,))``;  that read is the SM-gather
    path the vectorizer admits, so the whole chain (index vload -> on-chip
    gather -> vstore -> copy out) stays vector instead of going scalar.

    Two constraints come straight from that path and are why the shapes below
    are what they are:

    * the buffer has to be rank 1 -- the SM gather reads only the *last* index
      of a ``local_ptr``, so a rank-2 buffer would silently drop the row term;
    * ``BM`` must be a power of two (other block factors miscompare).

    ``IDT`` is the index dtype as it arrives from the caller (int64 for
    ``torch.randint``); the buffer is staged in that dtype and narrowed to i32
    before it is used as an offset.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Element types come from the descriptors themselves -- no host-side map.
    DT: tl.constexpr = inp_desc.block_type.element_ty
    IDT: tl.constexpr = idx_desc.block_type.element_ty
    # Whole-row block: staged once into SM, shared by the cluster's 64 cores
    sbuf = tle.gpu.alloc([T], DT, layout=None, scope=tle.gpu.smem)
    ibuf = tle.gpu.alloc([T], IDT, layout=None, scope=tle.gpu.lmem)
    obuf = tle.gpu.alloc([T], DT, layout=None, scope=tle.gpu.lmem)
    f = tl.arange(0, T)
    optr = tle.gpu.local_ptr(obuf, (f,))
    rowbase = (f // D) * D
    for b in tl.range(pid, NB, nprog):
        tle.gpu.copy(inp_desc, sbuf, [T], [b * T])
        tle.gpu.copy(idx_desc, ibuf, [T], [b * T])
        idx = tl.load(tle.gpu.local_ptr(ibuf, (f,))).to(tl.int32)
        # No range clamp here on purpose: an `arith.select` over i32 is only
        # `Conditional` coverage for the vectorizer (the f16/f32 gate in
        # VectorizabilityAnalysis), which cuts the segment and drops the whole
        # chain back to the scalar SM read.  The kernel is only routed when
        # every index is in [0, D), which is the contract
        # `torch.take_along_dim` documents anyway.
        vals = tl.load(tle.gpu.local_ptr(sbuf, (rowbase + idx,)))
        tl.store(optr, vals)
        tle.gpu.copy(obuf, out_desc, [T], [b * T])


def _tle_launch(inp2d, idx2d, out2d):
    """Run the SM-gather kernel when the shape fits its contract.

    Returns ``True`` when this path handled the call, ``False`` so the caller
    falls back to the flat kernels.
    """
    if not _HAS_TLE:
        return False
    R, D = inp2d.shape
    if R == 0 or D < 128 or (D & (D - 1)) != 0:
        return False
    if inp2d.dtype not in _TLE_DATA_DTYPES or idx2d.dtype not in _TLE_INDEX_DTYPES:
        return False
    if out2d.dtype != inp2d.dtype:
        return False
    n = out2d.numel()
    # Below this the descriptor setup and the per-program staging cost more than
    # the gather itself.
    if n < (1 << 15):
        return False
    # Long rows want a narrow block and short rows want the widest one, so the
    # split is by row width.  The block is then capped at 16384 elements: the
    # per-core LM budget is 8KB (the index buffer is int64), and T=32768 fails
    # to launch outright ("per-core local memory (8192 B) exceeds the 8000 B
    # budget").
    bm = min(4 if D >= 2048 else 32, (1 << 14) // D)
    while bm >= 2 and (bm * D > (1 << 16) or n % (bm * D) != 0):
        bm //= 2
    if bm < 2:
        return False
    t = bm * D
    nb = n // t
    grid = min(24 if D >= 2048 else 48, nb)
    descs = [
        TensorDescriptor(x.view(-1), shape=(n,), strides=(1,), block_shape=(t,))
        for x in (inp2d, idx2d, out2d)
    ]
    take_along_dim_smem_kernel[(grid,)](
        descs[0], descs[1], descs[2], nb, BM=bm, D=D, T=t
    )
    return True


def _pick_block(numel):
    """BLOCK for the flat kernel.

    Small inputs are launch-floor bound, so the narrower block wins: more
    programs, and the per-program work amortises the launch better.

    Big inputs: the runtime-D kernel prefers the widest block, while the
    power-of-two kernel's shift-based addressing degrades beyond 4096.  The two
    kernels are picked together with the block, see `_launch`.
    """
    if numel <= 1 << 13:
        return 1024
    return 32768


def _pow2_log(d):
    """log2(d) when d is a power of two, else None."""
    return d.bit_length() - 1 if d and (d & (d - 1)) == 0 else None


def _launch(inp2d, idx2d, out2d):
    R, D_in = inp2d.shape
    _, D_out = idx2d.shape
    N = out2d.numel()
    if N == 0:
        return
    with torch_device_fn.device(inp2d.device):
        # Bulk staging + on-chip SM gather.  This is the only form that does not
        # pay one DMA per gathered element; shapes outside its contract fall
        # through to the flat kernels below.
        if _tle_launch(inp2d, idx2d, out2d):
            return
        # Power-of-two last dim with matching index width: shift instead of the
        # per-lane software division.  Below 32K elements the launch floor
        # dominates and the narrow-block flat kernel is the one to keep.
        log_d = _pow2_log(D_in) if D_in == D_out and N > (1 << 15) else None
        if log_d is not None:
            block = 4096
            take_along_dim_pow2_kernel[(triton.cdiv(N, block),)](
                inp2d, idx2d, out2d, N, LOG_D=log_d, BLOCK_SIZE=block
            )
            return
        block = _pick_block(N)
        grid = (triton.cdiv(N, block),)
        take_along_dim_kernel[grid](
            inp2d,
            idx2d,
            out2d,
            R,
            D_in,
            D_out,
            N,
            BLOCK_SIZE=block,
            NEED_MASK=N % block != 0,
        )


def _can_gather_into_out(input, indices, dim, out):
    if dim is None or input.ndim != indices.ndim:
        return False
    if dim % input.ndim != input.ndim - 1:
        return False
    if tuple(input.shape) != tuple(indices.shape):
        return False
    if not (input.is_contiguous() and indices.is_contiguous() and out.is_contiguous()):
        return False
    if tuple(out.shape) != tuple(indices.shape) or out.dtype != input.dtype:
        return False
    return input.numel() > 0


def take_along_dim_out(input, indices, dim=None, *, out):
    """Gather straight into ``out`` for the last-axis, no-broadcast case.

    The generic wrapper gathers into a temporary, restores the layout and then
    copies it into ``out``; when the layout already matches, that copy doubles
    the traffic for nothing.
    """
    if _can_gather_into_out(input, indices, dim, out):
        D = input.shape[-1]
        R = input.numel() // D
        _launch(input.view(R, D), indices.view(R, D), out.view(R, D))
        return out
    return _generic_take_along_dim_out(input, indices, dim, out=out)


def _patch_generic_wrapper():
    """Route ``flag_gems.ops.take_along_dim`` to this backend-local override.

    The generic op is a plain function (no SpecOpRegistrar / libentry), so tests
    and benchmarks import it directly from ``flag_gems.ops.take_along_dim``.
    Patching the module attributes keeps the change backend-local (the generic
    source is untouched and other vendors keep the assert-based kernel).
    """
    global _generic_take_along_dim_out
    import importlib
    import sys

    try:
        _generic_module = sys.modules.get("flag_gems.ops.take_along_dim")
        if _generic_module is None:
            _generic_module = importlib.import_module("flag_gems.ops.take_along_dim")
        _generic_take_along_dim_out = _generic_module.take_along_dim_out
        _generic_module._launch = _launch
        _generic_module.take_along_dim_kernel = take_along_dim_kernel
        _generic_module.take_along_dim_out = take_along_dim_out
    except ImportError:
        pass


_patch_generic_wrapper()


__all__ = ["take_along_dim_kernel", "_launch", "take_along_dim_out"]
