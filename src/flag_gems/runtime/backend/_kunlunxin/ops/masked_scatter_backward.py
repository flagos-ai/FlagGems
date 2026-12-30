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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .contiguous import contiguous as _contiguous
from .nonzero import nonzero as _nonzero

logger = logging.getLogger(__name__)

# Element budget for the single-launch path.  Above it the three-kernel
# (count -> scan -> write) pipeline is used.  MUST stay <= 8192: the tile width
# of _msb_single_kernel is next_pow2(max(n, numel)) and a 16384-lane double
# discrete store in one program wedges the device (see module docstring).
_SP_MAX = 8192
# Tile width of the multi-block pipeline.
_BLOCK = 8192
# Widest exclusive scan the single-program scan kernel will run.
_SCAN_MAX = 32768

# Element budget above which the compaction is done by *gathering* through the
# mask's index list instead of scattering.  A discrete store costs ~1.3 us per
# element on this device (a scattered 16.7M-lane write measured 14.1 ms while
# the same bytes moved contiguously take ~0.1 ms), whereas a monotonic discrete
# *load* runs at >100 GB/s, so past a few tens of thousands of lanes
# "materialise the indices, then gather" wins.  Below the crossover the scatter
# pipeline is cheaper because it never touches an index buffer.  Measured on
# P800 at density ~0.62 (gems ms, park -> gather):
#   fp32  32K::0.066->0.107  64K::0.087->0.110  128K::0.152->0.114
#         256K::0.274->0.139  1M::0.975->0.280  16.7M::13.4(+index) -> 3.44
#   bf16  64K::0.096->0.113  128K::0.173->0.119  1M::1.071->0.221
# so the crossover sits between 64K and 128K.
_GATHER_MIN = 1 << 17
_GATHER_BLOCK = 8192


@libentry()
@triton.jit
def _msb_single_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    N: tl.constexpr,
    SCRATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    valid = lane < N
    m = tl.load(mask_ptr + lane, mask=valid)
    g = tl.load(grad_ptr + lane, mask=valid)

    active = valid & (m != 0)
    ones = tl.where(active, 1, 0)
    pos = tl.cumsum(ones, axis=0) - 1

    tgt = tl.where(active, pos, SCRATCH + lane)
    tl.store(out_ptr + tgt, g)


@libentry()
@triton.jit
def _msb_count_kernel(
    mask_ptr,
    counts_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Phase 1: per-block popcount of the mask.

    One scalar store per program; the output is pre-zeroed by the host
    (``torch.zeros``) so no tile store is needed here --
    cf. ``_msb_single_kernel`` on the two-store loss.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    if pid * BLOCK < N:
        m = tl.load(mask_ptr + offs, mask=offs < N)
        ones = tl.where((offs < N) & (m != 0), 1, 0)
        tl.store(counts_ptr + pid, tl.sum(ones, axis=0))
    else:
        tl.store(counts_ptr + pid, 0)


@libentry()
@triton.jit
def _msb_scan_kernel(counts_ptr, off_ptr, NP: tl.constexpr):
    """Phase 2: exclusive scan of the per-block counts, one program, no atomics.

    ``counts`` is allocated with ``NP`` (power of two) entries and every entry
    is written by phase 1, so the load and the store are both unmasked.  The
    result goes to a separate buffer: writing it back in place would store to
    an address the same program already stored to, which is a known device-hang
    pattern on this backend.
    """
    i = tl.arange(0, NP)
    c = tl.load(counts_ptr + i)
    tl.store(off_ptr + i, tl.cumsum(c, axis=0) - c)


@libentry()
@triton.jit
def _msb_write_kernel(
    grad_ptr,
    mask_ptr,
    off_ptr,
    out_ptr,
    N: tl.constexpr,
    SCRATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Phase 3: local scan + unmasked scatter into the already zeroed output.

    ``SCRATCH + offs`` (not ``SCRATCH + lane``) is essential: parking every
    program's inactive lanes in the *same* ``BLOCK``-wide scratch window makes
    the target addresses collide across programs, and colliding addresses in a
    discrete store serialise -- measured 142.3 ms vs 17.4 ms for 16.7M fp16
    lanes at BLOCK=8192, everything else identical.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    offs = pid * BLOCK + lane
    valid = offs < N

    m = tl.load(mask_ptr + offs, mask=valid)
    g = tl.load(grad_ptr + offs, mask=valid)

    active = valid & (m != 0)
    ones = tl.where(active, 1, 0)
    pos = tl.load(off_ptr + pid) + tl.cumsum(ones, axis=0) - 1

    tl.store(out_ptr + tl.where(active, pos, SCRATCH + offs), g)


@libentry()
@triton.jit
def _msb_gather_kernel(
    idx_ptr,
    grad_ptr,
    out_ptr,
    NNZ: tl.constexpr,
    IDX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compact by gather: ``out[j] = grad[idx[j]]`` for ``j < NNZ``.

    ``idx`` points at column 0 of the ``(nnz, 2)`` int64 coordinate tensor from
    ``nonzero(mask.view(-1, 1))``, hence the stride-2 read.  Store and index
    read are both contiguous/monotonic; only the value load is discrete, and a
    monotonic discrete load is ~40x faster than a discrete store here (see
    ``_GATHER_MIN``).  The rest of ``out`` is left as the caller's zeros.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offs < NNZ
    src = tl.load(idx_ptr + offs * IDX_STRIDE, mask=valid, other=0)
    g = tl.load(grad_ptr + src, mask=valid)
    tl.store(out_ptr + offs, g, mask=valid)


def _gather_compact(grad_flat, mask_flat, numel, dtype, device):
    """``grad_flat.masked_select(mask_flat)`` zero-padded to ``numel``, by gather.

    The index list comes from the backend's own ``nonzero``.  It is fed a
    ``(n, 1)`` view rather than the flat mask on purpose: the 1-D fast path of
    ``nonzero`` currently emits interleaved coordinates (see
    ``harness/solution/masked_scatter_backward/solution.md``), and only the
    row coordinate of the 2-D result is needed.
    """
    out = torch.zeros(numel, dtype=dtype, device=device)
    if mask_flat.numel():
        coords = _nonzero(mask_flat.view(-1, 1))
        if coords.numel():
            col = coords[:, 0]
            nnz = min(col.numel(), numel)
            _msb_gather_kernel[(triton.cdiv(nnz, _GATHER_BLOCK),)](
                col,
                grad_flat,
                out,
                NNZ=nnz,
                IDX_STRIDE=col.stride(0),
                BLOCK=_GATHER_BLOCK,
            )
    return out


def _flat_contiguous(t):
    """Flat, contiguous view of ``t``, on device, via the backend copy kernel.

    Non-contiguous inputs (transposed views, broadcast/stride-0 operands from
    ``broadcast_tensors``) are materialised with the backend's own
    ``contiguous``, i.e. ``empty_like`` + the Triton ``copy_`` kernel, so the
    normalisation never drops into a torch-side layout op.
    """
    if t.is_contiguous():
        return t.reshape(-1)
    return _contiguous(t).reshape(-1)


def masked_scatter_backward(grad_output, mask, sizes):
    """Backward of ``masked_scatter`` w.r.t. ``source``.

    ``grad_output.masked_select(mask)``, zero-padded up to ``prod(sizes)`` and
    viewed as ``sizes`` -- i.e. a stream compaction.
    """
    logger.debug("GEMS_KUNLUNXIN MASKED_SCATTER_BACKWARD")

    sizes = [int(s) for s in sizes]
    numel = 1
    for s in sizes:
        numel *= s

    device = grad_output.device
    dtype = grad_output.dtype

    if numel == 0:
        return torch.empty(sizes, dtype=dtype, device=device)

    if tuple(grad_output.shape) != tuple(mask.shape):
        grad_output, mask = torch.broadcast_tensors(grad_output, mask)

    grad_flat = _flat_contiguous(grad_output)
    mask_flat = _flat_contiguous(mask)
    n = mask_flat.numel()

    if n == 0:
        return torch.zeros(numel, dtype=dtype, device=device).view(sizes)

    with torch_device_fn.device(device):
        if numel >= _GATHER_MIN and not dtype.is_complex:
            return _gather_compact(grad_flat, mask_flat, numel, dtype, device).view(
                sizes
            )

        if max(n, numel) <= _SP_MAX:
            block = max(64, triton.next_power_of_2(max(n, numel)))
            out = torch.zeros(numel + block, dtype=dtype, device=device)
            _msb_single_kernel[(1,)](
                grad_flat,
                mask_flat,
                out,
                N=n,
                SCRATCH=numel,
                BLOCK=block,
            )
            return out[:numel].view(sizes)

        block = _BLOCK
        n_mask_blocks = triton.cdiv(n, block)
        n_out_blocks = triton.cdiv(numel, block)
        np_blocks = triton.next_power_of_2(max(n_mask_blocks, n_out_blocks))
        assert np_blocks <= _SCAN_MAX, (
            f"masked_scatter_backward: {n} elements need {np_blocks} scan lanes, "
            f"above the single-program scan limit {_SCAN_MAX}"
        )

        # ``scratch`` is both the start of the parking area for inactive lanes
        # and an upper bound on the largest compaction target, so it must cover
        # the output tiles *and* (for the ATen-invalid but memory-unsafe case
        # numel < count <= n) the mask tiles.  The parking area itself needs one
        # slot per input element -- see _msb_write_kernel.
        scratch = max(n_out_blocks, n_mask_blocks) * block
        out = torch.zeros(scratch + n_mask_blocks * block, dtype=dtype, device=device)
        counts = torch.empty(np_blocks, dtype=torch.int32, device=device)
        offsets = torch.empty(np_blocks, dtype=torch.int32, device=device)

        _msb_count_kernel[(np_blocks,)](mask_flat, counts, N=n, BLOCK=block)
        _msb_scan_kernel[(1,)](counts, offsets, NP=np_blocks)
        _msb_write_kernel[(n_mask_blocks,)](
            grad_flat, mask_flat, offsets, out, N=n, SCRATCH=scratch, BLOCK=block
        )

    return out[:numel].view(sizes)
