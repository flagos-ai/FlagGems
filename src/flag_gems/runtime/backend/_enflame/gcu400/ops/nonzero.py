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
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

SINGLE_BLOCK_LIMIT = 32768
MIN_BLOCK = 1024
MAX_GRID_X = 65535
MAX_MULTI_BLOCK = 32768


@libentry()
@triton.jit
def nonzero_flag_count_kernel(
    inp,
    flags,
    counts,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(inp + offs, mask=mask, other=0)
    nz = (x != 0).to(tl.int32)
    tl.store(flags + offs, nz, mask=mask)
    tl.store(counts + pid, tl.sum(nz))


@libentry()
@triton.jit
def nonzero_complex_flag_count_kernel(
    parts,
    flags,
    counts,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    idx = offs.to(tl.int64) * 2
    re = tl.load(parts + idx, mask=mask, other=0)
    im = tl.load(parts + idx + 1, mask=mask, other=0)
    nz = ((re != 0) | (im != 0)).to(tl.int32)
    tl.store(flags + offs, nz, mask=mask)
    tl.store(counts + pid, tl.sum(nz))


@libentry()
@triton.jit
def nonzero_block_offset_kernel(
    counts,
    offsets,
    total,
    n_blocks,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_blocks
    c = tl.load(counts + offs, mask=mask, other=0)
    p = tl.cumsum(c, axis=0)
    # Exclusive prefix sum (output start offset of each block)
    tl.store(offsets + offs, p - c, mask=mask)
    # Grid is (1,): this program already holds every block count, so store
    # the total here instead of reducing on host with an ATen tensor add.
    tl.store(total, tl.sum(c))


@libentry()
@triton.jit
def nonzero_compact_kernel_1d(
    flags,
    offsets,
    out,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    # Exclusive local prefix sum: output row index of the k-th nonzero element
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)
    tl.store(out + row, offs, mask=(nz == 1))


@libentry()
@triton.jit(do_not_specialize=["d0", "d1", "nnz"])
def nonzero_compact_kernel_2d(
    flags,
    offsets,
    out,
    n_elements,
    nnz,
    d0,
    d1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)

    idx_flat = offs
    r1 = idx_flat % d1
    idx_flat //= d1
    r0 = idx_flat
    tl.store(out + ext.column_offset(nnz, 0) + row, r0, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 1) + row, r1, mask=(nz == 1))


@libentry()
@triton.jit(do_not_specialize=["nnz"])
def nonzero_compact_kernel_2d_pow2(
    flags,
    offsets,
    out,
    n_elements,
    nnz,
    d1_log2,
    d1_mask,
    BLOCK_SIZE: tl.constexpr,
):
    """2D compact specialization: last dim d1 is a power of two, shifts/masks replace runtime div/mod (GCU has no
    hardware divider)."""
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)

    idx_flat = offs
    r0 = idx_flat >> d1_log2
    r1 = idx_flat & d1_mask
    tl.store(out + ext.column_offset(nnz, 0) + row, r0, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 1) + row, r1, mask=(nz == 1))


@libentry()
@triton.jit(do_not_specialize=["d0", "d1", "d2", "nnz"])
def nonzero_compact_kernel_3d(
    flags,
    offsets,
    out,
    n_elements,
    nnz,
    d0,
    d1,
    d2,
    BLOCK_SIZE: tl.constexpr,
):
    """3D compact specialization: scalar d0/d1/d2 replace the shape tensor."""
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)

    idx_flat = offs
    r2 = idx_flat % d2
    idx_flat //= d2
    r1 = idx_flat % d1
    idx_flat //= d1
    r0 = idx_flat
    tl.store(out + ext.column_offset(nnz, 0) + row, r0, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 1) + row, r1, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 2) + row, r2, mask=(nz == 1))


@libentry()
@triton.jit(do_not_specialize=["d0", "d1", "inv_d1", "nnz"])
def nonzero_compact_kernel_2d_fp(
    flags,
    offsets,
    out,
    n_elements,
    nnz,
    d0,
    d1,
    inv_d1,
    BLOCK_SIZE: tl.constexpr,
):
    """2D compact specialization: d1 is not a power of two, f32 reciprocal approximates division (GCU software integer
    division is slow).
    Requires n_elements < 2^24 (f32 exactness), with quotient/remainder correction."""
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)

    idx_flat = offs
    q = (idx_flat.to(tl.float32) * inv_d1).to(tl.int32)
    r = idx_flat - q * d1
    q = tl.where(r < 0, q - 1, q)
    r = tl.where(r < 0, r + d1, r)
    q = tl.where(r >= d1, q + 1, q)
    r = tl.where(r >= d1, r - d1, r)
    tl.store(out + ext.column_offset(nnz, 0) + row, q, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 1) + row, r, mask=(nz == 1))


@libentry()
@triton.jit(do_not_specialize=["d1_log2", "d1_mask", "d2_log2", "d2_mask", "nnz"])
def nonzero_compact_kernel_3d_pow2(
    flags,
    offsets,
    out,
    n_elements,
    nnz,
    d1_log2,
    d1_mask,
    d2_log2,
    d2_mask,
    BLOCK_SIZE: tl.constexpr,
):
    """3D compact specialization: d1/d2 are powers of two, shifts/masks replace div/mod."""
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)

    idx_flat = offs
    r2 = idx_flat & d2_mask
    idx_flat >>= d2_log2
    r1 = idx_flat & d1_mask
    idx_flat >>= d1_log2
    r0 = idx_flat
    tl.store(out + ext.column_offset(nnz, 0) + row, r0, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 1) + row, r1, mask=(nz == 1))
    tl.store(out + ext.column_offset(nnz, 2) + row, r2, mask=(nz == 1))


@libentry()
@triton.jit(do_not_specialize=["nnz"])
def nonzero_compact_kernel(
    flags,
    offsets,
    out,
    n_elements,
    nnz,
    shape,
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    nz = tl.load(flags + offs, mask=mask, other=0)
    local = tl.cumsum(nz, axis=0)
    base = tl.load(offsets + pid)
    # Exclusive local prefix sum: output row index of the k-th nonzero element
    out_pos = local - nz + base
    row = out_pos.to(tl.int64)

    idx_flat = offs
    for k in tl.static_range(ndim):
        dim = ndim - 1 - k
        dim_size = tl.load(shape + dim)
        remainder = idx_flat % dim_size
        idx_flat //= dim_size
        tl.store(
            out + ext.column_offset(nnz, dim) + row,
            remainder,
            mask=(nz == 1),
        )


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_ENFLAME_GCU400 NONZERO")

    # NumPy/as_tuple treats a scalar as a one-element vector.
    if as_tuple and inp.ndim == 0:
        inp = inp.reshape(1)

    inp_ndim = inp.ndim

    # Clear neg/conj metadata on a view so the storage can be viewed as real
    # pairs; the original input flags must stay untouched.
    src = inp
    if src.is_neg():
        src = src._neg_view()
    if src.is_conj():
        src = src.conj()
    is_complex = src.is_complex()
    src = src.contiguous()
    n_elements = src.numel()

    if n_elements == 0:
        out = torch.empty_strided(
            (0, inp_ndim), (1, 0), dtype=torch.int64, device=inp.device
        )
        if as_tuple:
            return torch.unbind(out, dim=1)
        return out

    is_1d = inp_ndim == 1
    is_2d = inp_ndim == 2
    is_3d = inp_ndim == 3

    if n_elements <= SINGLE_BLOCK_LIMIT:
        block = max(MIN_BLOCK, triton.next_power_of_2(n_elements))
        num_warps = 4
    else:
        if is_3d and n_elements <= 1048576:
            block, num_warps = 8192, 2
        elif n_elements <= 262144:
            block, num_warps = 4096, 4
        elif n_elements <= 1048576:
            block, num_warps = 8192, 2
        else:
            block, num_warps = 16384, 4
    n_blocks = triton.cdiv(n_elements, block)
    # grid_x hardware limit 65535: on overflow enlarge the block (cap
    # MAX_MULTI_BLOCK, DSM bound compact kernel peak<=20B/elem is safe) to
    # cut block count.
    while n_blocks > MAX_GRID_X and block < MAX_MULTI_BLOCK:
        block *= 2
        n_blocks = triton.cdiv(n_elements, block)

    flags = torch.empty(n_elements, dtype=torch.int32, device=inp.device)
    counts = torch.empty(n_blocks, dtype=torch.int32, device=inp.device)
    offsets = (
        torch.zeros(n_blocks, dtype=torch.int32, device=inp.device)
        if n_blocks == 1
        else torch.empty(n_blocks, dtype=torch.int32, device=inp.device)
    )
    grid = (n_blocks,)

    with torch_device_fn.device(inp.device):
        if is_complex:
            parts = torch.view_as_real(src).view(-1)
            nonzero_complex_flag_count_kernel[grid](
                parts, flags, counts, n_elements, block, num_warps=num_warps
            )
        else:
            nonzero_flag_count_kernel[grid](
                src.view(n_elements),
                flags,
                counts,
                n_elements,
                block,
                num_warps=num_warps,
            )
        if n_blocks > 1:
            offset_block = max(MIN_BLOCK, triton.next_power_of_2(n_blocks))
            total = torch.empty(1, dtype=torch.int32, device=inp.device)
            nonzero_block_offset_kernel[(1,)](
                counts, offsets, total, n_blocks, offset_block, num_warps=1
            )
            num_nonzeros = int(total[0].item())
        else:
            num_nonzeros = int(counts[0].item())

        out = torch.empty_strided(
            (num_nonzeros, inp_ndim),
            (1, num_nonzeros),
            dtype=torch.int64,
            device=inp.device,
        )

        if num_nonzeros > 0 and inp_ndim > 0:
            if is_1d:
                nonzero_compact_kernel_1d[grid](
                    flags, offsets, out, n_elements, block, num_warps=num_warps
                )
            elif is_2d:
                d1 = inp.shape[1]
                if (d1 & (d1 - 1)) == 0:
                    nonzero_compact_kernel_2d_pow2[grid](
                        flags,
                        offsets,
                        out,
                        n_elements,
                        num_nonzeros,
                        d1.bit_length() - 1,
                        d1 - 1,
                        block,
                        num_warps=num_warps,
                    )
                elif n_elements < (1 << 24):
                    nonzero_compact_kernel_2d_fp[grid](
                        flags,
                        offsets,
                        out,
                        n_elements,
                        num_nonzeros,
                        inp.shape[0],
                        d1,
                        1.0 / d1,
                        block,
                        num_warps=num_warps,
                    )
                else:
                    nonzero_compact_kernel_2d[grid](
                        flags,
                        offsets,
                        out,
                        n_elements,
                        num_nonzeros,
                        inp.shape[0],
                        d1,
                        block,
                        num_warps=num_warps,
                    )
            elif is_3d:
                d1, d2 = inp.shape[1], inp.shape[2]
                if ((d1 & (d1 - 1)) == 0) and ((d2 & (d2 - 1)) == 0):
                    nonzero_compact_kernel_3d_pow2[grid](
                        flags,
                        offsets,
                        out,
                        n_elements,
                        num_nonzeros,
                        d1.bit_length() - 1,
                        d1 - 1,
                        d2.bit_length() - 1,
                        d2 - 1,
                        block,
                        num_warps=num_warps,
                    )
                else:
                    nonzero_compact_kernel_3d[grid](
                        flags,
                        offsets,
                        out,
                        n_elements,
                        num_nonzeros,
                        inp.shape[0],
                        d1,
                        d2,
                        block,
                        num_warps=num_warps,
                    )
            else:
                shape = torch.tensor(inp.shape, dtype=torch.int32, device=inp.device)
                nonzero_compact_kernel[grid](
                    flags,
                    offsets,
                    out,
                    n_elements,
                    num_nonzeros,
                    shape,
                    inp_ndim,
                    block,
                    num_warps=num_warps,
                )

    if as_tuple:
        return torch.unbind(out, dim=1)
    else:
        return out
