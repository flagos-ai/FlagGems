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

"""Kunlunxin (XPU) override of aten::_embedding_bag_sparse_backward.

The generic implementation gives every program a *sample* (or four samples) and
therefore issues one 256-lane load + one 256-lane store per sample.  Measured on
this backend (2026-12-02), such narrow per-row ops are dominated by a fixed
per-program/per-row cost: the same 4 MB of output costs

    one program per sample            849 us
    one program; [S, D] tile          3558 us   (rank-3 tiles cannot be lowered at all)
    flat 1-D tile, full-width rows     18 us     (this file)

i.e. the backend only reaches full bandwidth when a program owns a *wide flat*
1-D lane range.  The op itself is a pure row-expansion (``values[s] =
grad[offset2bag[s]]``), so it is rewritten as one flat gather over the output:

    i   = flat lane index into values [nnz * D]
    s   = i // D          d = i % D
    bag = offset2bag[s]
    values[i] = grad[bag * D + d]

Two further backend quirks are load-bearing:

* ``i // D`` / ``i % D`` with a constexpr ``D`` is **15x faster** than the
  equivalent explicit shift/mask ``i >> log2D`` / ``i & (D - 1)`` (18 us vs
  414 us on a 1 M-lane output).  Keep the div/mod form.
* Rank-3 tiles are rejected outright (``tritonxpu-legalize allow-rank3=false``),
  and a data-dependent scalar store base (one program per bag, broadcasting a
  row) is 4x slower than the flat gather, so neither shape is used.

Padding filtering and the ``mode``/``per_sample_weights`` scaling keep the
generic semantics; only the address pattern of the values buffer changes.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

from .sparse_coo_tensor_with_dims_and_tensors import (  # noqa: E402
    sparse_coo_tensor_with_dims_and_tensors,
)

logger = logging.getLogger(__name__)

# Lanes per program.  The output is written with exactly one flat store, so the
# block only has to be wide enough to amortize program setup.  Swept over
# {256..16384} x num_warps {2,4,8} for all seven benchmark shapes and three
# dtypes (2026-12-02): the widest block that divides the lane count wins for
# every output >= 128K lanes, and 8 warps pays off from 8K lanes up.
_BLOCK = 16384
_WARP_SPLIT = 8192
# Smallest block worth a separate program; below this the launch dominates.
_MIN_BLOCK = 256
# int32 lane arithmetic is used below; keep n inside the signed 32-bit range.
_INT32_SAFE = 1 << 31


@libentry()
@triton.jit(do_not_specialize=["n"])
def _ebsb_flat_kernel(
    grad_ptr,
    o2b_ptr,
    bsz_ptr,
    psw_ptr,
    out_ptr,
    n,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    HAS_PSW: tl.constexpr,
    MASKED: tl.constexpr,
):
    """One flat lane range of ``values`` per program.

    ``n`` is only read on the MASKED path (exact tiling is used otherwise), so
    it is marked do_not_specialize to keep a single compiled variant per dtype.
    """
    pid = tle.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    if MASKED:
        m = i < n
        i = tl.where(m, i, 0)
    s = i // D
    d = i % D
    # int64 keeps ``bag * D`` safe for tables larger than 2 GB.
    bag = tl.load(o2b_ptr + s).to(tl.int64)
    v = tl.load(grad_ptr + bag * D + d)
    if MODE == 1 or HAS_PSW:
        v = v.to(tl.float32)
    if MODE == 1:
        bag_size = tl.load(bsz_ptr + bag).to(tl.float32)
        bag_size = tl.where(bag_size == 0.0, 1.0, bag_size)
        v = v * (1.0 / bag_size)
    if HAS_PSW:
        v = v * tl.load(psw_ptr + s).to(tl.float32)
    if MASKED:
        tl.store(out_ptr + i, v.to(out_ptr.dtype.element_ty), mask=m)
    else:
        tl.store(out_ptr + i, v.to(out_ptr.dtype.element_ty))


def _generic_fallback(*args):
    from flag_gems.ops._embedding_bag_sparse_backward import (
        _embedding_bag_sparse_backward as _generic,
    )

    return _generic(*args)


def _pick_block(n):
    """Widest power-of-two block <= _BLOCK, plus whether a tail mask is needed."""
    block = min(_BLOCK, triton.next_power_of_2(n))
    if n % block == 0:
        return block, False
    probe = block
    while probe > _MIN_BLOCK:
        if n % probe == 0:
            return probe, False
        probe //= 2
    return block, True


def _embedding_bag_sparse_backward(
    grad: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    offset2bag: torch.Tensor,
    bag_size: torch.Tensor,
    num_weights: int,
    scale_grad_by_freq: bool,
    mode: int,
    per_sample_weights: torch.Tensor = None,
    padding_idx: int = -1,
) -> torch.Tensor:
    """Compute the sparse (COO) gradient for embedding_bag backward."""
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG_SPARSE_BACKWARD")

    assert indices.dtype in (
        torch.int32,
        torch.int64,
    ), "Indices must be int32 or int64."

    if grad.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return _generic_fallback(
            grad,
            indices,
            offsets,
            offset2bag,
            bag_size,
            num_weights,
            scale_grad_by_freq,
            mode,
            per_sample_weights,
            padding_idx,
        )

    device = grad.device
    D = grad.shape[1]

    # Filter out padding_idx samples (same semantics as the generic op).
    has_padding = padding_idx is not None and padding_idx >= 0
    if has_padding:
        valid_mask = indices != padding_idx
        valid_indices = indices[valid_mask].to(torch.int64).contiguous()
        offset2bag_valid = offset2bag[valid_mask].contiguous()
        psw_valid = (
            per_sample_weights.contiguous()[valid_mask]
            if per_sample_weights is not None
            else None
        )
    else:
        valid_indices = (
            indices if indices.dtype == torch.int64 else indices.to(torch.int64)
        )
        offset2bag_valid = (
            offset2bag if offset2bag.is_contiguous() else offset2bag.contiguous()
        )
        psw_valid = (
            per_sample_weights.contiguous() if per_sample_weights is not None else None
        )

    nnz = valid_indices.numel()
    grad_dtype = grad.dtype
    values = torch.empty((nnz, D), device=device, dtype=grad_dtype)

    if nnz == 0:
        sparse_indices = torch.empty((1, 0), device=device, dtype=torch.int64)
        return sparse_coo_tensor_with_dims_and_tensors(
            1,
            1,
            (num_weights, D),
            sparse_indices,
            values,
            dtype=grad_dtype,
            device=device,
        ).coalesce()

    n = nnz * D
    if D == 0 or n >= _INT32_SAFE or nnz > (1 << 24):
        return _generic_fallback(
            grad,
            indices,
            offsets,
            offset2bag,
            bag_size,
            num_weights,
            scale_grad_by_freq,
            mode,
            per_sample_weights,
            padding_idx,
        )

    has_psw = psw_valid is not None
    # Triton cannot take None as a pointer; HAS_PSW is constexpr so the unused
    # pointer is never dereferenced.
    psw_arg = psw_valid if has_psw else values

    block, masked = _pick_block(n)
    grid = ((n + block - 1) // block,)
    num_warps = 8 if block >= _WARP_SPLIT else 4
    _ebsb_flat_kernel[grid](
        grad,
        offset2bag_valid,
        bag_size,
        psw_arg,
        values,
        n,
        D=D,
        BLOCK=block,
        MODE=mode,
        HAS_PSW=has_psw,
        MASKED=masked,
        num_warps=num_warps,
    )

    sparse_indices = valid_indices.unsqueeze(0)
    return sparse_coo_tensor_with_dims_and_tensors(
        1,
        1,
        (num_weights, D),
        sparse_indices,
        values,
        dtype=grad_dtype,
        device=device,
    )


__all__ = ["_embedding_bag_sparse_backward"]
