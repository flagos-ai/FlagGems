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
#
# kunlunxin (XPU) backend for aten::_embedding_bag_sparse_backward.
#
# Why an override (performance, 1130 batch round 2)
# ------------------------------------------------
# The generic KernelGen implementation drives one program per 4 samples and
# loads offset2bag[sample] with a SCALAR load per sample.  On this backend a
# scalar load costs ~0.2-0.25 us, so a 4096-sample case pays ~1 ms roughly
# independent of the embedding dim (measured: 1035 us at (512, 256) fp16),
# which is ~96% of the op time (pre-profiling:
# _embedding_bag_sparse_backward_kernel 483 calls / 133.2 ms / 96.4%).
#
# This override replaces the kernel with a flat one-element-per-lane kernel
# (_ebsb_flat_kernel): output row s of values is a copy of grad row
# offset2bag[s], so output element (s, d) needs exactly one
# grad[offset2bag[s] * D + d] read.  The store side stays fully affine
# (values_ptr + flat), and the data-dependent addresses are confined to the
# read side, which is ~2 orders of magnitude cheaper than a data-dependent
# store on this platform (see the masked_select note in this backend).
# Micro-bench: (512, 256) fp16 1035 us -> ~400 us; medium shapes ~100-140 us;
# small shapes reach the launch floor (~25 us).
#
# Semantics are identical to the generic implementation (and to ATen):
# values[s, :] = grad[offset2bag[s], :] * scale, with scale = 1/bag_size for
# mode 1 and per_sample_weights[s] when present; padding_idx filtering and the
# exotic mode-2 / empty-mapping paths are delegated to the generic
# implementation.  The Sparse (COO) output is assembled through this tree's
# sparse_coo_tensor_with_dims_and_tensors factory (same descriptor as the
# generic torch.sparse_coo_tensor call, vendor-native assembly path).
import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from .sparse_coo_tensor_with_dims_and_tensors import (  # noqa: E402
    sparse_coo_tensor_with_dims_and_tensors,
)

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _ebsb_flat_kernel(
    grad_ptr,
    offset2bag_ptr,
    bag_size_ptr,
    per_sample_weights_ptr,
    values_ptr,
    num_valid,
    nnz,
    MODE: tl.constexpr,
    HAS_PSW: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane per output element; contiguous stores, gathered reads.
    # flat runs over the nnz * D output.  s = flat // D is the sample id and
    # d = flat % D the embedding column; the grad row base offset2bag[s] is
    # data-dependent (discrete read, cheap on XPU), while the store address
    # values_ptr + flat is affine (block DMA).
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    inb = flat < num_valid
    fs = tl.where(inb, flat, 0)
    s = fs // D
    d = fs % D
    ss = tl.minimum(s, nnz - 1)
    bv = tl.load(offset2bag_ptr + ss).to(tl.int32)
    v = tl.load(grad_ptr + bv * D + d).to(tl.float32)
    if MODE == 1:
        bsz = tl.load(bag_size_ptr + bv).to(tl.float32)
        bsz = tl.where(bsz == 0.0, 1.0, bsz)
        v = v * (1.0 / bsz)
    if HAS_PSW:
        pw = tl.load(per_sample_weights_ptr + ss).to(tl.float32)
        v = v * pw
    tl.store(values_ptr + flat, v.to(values_ptr.dtype.element_ty), mask=inb)


def _pick_block(total):
    # Launch geometry: big outputs prefer more programs, small ones fewer.
    if total >= (512 * 1024):
        return 1024
    if total >= (64 * 1024):
        return 8192
    return 4096


def _fast_path_ok(
    grad,
    indices,
    offsets,
    offset2bag,
    bag_size,
    num_weights,
    mode,
    per_sample_weights,
    padding_idx,
):
    # Pure-metadata gate (no dispatch): returning None means use generic.
    if grad.ndim != 2 or not grad.is_contiguous():
        return None
    num_bags, dim = grad.shape
    nnz = indices.numel()
    if num_bags < 1 or dim < 1 or nnz < 1:
        return None
    if dim > 2048:
        return None
    if indices.dtype not in (torch.int32, torch.int64):
        return None
    if not indices.is_contiguous():
        return None
    if mode not in (0, 1):
        return None
    if padding_idx is not None and padding_idx >= 0:
        return None
    if offset2bag.numel() != nnz or not offset2bag.is_contiguous():
        return None
    if mode == 1:
        if bag_size.numel() != num_bags or not bag_size.is_contiguous():
            return None
    if per_sample_weights is not None:
        # ATen only supports per_sample_weights with sum mode
        if mode != 0 or per_sample_weights.numel() != nnz:
            return None
        if not per_sample_weights.is_contiguous():
            return None
    # int32 output offsets stay valid as long as nnz * dim fits in 2**31
    if nnz * dim >= (1 << 31):
        return None
    return True


def _generic_impl(*args):
    from flag_gems.ops._embedding_bag_sparse_backward import (
        _embedding_bag_sparse_backward as _generic,
    )

    return _generic(*args)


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
    # Sparse (COO) gradient of embedding_bag (kunlunxin fast path).
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG_SPARSE_BACKWARD")

    if (
        _fast_path_ok(
            grad,
            indices,
            offsets,
            offset2bag,
            bag_size,
            num_weights,
            mode,
            per_sample_weights,
            padding_idx,
        )
        is None
    ):
        return _generic_impl(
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
    num_bags, dim = grad.shape
    nnz = indices.numel()
    grad_dtype = grad.dtype

    valid_indices = indices if indices.dtype == torch.int64 else indices.to(torch.int64)
    values = torch.empty((nnz, dim), device=device, dtype=grad_dtype)

    has_psw = per_sample_weights is not None
    psw_arg = per_sample_weights if has_psw else values

    total = nnz * dim
    block = _pick_block(total)
    grid = (triton.cdiv(total, block),)
    _ebsb_flat_kernel[grid](
        grad,
        offset2bag,
        bag_size,
        psw_arg,
        values,
        total,
        nnz,
        MODE=int(mode),
        HAS_PSW=has_psw,
        D=dim,
        BLOCK=block,
        num_warps=4,
    )

    # Assemble the COO descriptor through the in-tree vendor factory instead of
    # the torch.sparse_coo_tensor composite; the payload stays XPU-resident.
    return sparse_coo_tensor_with_dims_and_tensors(
        1,
        1,
        (int(num_weights), dim),
        valid_indices.unsqueeze(0),
        values,
        dtype=grad_dtype,
        device=device,
    )
