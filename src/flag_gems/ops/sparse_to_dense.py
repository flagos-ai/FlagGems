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

logger = logging.getLogger(__name__)


@triton.jit
def _scatter_coo(
    indices,
    values,
    out,
    count,
    payload,
    dim_stride,
    entry_stride,
    SHAPE: tl.constexpr,
    COALESCED: tl.constexpr,
    BOOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    entry = offset // payload
    valid = offset < count
    linear = tl.full((BLOCK,), 0, tl.int64)
    for dim in tl.static_range(len(SHAPE)):
        index = tl.load(
            indices + dim * dim_stride + entry * entry_stride, valid, other=0
        )
        valid = valid & (index >= 0) & (index < SHAPE[dim])
        linear = linear * SHAPE[dim] + index
    dst = out + linear * payload + offset % payload
    value = tl.load(values + offset, valid, other=0)
    if COALESCED:
        tl.store(dst, value, valid)
    elif BOOL:
        tl.atomic_or(dst, (value != 0).to(tl.int32), valid, sem="relaxed")
    else:
        tl.atomic_add(dst, value.to(out.dtype.element_ty), valid, sem="relaxed")


@triton.jit
def _copy_coo_accumulator(src, dst, count, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + offset, offset < count, other=0)
    tl.store(dst + offset, value, offset < count)


def sparse_to_dense(self, dtype=None, masked_grad=None):
    """Densify a sparse COO tensor, accumulating duplicate coordinates."""
    logger.debug("GEMS SPARSE_TO_DENSE")
    if dtype is not None:
        raise RuntimeError("dtype argument is not supported by sparse_to_dense")
    if self.layout != torch.sparse_coo:
        raise RuntimeError("sparse_to_dense expects a sparse COO tensor")

    values = self._values().resolve_conj().resolve_neg()
    if values.is_complex():
        values = torch.view_as_real(values)
        target = torch.zeros((*self.shape, 2), dtype=values.dtype, device=values.device)
        out = torch.view_as_complex(target)
    else:
        out = target = torch.zeros(self.shape, dtype=self.dtype, device=values.device)
    if values.numel() == 0:
        return out
    values = values.contiguous()

    coalesced = self.is_coalesced()
    accumulator = target
    if not coalesced:
        # Triton atomics require a suitable storage type for these payloads.
        if values.dtype in (torch.float16, torch.bfloat16):
            acc_dtype = torch.float32
        elif values.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16):
            acc_dtype = torch.int32
        else:
            acc_dtype = values.dtype
        if acc_dtype != target.dtype:
            accumulator = torch.zeros(target.shape, dtype=acc_dtype, device=out.device)

    indices = self._indices()
    block = 256
    count = values.numel()
    with torch_device_fn.device(out.device):
        _scatter_coo[(triton.cdiv(count, block),)](
            indices,
            values,
            accumulator,
            count,
            count // self._nnz(),
            *indices.stride(),
            tuple(self.shape[: self.sparse_dim()]),
            coalesced,
            values.dtype == torch.bool,
            block,
        )
        if accumulator is not target:
            _copy_coo_accumulator[(triton.cdiv(target.numel(), block),)](
                accumulator, target, target.numel(), block
            )
    return out
