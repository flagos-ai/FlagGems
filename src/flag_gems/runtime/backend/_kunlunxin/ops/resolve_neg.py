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

from flag_gems.ops.neg import neg_func
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _neg_imag_xor_kernel(fin, fout, N, BLOCK: tl.constexpr, NEED_MASK: tl.constexpr):
    # Start from the aligned complex64 storage, select the imaginary word,
    # then toggle only its sign bit. Preserve signed zeros and NaN payloads.
    words = fin.to(tl.pointer_type(tl.int32))
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offs < N
        bits = tl.load(words + 2 * offs + 1, mask=mask, other=0)
        tl.store(fout + offs, bits ^ (-2147483648), mask=mask)
    else:
        bits = tl.load(words + 2 * offs + 1)
        tl.store(fout + offs, bits ^ (-2147483648))


def _contig_strides(shape):
    s = []
    acc = 1
    for d in reversed(shape):
        s.append(acc)
        acc *= d
    return tuple(reversed(s))


def resolve_neg(A: torch.Tensor):
    logger.debug("GEMS_KUNLUNXIN RESOLVE_NEG")
    if not A.is_neg():
        return A
    # Fast path: A is the imaginary view of a contiguous complex64 tensor, i.e.
    # storage_offset 1 and strides = 2 * (contiguous strides of A.shape).
    fast = (
        A.dtype == torch.float32
        and 0 < A.numel() < 2**30
        and A.storage_offset() == 1
        and A.stride() == tuple(2 * s for s in _contig_strides(A.shape))
    )
    if not fast:
        return neg_func(A)
    N = A.numel()
    total = A.untyped_storage().nbytes() // 4
    fin = torch.empty(0, dtype=torch.int64, device=A.device)
    fin.set_(A.untyped_storage(), 0, (total // 2,), (1,))
    out = torch.empty(A.shape, dtype=torch.float32, device=A.device)
    # Same-size dtype view (bit reinterpretation), NOT `.to(torch.int32)` which
    # does a numeric conversion COPY and would leave `out` unwritten.
    fout = out.reshape(-1).view(torch.int32)
    # Larger strided tiles lose the efficient load path on P800.
    block = 512 if N < 16384 else 16384
    grid = (triton.cdiv(N, block),)
    with torch_device_fn.device(A.device):
        _neg_imag_xor_kernel[grid](
            fin,
            fout,
            N,
            BLOCK=block,
            NEED_MASK=(N % block != 0),
            num_warps=2,
            num_stages=3,
        )
    return out
