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

"""Ascend ``eq_scalar``.

The shared pointwise kernel runs a 512-element tile per program and widens
the operands to float32 for the comparison, which on Ascend measured
0.49-0.82x of ATen on the core benchmark shapes.  This override serves the
contiguous float16/bfloat16/float32 fast path with a persistent grid-stride
kernel whose grid is capped at the vector-core count and whose wide tile
(16384 elements) fits the 192 KiB unified buffer.  Float32 and bfloat16
disable double buffering: an fp32 double-buffered tile would need 256 KiB,
and single buffering measured faster for bfloat16.  Small inputs use a tile
sized to the problem so a single program covers them without launch overhead.

ATen compares a Python scalar after rounding it to the tensor dtype, so the
scalar is rounded on the host and passed as a value exactly representable in
the element type; the kernel then compares natively without a float32
conversion, and without re-rounding a 16-bit scalar constant in the compiler
(which rounded differently for bfloat16).

Everything else (other dtypes, non-contiguous tensors, complex or non-scalar
tensor operands) is delegated to the shared implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.eq import eq as _generic_eq
from flag_gems.ops.eq import eq_scalar as _generic_eq_scalar
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_GRID = 65535
_WIDE_TILE = 16384
_SINGLE_BUFFER_DTYPES = (torch.bfloat16, torch.float32)


def _vector_cores(device):
    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(
            device.index
        )
        cores = int(properties.get("num_vectorcore") or 0)
        if cores > 0:
            return cores
    except Exception:
        pass
    return 32


@triton.jit
def _eq_scalar_kernel(x_ptr, val, out_ptr, n_elements, BLOCK: tl.constexpr):
    v = tl.cast(val, x_ptr.dtype.element_ty)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
        tl.store(out_ptr + offsets, x == v, mask=mask)


def eq_scalar(A, B):
    logger.debug("GEMS_ASCEND EQ_SCALAR")
    if (
        isinstance(A, torch.Tensor)
        and A.device.type == "npu"
        and A.dtype in _FAST_DTYPES
        and A.is_contiguous()
    ):
        if torch.is_tensor(B):
            # Tensor operands follow tensor promotion/broadcasting semantics.
            # Only a same-dtype, same-device 0-D tensor is safe to treat as a
            # wrapped scalar; rank>0 tensors must use the tensor comparison
            # path (see test_eq_scalar_rank1_tensor_operand).
            if (
                B.ndim != 0
                or B.is_complex()
                or B.dtype != A.dtype
                or B.device != A.device
            ):
                return _generic_eq(A, B)
            B = B.item()
        elif not isinstance(B, (bool, int, float)):
            return _generic_eq_scalar(A, B)
        n = A.numel()
        out = torch.empty(A.shape, dtype=torch.bool, device=A.device)
        if n == 0:
            return out
        # Round the scalar in A's dtype on the host, matching ATen's wrapped
        # scalar comparison; the rounded value is exact in the kernel.
        val = torch.tensor(B, dtype=A.dtype).item()
        # Small/medium inputs are launch-bound: size the tile to the problem
        # (one or a few programs).  A 512-wide multi-program split measured
        # slower and noisier than a single program at 64x64.
        if n >= _WIDE_TILE * 4:
            block = _WIDE_TILE
        else:
            # next_power_of_2(n) must not exceed the UB-bounded wide tile;
            # let the grid-stride loop cover the remainder.
            block = min(_WIDE_TILE, 1 << max(0, (n - 1).bit_length()))
        grid = min(triton.cdiv(n, block), _vector_cores(A.device), _MAX_GRID)
        with torch_device_fn.device(A.device):
            _eq_scalar_kernel[(grid,)](
                A,
                val,
                out,
                n,
                BLOCK=block,
                multibuffer=A.dtype not in _SINGLE_BUFFER_DTYPES,
            )
        return out
    return _generic_eq_scalar(A, B)
