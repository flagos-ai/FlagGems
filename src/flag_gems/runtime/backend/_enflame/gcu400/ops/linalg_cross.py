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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sum_to_size import sum_to_size

logger = logging.getLogger(__name__)


_SUPPORTED_DTYPES = (
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.float64,
    torch.complex64,
    torch.complex128,
)

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@triton.jit
def _real_cross_component(
    lhs_a,
    rhs_a,
    lhs_b,
    rhs_b,
    ELEMENT_TY: tl.constexpr,
    MATCH_ATEN_ROUNDING: tl.constexpr,
):
    if tl.constexpr(ELEMENT_TY == tl.bfloat16 and MATCH_ATEN_ROUNDING):
        # aten bf16 linalg_cross rounds every product and difference to bf16.
        left = (lhs_a.to(tl.float32) * rhs_a.to(tl.float32)).to(ELEMENT_TY)
        right = (lhs_b.to(tl.float32) * rhs_b.to(tl.float32)).to(ELEMENT_TY)
        return (left.to(tl.float32) - right.to(tl.float32)).to(ELEMENT_TY)
    if tl.constexpr(ELEMENT_TY == tl.float16) or tl.constexpr(
        ELEMENT_TY == tl.bfloat16
    ):
        return (
            lhs_a.to(tl.float32) * rhs_a.to(tl.float32)
            - lhs_b.to(tl.float32) * rhs_b.to(tl.float32)
        ).to(ELEMENT_TY, fp_downcast_rounding="rtne")
    return lhs_a * rhs_a - lhs_b * rhs_b


@libentry()
@triton.jit
def _linalg_cross_real_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    MATCH_ATEN_ROUNDING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute a block of contiguous, real three-component cross products."""
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vector_offsets < num_vectors
    offsets = vector_offsets * 3

    input_0 = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    input_1 = tl.load(input_ptr + offsets + 1, mask=mask, other=0.0)
    input_2 = tl.load(input_ptr + offsets + 2, mask=mask, other=0.0)
    other_0 = tl.load(other_ptr + offsets, mask=mask, other=0.0)
    other_1 = tl.load(other_ptr + offsets + 1, mask=mask, other=0.0)
    other_2 = tl.load(other_ptr + offsets + 2, mask=mask, other=0.0)

    element_ty = input_ptr.dtype.element_ty
    output_0 = _real_cross_component(
        input_1, other_2, input_2, other_1, element_ty, MATCH_ATEN_ROUNDING
    )
    output_1 = _real_cross_component(
        input_2, other_0, input_0, other_2, element_ty, MATCH_ATEN_ROUNDING
    )
    output_2 = _real_cross_component(
        input_0, other_1, input_1, other_0, element_ty, MATCH_ATEN_ROUNDING
    )
    tl.store(output_ptr + offsets, output_0, mask=mask)
    tl.store(output_ptr + offsets + 1, output_1, mask=mask)
    tl.store(output_ptr + offsets + 2, output_2, mask=mask)


@libentry()
@triton.jit
def _linalg_cross_complex_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute a block of cross products over interleaved real/imaginary data."""
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vector_offsets < num_vectors
    offsets = vector_offsets * 6

    input_0_real = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    input_0_imag = tl.load(input_ptr + offsets + 1, mask=mask, other=0.0)
    input_1_real = tl.load(input_ptr + offsets + 2, mask=mask, other=0.0)
    input_1_imag = tl.load(input_ptr + offsets + 3, mask=mask, other=0.0)
    input_2_real = tl.load(input_ptr + offsets + 4, mask=mask, other=0.0)
    input_2_imag = tl.load(input_ptr + offsets + 5, mask=mask, other=0.0)

    other_0_real = tl.load(other_ptr + offsets, mask=mask, other=0.0)
    other_0_imag = tl.load(other_ptr + offsets + 1, mask=mask, other=0.0)
    other_1_real = tl.load(other_ptr + offsets + 2, mask=mask, other=0.0)
    other_1_imag = tl.load(other_ptr + offsets + 3, mask=mask, other=0.0)
    other_2_real = tl.load(other_ptr + offsets + 4, mask=mask, other=0.0)
    other_2_imag = tl.load(other_ptr + offsets + 5, mask=mask, other=0.0)

    product_12_real = input_1_real * other_2_real - input_1_imag * other_2_imag
    product_12_imag = input_1_real * other_2_imag + input_1_imag * other_2_real
    product_21_real = input_2_real * other_1_real - input_2_imag * other_1_imag
    product_21_imag = input_2_real * other_1_imag + input_2_imag * other_1_real

    product_20_real = input_2_real * other_0_real - input_2_imag * other_0_imag
    product_20_imag = input_2_real * other_0_imag + input_2_imag * other_0_real
    product_02_real = input_0_real * other_2_real - input_0_imag * other_2_imag
    product_02_imag = input_0_real * other_2_imag + input_0_imag * other_2_real

    product_01_real = input_0_real * other_1_real - input_0_imag * other_1_imag
    product_01_imag = input_0_real * other_1_imag + input_0_imag * other_1_real
    product_10_real = input_1_real * other_0_real - input_1_imag * other_0_imag
    product_10_imag = input_1_real * other_0_imag + input_1_imag * other_0_real

    tl.store(output_ptr + offsets, product_12_real - product_21_real, mask=mask)
    tl.store(output_ptr + offsets + 1, product_12_imag - product_21_imag, mask=mask)
    tl.store(output_ptr + offsets + 2, product_20_real - product_02_real, mask=mask)
    tl.store(output_ptr + offsets + 3, product_20_imag - product_02_imag, mask=mask)
    tl.store(output_ptr + offsets + 4, product_01_real - product_10_real, mask=mask)
    tl.store(output_ptr + offsets + 5, product_01_imag - product_10_imag, mask=mask)


@libentry()
@triton.jit
def _linalg_cross_complex_contiguous_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    BLOCK_SIZE: tl.constexpr,
):
    """Use coalesced transactions for interleaved contiguous complex data."""
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    head_columns = tl.arange(0, 4)
    tail_columns = tl.arange(0, 2)
    vector_mask = vector_offsets < num_vectors
    vector_base = vector_offsets[:, None] * 6
    head_offsets = vector_base + head_columns[None, :]
    tail_offsets = vector_base + 4 + tail_columns[None, :]
    mask = vector_mask[:, None]

    input_head = tl.load(input_ptr + head_offsets, mask=mask, other=0.0)
    input_tail = tl.load(input_ptr + tail_offsets, mask=mask, other=0.0)
    other_head = tl.load(other_ptr + head_offsets, mask=mask, other=0.0)
    other_tail = tl.load(other_ptr + tail_offsets, mask=mask, other=0.0)

    input_head_real, input_head_imag = tl.split(
        tl.reshape(input_head, (BLOCK_SIZE * 2, 2))
    )
    input_0_real, input_1_real = tl.split(tl.reshape(input_head_real, (BLOCK_SIZE, 2)))
    input_0_imag, input_1_imag = tl.split(tl.reshape(input_head_imag, (BLOCK_SIZE, 2)))
    input_2_real, input_2_imag = tl.split(input_tail)

    other_head_real, other_head_imag = tl.split(
        tl.reshape(other_head, (BLOCK_SIZE * 2, 2))
    )
    other_0_real, other_1_real = tl.split(tl.reshape(other_head_real, (BLOCK_SIZE, 2)))
    other_0_imag, other_1_imag = tl.split(tl.reshape(other_head_imag, (BLOCK_SIZE, 2)))
    other_2_real, other_2_imag = tl.split(other_tail)

    out_0_real = (
        input_1_real * other_2_real
        - input_1_imag * other_2_imag
        - input_2_real * other_1_real
        + input_2_imag * other_1_imag
    )
    out_0_imag = (
        input_1_real * other_2_imag
        + input_1_imag * other_2_real
        - input_2_real * other_1_imag
        - input_2_imag * other_1_real
    )
    out_1_real = (
        input_2_real * other_0_real
        - input_2_imag * other_0_imag
        - input_0_real * other_2_real
        + input_0_imag * other_2_imag
    )
    out_1_imag = (
        input_2_real * other_0_imag
        + input_2_imag * other_0_real
        - input_0_real * other_2_imag
        - input_0_imag * other_2_real
    )
    out_2_real = (
        input_0_real * other_1_real
        - input_0_imag * other_1_imag
        - input_1_real * other_0_real
        + input_1_imag * other_0_imag
    )
    out_2_imag = (
        input_0_real * other_1_imag
        + input_0_imag * other_1_real
        - input_1_real * other_0_imag
        - input_1_imag * other_0_real
    )

    output_head = tl.where(
        head_columns[None, :] == 0,
        out_0_real[:, None],
        tl.where(
            head_columns[None, :] == 1,
            out_0_imag[:, None],
            tl.where(
                head_columns[None, :] == 2,
                out_1_real[:, None],
                out_1_imag[:, None],
            ),
        ),
    )
    output_tail = tl.where(
        tail_columns[None, :] == 0, out_2_real[:, None], out_2_imag[:, None]
    )
    tl.store(output_ptr + head_offsets, output_head, mask=mask)
    tl.store(output_ptr + tail_offsets, output_tail, mask=mask)


@libentry()
@triton.jit
def _linalg_cross_real_strided_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    INPUT_OUTER0_STRIDE: tl.constexpr,
    INPUT_OUTER1_STRIDE: tl.constexpr,
    INPUT_COMPONENT_STRIDE: tl.constexpr,
    OTHER_OUTER0_STRIDE: tl.constexpr,
    OTHER_OUTER1_STRIDE: tl.constexpr,
    OTHER_COMPONENT_STRIDE: tl.constexpr,
    OUTPUT_OUTER0_STRIDE: tl.constexpr,
    OUTPUT_OUTER1_STRIDE: tl.constexpr,
    OUTPUT_COMPONENT_STRIDE: tl.constexpr,
    OUTER1_SIZE: tl.constexpr,
    MATCH_ATEN_ROUNDING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vector_offsets < num_vectors
    outer0 = vector_offsets // OUTER1_SIZE
    outer1 = vector_offsets % OUTER1_SIZE

    input_base = outer0 * INPUT_OUTER0_STRIDE + outer1 * INPUT_OUTER1_STRIDE
    other_base = outer0 * OTHER_OUTER0_STRIDE + outer1 * OTHER_OUTER1_STRIDE
    output_base = outer0 * OUTPUT_OUTER0_STRIDE + outer1 * OUTPUT_OUTER1_STRIDE

    input_0 = tl.load(input_ptr + input_base, mask=mask, other=0.0)
    input_1 = tl.load(
        input_ptr + input_base + INPUT_COMPONENT_STRIDE, mask=mask, other=0.0
    )
    input_2 = tl.load(
        input_ptr + input_base + 2 * INPUT_COMPONENT_STRIDE, mask=mask, other=0.0
    )
    other_0 = tl.load(other_ptr + other_base, mask=mask, other=0.0)
    other_1 = tl.load(
        other_ptr + other_base + OTHER_COMPONENT_STRIDE, mask=mask, other=0.0
    )
    other_2 = tl.load(
        other_ptr + other_base + 2 * OTHER_COMPONENT_STRIDE, mask=mask, other=0.0
    )

    element_ty = input_ptr.dtype.element_ty
    output_0 = _real_cross_component(
        input_1, other_2, input_2, other_1, element_ty, MATCH_ATEN_ROUNDING
    )
    output_1 = _real_cross_component(
        input_2, other_0, input_0, other_2, element_ty, MATCH_ATEN_ROUNDING
    )
    output_2 = _real_cross_component(
        input_0, other_1, input_1, other_0, element_ty, MATCH_ATEN_ROUNDING
    )
    tl.store(output_ptr + output_base, output_0, mask=mask)
    tl.store(
        output_ptr + output_base + OUTPUT_COMPONENT_STRIDE,
        output_1,
        mask=mask,
    )
    tl.store(
        output_ptr + output_base + 2 * OUTPUT_COMPONENT_STRIDE,
        output_2,
        mask=mask,
    )


@libentry()
@triton.jit
def _linalg_cross_complex_strided_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    INPUT_OUTER0_STRIDE: tl.constexpr,
    INPUT_OUTER1_STRIDE: tl.constexpr,
    INPUT_COMPONENT_STRIDE: tl.constexpr,
    OTHER_OUTER0_STRIDE: tl.constexpr,
    OTHER_OUTER1_STRIDE: tl.constexpr,
    OTHER_COMPONENT_STRIDE: tl.constexpr,
    OUTPUT_OUTER0_STRIDE: tl.constexpr,
    OUTPUT_OUTER1_STRIDE: tl.constexpr,
    OUTPUT_COMPONENT_STRIDE: tl.constexpr,
    OUTER1_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vector_offsets < num_vectors
    outer0 = vector_offsets // OUTER1_SIZE
    outer1 = vector_offsets % OUTER1_SIZE

    input_base = outer0 * INPUT_OUTER0_STRIDE + outer1 * INPUT_OUTER1_STRIDE
    other_base = outer0 * OTHER_OUTER0_STRIDE + outer1 * OTHER_OUTER1_STRIDE
    output_base = outer0 * OUTPUT_OUTER0_STRIDE + outer1 * OUTPUT_OUTER1_STRIDE

    input_0_real = tl.load(input_ptr + input_base, mask=mask, other=0.0)
    input_0_imag = tl.load(input_ptr + input_base + 1, mask=mask, other=0.0)
    input_1_real = tl.load(
        input_ptr + input_base + INPUT_COMPONENT_STRIDE, mask=mask, other=0.0
    )
    input_1_imag = tl.load(
        input_ptr + input_base + INPUT_COMPONENT_STRIDE + 1,
        mask=mask,
        other=0.0,
    )
    input_2_real = tl.load(
        input_ptr + input_base + 2 * INPUT_COMPONENT_STRIDE,
        mask=mask,
        other=0.0,
    )
    input_2_imag = tl.load(
        input_ptr + input_base + 2 * INPUT_COMPONENT_STRIDE + 1,
        mask=mask,
        other=0.0,
    )

    other_0_real = tl.load(other_ptr + other_base, mask=mask, other=0.0)
    other_0_imag = tl.load(other_ptr + other_base + 1, mask=mask, other=0.0)
    other_1_real = tl.load(
        other_ptr + other_base + OTHER_COMPONENT_STRIDE, mask=mask, other=0.0
    )
    other_1_imag = tl.load(
        other_ptr + other_base + OTHER_COMPONENT_STRIDE + 1,
        mask=mask,
        other=0.0,
    )
    other_2_real = tl.load(
        other_ptr + other_base + 2 * OTHER_COMPONENT_STRIDE,
        mask=mask,
        other=0.0,
    )
    other_2_imag = tl.load(
        other_ptr + other_base + 2 * OTHER_COMPONENT_STRIDE + 1,
        mask=mask,
        other=0.0,
    )

    out_0_real = (
        input_1_real * other_2_real
        - input_1_imag * other_2_imag
        - input_2_real * other_1_real
        + input_2_imag * other_1_imag
    )
    out_0_imag = (
        input_1_real * other_2_imag
        + input_1_imag * other_2_real
        - input_2_real * other_1_imag
        - input_2_imag * other_1_real
    )
    out_1_real = (
        input_2_real * other_0_real
        - input_2_imag * other_0_imag
        - input_0_real * other_2_real
        + input_0_imag * other_2_imag
    )
    out_1_imag = (
        input_2_real * other_0_imag
        + input_2_imag * other_0_real
        - input_0_real * other_2_imag
        - input_0_imag * other_2_real
    )
    out_2_real = (
        input_0_real * other_1_real
        - input_0_imag * other_1_imag
        - input_1_real * other_0_real
        + input_1_imag * other_0_imag
    )
    out_2_imag = (
        input_0_real * other_1_imag
        + input_0_imag * other_1_real
        - input_1_real * other_0_imag
        - input_1_imag * other_0_real
    )

    tl.store(output_ptr + output_base, out_0_real, mask=mask)
    tl.store(output_ptr + output_base + 1, out_0_imag, mask=mask)
    tl.store(output_ptr + output_base + OUTPUT_COMPONENT_STRIDE, out_1_real, mask=mask)
    tl.store(
        output_ptr + output_base + OUTPUT_COMPONENT_STRIDE + 1,
        out_1_imag,
        mask=mask,
    )
    tl.store(
        output_ptr + output_base + 2 * OUTPUT_COMPONENT_STRIDE,
        out_2_real,
        mask=mask,
    )
    tl.store(
        output_ptr + output_base + 2 * OUTPUT_COMPONENT_STRIDE + 1,
        out_2_imag,
        mask=mask,
    )


@triton.jit
def _complex_cross_values(
    input_0_real,
    input_0_imag,
    input_1_real,
    input_1_imag,
    input_2_real,
    input_2_imag,
    other_0_real,
    other_0_imag,
    other_1_real,
    other_1_imag,
    other_2_real,
    other_2_imag,
):
    out_0_real = (
        input_1_real * other_2_real
        - input_1_imag * other_2_imag
        - input_2_real * other_1_real
        + input_2_imag * other_1_imag
    )
    out_0_imag = (
        input_1_real * other_2_imag
        + input_1_imag * other_2_real
        - input_2_real * other_1_imag
        - input_2_imag * other_1_real
    )
    out_1_real = (
        input_2_real * other_0_real
        - input_2_imag * other_0_imag
        - input_0_real * other_2_real
        + input_0_imag * other_2_imag
    )
    out_1_imag = (
        input_2_real * other_0_imag
        + input_2_imag * other_0_real
        - input_0_real * other_2_imag
        - input_0_imag * other_2_real
    )
    out_2_real = (
        input_0_real * other_1_real
        - input_0_imag * other_1_imag
        - input_1_real * other_0_real
        + input_1_imag * other_0_imag
    )
    out_2_imag = (
        input_0_real * other_1_imag
        + input_0_imag * other_1_real
        - input_1_real * other_0_imag
        - input_1_imag * other_0_real
    )
    return (
        out_0_real,
        out_0_imag,
        out_1_real,
        out_1_imag,
        out_2_real,
        out_2_imag,
    )


@libentry()
@triton.jit
def _linalg_cross_real_lastdim_broadcast_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    INPUT_VECTORS: tl.constexpr,
    OTHER_VECTORS: tl.constexpr,
    MATCH_ATEN_ROUNDING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    vectors = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vectors < num_vectors
    input_base = (vectors % INPUT_VECTORS) * 3
    other_base = (vectors % OTHER_VECTORS) * 3
    output_base = vectors * 3

    input_0 = tl.load(input_ptr + input_base, mask=mask, other=0.0)
    input_1 = tl.load(input_ptr + input_base + 1, mask=mask, other=0.0)
    input_2 = tl.load(input_ptr + input_base + 2, mask=mask, other=0.0)
    other_0 = tl.load(other_ptr + other_base, mask=mask, other=0.0)
    other_1 = tl.load(other_ptr + other_base + 1, mask=mask, other=0.0)
    other_2 = tl.load(other_ptr + other_base + 2, mask=mask, other=0.0)

    element_ty = input_ptr.dtype.element_ty
    output_0 = _real_cross_component(
        input_1, other_2, input_2, other_1, element_ty, MATCH_ATEN_ROUNDING
    )
    output_1 = _real_cross_component(
        input_2, other_0, input_0, other_2, element_ty, MATCH_ATEN_ROUNDING
    )
    output_2 = _real_cross_component(
        input_0, other_1, input_1, other_0, element_ty, MATCH_ATEN_ROUNDING
    )
    tl.store(output_ptr + output_base, output_0, mask=mask)
    tl.store(output_ptr + output_base + 1, output_1, mask=mask)
    tl.store(output_ptr + output_base + 2, output_2, mask=mask)


@libentry()
@triton.jit
def _linalg_cross_complex_lastdim_broadcast_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    INPUT_VECTORS: tl.constexpr,
    OTHER_VECTORS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    vectors = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vectors < num_vectors
    input_base = (vectors % INPUT_VECTORS) * 6
    other_base = (vectors % OTHER_VECTORS) * 6
    output_base = vectors * 6

    (
        out_0_real,
        out_0_imag,
        out_1_real,
        out_1_imag,
        out_2_real,
        out_2_imag,
    ) = _complex_cross_values(
        tl.load(input_ptr + input_base, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 1, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 2, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 3, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 4, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 5, mask=mask, other=0.0),
        tl.load(other_ptr + other_base, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 1, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 2, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 3, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 4, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 5, mask=mask, other=0.0),
    )
    tl.store(output_ptr + output_base, out_0_real, mask=mask)
    tl.store(output_ptr + output_base + 1, out_0_imag, mask=mask)
    tl.store(output_ptr + output_base + 2, out_1_real, mask=mask)
    tl.store(output_ptr + output_base + 3, out_1_imag, mask=mask)
    tl.store(output_ptr + output_base + 4, out_2_real, mask=mask)
    tl.store(output_ptr + output_base + 5, out_2_imag, mask=mask)


@libentry()
@triton.jit
def _linalg_cross_real_dim1_3d_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    INNER_SIZE: tl.constexpr,
    INPUT_BATCH_STRIDE: tl.constexpr,
    OTHER_BATCH_STRIDE: tl.constexpr,
    MATCH_ATEN_ROUNDING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    vectors = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vectors < num_vectors
    batch = vectors // INNER_SIZE
    inner = vectors % INNER_SIZE
    input_base = batch * INPUT_BATCH_STRIDE + inner
    other_base = batch * OTHER_BATCH_STRIDE + inner
    output_base = batch * (3 * INNER_SIZE) + inner

    input_0 = tl.load(input_ptr + input_base, mask=mask, other=0.0)
    input_1 = tl.load(input_ptr + input_base + INNER_SIZE, mask=mask, other=0.0)
    input_2 = tl.load(input_ptr + input_base + 2 * INNER_SIZE, mask=mask, other=0.0)
    other_0 = tl.load(other_ptr + other_base, mask=mask, other=0.0)
    other_1 = tl.load(other_ptr + other_base + INNER_SIZE, mask=mask, other=0.0)
    other_2 = tl.load(other_ptr + other_base + 2 * INNER_SIZE, mask=mask, other=0.0)

    element_ty = input_ptr.dtype.element_ty
    output_0 = _real_cross_component(
        input_1, other_2, input_2, other_1, element_ty, MATCH_ATEN_ROUNDING
    )
    output_1 = _real_cross_component(
        input_2, other_0, input_0, other_2, element_ty, MATCH_ATEN_ROUNDING
    )
    output_2 = _real_cross_component(
        input_0, other_1, input_1, other_0, element_ty, MATCH_ATEN_ROUNDING
    )
    tl.store(output_ptr + output_base, output_0, mask=mask)
    tl.store(
        output_ptr + output_base + INNER_SIZE,
        output_1,
        mask=mask,
    )
    tl.store(
        output_ptr + output_base + 2 * INNER_SIZE,
        output_2,
        mask=mask,
    )


@libentry()
@triton.jit
def _linalg_cross_complex_dim1_3d_kernel(
    input_ptr,
    other_ptr,
    output_ptr,
    num_vectors,
    INNER_SIZE: tl.constexpr,
    INPUT_BATCH_STRIDE: tl.constexpr,
    OTHER_BATCH_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    vectors = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vectors < num_vectors
    batch = vectors // INNER_SIZE
    inner = vectors % INNER_SIZE
    input_base = 2 * (batch * INPUT_BATCH_STRIDE + inner)
    other_base = 2 * (batch * OTHER_BATCH_STRIDE + inner)
    output_base = 2 * (batch * (3 * INNER_SIZE) + inner)
    component_stride = 2 * INNER_SIZE

    (
        out_0_real,
        out_0_imag,
        out_1_real,
        out_1_imag,
        out_2_real,
        out_2_imag,
    ) = _complex_cross_values(
        tl.load(input_ptr + input_base, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 1, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + component_stride, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + component_stride + 1, mask=mask, other=0.0),
        tl.load(input_ptr + input_base + 2 * component_stride, mask=mask, other=0.0),
        tl.load(
            input_ptr + input_base + 2 * component_stride + 1,
            mask=mask,
            other=0.0,
        ),
        tl.load(other_ptr + other_base, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 1, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + component_stride, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + component_stride + 1, mask=mask, other=0.0),
        tl.load(other_ptr + other_base + 2 * component_stride, mask=mask, other=0.0),
        tl.load(
            other_ptr + other_base + 2 * component_stride + 1,
            mask=mask,
            other=0.0,
        ),
    )
    tl.store(output_ptr + output_base, out_0_real, mask=mask)
    tl.store(output_ptr + output_base + 1, out_0_imag, mask=mask)
    tl.store(output_ptr + output_base + component_stride, out_1_real, mask=mask)
    tl.store(output_ptr + output_base + component_stride + 1, out_1_imag, mask=mask)
    tl.store(output_ptr + output_base + 2 * component_stride, out_2_real, mask=mask)
    tl.store(
        output_ptr + output_base + 2 * component_stride + 1,
        out_2_imag,
        mask=mask,
    )


def _normalize_dim(dim, ndim, name):
    if ndim == 0:
        raise RuntimeError(f"linalg_cross: {name} must have at least one dimension")
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected range [{-ndim}, {ndim - 1}], "
            f"but got {dim})"
        )
    return dim % ndim


def _validate_inputs(input, other, dim):
    if input.device != other.device:
        raise RuntimeError("linalg_cross: input and other must be on the same device")
    if input.ndim != other.ndim:
        raise RuntimeError(
            "linalg.cross: inputs must have the same number of dimensions."
        )
    if input.dtype != other.dtype:
        raise RuntimeError("linalg_cross: input and other must have the same dtype")
    if input.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            "linalg_cross only supports float16, float32, bfloat16, float64, "
            "complex64, and complex128"
        )

    input_dim = _normalize_dim(dim, input.ndim, "input")
    other_dim = _normalize_dim(dim, other.ndim, "other")
    if input.shape[input_dim] != 3 or other.shape[other_dim] != 3:
        raise RuntimeError(
            "linalg_cross: inputs must have length 3 along the cross-product dimension"
        )

    if input.shape == other.shape:
        output_shape = input.shape
    else:
        output_shape = []
        for input_size, other_size in zip(input.shape, other.shape):
            if input_size == other_size or other_size == 1:
                output_shape.append(input_size)
            elif input_size == 1:
                output_shape.append(other_size)
            else:
                raise RuntimeError(
                    "The size of tensor input must match the size of tensor other "
                    "at non-singleton dimensions"
                )
        output_shape = tuple(output_shape)
    return input_dim, output_shape


def _prepare_inputs(input, other, dim):
    """Materialized fallback used only for tensors with more than three dims."""
    input_dim, _ = _validate_inputs(input, other, dim)
    input_moved = input.movedim(input_dim, -1)
    other_moved = other.movedim(input_dim, -1)
    input_moved, other_moved = torch.broadcast_tensors(input_moved, other_moved)
    return input_moved.contiguous(), other_moved.contiguous(), input_dim


def _resolve_view(input):
    if input.is_complex() and input.is_conj():
        # gcu400: Tensor.resolve_conj() leaves the conj bit set, and
        # conj_physical() applied to a conj view double-conjugates.  Toggle the
        # view first, then materialise: the result carries the logical values
        # with the flag cleared (verified against CPU for the same input).
        input = torch.conj_physical(input.conj())
    if input.is_neg():
        input = torch.ops.aten.neg.default.redispatch(_FALLBACK_KEYSET, input)
    return input


def _get_strided_layout(input, other, output, dim):
    outer_dims = [axis for axis in range(output.ndim) if axis != dim]
    if len(outer_dims) > 2:
        return None

    input_strides = list(input.stride())
    other_strides = list(other.stride())
    for axis, output_size in enumerate(output.shape):
        if input.shape[axis] == 1 and output_size != 1:
            input_strides[axis] = 0
        if other.shape[axis] == 1 and output_size != 1:
            other_strides[axis] = 0

    if len(outer_dims) == 0:
        outer1_size = 1
        input_outer_strides = (0, 0)
        other_outer_strides = (0, 0)
        output_outer_strides = (0, 0)
    elif len(outer_dims) == 1:
        axis = outer_dims[0]
        outer1_size = output.shape[axis]
        input_outer_strides = (0, input_strides[axis])
        other_outer_strides = (0, other_strides[axis])
        output_outer_strides = (0, output.stride(axis))
    else:
        outer0, outer1 = outer_dims
        outer1_size = output.shape[outer1]
        input_outer_strides = (
            input_strides[outer0],
            input_strides[outer1],
        )
        other_outer_strides = (
            other_strides[outer0],
            other_strides[outer1],
        )
        output_outer_strides = (output.stride(outer0), output.stride(outer1))

    return (
        input_outer_strides,
        other_outer_strides,
        output_outer_strides,
        input.stride(dim),
        other.stride(dim),
        output.stride(dim),
        outer1_size,
    )


def _launch_linalg_cross_kernel(
    input, other, output, dim, layout=None, match_aten_rounding=False
):
    num_vectors = output.numel() // 3
    if num_vectors == 0:
        return

    block_size = 128 if output.is_complex() and layout is not None else 256
    grid = (triton.cdiv(num_vectors, block_size),)
    with torch_device_fn.device(output.device):
        if output.is_complex():
            input_real = torch.view_as_real(input)
            other_real = torch.view_as_real(other)
            output_real = torch.view_as_real(output)
            if layout is None:
                # gcu400: the coalesced 2-D tile kernel (tl.reshape/split over
                # a (BLOCK, 4) tile) miscomputes every vector on this backend;
                # the per-lane interleaved kernel below is exact.
                _linalg_cross_complex_kernel[grid](
                    input_real,
                    other_real,
                    output_real,
                    num_vectors,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )
            else:
                (
                    input_outer,
                    other_outer,
                    output_outer,
                    input_component,
                    other_component,
                    output_component,
                    outer1_size,
                ) = layout
                _linalg_cross_complex_strided_kernel[grid](
                    input_real,
                    other_real,
                    output_real,
                    num_vectors,
                    INPUT_OUTER0_STRIDE=2 * input_outer[0],
                    INPUT_OUTER1_STRIDE=2 * input_outer[1],
                    INPUT_COMPONENT_STRIDE=2 * input_component,
                    OTHER_OUTER0_STRIDE=2 * other_outer[0],
                    OTHER_OUTER1_STRIDE=2 * other_outer[1],
                    OTHER_COMPONENT_STRIDE=2 * other_component,
                    OUTPUT_OUTER0_STRIDE=2 * output_outer[0],
                    OUTPUT_OUTER1_STRIDE=2 * output_outer[1],
                    OUTPUT_COMPONENT_STRIDE=2 * output_component,
                    OUTER1_SIZE=outer1_size,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )
        else:
            if layout is None:
                _linalg_cross_real_kernel[grid](
                    input,
                    other,
                    output,
                    num_vectors,
                    MATCH_ATEN_ROUNDING=match_aten_rounding,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )
            else:
                (
                    input_outer,
                    other_outer,
                    output_outer,
                    input_component,
                    other_component,
                    output_component,
                    outer1_size,
                ) = layout
                _linalg_cross_real_strided_kernel[grid](
                    input,
                    other,
                    output,
                    num_vectors,
                    INPUT_OUTER0_STRIDE=input_outer[0],
                    INPUT_OUTER1_STRIDE=input_outer[1],
                    INPUT_COMPONENT_STRIDE=input_component,
                    OTHER_OUTER0_STRIDE=other_outer[0],
                    OTHER_OUTER1_STRIDE=other_outer[1],
                    OTHER_COMPONENT_STRIDE=other_component,
                    OUTPUT_OUTER0_STRIDE=output_outer[0],
                    OUTPUT_OUTER1_STRIDE=output_outer[1],
                    OUTPUT_COMPONENT_STRIDE=output_component,
                    OUTER1_SIZE=outer1_size,
                    MATCH_ATEN_ROUNDING=match_aten_rounding,
                    BLOCK_SIZE=block_size,
                    num_warps=4,
                )


def _launch_lastdim_broadcast_kernel(input, other, output, match_aten_rounding=False):
    num_vectors = output.numel() // 3
    block_size = 128 if output.is_complex() else 256
    grid = (triton.cdiv(num_vectors, block_size),)
    with torch_device_fn.device(output.device):
        if output.is_complex():
            _linalg_cross_complex_lastdim_broadcast_kernel[grid](
                torch.view_as_real(input),
                torch.view_as_real(other),
                torch.view_as_real(output),
                num_vectors,
                INPUT_VECTORS=input.numel() // 3,
                OTHER_VECTORS=other.numel() // 3,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
        else:
            _linalg_cross_real_lastdim_broadcast_kernel[grid](
                input,
                other,
                output,
                num_vectors,
                INPUT_VECTORS=input.numel() // 3,
                OTHER_VECTORS=other.numel() // 3,
                MATCH_ATEN_ROUNDING=match_aten_rounding,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )


def _launch_dim1_3d_kernel(input, other, output, match_aten_rounding=False):
    num_vectors = output.numel() // 3
    is_small = num_vectors <= 32
    block_size = (
        triton.next_power_of_2(num_vectors)
        if is_small
        else (128 if output.is_complex() else 256)
    )
    num_warps = 1 if is_small else 4
    grid = (triton.cdiv(num_vectors, block_size),)
    input_batch_stride = 0 if input.shape[0] == 1 else input.stride(0)
    other_batch_stride = 0 if other.shape[0] == 1 else other.stride(0)
    with torch_device_fn.device(output.device):
        if output.is_complex():
            _linalg_cross_complex_dim1_3d_kernel[grid](
                torch.view_as_real(input),
                torch.view_as_real(other),
                torch.view_as_real(output),
                num_vectors,
                INNER_SIZE=output.shape[2],
                INPUT_BATCH_STRIDE=input_batch_stride,
                OTHER_BATCH_STRIDE=other_batch_stride,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        else:
            _linalg_cross_real_dim1_3d_kernel[grid](
                input,
                other,
                output,
                num_vectors,
                INNER_SIZE=output.shape[2],
                INPUT_BATCH_STRIDE=input_batch_stride,
                OTHER_BATCH_STRIDE=other_batch_stride,
                MATCH_ATEN_ROUNDING=match_aten_rounding,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )


def _linalg_cross_impl(input, other, dim, output=None, _match_aten_rounding=False):
    dim, output_shape = _validate_inputs(input, other, dim)
    input = _resolve_view(input)
    other = _resolve_view(other)

    if input.ndim <= 3:
        if output is None:
            if input.shape == output_shape and input.is_contiguous():
                output = torch.empty_like(input)
            elif other.shape == output_shape and other.is_contiguous():
                output = torch.empty_like(other)
            else:
                output = torch.empty(
                    output_shape, dtype=input.dtype, device=input.device
                )

        fast_contiguous = (
            dim == input.ndim - 1
            and input.shape == output_shape
            and other.shape == output_shape
            and input.is_contiguous()
            and other.is_contiguous()
            and output.is_contiguous()
        )
        if fast_contiguous:
            _launch_linalg_cross_kernel(
                input,
                other,
                output,
                dim,
                match_aten_rounding=_match_aten_rounding,
            )
            return output

        if (
            input.ndim == 2
            and dim == 1
            and input.is_contiguous()
            and other.is_contiguous()
            and output.is_contiguous()
        ):
            _launch_lastdim_broadcast_kernel(
                input, other, output, match_aten_rounding=_match_aten_rounding
            )
            return output

        if (
            input.ndim == 3
            and dim == 1
            and input.is_contiguous()
            and other.is_contiguous()
            and input.shape[2] == output.shape[2]
            and other.shape[2] == output.shape[2]
            and output.is_contiguous()
        ):
            _launch_dim1_3d_kernel(
                input, other, output, match_aten_rounding=_match_aten_rounding
            )
            return output

        layout = _get_strided_layout(input, other, output, dim)
        _launch_linalg_cross_kernel(
            input,
            other,
            output,
            dim,
            layout,
            match_aten_rounding=_match_aten_rounding,
        )
        return output

    input_moved, other_moved, output_dim = _prepare_inputs(input, other, dim)
    output_moved = torch.empty_like(input_moved)
    _launch_linalg_cross_kernel(
        input_moved,
        other_moved,
        output_moved,
        -1,
        match_aten_rounding=_match_aten_rounding,
    )
    result = output_moved.movedim(-1, output_dim).contiguous()
    if output is not None:
        output.copy_(result)
        return output
    return result


@triton.jit
def _linalg_cross_backward_kernel(
    input_ptr,
    other_ptr,
    grad_ptr,
    grad_input_ptr,
    grad_other_ptr,
    num_vectors,
    INPUT_OUTER0_STRIDE: tl.constexpr,
    INPUT_OUTER1_STRIDE: tl.constexpr,
    INPUT_COMPONENT_STRIDE: tl.constexpr,
    OTHER_OUTER0_STRIDE: tl.constexpr,
    OTHER_OUTER1_STRIDE: tl.constexpr,
    OTHER_COMPONENT_STRIDE: tl.constexpr,
    GRAD_OUTER0_STRIDE: tl.constexpr,
    GRAD_OUTER1_STRIDE: tl.constexpr,
    GRAD_COMPONENT_STRIDE: tl.constexpr,
    GRAD_INPUT_OUTER0_STRIDE: tl.constexpr,
    GRAD_INPUT_OUTER1_STRIDE: tl.constexpr,
    GRAD_INPUT_COMPONENT_STRIDE: tl.constexpr,
    GRAD_OTHER_OUTER0_STRIDE: tl.constexpr,
    GRAD_OTHER_OUTER1_STRIDE: tl.constexpr,
    GRAD_OTHER_COMPONENT_STRIDE: tl.constexpr,
    OUTER1_SIZE: tl.constexpr,
    NEED_INPUT: tl.constexpr,
    NEED_OTHER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused gradient kernels: ``other x g`` and ``g x input`` in one launch."""
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vector_offsets < num_vectors
    outer0 = vector_offsets // OUTER1_SIZE
    outer1 = vector_offsets % OUTER1_SIZE

    grad_base = outer0 * GRAD_OUTER0_STRIDE + outer1 * GRAD_OUTER1_STRIDE
    grad_0 = tl.load(grad_ptr + grad_base, mask=mask, other=0.0)
    grad_1 = tl.load(grad_ptr + grad_base + GRAD_COMPONENT_STRIDE, mask=mask, other=0.0)
    grad_2 = tl.load(
        grad_ptr + grad_base + 2 * GRAD_COMPONENT_STRIDE, mask=mask, other=0.0
    )
    element_ty = grad_ptr.dtype.element_ty

    if NEED_INPUT:
        other_base = outer0 * OTHER_OUTER0_STRIDE + outer1 * OTHER_OUTER1_STRIDE
        other_0 = tl.load(other_ptr + other_base, mask=mask, other=0.0)
        other_1 = tl.load(
            other_ptr + other_base + OTHER_COMPONENT_STRIDE, mask=mask, other=0.0
        )
        other_2 = tl.load(
            other_ptr + other_base + 2 * OTHER_COMPONENT_STRIDE, mask=mask, other=0.0
        )
        grad_input_base = (
            outer0 * GRAD_INPUT_OUTER0_STRIDE + outer1 * GRAD_INPUT_OUTER1_STRIDE
        )
        tl.store(
            grad_input_ptr + grad_input_base,
            _real_cross_component(other_1, grad_2, other_2, grad_1, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_input_ptr + grad_input_base + GRAD_INPUT_COMPONENT_STRIDE,
            _real_cross_component(other_2, grad_0, other_0, grad_2, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_input_ptr + grad_input_base + 2 * GRAD_INPUT_COMPONENT_STRIDE,
            _real_cross_component(other_0, grad_1, other_1, grad_0, element_ty, True),
            mask=mask,
        )

    if NEED_OTHER:
        input_base = outer0 * INPUT_OUTER0_STRIDE + outer1 * INPUT_OUTER1_STRIDE
        input_0 = tl.load(input_ptr + input_base, mask=mask, other=0.0)
        input_1 = tl.load(
            input_ptr + input_base + INPUT_COMPONENT_STRIDE, mask=mask, other=0.0
        )
        input_2 = tl.load(
            input_ptr + input_base + 2 * INPUT_COMPONENT_STRIDE, mask=mask, other=0.0
        )
        grad_other_base = (
            outer0 * GRAD_OTHER_OUTER0_STRIDE + outer1 * GRAD_OTHER_OUTER1_STRIDE
        )
        tl.store(
            grad_other_ptr + grad_other_base,
            _real_cross_component(grad_1, input_2, grad_2, input_1, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_other_ptr + grad_other_base + GRAD_OTHER_COMPONENT_STRIDE,
            _real_cross_component(grad_2, input_0, grad_0, input_2, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_other_ptr + grad_other_base + 2 * GRAD_OTHER_COMPONENT_STRIDE,
            _real_cross_component(grad_0, input_1, grad_1, input_0, element_ty, True),
            mask=mask,
        )


@triton.jit
def _linalg_cross_backward_contiguous_kernel(
    input_ptr,
    other_ptr,
    grad_ptr,
    grad_input_ptr,
    grad_other_ptr,
    num_vectors,
    NEED_INPUT: tl.constexpr,
    NEED_OTHER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused gradients for the common contiguous, last-dimension layout."""
    vector_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = vector_offsets < num_vectors
    offsets = vector_offsets * 3

    grad_0 = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
    grad_1 = tl.load(grad_ptr + offsets + 1, mask=mask, other=0.0)
    grad_2 = tl.load(grad_ptr + offsets + 2, mask=mask, other=0.0)
    element_ty = grad_ptr.dtype.element_ty

    if NEED_INPUT:
        other_0 = tl.load(other_ptr + offsets, mask=mask, other=0.0)
        other_1 = tl.load(other_ptr + offsets + 1, mask=mask, other=0.0)
        other_2 = tl.load(other_ptr + offsets + 2, mask=mask, other=0.0)
        tl.store(
            grad_input_ptr + offsets,
            _real_cross_component(other_1, grad_2, other_2, grad_1, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_input_ptr + offsets + 1,
            _real_cross_component(other_2, grad_0, other_0, grad_2, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_input_ptr + offsets + 2,
            _real_cross_component(other_0, grad_1, other_1, grad_0, element_ty, True),
            mask=mask,
        )

    if NEED_OTHER:
        input_0 = tl.load(input_ptr + offsets, mask=mask, other=0.0)
        input_1 = tl.load(input_ptr + offsets + 1, mask=mask, other=0.0)
        input_2 = tl.load(input_ptr + offsets + 2, mask=mask, other=0.0)
        tl.store(
            grad_other_ptr + offsets,
            _real_cross_component(grad_1, input_2, grad_2, input_1, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_other_ptr + offsets + 1,
            _real_cross_component(grad_2, input_0, grad_0, input_2, element_ty, True),
            mask=mask,
        )
        tl.store(
            grad_other_ptr + offsets + 2,
            _real_cross_component(grad_0, input_1, grad_1, input_0, element_ty, True),
            mask=mask,
        )


def _backward_layout(tensor, out_shape, dim):
    """Strides for a kernel that indexes the broadcast output shape.

    Returns ``(outer0_stride, outer1_stride, component_stride, outer1_size)``;
    broadcast axes get a zero stride so every output vector reuses the same
    input vector.
    """
    outer_dims = [axis for axis in range(len(out_shape)) if axis != dim]
    strides = list(tensor.stride())
    for axis, out_size in enumerate(out_shape):
        if tensor.shape[axis] == 1 and out_size != 1:
            strides[axis] = 0
    component_stride = strides[dim]
    if not outer_dims:
        return 0, 0, component_stride, 1
    if len(outer_dims) == 1:
        axis = outer_dims[0]
        return 0, strides[axis], component_stride, out_shape[axis]
    outer0, outer1 = outer_dims
    return strides[outer0], strides[outer1], component_stride, out_shape[outer1]


def _launch_linalg_cross_backward(
    input, other, grad_output, out_shape, dim, needs_input_grad
):
    needs_input, needs_other = needs_input_grad
    num_vectors = 1
    for size in out_shape:
        num_vectors *= size
    num_vectors //= 3

    grad_input = (
        torch.empty(out_shape, dtype=grad_output.dtype, device=grad_output.device)
        if needs_input
        else None
    )
    grad_other = (
        torch.empty(out_shape, dtype=grad_output.dtype, device=grad_output.device)
        if needs_other
        else None
    )
    if num_vectors == 0:
        return grad_input, grad_other

    block_size = 256
    if (
        dim == len(out_shape) - 1
        and input.shape == out_shape
        and other.shape == out_shape
        and input.is_contiguous()
        and other.is_contiguous()
        and grad_output.is_contiguous()
    ):
        grid = (triton.cdiv(num_vectors, block_size),)
        with torch_device_fn.device(grad_output.device):
            _linalg_cross_backward_contiguous_kernel[grid](
                input,
                other,
                grad_output,
                grad_input if needs_input else grad_output,
                grad_other if needs_other else grad_output,
                num_vectors,
                NEED_INPUT=needs_input,
                NEED_OTHER=needs_other,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
        return grad_input, grad_other

    input_layout = _backward_layout(input, out_shape, dim)
    other_layout = _backward_layout(other, out_shape, dim)
    grad_layout = _backward_layout(grad_output, out_shape, dim)
    grad_input_layout = (
        _backward_layout(grad_input, out_shape, dim)
        if needs_input
        else (
            0,
            0,
            1,
            1,
        )
    )
    grad_other_layout = (
        _backward_layout(grad_other, out_shape, dim)
        if needs_other
        else (
            0,
            0,
            1,
            1,
        )
    )

    grid = (triton.cdiv(num_vectors, block_size),)
    with torch_device_fn.device(grad_output.device):
        _linalg_cross_backward_kernel[grid](
            input,
            other,
            grad_output,
            grad_input if needs_input else grad_output,
            grad_other if needs_other else grad_output,
            num_vectors,
            INPUT_OUTER0_STRIDE=input_layout[0],
            INPUT_OUTER1_STRIDE=input_layout[1],
            INPUT_COMPONENT_STRIDE=input_layout[2],
            OTHER_OUTER0_STRIDE=other_layout[0],
            OTHER_OUTER1_STRIDE=other_layout[1],
            OTHER_COMPONENT_STRIDE=other_layout[2],
            GRAD_OUTER0_STRIDE=grad_layout[0],
            GRAD_OUTER1_STRIDE=grad_layout[1],
            GRAD_COMPONENT_STRIDE=grad_layout[2],
            GRAD_INPUT_OUTER0_STRIDE=grad_input_layout[0],
            GRAD_INPUT_OUTER1_STRIDE=grad_input_layout[1],
            GRAD_INPUT_COMPONENT_STRIDE=grad_input_layout[2],
            GRAD_OTHER_OUTER0_STRIDE=grad_other_layout[0],
            GRAD_OTHER_OUTER1_STRIDE=grad_other_layout[1],
            GRAD_OTHER_COMPONENT_STRIDE=grad_other_layout[2],
            OUTER1_SIZE=grad_layout[3],
            NEED_INPUT=needs_input,
            NEED_OTHER=needs_other,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return grad_input, grad_other


def _materialize_lazy_view(tensor):
    return _resolve_view(tensor)


def _sum_broadcast_gradient(grad, shape):
    """Reduce a broadcast output gradient back to an input's original shape.

    ``torch.linalg.cross`` broadcasts every dimension except the cross-product
    dimension.  The gradient of a broadcasted input is the sum over the
    replicated axes; ``sum_to_size`` performs that reduction with a Triton
    kernel.  Complex tensors are reduced through their real/imaginary view
    because the reduction kernel is real-valued.
    """
    if grad.shape == shape:
        return grad
    if grad.is_complex():
        return torch.view_as_complex(
            sum_to_size(torch.view_as_real(grad), tuple(shape) + (2,))
        )
    return sum_to_size(grad, shape)


def linalg_cross_backward(
    grad_output,
    input,
    other,
    dim=-1,
    out_shape=None,
    needs_input_grad=(True, True),
    *,
    _ctx=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_CROSS_BACKWARD")
    if (
        _ctx is not None
        and _ctx.direct_launch is not None
        and grad_output.is_contiguous()
        and grad_output.data_ptr() % 16 == 0
        and not grad_output.is_neg()
        and not grad_output.is_conj()
    ):
        need_input, need_other = _ctx.direct_needs
        gi = torch.empty_like(input) if need_input else grad_output
        go = torch.empty_like(other) if need_other else grad_output
        args = (
            input,
            other,
            grad_output,
            gi,
            go,
            _ctx.direct_vectors,
            need_input,
            need_other,
            256,
        )
        if torch_device_fn.current_device() == _ctx.direct_device:
            _ctx.direct_launch(*args)
        else:
            with torch_device_fn.device(input.device):
                _ctx.direct_launch(*args)
        return gi if need_input else None, go if need_other else None
    if out_shape is None:
        dim, out_shape = _validate_inputs(input, other, dim)
    if not needs_input_grad[0] and not needs_input_grad[1]:
        return None, None

    grad_output = _materialize_lazy_view(grad_output)
    # Real inputs with at most three dimensions use the fused kernel: one
    # launch produces both gradients (when requested), and broadcast axes get
    # a zero stride so the kernel writes the full output shape directly.
    if not input.is_complex() and input.ndim <= 3:
        grad_input_full, grad_other_full = _launch_linalg_cross_backward(
            input,
            other,
            grad_output,
            out_shape,
            dim,
            (bool(needs_input_grad[0]), bool(needs_input_grad[1])),
        )
        grad_input = (
            _sum_broadcast_gradient(grad_input_full, input.shape)
            if grad_input_full is not None
            else None
        )
        grad_other = (
            _sum_broadcast_gradient(grad_other_full, other.shape)
            if grad_other_full is not None
            else None
        )
        return grad_input, grad_other

    grad_input = None
    grad_other = None
    # d/dx (x cross y) = y cross g and d/dy (x cross y) = g cross x for the
    # real case.  Complex autograd takes the conjugate of the held operand.
    if needs_input_grad[0]:
        lhs = _materialize_lazy_view(other.conj()) if other.is_complex() else other
        grad_input = _sum_broadcast_gradient(
            _linalg_cross_impl(
                lhs,
                grad_output,
                dim,
                _match_aten_rounding=not input.is_complex(),
            ),
            input.shape,
        )
    if needs_input_grad[1]:
        lhs = _materialize_lazy_view(input.conj()) if input.is_complex() else input
        grad_other = _sum_broadcast_gradient(
            _linalg_cross_impl(
                grad_output,
                lhs,
                dim,
                _match_aten_rounding=not input.is_complex(),
            ),
            other.shape,
        )
    return grad_input, grad_other


class LinalgCrossFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input, other, dim):
        # Normalize ``dim`` once so the same value drives both cross products in
        # the backward pass, and materialise lazy conjugate/negative views so the
        # saved tensors describe exactly what the Triton kernel consumed.
        dim, out_shape = _validate_inputs(input, other, dim)
        input_resolved = _materialize_lazy_view(input)
        other_resolved = _materialize_lazy_view(other)
        ctx.dim = dim
        ctx.out_shape = out_shape
        ctx.save_for_backward(input_resolved, other_resolved)
        ctx.direct_launch = None
        needs = (bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]))
        if (
            not input_resolved.is_complex()
            and input_resolved.shape == other_resolved.shape == out_shape
            and dim == input_resolved.ndim - 1
            and input_resolved.is_contiguous()
            and other_resolved.is_contiguous()
            and input_resolved.data_ptr() % 16 == 0
            and other_resolved.data_ptr() % 16 == 0
            and input_resolved.numel()
        ):
            # Dtype, input alignment, shape and required outputs are immutable
            # within this graph. Bind the compiled launch once; each backward
            # still supplies its current upstream gradient and fresh outputs.
            vectors = input_resolved.numel() // 3
            grid = (triton.cdiv(vectors, 256),)
            with torch_device_fn.device(input_resolved.device):
                kernel = _linalg_cross_backward_contiguous_kernel.warmup(
                    input_resolved,
                    other_resolved,
                    input_resolved,
                    input_resolved,
                    other_resolved,
                    vectors,
                    NEED_INPUT=needs[0],
                    NEED_OTHER=needs[1],
                    # Match the 256-vector launch grid prepared above.
                    BLOCK_SIZE=256,
                    num_warps=4,
                    grid=grid,
                )
            ctx.direct_launch = kernel[(grid[0], 1, 1)]
            ctx.direct_vectors = vectors
            ctx.direct_needs = needs
            ctx.direct_device = input_resolved.device.index
        return _linalg_cross_impl(input_resolved, other_resolved, dim)

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            return LinalgCrossFunction._backward_once(ctx, grad_output)
        return LinalgCrossFunction._backward_impl(ctx, grad_output)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad_output):
        return LinalgCrossFunction._backward_impl(ctx, grad_output)

    @staticmethod
    def _backward_impl(ctx, grad_output):
        input, other = ctx.saved_tensors
        grad_input, grad_other = linalg_cross_backward(
            grad_output,
            input,
            other,
            ctx.dim,
            ctx.out_shape,
            ctx.needs_input_grad,
            _ctx=ctx,
        )
        return grad_input, grad_other, None


def linalg_cross(input, other, *, dim=-1):
    """NVIDIA Triton implementation of ``torch.linalg.cross``."""
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_CROSS")
    if torch.is_grad_enabled() and (input.requires_grad or other.requires_grad):
        return LinalgCrossFunction.apply(input, other, dim)
    return _linalg_cross_impl(input, other, dim)


def linalg_cross_out(input, other, *, dim=-1, out):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_CROSS_OUT")
    if torch._C._is_alias_of(out, input) or torch._C._is_alias_of(out, other):
        raise RuntimeError(
            "linalg_cross: out must not share memory with either input tensor"
        )
    dim, output_shape = _validate_inputs(input, other, dim)
    if out.dtype != input.dtype:
        raise RuntimeError(
            f"linalg_cross: expected out dtype {input.dtype}, but got {out.dtype}"
        )
    if out.device != input.device:
        raise RuntimeError("linalg_cross: out must be on the same device as input")
    if out.shape != output_shape:
        out.resize_(output_shape)
    return _linalg_cross_impl(input, other, dim, output=out)
