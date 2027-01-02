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

import flag_gems

logger = logging.getLogger(__name__)


@triton.jit
def _conj_interleaved(src, dst, n, BLOCK: tl.constexpr):
    # Consecutive real/imaginary lanes share one vectorized load and store.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(src + i, i < n, 0)
    sign = (i & 1) << 31
    tl.store(dst + i, bits ^ sign, i < n)


@triton.jit
def resolve_conj_kernel_1d(
    x_real_ptr,  # Real part input pointer (float32, separate storage)
    x_img_ptr,  # Imaginary part input pointer (float32, separate storage)
    output_ptr,  # Output pointer (maintain original interleaved layout, float32 view)
    n_elements_total,  # Total number of elements (number of complex pairs)
    is_conj: tl.constexpr,  # Whether to set conjugate flag
    BLOCK_SIZE: tl.constexpr,  # Block size
):
    # Get PID of current program
    pid = tl.program_id(axis=0)

    # Create element index range for current block (complex element index, not float32 index)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Create mask to prevent out-of-bounds access
    mask = offsets < n_elements_total

    # Input: Load real/imaginary parts directly via separate pointers (no need ×2, already separate storage)
    real = tl.load(x_real_ptr + offsets, mask=mask)
    imag = tl.load(x_img_ptr + offsets, mask=mask)

    # Output: Maintain original interleaved layout (real part at even indices, imaginary part at odd indices)
    output_real_offsets = 2 * offsets
    output_img_offsets = 2 * offsets + 1

    if is_conj:
        # Conjugate: Real part unchanged, imaginary part negated, stored in original layout
        tl.store(output_ptr + output_real_offsets, real, mask=mask)
        tl.store(output_ptr + output_img_offsets, -imag, mask=mask)
    else:
        # Direct copy, maintain original layout
        tl.store(output_ptr + output_real_offsets, real, mask=mask)
        tl.store(output_ptr + output_img_offsets, imag, mask=mask)


@triton.jit
def resolve_conj_kernel_2d_strided(
    x_real_ptr,  # Real part input pointer (float32, separate storage)
    x_img_ptr,  # Imaginary part input pointer (float32, separate storage)
    output_ptr,  # Output pointer (maintain original interleaved layout, float32 view)
    n_rows,  # Number of rows
    n_cols,  # Number of columns
    stride_row,  # Row stride (in complex elements)
    stride_col,  # Column stride (in complex elements)
    is_conj: tl.constexpr,  # Whether to set conjugate flag
    BLOCK_SIZE: tl.constexpr,  # Block size
):
    # Get 2D PID of current program
    pid_row = tl.program_id(axis=0)
    pid_col_block = tl.program_id(axis=1)

    # Calculate column index range (complex element index)
    col_start = pid_col_block * BLOCK_SIZE
    col_offsets = col_start + tl.arange(0, BLOCK_SIZE)

    # Create column mask
    col_mask = col_offsets < n_cols

    # Input: Calculate base offset of complex elements (no need ×2, real/imaginary parts separated)
    base_offset = pid_row * stride_row + col_offsets * stride_col

    # Create full mask
    mask = col_mask & (pid_row < n_rows)

    # Load separated real and imaginary parts
    real = tl.load(x_real_ptr + base_offset, mask=mask)
    imag = tl.load(x_img_ptr + base_offset, mask=mask)

    # Output: Convert to interleaved layout offset (×2, real part first, imaginary part second)
    output_base_offset = base_offset * 2

    if is_conj:
        tl.store(output_ptr + output_base_offset, real, mask=mask)
        tl.store(output_ptr + output_base_offset + 1, -imag, mask=mask)
    else:
        tl.store(output_ptr + output_base_offset, real, mask=mask)
        tl.store(output_ptr + output_base_offset + 1, imag, mask=mask)


@triton.jit
def resolve_conj_kernel_large_2d(
    x_real_ptr,  # Real part input pointer (float32, separate storage)
    x_img_ptr,  # Imaginary part input pointer (float32, separate storage)
    output_ptr,  # Output pointer (maintain original interleaved layout, float32 view)
    n_rows,  # Number of rows
    n_cols,  # Number of columns
    stride_row,  # Row stride (in complex elements)
    stride_col,  # Column stride (in complex elements)
    is_conj: tl.constexpr,  # Whether to set conjugate flag
    BLOCK_SIZE_ROWS: tl.constexpr,  # Row block size
    BLOCK_SIZE_COLS: tl.constexpr,  # Column block size
):
    # Get 2D PID of current program
    pid_row = tl.program_id(axis=0)
    pid_col = tl.program_id(axis=1)

    # Calculate row and column index ranges (complex element index)
    row_offsets = pid_row * BLOCK_SIZE_ROWS + tl.arange(0, BLOCK_SIZE_ROWS)
    col_offsets = pid_col * BLOCK_SIZE_COLS + tl.arange(0, BLOCK_SIZE_COLS)

    # Create row and column masks
    row_mask = row_offsets < n_rows
    col_mask = col_offsets < n_cols

    # Input: Calculate base offset of complex elements (no need ×2, real/imaginary parts separated)
    base_offsets = row_offsets[:, None] * stride_row + col_offsets[None, :] * stride_col

    # Create full mask
    mask = row_mask[:, None] & col_mask[None, :]

    # Load separated real and imaginary parts
    real = tl.load(x_real_ptr + base_offsets, mask=mask)
    imag = tl.load(x_img_ptr + base_offsets, mask=mask)

    # Output: Convert to interleaved layout offset (×2)
    output_base_offsets = base_offsets * 2

    if is_conj:
        tl.store(output_ptr + output_base_offsets, real, mask=mask)
        tl.store(output_ptr + output_base_offsets + 1, -imag, mask=mask)
    else:
        tl.store(output_ptr + output_base_offsets, real, mask=mask)
        tl.store(output_ptr + output_base_offsets + 1, imag, mask=mask)


def resolve_conj_triton(x: torch.Tensor, is_conj: bool) -> torch.Tensor:
    """
    resolve_conj function implemented with Triton, supporting arbitrary shapes
    Input: Separate real/imaginary parts (avoid x.view()), Output: Maintain original complex tensor structure

    Args:
        x: Input tensor
        is_conj: Whether conjugate flag is set

    Returns:
        Resolved tensor (structure consistent with input)
    """
    # Ensure tensor is on GPU
    if x.device.type != flag_gems.device:
        x = x.to(flag_gems.device)

    # Check if it is complex type
    is_complex = x.is_complex()

    # If no conjugate needed and is real, return copy directly
    if not is_conj and not is_complex:
        return x.clone()

    if not is_complex:
        return x.clone()

    # Output maintains original structure (unchanged), still complex tensor.
    # The kernel writes through an interleaved float view, which needs the last
    # axis stride to be 1, so allocate dense storage even for a strided input.
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if (
        flag_gems.vendor_name == "iluvatar"
        and is_conj
        and x.dtype == torch.complex64
        and not x.is_neg()
        and x.is_contiguous()
        and x.numel() < 2**30
    ):
        n = 2 * x.numel()
        if n:
            with flag_gems.runtime.torch_device_fn.device(x.device):
                _conj_interleaved[(triton.cdiv(n, 1024),)](
                    x.reshape(-1).view(torch.int32),
                    output.reshape(-1).view(torch.int32),
                    n,
                    1024,
                )
        return output

    if x.dtype in (torch.complex64, torch.complex128):
        # Access real/imag parts by reinterpreting the underlying storage as
        # the matching float dtype via view(). The caller passes a tensor whose
        # lazy conjugate bit is already cleared (A.conj() is a bit toggle on a
        # view), so .contiguous() here only makes the storage dense -- it does
        # not need to resolve conjugation.
        #
        # The flat kernel indexes x_real/x_img as dense arrays, so slice the
        # even/odd elements and make each slice contiguous; passing the
        # stride-2 views directly would make the kernel read the interleaved
        # lane next to each real value.
        real_dtype = torch.float32 if x.dtype == torch.complex64 else torch.float64
        x_contig = x.contiguous()
        x_float = x_contig.view(real_dtype)  # [..., 2*N] interleaved layout
        x_real = x_float[..., 0::2].contiguous()  # even indices = real parts
        x_img = x_float[..., 1::2].contiguous()  # odd indices = imaginary parts

        # Output still uses view() to convert to a float pointer (only for
        # kernel storage, no change to the output structure).
        output_view = output.view(real_dtype)
        n_elements_total = x.numel()
        BLOCK_SIZE = 1024 if n_elements_total > 1000000 else 256
        grid = (triton.cdiv(n_elements_total, BLOCK_SIZE),)
        resolve_conj_kernel_1d[grid](
            x_real, x_img, output_view, n_elements_total, is_conj, BLOCK_SIZE
        )

        # Output is still complex tensor, structure unchanged
        return output
    else:
        # Unsupported complex type, fallback to PyTorch implementation
        if is_conj:
            return torch.conj(x)
        else:
            return x.clone()


def resolve_conj(A: torch.Tensor):
    logger.debug("GEMS RESOLVE_CONJ")
    if A.is_conj():
        # Cannot delegate to torch.ops.aten.resolve_conj.default(): FlagGems
        # registers at the aten dispatch level, so it would recurse.
        #
        # A.clone() is not safe either: FlagGems' clone resolves a complex
        # input's conjugate bit by calling resolve_conj again, which recursed
        # without bound (measured on the perf lane). Clear the lazy bit first
        # with A.conj() -- a bit toggle on a view, not a copy -- and let the
        # Triton kernel materialize the conjugated values into a fresh tensor.
        if A.dtype in (torch.complex64, torch.complex128):
            return resolve_conj_triton(A.conj(), True)
        return A.clone()
    else:
        return A
