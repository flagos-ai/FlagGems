"""EVAS vdot using the existing partial dot and final reduction kernels."""

import logging

import torch
import triton

from flag_gems import runtime
from flag_gems.ops.vdot import (
    dot_kernel,
    reduce_kernel,
    reduce_kernel_complex,
    vdot_kernel_complex,
)
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


def vdot(input: torch.Tensor, other: torch.Tensor):
    logger.debug("GEMS_EVAS VDOT")
    assert (
        input.dtype == other.dtype
    ), f"Input tensors must have the same dtype. Got {input.dtype} and {other.dtype}."
    assert (
        input.ndim == 1 and other.ndim == 1
    ), f"Input tensors must be 1D. Got {input.ndim}D and {other.ndim}D."
    assert (
        input.size() == other.size()
    ), f"Input tensors must have the same size. Got {input.size()} and {other.size()}."

    inp = input
    inp_stride = inp.stride()[0]
    other_stride = other.stride()[0]
    # No launch has a valid writer for an empty reduction grid.
    if inp.numel() == 0 and not inp.is_complex():
        return torch.zeros((), dtype=inp.dtype, device=inp.device)

    if inp.is_complex():
        inp_is_conj = inp.is_conj()
        other_is_conj = other.is_conj()
        # The kernels read raw words and apply these conjugation flags. Keep
        # the original owners; constructing another native view inside public
        # dispatch can erase its Python base, including for strided inputs.
        component_dtype = {
            torch.complex32: torch.float16,
            torch.complex64: torch.float32,
            torch.complex128: torch.float64,
        }[inp.dtype]
        # Allocate the public scalar in its final dtype and shape. Its real
        # pointer alias lets the unchanged reduction kernel write both words.
        output = torch.empty((), dtype=inp.dtype, device=inp.device)
        output_real = StridedBuffer(
            output, shape=(2,), strides=(1,), dtype=component_dtype
        )
        if inp.numel() == 0:
            # Native complex fill is unavailable. The original reduction's
            # masked loads return zero for no partials and write the empty sum.
            reduce_kernel_complex[(1,)](output_real, output_real, 0, BLOCK_SIZE=1)
            return output
        # Keep the original complex allocation as the owner. Public dispatch
        # can erase the Python base of native real views, whose SDK shard
        # metadata still describes the original complex elements.
        inp_real = StridedBuffer(
            inp,
            shape=(*inp.shape, 2),
            strides=(2 * inp_stride, 1),
            dtype=component_dtype,
        )
        other_real = StridedBuffer(
            other,
            shape=(*other.shape, 2),
            strides=(2 * other_stride, 1),
            dtype=component_dtype,
        )
        n_elements = inp_real.numel()
        block_size = runtime.get_heuristic_config("vdot")["BLOCK_SIZE"](
            {"n_elements": n_elements}
        )
        grid_size = min(triton.cdiv(inp.numel(), block_size), 1024)
        # The existing kernel writes a real and an imaginary component per CTA.
        partial_real_sums = torch.empty(
            (grid_size, 2), dtype=inp_real.dtype, device=inp.device
        )
        vdot_kernel_complex[(grid_size,)](
            inp_real,
            other_real,
            partial_real_sums,
            n_elements=n_elements,
            inp_is_conj=inp_is_conj,
            other_is_conj=other_is_conj,
            inp_stride=inp_stride,
            other_stride=other_stride,
            BLOCK_SIZE=block_size,
        )
        reduce_kernel_complex[(1,)](
            partial_real_sums,
            output_real,
            grid_size,
            BLOCK_SIZE=triton.next_power_of_2(grid_size),
        )
        return output

    n_elements = inp.numel()
    block_size = runtime.get_heuristic_config("vdot")["BLOCK_SIZE"](
        {"n_elements": n_elements}
    )
    grid_size = min(triton.cdiv(n_elements, block_size), 1024)
    partial_sums = torch.empty(grid_size, dtype=torch.float32, device=inp.device)
    # Reuse the existing grid-stride partial kernel for Float32 as well. Each
    # CTA owns one partial, avoiding the unsupported floating-point atomic add.
    dot_kernel[(grid_size,)](
        inp,
        other,
        partial_sums,
        n_elements=n_elements,
        inp_stride=inp_stride,
        other_stride=other_stride,
        BLOCK_SIZE=block_size,
    )
    output = torch.empty((), dtype=input.dtype, device=inp.device)
    reduce_kernel[(1,)](
        partial_sums,
        output,
        grid_size,
        BLOCK_SIZE=triton.next_power_of_2(grid_size),
    )
    return output
