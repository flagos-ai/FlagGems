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

"""Kunlunxin (XPU) override of ``replication_pad1d_backward``.

The generic kernel fails to compile on this backend: ``TritonXPULegalize``
rejects the scalar control flow around the reflected-edge accumulation

    loc("right_start"): operand #1 does not dominate this use
    PassManager::run failed: ... [`TritonXPULegalize`]

so every call raises before any launch.  The implementation here keeps the
same math in one flat kernel, one program per row
(``_replication_pad1d_backward_loop_kernel``):

* centre gather -- every input column ``w`` takes ``grad_output[w + pad_left]``
  when that column exists in the padded output (the inverse of
  ``out[i] = in[clamp(i - pad_left)]``), and zero when the column was cropped
  away by negative padding;
* first and last columns -- the first input column additionally receives
  ``sum(grad_output[0:left_hi])`` and the last one
  ``sum(grad_output[right_lo:W_out])``, where ``left_hi`` / ``right_lo`` come
  from the same clamp; ``W_in == 1`` folds both edges of the single column into
  one store so nothing is counted twice;
* all loads are clamped and tail lanes are dropped with ``tl.where`` (a masked
  load's ``other`` is not honoured at a sparse tail on this backend), while
  stores are masked and contiguous, which this backend lowers correctly.

Running one program per row makes the edge read-modify-write safe without
atomics (they are not usable here), and the row index is promoted to 64-bit
before the ``row * W_out`` / ``row * W_in`` offsets so large tensors do not
overflow.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# ATen's error messages use the C++ scalar-type spelling, e.g. "Float"/"Double".
_SCALAR_NAMES = {
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.float32: "Float",
    torch.float64: "Double",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}


def _scalar_name(dtype):
    return _SCALAR_NAMES.get(dtype, str(dtype).replace("torch.", ""))


@triton.jit
def _replication_pad1d_backward_loop_kernel(
    grad_out_ptr,
    grad_in_ptr,
    W_in,
    W_out,
    pad_left,
    ACC_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    TILE: tl.constexpr,
):
    """One program per row: gather the centre values, then fold both edges.

    ``gi[row, w] = go[row, w + pad_left]`` when that column exists (cropped
    columns by negative padding get 0); the first and last input columns then
    receive the sums of the output columns whose forward map saturates the
    clamp in ``out[i] = in[clamp(i - pad_left, 0, W_in-1)]``:

    * first column: ``sum(go[0:pad_left+1])``,
    * last column: ``sum(go[pad_left+W_in-1:W_out])``,
    * ``W_in == 1``: both edges are the same cell, which receives the whole
      row sum (the second store below repeats the first for that case).

    Every load is clamped and every tail lane is dropped with ``tl.where``: a
    masked load's ``other`` is not honoured on this backend (see the generic
    poisson reduction for the same note).  The stores are masked and
    contiguous, which this backend lowers correctly.  Running one program per
    row makes the edge read-modify-write safe without atomics (they are not
    usable here) and keeps the whole operator to a single launch -- the
    benchmark shapes are launch-bound.
    """
    row = tl.program_id(0).to(tl.int64)
    out_base = row * W_out
    in_base = row * W_in
    lane = tl.arange(0, TILE)

    # Centre gather (all input columns; the two edges are overwritten below).
    n_fill = tl.cdiv(W_in, TILE)
    for i in range(0, n_fill):
        w = i * TILE + lane
        valid = w < W_in
        src = w + pad_left
        in_range = valid & (src >= 0) & (src < W_out)
        src_c = tl.minimum(tl.maximum(src, 0), W_out - 1)
        value = tl.load(grad_out_ptr + out_base + src_c)
        tl.store(
            grad_in_ptr + in_base + w,
            tl.where(in_range, value, 0.0).to(OUT_DTYPE),
            mask=valid,
        )

    single = W_in == 1
    left_hi = tl.where(single, W_out, tl.minimum(tl.maximum(pad_left + 1, 0), W_out))
    right_lo = tl.where(single, W_out, tl.maximum(pad_left + W_in - 1, 0))

    # First-column span [0, left_hi).
    acc_left = tl.zeros((), dtype=ACC_DTYPE)
    for i in range(0, tl.cdiv(tl.maximum(left_hi, 0), TILE)):
        idx = i * TILE + lane
        inb = idx < left_hi
        ic = tl.minimum(idx, tl.maximum(left_hi - 1, 0))
        value = tl.load(grad_out_ptr + out_base + ic)
        acc_left += tl.sum(tl.where(inb, value, 0.0).to(ACC_DTYPE))

    # Last-column span [right_lo, W_out).
    acc_right = tl.zeros((), dtype=ACC_DTYPE)
    for i in range(0, tl.cdiv(tl.maximum(W_out - right_lo, 0), TILE)):
        idx = right_lo + i * TILE + lane
        inb = idx < W_out
        ic = tl.minimum(idx, W_out - 1)
        value = tl.load(grad_out_ptr + out_base + ic)
        acc_right += tl.sum(tl.where(inb, value, 0.0).to(ACC_DTYPE))

    tl.store(grad_in_ptr + in_base, acc_left.to(OUT_DTYPE))
    last = tl.where(single, 0, W_in - 1)
    tl.store(
        grad_in_ptr + in_base + last,
        tl.where(single, acc_left, acc_right).to(OUT_DTYPE),
    )


def _launch_replication_pad1d_backward_kernel(
    grad_output: torch.Tensor,
    self_tensor: torch.Tensor,
    padding,
    grad_input: torch.Tensor,
):
    if isinstance(padding, torch.Tensor):
        padding = tuple(padding.tolist())
    left, right = int(padding[0]), int(padding[1])

    dim = self_tensor.dim()
    if dim not in (2, 3):
        raise ValueError(
            "replication_pad1d_backward expects 2D (C, W) or 3D (N, C, W) input"
        )

    if dim == 3:
        N, C, W_in = self_tensor.shape
        rows = N * C
        expected = (N, C, W_in + left + right)
    else:
        C, W_in = self_tensor.shape
        rows = C
        expected = (C, W_in + left + right)

    W_out = W_in + left + right
    if tuple(grad_output.shape) != expected:
        raise ValueError(
            f"grad_output has incorrect shape. Expected {expected}, got {tuple(grad_output.shape)}"
        )
    if tuple(grad_input.shape) != tuple(self_tensor.shape):
        raise ValueError(
            f"grad_input has incorrect shape. Expected {tuple(self_tensor.shape)}, got {tuple(grad_input.shape)}"
        )

    if grad_output.numel() == 0 or grad_input.numel() == 0:
        return grad_input

    go = grad_output.contiguous()

    # One program per row; TILE is the vector width of each chunked pass, and
    # rows wider than 1024 iterate in multiple tiles inside the kernel.
    TILE = max(256, min(1024, triton.next_power_of_2(max(W_in, W_out))))
    with torch_device_fn.device(go.device):
        kernel = _replication_pad1d_backward_loop_kernel
        kernel[(rows,)](
            go,
            grad_input,
            W_in,
            W_out,
            left,
            ACC_DTYPE=_acc_dtype(grad_input.dtype),
            OUT_DTYPE=_out_dtype(grad_input.dtype),
            TILE=TILE,
        )
    return grad_input


def _out_dtype(dtype):
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float64:
        return tl.float64
    return tl.float32


def _acc_dtype(dtype):
    if dtype == torch.float64:
        return tl.float64
    return tl.float32


def replication_pad1d_backward(
    grad_output: torch.Tensor, self_tensor: torch.Tensor, padding
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN REPLICATION_PAD1D_BACKWARD")
    if isinstance(padding, torch.Tensor):
        padding = tuple(padding.tolist())
    left, right = int(padding[0]), int(padding[1])

    dim = self_tensor.dim()
    if dim not in (2, 3):
        raise ValueError(
            "replication_pad1d_backward expects 2D (C, W) or 3D (N, C, W) input"
        )

    # ATen rejects a gradient whose dtype differs from the input rather than
    # promoting it, with this wording.
    if grad_output.dtype != self_tensor.dtype:
        raise RuntimeError(
            f"expected scalar type {_scalar_name(self_tensor.dtype)} but found "
            f"{_scalar_name(grad_output.dtype)}"
        )
    if grad_output.device != self_tensor.device:
        raise RuntimeError(
            f"expected grad_output to be on device {self_tensor.device} but found "
            f"{grad_output.device}"
        )

    # The output takes the *input's* options, not the gradient's: ATen returns
    # ``at::empty_like(self)``.  A non-positive padded width leaves nothing to
    # gather, so that degenerate case gets the zero fill up front.
    W_out = self_tensor.shape[-1] + left + right
    if W_out > 0 and self_tensor.numel() > 0:
        grad_input = torch.empty(
            self_tensor.shape,
            device=self_tensor.device,
            dtype=self_tensor.dtype,
        )
    else:
        grad_input = torch.zeros(
            self_tensor.shape,
            device=self_tensor.device,
            dtype=self_tensor.dtype,
        )

    if self_tensor.is_complex():
        # Triton has no complex scalar type, and this operator never mixes the
        # real and imaginary parts: it only gathers and sums gradients along W.
        # Resolve lazy conjugate/negative flags first: view_as_real refuses
        # conjugated (and negative) tensors. Slicing the last axis of
        # ``view_as_real`` keeps the original W layout (only the element stride
        # changes), so run the real kernel once per component. ``self_tensor``
        # is only read for its shape, so it does not need a real view.
        grad_output = grad_output.resolve_conj().resolve_neg()
        go_real = torch.view_as_real(grad_output)
        gi_real = torch.view_as_real(grad_input)
        for comp in (0, 1):
            # The kernels write a dense buffer, while ``gi_real[..., comp]`` is
            # a stride-2 view of the interleaved storage: run into a dense
            # component buffer and copy it into the view afterwards.
            comp_out = torch.empty(
                grad_input.shape,
                dtype=go_real.dtype,
                device=grad_input.device,
            )
            _launch_replication_pad1d_backward_kernel(
                go_real[..., comp],
                self_tensor,
                (left, right),
                comp_out,
            )
            copy_(gi_real[..., comp], comp_out)
        return grad_input

    return _launch_replication_pad1d_backward_kernel(
        grad_output, self_tensor, (left, right), grad_input
    )
