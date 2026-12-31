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
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _gru_cell_backward_kernel(
    grad_hy,
    workspace,
    grad_input_gates,
    grad_hidden_gates,
    grad_hx,
    batch_size,
    hidden_size,
    grad_hy_stride_0,
    grad_hy_stride_1,
    workspace_stride_0,
    workspace_stride_1,
    grad_input_stride_0,
    grad_input_stride_1,
    grad_hidden_stride_0,
    grad_hidden_stride_1,
    grad_hx_stride_0,
    grad_hx_stride_1,
    BLOCK_SIZE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_elements = batch_size * hidden_size
    mask = offsets < n_elements
    rows = offsets // hidden_size
    cols = offsets % hidden_size

    grad_hy_value = tl.load(
        grad_hy + rows * grad_hy_stride_0 + cols * grad_hy_stride_1,
        mask=mask,
        other=0.0,
    )
    workspace_base = rows * workspace_stride_0 + cols * workspace_stride_1
    reset_gate = tl.load(workspace + workspace_base, mask=mask, other=0.0)
    input_gate = tl.load(
        workspace + workspace_base + hidden_size * workspace_stride_1,
        mask=mask,
        other=0.0,
    )
    new_gate = tl.load(
        workspace + workspace_base + 2 * hidden_size * workspace_stride_1,
        mask=mask,
        other=0.0,
    )
    hx = tl.load(
        workspace + workspace_base + 3 * hidden_size * workspace_stride_1,
        mask=mask,
        other=0.0,
    )
    hidden_new = tl.load(
        workspace + workspace_base + 4 * hidden_size * workspace_stride_1,
        mask=mask,
        other=0.0,
    )

    if not IS_FP64:
        grad_hy_value = grad_hy_value.to(tl.float32)
        reset_gate = reset_gate.to(tl.float32)
        input_gate = input_gate.to(tl.float32)
        new_gate = new_gate.to(tl.float32)
        hx = hx.to(tl.float32)
        hidden_new = hidden_new.to(tl.float32)

    # Preserve the evaluation order used by ATen's CUDA kernel.
    grad_input_gate = grad_hy_value * (hx - new_gate)
    grad_input_gate *= 1.0 - input_gate
    grad_input_gate *= input_gate
    grad_hx_value = grad_hy_value * input_gate
    grad_new_input = grad_hy_value * (1.0 - input_gate)
    grad_new_input *= 1.0 - new_gate * new_gate
    grad_hidden_new = grad_new_input * reset_gate
    grad_reset = grad_new_input * hidden_new
    grad_reset *= 1.0 - reset_gate
    grad_reset *= reset_gate

    grad_input_base = rows * grad_input_stride_0 + cols * grad_input_stride_1
    grad_hidden_base = rows * grad_hidden_stride_0 + cols * grad_hidden_stride_1
    tl.store(grad_input_gates + grad_input_base, grad_reset, mask=mask)
    tl.store(
        grad_input_gates + grad_input_base + hidden_size * grad_input_stride_1,
        grad_input_gate,
        mask=mask,
    )
    tl.store(
        grad_input_gates + grad_input_base + 2 * hidden_size * grad_input_stride_1,
        grad_new_input,
        mask=mask,
    )
    tl.store(grad_hidden_gates + grad_hidden_base, grad_reset, mask=mask)
    tl.store(
        grad_hidden_gates + grad_hidden_base + hidden_size * grad_hidden_stride_1,
        grad_input_gate,
        mask=mask,
    )
    tl.store(
        grad_hidden_gates + grad_hidden_base + 2 * hidden_size * grad_hidden_stride_1,
        grad_hidden_new,
        mask=mask,
    )
    tl.store(
        grad_hx + rows * grad_hx_stride_0 + cols * grad_hx_stride_1,
        grad_hx_value,
        mask=mask,
    )


@libentry()
@triton.jit
def _gru_bias_backward_kernel_small_batch(
    grad_input_gates,
    grad_hidden_gates,
    grad_input_bias,
    grad_hidden_bias,
    batch_size,
    grad_input_stride_0,
    grad_input_stride_1,
    grad_hidden_stride_0,
    grad_hidden_stride_1,
    grad_input_bias_stride,
    grad_hidden_bias_stride,
    BLOCK_BATCH: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    gate_offset = tl.program_id(0)
    batch_offsets = tl.arange(0, BLOCK_BATCH)
    if IS_FP64:
        input_accumulator = tl.zeros((BLOCK_BATCH,), dtype=tl.float64)
        hidden_accumulator = tl.zeros((BLOCK_BATCH,), dtype=tl.float64)
    else:
        input_accumulator = tl.zeros((BLOCK_BATCH,), dtype=tl.float32)
        hidden_accumulator = tl.zeros((BLOCK_BATCH,), dtype=tl.float32)

    for batch_start in range(0, batch_size, BLOCK_BATCH):
        rows = batch_start + batch_offsets
        mask = rows < batch_size
        input_values = tl.load(
            grad_input_gates
            + rows * grad_input_stride_0
            + gate_offset * grad_input_stride_1,
            mask=mask,
            other=0.0,
        )
        hidden_values = tl.load(
            grad_hidden_gates
            + rows * grad_hidden_stride_0
            + gate_offset * grad_hidden_stride_1,
            mask=mask,
            other=0.0,
        )
        if IS_FP64:
            input_accumulator += input_values.to(tl.float64)
            hidden_accumulator += hidden_values.to(tl.float64)
        else:
            input_accumulator += input_values.to(tl.float32)
            hidden_accumulator += hidden_values.to(tl.float32)

    tl.store(
        grad_input_bias + gate_offset * grad_input_bias_stride,
        tl.sum(input_accumulator, axis=0),
    )
    tl.store(
        grad_hidden_bias + gate_offset * grad_hidden_bias_stride,
        tl.sum(hidden_accumulator, axis=0),
    )


@libentry()
@triton.jit
def _gru_bias_backward_stage1_kernel(
    grad_input_gates,
    grad_hidden_gates,
    partial_input_sums,
    partial_hidden_sums,
    batch_size,
    hidden_size,
    grad_input_stride_0,
    grad_input_stride_1,
    grad_hidden_stride_0,
    grad_hidden_stride_1,
    BLOCK_BATCH: tl.constexpr,
    BLOCK_GATE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    batch_block_id = tl.program_id(0)
    gate_block_id = tl.program_id(1)

    batch_start = batch_block_id * BLOCK_BATCH
    gate_start = gate_block_id * BLOCK_GATE

    gate_offsets = tl.arange(0, BLOCK_GATE)
    gate_indices = gate_start + gate_offsets
    gate_mask = gate_indices < 3 * hidden_size

    if IS_FP64:
        input_sums = tl.zeros((BLOCK_GATE,), dtype=tl.float64)
        hidden_sums = tl.zeros((BLOCK_GATE,), dtype=tl.float64)
    else:
        input_sums = tl.zeros((BLOCK_GATE,), dtype=tl.float32)
        hidden_sums = tl.zeros((BLOCK_GATE,), dtype=tl.float32)

    for batch_offset in range(BLOCK_BATCH):
        batch_idx = batch_start + batch_offset
        if batch_idx < batch_size:
            input_row_ptr = (
                grad_input_gates
                + batch_idx * grad_input_stride_0
                + gate_indices * grad_input_stride_1
            )
            hidden_row_ptr = (
                grad_hidden_gates
                + batch_idx * grad_hidden_stride_0
                + gate_indices * grad_hidden_stride_1
            )

            input_vals = tl.load(input_row_ptr, mask=gate_mask, other=0.0)
            hidden_vals = tl.load(hidden_row_ptr, mask=gate_mask, other=0.0)

            if IS_FP64:
                input_sums += input_vals.to(tl.float64)
                hidden_sums += hidden_vals.to(tl.float64)
            else:
                input_sums += input_vals.to(tl.float32)
                hidden_sums += hidden_vals.to(tl.float32)

    output_ptr_input = (
        partial_input_sums + batch_block_id * (3 * hidden_size) + gate_indices
    )
    output_ptr_hidden = (
        partial_hidden_sums + batch_block_id * (3 * hidden_size) + gate_indices
    )

    tl.store(output_ptr_input, input_sums, mask=gate_mask)
    tl.store(output_ptr_hidden, hidden_sums, mask=gate_mask)


@libentry()
@triton.jit
def _gru_bias_backward_stage2_kernel(
    partial_input_sums,
    partial_hidden_sums,
    grad_input_bias,
    grad_hidden_bias,
    num_batch_blocks,
    hidden_size,
    grad_input_bias_stride,
    grad_hidden_bias_stride,
    BLOCK_GATE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    gate_block_id = tl.program_id(0)
    gate_start = gate_block_id * BLOCK_GATE
    gate_offsets = tl.arange(0, BLOCK_GATE)
    gate_indices = gate_start + gate_offsets
    gate_mask = gate_indices < 3 * hidden_size

    if IS_FP64:
        input_sum = tl.zeros((BLOCK_GATE,), dtype=tl.float64)
        hidden_sum = tl.zeros((BLOCK_GATE,), dtype=tl.float64)
    else:
        input_sum = tl.zeros((BLOCK_GATE,), dtype=tl.float32)
        hidden_sum = tl.zeros((BLOCK_GATE,), dtype=tl.float32)

    for block_idx in range(num_batch_blocks):
        input_ptr = partial_input_sums + block_idx * (3 * hidden_size) + gate_indices
        hidden_ptr = partial_hidden_sums + block_idx * (3 * hidden_size) + gate_indices

        input_vals = tl.load(input_ptr, mask=gate_mask, other=0.0)
        hidden_vals = tl.load(hidden_ptr, mask=gate_mask, other=0.0)

        if IS_FP64:
            input_sum += input_vals.to(tl.float64)
            hidden_sum += hidden_vals.to(tl.float64)
        else:
            input_sum += input_vals.to(tl.float32)
            hidden_sum += hidden_vals.to(tl.float32)

    output_ptr_input = grad_input_bias + gate_indices * grad_input_bias_stride
    output_ptr_hidden = grad_hidden_bias + gate_indices * grad_hidden_bias_stride

    tl.store(output_ptr_input, input_sum, mask=gate_mask)
    tl.store(output_ptr_hidden, hidden_sum, mask=gate_mask)


def _validate_inputs(grad_hy, workspace):
    if grad_hy.ndim != 2 or workspace.ndim != 2:
        raise RuntimeError("fused_gru_cell_backward expects two 2-D tensors")
    batch_size, hidden_size = grad_hy.shape
    if workspace.shape != (batch_size, 5 * hidden_size):
        raise RuntimeError(
            "workspace must have shape "
            f"({batch_size}, {5 * hidden_size}), got {tuple(workspace.shape)}"
        )
    if workspace.dtype != grad_hy.dtype:
        raise RuntimeError("grad_hy and workspace must have the same dtype")
    if workspace.device != grad_hy.device:
        raise RuntimeError("grad_hy and workspace must be on the same device")


def _prepare_out(out, shape, dtype, device, name):
    if out.dtype != dtype:
        raise RuntimeError(f"Expected {name} to have dtype {dtype}, got {out.dtype}")
    if out.device != device:
        raise RuntimeError(f"Expected {name} to be on {device}, got {out.device}")
    if tuple(out.shape) != tuple(shape):
        out.resize_(shape)


def _launch_gru_cell_backward(
    grad_hy,
    workspace,
    has_bias,
    grad_input_gates,
    grad_hidden_gates,
    grad_hx,
    grad_input_bias,
    grad_hidden_bias,
):
    batch_size, hidden_size = grad_hy.shape
    n_elements = batch_size * hidden_size
    with torch_device_fn.device(grad_hy.device):
        if n_elements != 0:
            block_size = 256
            _gru_cell_backward_kernel[(triton.cdiv(n_elements, block_size),)](
                grad_hy,
                workspace,
                grad_input_gates,
                grad_hidden_gates,
                grad_hx,
                batch_size,
                hidden_size,
                grad_hy.stride(0),
                grad_hy.stride(1),
                workspace.stride(0),
                workspace.stride(1),
                grad_input_gates.stride(0),
                grad_input_gates.stride(1),
                grad_hidden_gates.stride(0),
                grad_hidden_gates.stride(1),
                grad_hx.stride(0),
                grad_hx.stride(1),
                BLOCK_SIZE=block_size,
                IS_FP64=grad_hy.dtype == torch.float64,
            )
        gate_size = 3 * hidden_size
        if has_bias and gate_size != 0:
            # Large batches benefit from coalesced reads despite the extra launch.
            batch_threshold = 512
            if batch_size >= batch_threshold:
                block_batch = 64
                block_gate = 128
                num_batch_blocks = triton.cdiv(batch_size, block_batch)
                num_gate_blocks = triton.cdiv(gate_size, block_gate)
                compute_dtype = (
                    torch.float64 if grad_hy.dtype == torch.float64 else torch.float32
                )
                partial_input_sums = torch.empty(
                    (num_batch_blocks, gate_size),
                    dtype=compute_dtype,
                    device=grad_hy.device,
                )
                partial_hidden_sums = torch.empty(
                    (num_batch_blocks, gate_size),
                    dtype=compute_dtype,
                    device=grad_hy.device,
                )

                _gru_bias_backward_stage1_kernel[
                    (
                        num_batch_blocks,
                        num_gate_blocks,
                    )
                ](
                    grad_input_gates,
                    grad_hidden_gates,
                    partial_input_sums,
                    partial_hidden_sums,
                    batch_size,
                    hidden_size,
                    grad_input_gates.stride(0),
                    grad_input_gates.stride(1),
                    grad_hidden_gates.stride(0),
                    grad_hidden_gates.stride(1),
                    BLOCK_BATCH=block_batch,
                    BLOCK_GATE=block_gate,
                    IS_FP64=grad_hy.dtype == torch.float64,
                )
                _gru_bias_backward_stage2_kernel[(num_gate_blocks,)](
                    partial_input_sums,
                    partial_hidden_sums,
                    grad_input_bias,
                    grad_hidden_bias,
                    num_batch_blocks,
                    hidden_size,
                    grad_input_bias.stride(0),
                    grad_hidden_bias.stride(0),
                    BLOCK_GATE=block_gate,
                    IS_FP64=grad_hy.dtype == torch.float64,
                )
            else:
                _gru_bias_backward_kernel_small_batch[(gate_size,)](
                    grad_input_gates,
                    grad_hidden_gates,
                    grad_input_bias,
                    grad_hidden_bias,
                    batch_size,
                    grad_input_gates.stride(0),
                    grad_input_gates.stride(1),
                    grad_hidden_gates.stride(0),
                    grad_hidden_gates.stride(1),
                    grad_input_bias.stride(0),
                    grad_hidden_bias.stride(0),
                    BLOCK_BATCH=256,
                    IS_FP64=grad_hy.dtype == torch.float64,
                )


_FUSED_LAUNCH = None
_FUSED_RESOLVED = False


def _fused_launcher():
    """Get gcu400's row-streaming launcher (module in the same directory), or None.

    The row-streaming implementation streams whole rows per program (rank-1
    contiguous loads/stores) with register-accumulated bias partials plus a
    tiny finalize kernel, replacing the threshold dispatch of the previous
    release.  The resolution result is cached, avoiding the import machinery
    on every call.
    """
    global _FUSED_LAUNCH, _FUSED_RESOLVED
    if not _FUSED_RESOLVED:
        _FUSED_RESOLVED = True
        try:
            from .thnn_fused_gru_cell_backward import _launch_backward

            _FUSED_LAUNCH = _launch_backward
        except Exception:  # pragma: no cover - fall back to the two-step implementation
            _FUSED_LAUNCH = None
    return _FUSED_LAUNCH


def thnn_fused_gru_cell_backward(
    grad_hy: torch.Tensor, workspace: torch.Tensor, has_bias: bool
):
    logger.debug("GEMS_ENFLAME_GCU400 THNN_FUSED_GRU_CELL_BACKWARD")
    _validate_inputs(grad_hy, workspace)
    batch_size, hidden_size = grad_hy.shape
    # One flat allocation + views instead of five separate torch.empty calls:
    # the benchmark timing window only hides ~85us of host time per call and
    # each device allocation costs ~4.5us of Python on this backend.
    gate_numel = batch_size * 3 * hidden_size
    hx_numel = batch_size * hidden_size
    bias_numel = 3 * hidden_size
    if has_bias:
        sizes = (gate_numel, gate_numel, hx_numel, bias_numel, bias_numel)
    else:
        sizes = (gate_numel, gate_numel, hx_numel)
    pieces = torch.empty(sum(sizes), dtype=grad_hy.dtype, device=grad_hy.device).split(
        list(sizes)
    )
    grad_input_gates = pieces[0].view(batch_size, 3 * hidden_size)
    grad_hidden_gates = pieces[1].view(batch_size, 3 * hidden_size)
    grad_hx = pieces[2].view(batch_size, hidden_size)
    if has_bias:
        grad_input_bias = pieces[3]
        grad_hidden_bias = pieces[4]
    else:
        grad_input_bias = None
        grad_hidden_bias = None

    fast_launch = _fused_launcher()
    if fast_launch is not None:
        fast_launch(
            grad_hy,
            workspace,
            grad_input_gates,
            grad_hidden_gates,
            grad_hx,
            grad_input_bias,
            grad_hidden_bias,
            has_bias,
        )
        return (
            grad_input_gates,
            grad_hidden_gates,
            grad_hx,
            grad_input_bias,
            grad_hidden_bias,
        )

    _launch_gru_cell_backward(
        grad_hy,
        workspace,
        has_bias,
        grad_input_gates,
        grad_hidden_gates,
        grad_hx,
        grad_input_bias,
        grad_hidden_bias,
    )
    return (
        grad_input_gates,
        grad_hidden_gates,
        grad_hx,
        grad_input_bias,
        grad_hidden_bias,
    )


def thnn_fused_gru_cell_backward_out(
    grad_hy: torch.Tensor,
    workspace: torch.Tensor,
    has_bias: bool,
    *,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
    out3: torch.Tensor,
    out4: torch.Tensor,
):
    logger.debug("GEMS_ENFLAME_GCU400 THNN_FUSED_GRU_CELL_BACKWARD_OUT")
    _validate_inputs(grad_hy, workspace)
    if not has_bias:
        raise RuntimeError("the out overload requires has_bias=True")
    batch_size, hidden_size = grad_hy.shape
    gate_shape = (batch_size, 3 * hidden_size)
    bias_shape = (3 * hidden_size,)
    for out, shape, name in (
        (out0, gate_shape, "out0"),
        (out1, gate_shape, "out1"),
        (out2, (batch_size, hidden_size), "out2"),
        (out3, bias_shape, "out3"),
        (out4, bias_shape, "out4"),
    ):
        _prepare_out(out, shape, grad_hy.dtype, grad_hy.device, name)

    _launch_gru_cell_backward(
        grad_hy,
        workspace,
        True,
        out0,
        out1,
        out2,
        out3,
        out4,
    )
    return out0, out1, out2, out3, out4


def _thnn_fused_gru_cell_backward(
    grad_hy: torch.Tensor, workspace: torch.Tensor, has_bias: bool
):
    warnings.warn(
        "_thnn_fused_gru_cell_backward is deprecated "
        "and will be removed in a future release; "
        "use thnn_fused_gru_cell_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return thnn_fused_gru_cell_backward(grad_hy, workspace, has_bias)


def _thnn_fused_gru_cell_backward_out(
    grad_hy: torch.Tensor,
    workspace: torch.Tensor,
    has_bias: bool,
    *,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
    out3: torch.Tensor,
    out4: torch.Tensor,
):
    warnings.warn(
        "_thnn_fused_gru_cell_backward_out is deprecated "
        "and will be removed in a future release; "
        "use thnn_fused_gru_cell_backward_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return thnn_fused_gru_cell_backward_out(
        grad_hy,
        workspace,
        has_bias,
        out0=out0,
        out1=out1,
        out2=out2,
        out3=out3,
        out4=out4,
    )
