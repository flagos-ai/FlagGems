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
#
# Kunlunxin specialization of ``_thnn_fused_gru_cell_backward``.
#
# What the generic implementation costs on this backend
# -----------------------------------------------------
# It walks the output flat and recovers ``(row, col)`` with a division by a
# *runtime* ``hidden_size``, then rebuilds every address as
# ``row * stride_0 + col * stride_1``.  With a runtime divisor the backend can
# prove nothing about the address expression, so all 14 access streams (7 loads,
# 7 stores) lower to per-lane scalar traffic, and the cost grows super-linearly
# with ``hidden``.
#
# Two properties of this backend shape the override
# -------------------------------------------------
# 1. The layout pass splits a tile's **last dimension** across all 64 cores of a
#    cluster, so the contiguous elements a core ever moves is
#    ``tile_last_dim / 64``.  A one-row tile (last dim = ``hidden``) therefore
#    leaves each core with only a few tens of bytes and cannot saturate the
#    memory system, no matter how the math is written.  A flat tile hands each
#    core a contiguous slice wide enough to use it.  Neither ``core_num`` (which
#    only shrinks the core count and loses parallelism) nor
#    ``TRITONXPU_BUFFER_SIZE`` changes this.
# 2. With ``hidden`` a constexpr the flat index recovers ``row`` with a shift, so
#    the resulting offsets stay piecewise affine and the backend *does* vectorise
#    them.  That is what makes the flat form legal here even though the same
#    shape with a runtime divisor was the original 100x pathology.
#
# So the fast path is a flat grid over ``batch * hidden`` elements.  ``grad_hy``,
# ``grad_hx`` and the workspace/gate rows are all reached as ``offset + k * row``
# because the tensors are contiguous, which keeps every stream piecewise affine.
# Tile width is picked per element count (see ``_flat_block``): a wider tile only
# pays off once the grid still fills the machine.
#
# A strided row kernel stays as the fallback for non-contiguous inputs (the
# operator is also tested with a transposed ``grad_hy`` and a strided workspace).
#
# The bias reduction cannot use a reduction at all: every cross-lane / 2-D-tile
# ``tl.sum`` on this backend either fails to compile (uni_sram -- the production
# ``sum_dim_kernel_non_inner`` included) or falls back to a serial batch loop
# that cannot be pipelined.  It is written as a *fold*
# instead: a contiguous (batch, gate) matrix viewed as
# ``(FOLD, batch // FOLD, gate)`` has equal-length contiguous planes, so folding
# them is a plain elementwise add over FOLD contiguous streams -- the same shape
# the cell kernel rides -- repeated until one plane is left.
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Flat tile widths: narrow tiles win while the grid still fills the machine,
# wide tiles only pay off once it does not, hence a ladder rather than a plain
# max().
_FLAT_BLOCK_SMALL = 2048
_FLAT_BLOCK_LARGE = 8192
_FLAT_N_LARGE = 1 << 15

# Planes folded per pass in the bias reduction, and its tile width.  The fold is
# a flat contiguous add so it rides the same vectorisation as the cell kernel; the
# cap keeps the footprint of one tile bounded, since each extra plane is one more
# stream in flight.  The alternatives all lose: a per-column serial batch loop
# (no pipelining), two ``sum_dim_out`` calls, and a (RB, BG) 2-D accumulate with
# one ``tl.sum`` (uni_sram).
_FOLD_BLOCK = 2048


@libentry()
@triton.jit
def _gru_cell_backward_flat_kernel(
    grad_hy,
    workspace,
    grad_input_gates,
    grad_hidden_gates,
    grad_hx,
    n_elements,
    HIDDEN_SIZE: tl.constexpr,
    WORKSPACE_SPAN: tl.constexpr,
    GATE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    """Flat grid over ``batch * hidden``; every stream is ``offset + k * row``."""
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # The mask is kept even when the tile divides the element count: the masked
    # path costs the same as the unmasked one at these tile widths, and dropping
    # it would duplicate every load and store.
    mask = offsets < n_elements
    row = offsets // HIDDEN_SIZE

    grad_hy_value = tl.load(grad_hy + offsets, mask=mask, other=0.0)
    # The workspace row of this element is 5 * hidden wide and starts at
    # ``row * 5 * hidden``, i.e. ``offsets`` shifted by 4 * hidden * row.
    workspace_offsets = offsets + (WORKSPACE_SPAN - HIDDEN_SIZE) * row
    reset_gate = tl.load(workspace + workspace_offsets, mask=mask, other=0.0)
    input_gate = tl.load(
        workspace + workspace_offsets + HIDDEN_SIZE, mask=mask, other=0.0
    )
    new_gate = tl.load(
        workspace + workspace_offsets + 2 * HIDDEN_SIZE, mask=mask, other=0.0
    )
    hx = tl.load(
        workspace + workspace_offsets + 3 * HIDDEN_SIZE, mask=mask, other=0.0
    )
    hidden_new = tl.load(
        workspace + workspace_offsets + 4 * HIDDEN_SIZE, mask=mask, other=0.0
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

    # Same shift as the workspace: the gate row is 3 * hidden wide.
    gate_offsets = offsets + (GATE_SIZE - HIDDEN_SIZE) * row
    tl.store(grad_input_gates + gate_offsets, grad_reset, mask=mask)
    tl.store(
        grad_input_gates + gate_offsets + HIDDEN_SIZE, grad_input_gate, mask=mask
    )
    tl.store(
        grad_input_gates + gate_offsets + 2 * HIDDEN_SIZE, grad_new_input, mask=mask
    )
    tl.store(grad_hidden_gates + gate_offsets, grad_reset, mask=mask)
    tl.store(
        grad_hidden_gates + gate_offsets + HIDDEN_SIZE, grad_input_gate, mask=mask
    )
    tl.store(
        grad_hidden_gates + gate_offsets + 2 * HIDDEN_SIZE, grad_hidden_new, mask=mask
    )
    tl.store(grad_hx + offsets, grad_hx_value, mask=mask)


@libentry()
@triton.jit
def _gru_cell_backward_strided_kernel(
    grad_hy,
    workspace,
    grad_input_gates,
    grad_hidden_gates,
    grad_hx,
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
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    """One program per (row, column chunk); every address is affine in `cols`.

    Only used when an input or output is not contiguous, where the flat form's
    ``offset + k * row`` identity does not hold.
    """
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    grad_hy_value = tl.load(
        grad_hy + row * grad_hy_stride_0 + cols * grad_hy_stride_1,
        mask=mask,
        other=0.0,
    )
    workspace_base = row * workspace_stride_0 + cols * workspace_stride_1
    reset_gate = tl.load(workspace + workspace_base, mask=mask, other=0.0)
    input_gate = tl.load(
        workspace + workspace_base + HIDDEN_SIZE * workspace_stride_1,
        mask=mask,
        other=0.0,
    )
    new_gate = tl.load(
        workspace + workspace_base + 2 * HIDDEN_SIZE * workspace_stride_1,
        mask=mask,
        other=0.0,
    )
    hx = tl.load(
        workspace + workspace_base + 3 * HIDDEN_SIZE * workspace_stride_1,
        mask=mask,
        other=0.0,
    )
    hidden_new = tl.load(
        workspace + workspace_base + 4 * HIDDEN_SIZE * workspace_stride_1,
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

    grad_input_base = row * grad_input_stride_0 + cols * grad_input_stride_1
    grad_hidden_base = row * grad_hidden_stride_0 + cols * grad_hidden_stride_1
    tl.store(grad_input_gates + grad_input_base, grad_reset, mask=mask)
    tl.store(
        grad_input_gates + grad_input_base + HIDDEN_SIZE * grad_input_stride_1,
        grad_input_gate,
        mask=mask,
    )
    tl.store(
        grad_input_gates + grad_input_base + 2 * HIDDEN_SIZE * grad_input_stride_1,
        grad_new_input,
        mask=mask,
    )
    tl.store(grad_hidden_gates + grad_hidden_base, grad_reset, mask=mask)
    tl.store(
        grad_hidden_gates + grad_hidden_base + HIDDEN_SIZE * grad_hidden_stride_1,
        grad_input_gate,
        mask=mask,
    )
    tl.store(
        grad_hidden_gates + grad_hidden_base + 2 * HIDDEN_SIZE * grad_hidden_stride_1,
        grad_hidden_new,
        mask=mask,
    )
    tl.store(
        grad_hx + row * grad_hx_stride_0 + cols * grad_hx_stride_1,
        grad_hx_value,
        mask=mask,
    )


@libentry()
@triton.jit
def _gru_bias_fold_kernel(
    src_input,
    src_hidden,
    dst_input,
    dst_hidden,
    n_out,
    FOLD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FINAL: tl.constexpr,
    DST_STRIDE: tl.constexpr,
):
    """Fold ``FOLD`` equally sized planes of one matrix onto each other.

    A (batch, gate) matrix is contiguous, so viewing it as
    ``(FOLD, batch // FOLD, gate)`` makes every folded plane a *contiguous run
    of the same length*.  Folding N planes therefore becomes a flat elementwise
    add over N contiguous streams -- the one shape this backend vectorises --
    with no cross-lane reduction at all.  Repeat until one plane is left.

    This is what makes the reduction cheap: every cross-lane / 2-D-tile reduce
    on this backend either fails (uni_sram) or needs a serial batch loop that
    cannot be pipelined.
    """
    off = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < n_out
    input_acc = tl.load(src_input + off, mask=mask, other=0.0).to(tl.float32)
    hidden_acc = tl.load(src_hidden + off, mask=mask, other=0.0).to(tl.float32)
    for plane in tl.static_range(1, FOLD):
        shift = plane * n_out
        input_acc += tl.load(src_input + off + shift, mask=mask, other=0.0).to(
            tl.float32
        )
        hidden_acc += tl.load(src_hidden + off + shift, mask=mask, other=0.0).to(
            tl.float32
        )
    if FINAL:
        tl.store(
            dst_input + off * DST_STRIDE,
            input_acc.to(dst_input.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            dst_hidden + off * DST_STRIDE,
            hidden_acc.to(dst_hidden.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.store(dst_input + off, input_acc, mask=mask)
        tl.store(dst_hidden + off, hidden_acc, mask=mask)


@libentry()
@triton.jit
def _gru_bias_strided_kernel(
    grad_input_gates,
    grad_hidden_gates,
    grad_input_bias,
    grad_hidden_bias,
    batch_size,
    gate_size,
    grad_input_stride_0,
    grad_input_stride_1,
    grad_hidden_stride_0,
    grad_hidden_stride_1,
    grad_input_bias_stride,
    grad_hidden_bias_stride,
    BLOCK_G: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Batch sum for a non-contiguous gate matrix (correctness path).

    The fold kernel relies on each plane being a contiguous run, which only holds
    for a contiguous input.  This walks the batch by rows instead -- the serial
    form the fold replaces, kept for the strided case the out overload accepts.
    """
    gate = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
    input_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
    hidden_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
    if NEED_MASK:
        mask = gate < gate_size
        for row in range(0, batch_size):
            input_acc += tl.load(
                grad_input_gates
                + row * grad_input_stride_0
                + gate * grad_input_stride_1,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            hidden_acc += tl.load(
                grad_hidden_gates
                + row * grad_hidden_stride_0
                + gate * grad_hidden_stride_1,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            grad_input_bias + gate * grad_input_bias_stride,
            input_acc.to(grad_input_bias.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            grad_hidden_bias + gate * grad_hidden_bias_stride,
            hidden_acc.to(grad_hidden_bias.dtype.element_ty),
            mask=mask,
        )
    else:
        for row in range(0, batch_size):
            input_acc += tl.load(
                grad_input_gates
                + row * grad_input_stride_0
                + gate * grad_input_stride_1
            ).to(tl.float32)
            hidden_acc += tl.load(
                grad_hidden_gates
                + row * grad_hidden_stride_0
                + gate * grad_hidden_stride_1
            ).to(tl.float32)
        tl.store(
            grad_input_bias + gate * grad_input_bias_stride,
            input_acc.to(grad_input_bias.dtype.element_ty),
        )
        tl.store(
            grad_hidden_bias + gate * grad_hidden_bias_stride,
            hidden_acc.to(grad_hidden_bias.dtype.element_ty),
        )


def _fold_plan(batch_size):
    """Fold factors that reduce ``batch_size`` to one plane.

    The cap is the number of streams one tile may have in flight, and it grows
    with the batch because a bigger batch means more bytes per pass and therefore
    more parallelism to hide them.
    """
    if batch_size <= 32:
        return [batch_size] if batch_size > 1 else []
    cap = 32 if batch_size > 128 else (16 if batch_size > 64 else 8)
    folds = []
    remaining = batch_size
    while remaining > 1:
        factor = min(remaining, cap)
        while factor > 1 and remaining % factor:
            factor -= 1
        if factor == 1:  # prime batch above the cap: shrink by its smallest factor
            factor = next(d for d in range(2, remaining + 1) if remaining % d == 0)
        folds.append(factor)
        remaining //= factor
    return folds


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


def _flat_block(n_elements, hidden_size):
    """Tile width for the flat path, or None when the flat path does not apply.

    ``offsets // hidden_size`` has to stay cheap and analysable, so the flat form
    is only used for a power-of-two ``hidden_size``.
    """
    if hidden_size & (hidden_size - 1):
        return None
    if n_elements >= _FLAT_N_LARGE:
        return _FLAT_BLOCK_LARGE
    return _FLAT_BLOCK_SMALL


def _launch_bias_reduction(
    grad_input_gates, grad_hidden_gates, grad_input_bias, grad_hidden_bias, batch_size
):
    """Reduce the gate matrices over the batch, matching ATen's composition."""
    gate_size = grad_input_gates.shape[1]
    if not (grad_input_gates.is_contiguous() and grad_hidden_gates.is_contiguous()):
        block_g = min(triton.next_power_of_2(gate_size), 1024)
        _gru_bias_strided_kernel[(triton.cdiv(gate_size, block_g),)](
            grad_input_gates,
            grad_hidden_gates,
            grad_input_bias,
            grad_hidden_bias,
            batch_size,
            gate_size,
            grad_input_gates.stride(0),
            grad_input_gates.stride(1),
            grad_hidden_gates.stride(0),
            grad_hidden_gates.stride(1),
            grad_input_bias.stride(0),
            grad_hidden_bias.stride(0),
            BLOCK_G=block_g,
            NEED_MASK=gate_size % block_g != 0,
            # The batch trip count is a runtime value; the XPU unroll pass
            # otherwise sizes a uni_sram buffer for it and aborts.
            isCloseUnrollControl=True,
        )
        return
    folds = _fold_plan(batch_size)
    if not folds:
        # A single batch row: the reduction is a cast, keep it in one kernel.
        folds = [1]
    src_input, src_hidden = grad_input_gates, grad_hidden_gates
    remaining = batch_size
    # Each intermediate stays referenced until every launch that reads it has been
    # enqueued, so the caching allocator cannot hand its storage to the next pass.
    intermediates = []
    for index, factor in enumerate(folds):
        remaining //= factor
        final = index == len(folds) - 1
        if final:
            dst_input, dst_hidden = grad_input_bias, grad_hidden_bias
        else:
            plane = remaining * gate_size
            # ``empty_strided`` is a plain native allocation; ``torch.empty`` is
            # intercepted by the gems override inside a gems context and adds a
            # zeroing kernel.
            dst_input = torch.empty_strided(
                (plane,), (1,), dtype=torch.float32, device=grad_input_gates.device
            )
            dst_hidden = torch.empty_strided(
                (plane,), (1,), dtype=torch.float32, device=grad_input_gates.device
            )
            intermediates += [dst_input, dst_hidden]
        n_out = remaining * gate_size
        block = min(_FOLD_BLOCK, triton.next_power_of_2(n_out))
        _gru_bias_fold_kernel[(triton.cdiv(n_out, block),)](
            src_input,
            src_hidden,
            dst_input,
            dst_hidden,
            n_out,
            FOLD=factor,
            BLOCK_SIZE=block,
            FINAL=final,
            DST_STRIDE=grad_input_bias.stride(0) if final else 1,
        )
        src_input, src_hidden = dst_input, dst_hidden
    del intermediates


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
    is_fp64 = grad_hy.dtype == torch.float64
    with torch_device_fn.device(grad_hy.device):
        if n_elements != 0:
            block_size = _flat_block(n_elements, hidden_size)
            contiguous = all(
                tensor.is_contiguous()
                for tensor in (
                    grad_hy,
                    workspace,
                    grad_input_gates,
                    grad_hidden_gates,
                    grad_hx,
                )
            )
            if block_size is not None and contiguous:
                _gru_cell_backward_flat_kernel[
                    (triton.cdiv(n_elements, block_size),)
                ](
                    grad_hy,
                    workspace,
                    grad_input_gates,
                    grad_hidden_gates,
                    grad_hx,
                    n_elements,
                    HIDDEN_SIZE=hidden_size,
                    WORKSPACE_SPAN=5 * hidden_size,
                    GATE_SIZE=3 * hidden_size,
                    BLOCK_SIZE=block_size,
                    IS_FP64=is_fp64,
                )
            else:
                col_block = min(triton.next_power_of_2(hidden_size), 1024)
                _gru_cell_backward_strided_kernel[
                    (batch_size, triton.cdiv(hidden_size, col_block))
                ](
                    grad_hy,
                    workspace,
                    grad_input_gates,
                    grad_hidden_gates,
                    grad_hx,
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
                    HIDDEN_SIZE=hidden_size,
                    BLOCK_SIZE=col_block,
                    IS_FP64=is_fp64,
                )
        if has_bias and 3 * hidden_size != 0 and batch_size != 0:
            _launch_bias_reduction(
                grad_input_gates,
                grad_hidden_gates,
                grad_input_bias,
                grad_hidden_bias,
                batch_size,
            )


def _thnn_fused_gru_cell_backward(
    grad_hy: torch.Tensor, workspace: torch.Tensor, has_bias: bool
):
    logger.debug("GEMS_KUNLUNXIN _THNN_FUSED_GRU_CELL_BACKWARD")
    _validate_inputs(grad_hy, workspace)
    batch_size, hidden_size = grad_hy.shape
    gate_shape = (batch_size, 3 * hidden_size)
    options = {"dtype": grad_hy.dtype, "device": grad_hy.device}
    grad_input_gates = torch.empty(gate_shape, **options)
    grad_hidden_gates = torch.empty(gate_shape, **options)
    grad_hx = torch.empty((batch_size, hidden_size), **options)
    if has_bias:
        bias_shape = (3 * hidden_size,)
        # A sum over an empty batch is zero, and the reduction kernel is skipped
        # for batch_size == 0 (its grid math divides by the row count), so seed
        # the buffers with the value that contract requires.
        alloc_bias = torch.zeros if batch_size == 0 else torch.empty
        grad_input_bias = alloc_bias(bias_shape, **options)
        grad_hidden_bias = alloc_bias(bias_shape, **options)
    else:
        # ATen's contract: with no bias the two bias grads are **None**, not
        # empty tensors -- tests/test_thnn_fused_gru_cell_backward.py's
        # `_manual_reference` returns (gates, gates, hx, None, None) and the
        # comparison asserts `actual is None`.  Returning empty tensors failed
        # every `has_bias=False` shape.  `_launch_gru_cell_backward` guards its
        # bias reduction on `has_bias`, so None never reaches a kernel.
        grad_input_bias = None
        grad_hidden_bias = None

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
    logger.debug("GEMS_KUNLUNXIN _THNN_FUSED_GRU_CELL_BACKWARD_OUT")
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
