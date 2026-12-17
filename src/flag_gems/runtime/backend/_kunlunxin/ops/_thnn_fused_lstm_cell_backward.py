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
# Kunlunxin (XPU) override of ``aten::_thnn_fused_lstm_cell_backward``.
#
# The generic implementation indexes the workspace with a runtime ``//`` and
# ``%`` on every lane (``workspace_linear // workspace_size_1``).  On this
# backend those integer divisions sit inside the load address, so the accesses
# stop being affine and degrade into per-lane gathers -- the large shapes run
# roughly two orders of magnitude off the memory roofline.
#
# This override keeps the same math but recovers an affine address pattern: one
# program owns a whole ``(batch row, hidden tile)`` slab, so every address is
# ``pid_b * stride + tl.arange(...)`` with stride 1 along the hidden axis.  The
# workspace gate columns are addressed through the same ``(rows, 4, cols/4)``
# view that ATen uses, so reshaped-workspace inputs resolve identically.
#
# The bias reduction is also rewritten: the generic kernel folds a masked tail
# straight into ``tl.sum``, and on XPU the masked tail lanes still take part in
# that reduction (they read past the end of the buffer), which inflates
# ``grad_biases``.  Here each program owns an independent column block and the
# batch axis is a scalar runtime loop, so no masked lane can leak into another
# column's sum.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from .clone import clone

logger = logging.getLogger(__name__)

_tanh = tl_extra_shim.tanh


def _as_contiguous(x):
    return x if x.is_contiguous() else clone(x, memory_format=torch.contiguous_format)


@libentry()
@triton.jit(do_not_specialize=["n_rows"])
def _lstm_cell_backward_gates_kernel(
    grad_hy_ptr,
    grad_cy_ptr,
    cx_ptr,
    cy_ptr,
    workspace_ptr,
    grad_gates_ptr,
    grad_cx_ptr,
    n_rows,
    H: tl.constexpr,
    CWS: tl.constexpr,
    HWS: tl.constexpr,
    HAS_GRAD_HY: tl.constexpr,
    HAS_GRAD_CY: tl.constexpr,
    IS_FP64: tl.constexpr,
    GENERAL: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h < H

    if GENERAL:
        q = pid_b * H + h
        r = q // HWS
        c = q % HWS
        ws_off = r * CWS + c
    else:
        ws_off = pid_b * CWS + h

    state_off = pid_b * H + h

    i_gate = tl.load(workspace_ptr + ws_off, mask=mask, other=0.0)
    f_gate = tl.load(workspace_ptr + ws_off + HWS, mask=mask, other=0.0)
    g_gate = tl.load(workspace_ptr + ws_off + 2 * HWS, mask=mask, other=0.0)
    o_gate = tl.load(workspace_ptr + ws_off + 3 * HWS, mask=mask, other=0.0)
    cxv = tl.load(cx_ptr + state_off, mask=mask, other=0.0)
    cyv = tl.load(cy_ptr + state_off, mask=mask, other=0.0)

    if IS_FP64:
        i_gate = i_gate.to(tl.float64)
        f_gate = f_gate.to(tl.float64)
        g_gate = g_gate.to(tl.float64)
        o_gate = o_gate.to(tl.float64)
        cxv = cxv.to(tl.float64)
        cyv = cyv.to(tl.float64)
        zero = tl.zeros((BLOCK_H,), dtype=tl.float64)
    else:
        i_gate = i_gate.to(tl.float32)
        f_gate = f_gate.to(tl.float32)
        g_gate = g_gate.to(tl.float32)
        o_gate = o_gate.to(tl.float32)
        cxv = cxv.to(tl.float32)
        cyv = cyv.to(tl.float32)
        zero = tl.zeros((BLOCK_H,), dtype=tl.float32)

    tanh_cy = _tanh(cyv)

    if HAS_GRAD_HY:
        ghy = tl.load(grad_hy_ptr + state_off, mask=mask, other=0.0)
        ghy = ghy.to(tl.float64) if IS_FP64 else ghy.to(tl.float32)
        grad_cell = ghy * o_gate * (1.0 - tanh_cy * tanh_cy)
        grad_o = ghy * tanh_cy * o_gate * (1.0 - o_gate)
    else:
        ghy = zero
        grad_cell = zero
        grad_o = zero

    if HAS_GRAD_CY:
        gcy = tl.load(grad_cy_ptr + state_off, mask=mask, other=0.0)
        gcy = gcy.to(tl.float64) if IS_FP64 else gcy.to(tl.float32)
        grad_cell = grad_cell + gcy

    grad_i = grad_cell * g_gate * i_gate * (1.0 - i_gate)
    grad_f = grad_cell * cxv * f_gate * (1.0 - f_gate)
    grad_g = grad_cell * i_gate * (1.0 - g_gate * g_gate)
    grad_cx = grad_cell * f_gate

    tgt = grad_gates_ptr.dtype.element_ty
    tl.store(grad_gates_ptr + ws_off, grad_i.to(tgt), mask=mask)
    tl.store(grad_gates_ptr + ws_off + HWS, grad_f.to(tgt), mask=mask)
    tl.store(grad_gates_ptr + ws_off + 2 * HWS, grad_g.to(tgt), mask=mask)
    tl.store(grad_gates_ptr + ws_off + 3 * HWS, grad_o.to(tgt), mask=mask)
    tl.store(
        grad_cx_ptr + state_off, grad_cx.to(grad_cx_ptr.dtype.element_ty), mask=mask
    )


@libentry()
@triton.jit(do_not_specialize=["n_rows"])
def _lstm_cell_backward_bias_kernel(
    grad_gates_ptr,
    grad_bias_ptr,
    n_rows,
    C: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float64 if IS_FP64 else tl.float32)
    for r in range(n_rows):
        vals = tl.load(grad_gates_ptr + r * C + offs, mask=mask, other=0.0)
        if IS_FP64:
            acc += vals.to(tl.float64)
        else:
            acc += vals.to(tl.float32)
    tl.store(
        grad_bias_ptr + offs,
        acc.to(grad_bias_ptr.dtype.element_ty),
        mask=mask,
    )


def _validate_inputs(grad_hy, grad_cy, cx, cy, workspace):
    if any(tensor.ndim != 2 for tensor in (cx, cy, workspace)):
        raise RuntimeError("fused LSTM cell backward expects 2-D tensors")
    if cx.shape != cy.shape:
        raise RuntimeError("cx and cy must have the same shape")
    batch_size, hidden_size = cx.shape
    if workspace.numel() != batch_size * 4 * hidden_size:
        raise RuntimeError(
            "workspace must have " f"{batch_size * 4 * hidden_size} elements"
        )
    for name, grad in (("grad_hy", grad_hy), ("grad_cy", grad_cy)):
        if grad is not None and grad.shape != cx.shape:
            raise RuntimeError(f"{name} and cx must have the same shape")
    for name, tensor in (("cx", cx), ("cy", cy), ("workspace", workspace)):
        if tensor.device != workspace.device:
            raise RuntimeError(f"{name} and workspace must be on the same device")
        if tensor.dtype != workspace.dtype:
            raise RuntimeError(f"{name} and workspace must have the same dtype")
    for name, grad in (("grad_hy", grad_hy), ("grad_cy", grad_cy)):
        if grad is not None:
            if grad.device != workspace.device:
                raise RuntimeError(f"{name} and workspace must be on the same device")
            if grad.dtype != workspace.dtype:
                raise RuntimeError(f"{name} and workspace must have the same dtype")


def _compute_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    """Launch the affine kernels and return ``(grad_gates, grad_cx, grad_biases)``.

    Shared by the five-output wrapper and the three-output ``_impl`` entry point;
    ``grad_biases`` is ``None`` when ``has_bias`` is false.
    """
    batch_size, hidden_size = cx.shape
    rows, gate_width = workspace.shape
    hidden_ws = gate_width // 4
    is_fp64 = workspace.dtype == torch.float64

    workspace_c = _as_contiguous(workspace)
    cx_c = _as_contiguous(cx)
    cy_c = _as_contiguous(cy)
    grad_hy_c = _as_contiguous(grad_hy) if grad_hy is not None else cx_c
    grad_cy_c = _as_contiguous(grad_cy) if grad_cy is not None else cx_c

    grad_gates = torch.empty_like(workspace_c, memory_format=torch.contiguous_format)
    grad_cx = torch.empty_like(cx_c, memory_format=torch.contiguous_format)

    n_elements = batch_size * hidden_size
    general = hidden_ws != hidden_size
    block_h = min(triton.next_power_of_2(max(hidden_size, 1)), 512)

    with torch_device_fn.device(workspace.device):
        if n_elements != 0:
            grid = (batch_size, triton.cdiv(hidden_size, block_h))
            _lstm_cell_backward_gates_kernel[grid](
                grad_hy_c,
                grad_cy_c,
                cx_c,
                cy_c,
                workspace_c,
                grad_gates,
                grad_cx,
                rows,
                hidden_size,
                gate_width,
                hidden_ws,
                HAS_GRAD_HY=grad_hy is not None,
                HAS_GRAD_CY=grad_cy is not None,
                IS_FP64=is_fp64,
                GENERAL=general,
                BLOCK_H=block_h,
                num_warps=4,
            )

        if has_bias:
            grad_bias = torch.empty(
                (gate_width,), dtype=workspace.dtype, device=workspace.device
            )
            if gate_width != 0:
                # A 64-wide column tile keeps the runtime batch loop clear of
                # the backend unroll pass, which rejects 128/256/512-wide
                # tiles here.
                block_c = 64
                _lstm_cell_backward_bias_kernel[(triton.cdiv(gate_width, block_c),)](
                    grad_gates,
                    grad_bias,
                    rows,
                    gate_width,
                    IS_FP64=is_fp64,
                    BLOCK_C=block_c,
                    num_warps=4,
                )
        else:
            grad_bias = None

    return grad_gates, grad_cx, grad_bias


def _thnn_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    logger.debug("GEMS_KUNLUNXIN _THNN_FUSED_LSTM_CELL_BACKWARD")

    if torch.is_grad_enabled():
        raise RuntimeError(
            "_thnn_fused_lstm_cell_backward may only be called with grad mode disabled"
        )
    if grad_hy is None and grad_cy is None:
        return None, None, None, None, None

    _validate_inputs(grad_hy, grad_cy, cx, cy, workspace)
    if workspace.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError("fused LSTM backward only supports FP16/BF16/FP32/FP64")

    grad_gates, grad_cx, grad_bias = _compute_fused_lstm_cell_backward(
        grad_hy, grad_cy, cx, cy, workspace, has_bias
    )

    if not has_bias:
        return grad_gates, grad_gates, grad_cx, None, None
    return grad_gates, grad_gates, grad_cx, grad_bias, grad_bias
