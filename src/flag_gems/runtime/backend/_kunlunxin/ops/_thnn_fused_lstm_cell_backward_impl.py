import contextlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)


_tanh = tl_extra_shim.tanh


@triton.jit
def _masked_load(ptr, mask, USE_OTHER: tl.constexpr):
    if USE_OTHER:
        return tl.load(ptr, mask=mask, other=0.0)
    else:
        return tl.load(ptr, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _lstm_cell_bwd_kernel(
    grad_hy_ptr,
    grad_cy_ptr,
    cx_ptr,
    cy_ptr,
    workspace_ptr,
    grad_gates_ptr,
    grad_cx_ptr,
    N,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_OTHER: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    b = offs // H
    h = offs % H
    ws_row = b * (4 * H)

    i_gate = _masked_load(workspace_ptr + ws_row + h, mask, USE_OTHER).to(tl.float32)
    f_gate = _masked_load(workspace_ptr + ws_row + H + h, mask, USE_OTHER).to(
        tl.float32
    )
    g_gate = _masked_load(workspace_ptr + ws_row + 2 * H + h, mask, USE_OTHER).to(
        tl.float32
    )
    o_gate = _masked_load(workspace_ptr + ws_row + 3 * H + h, mask, USE_OTHER).to(
        tl.float32
    )
    ghy = _masked_load(grad_hy_ptr + offs, mask, USE_OTHER).to(tl.float32)
    gcy = _masked_load(grad_cy_ptr + offs, mask, USE_OTHER).to(tl.float32)
    cxv = _masked_load(cx_ptr + offs, mask, USE_OTHER).to(tl.float32)
    cyv = _masked_load(cy_ptr + offs, mask, USE_OTHER).to(tl.float32)

    tanh_cy = _tanh(cyv)
    d_cy = ghy * o_gate * (1.0 - tanh_cy * tanh_cy) + gcy

    grad_i = d_cy * g_gate * i_gate * (1.0 - i_gate)
    grad_f = d_cy * cxv * f_gate * (1.0 - f_gate)
    grad_g = d_cy * i_gate * (1.0 - g_gate * g_gate)
    grad_o = ghy * tanh_cy * o_gate * (1.0 - o_gate)
    grad_cx = d_cy * f_gate

    out_row = b * (4 * H)
    ty = grad_gates_ptr.dtype.element_ty
    tl.store(grad_gates_ptr + out_row + h, grad_i.to(ty), mask=mask)
    tl.store(grad_gates_ptr + out_row + H + h, grad_f.to(ty), mask=mask)
    tl.store(grad_gates_ptr + out_row + 2 * H + h, grad_g.to(ty), mask=mask)
    tl.store(grad_gates_ptr + out_row + 3 * H + h, grad_o.to(ty), mask=mask)
    tl.store(grad_cx_ptr + offs, grad_cx.to(grad_cx_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def _lstm_cell_bwd_kernel_exact(
    grad_hy_ptr,
    grad_cy_ptr,
    cx_ptr,
    cy_ptr,
    workspace_ptr,
    grad_gates_ptr,
    grad_cx_ptr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    b = offs // H
    h = offs % H
    ws_row = b * (4 * H)

    i_gate = tl.load(workspace_ptr + ws_row + h).to(tl.float32)
    f_gate = tl.load(workspace_ptr + ws_row + H + h).to(tl.float32)
    g_gate = tl.load(workspace_ptr + ws_row + 2 * H + h).to(tl.float32)
    o_gate = tl.load(workspace_ptr + ws_row + 3 * H + h).to(tl.float32)
    ghy = tl.load(grad_hy_ptr + offs).to(tl.float32)
    gcy = tl.load(grad_cy_ptr + offs).to(tl.float32)
    cxv = tl.load(cx_ptr + offs).to(tl.float32)
    cyv = tl.load(cy_ptr + offs).to(tl.float32)

    tanh_cy = _tanh(cyv)
    d_cy = ghy * o_gate * (1.0 - tanh_cy * tanh_cy) + gcy

    grad_i = d_cy * g_gate * i_gate * (1.0 - i_gate)
    grad_f = d_cy * cxv * f_gate * (1.0 - f_gate)
    grad_g = d_cy * i_gate * (1.0 - g_gate * g_gate)
    grad_o = ghy * tanh_cy * o_gate * (1.0 - o_gate)
    grad_cx = d_cy * f_gate

    out_row = b * (4 * H)
    ty = grad_gates_ptr.dtype.element_ty
    tl.store(grad_gates_ptr + out_row + h, grad_i.to(ty))
    tl.store(grad_gates_ptr + out_row + H + h, grad_f.to(ty))
    tl.store(grad_gates_ptr + out_row + 2 * H + h, grad_g.to(ty))
    tl.store(grad_gates_ptr + out_row + 3 * H + h, grad_o.to(ty))
    tl.store(grad_cx_ptr + offs, grad_cx.to(grad_cx_ptr.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["M"])
def _bias_grad_kernel(
    grad_gates_ptr,
    grad_biases_ptr,
    B: tl.constexpr,
    M,
    BLOCK_M: tl.constexpr,
    USE_OTHER: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for b in tl.static_range(B):
        acc += _masked_load(grad_gates_ptr + b * M + offs, m_mask, USE_OTHER)
    tl.store(
        grad_biases_ptr + offs,
        acc.to(grad_biases_ptr.dtype.element_ty),
        mask=m_mask,
    )


@libentry()
@triton.jit
def _bias_grad_kernel_exact(
    grad_gates_ptr,
    grad_biases_ptr,
    B: tl.constexpr,
    M: tl.constexpr,
):
    offs = tl.arange(0, M)
    acc = tl.zeros((M,), dtype=tl.float32)
    for b in tl.static_range(B):
        acc += tl.load(grad_gates_ptr + b * M + offs)
    tl.store(grad_biases_ptr + offs, acc.to(grad_biases_ptr.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["N"])
def _lstm_cell_bwd_b1_kernel(
    grad_hy_ptr,
    grad_cy_ptr,
    cx_ptr,
    cy_ptr,
    workspace_ptr,
    grad_gates_ptr,
    grad_cx_ptr,
    grad_biases_ptr,
    N,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_OTHER: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    h = offs

    i_gate = _masked_load(workspace_ptr + h, mask, USE_OTHER).to(tl.float32)
    f_gate = _masked_load(workspace_ptr + H + h, mask, USE_OTHER).to(tl.float32)
    g_gate = _masked_load(workspace_ptr + 2 * H + h, mask, USE_OTHER).to(tl.float32)
    o_gate = _masked_load(workspace_ptr + 3 * H + h, mask, USE_OTHER).to(tl.float32)
    ghy = _masked_load(grad_hy_ptr + offs, mask, USE_OTHER).to(tl.float32)
    gcy = _masked_load(grad_cy_ptr + offs, mask, USE_OTHER).to(tl.float32)
    cxv = _masked_load(cx_ptr + offs, mask, USE_OTHER).to(tl.float32)
    cyv = _masked_load(cy_ptr + offs, mask, USE_OTHER).to(tl.float32)

    tanh_cy = _tanh(cyv)
    d_cy = ghy * o_gate * (1.0 - tanh_cy * tanh_cy) + gcy

    grad_i = d_cy * g_gate * i_gate * (1.0 - i_gate)
    grad_f = d_cy * cxv * f_gate * (1.0 - f_gate)
    grad_g = d_cy * i_gate * (1.0 - g_gate * g_gate)
    grad_o = ghy * tanh_cy * o_gate * (1.0 - o_gate)
    grad_cx = d_cy * f_gate

    ty = grad_gates_ptr.dtype.element_ty
    tl.store(grad_gates_ptr + h, grad_i.to(ty), mask=mask)
    tl.store(grad_gates_ptr + H + h, grad_f.to(ty), mask=mask)
    tl.store(grad_gates_ptr + 2 * H + h, grad_g.to(ty), mask=mask)
    tl.store(grad_gates_ptr + 3 * H + h, grad_o.to(ty), mask=mask)
    tl.store(grad_cx_ptr + offs, grad_cx.to(grad_cx_ptr.dtype.element_ty), mask=mask)

    # batch_size == 1: grad_biases == grad_input_gates row 0 (no reduction needed)
    tyb = grad_biases_ptr.dtype.element_ty
    tl.store(grad_biases_ptr + h, grad_i.to(tyb), mask=mask)
    tl.store(grad_biases_ptr + H + h, grad_f.to(tyb), mask=mask)
    tl.store(grad_biases_ptr + 2 * H + h, grad_g.to(tyb), mask=mask)
    tl.store(grad_biases_ptr + 3 * H + h, grad_o.to(tyb), mask=mask)


def _thnn_fused_lstm_cell_backward_impl(
    grad_hy: torch.Tensor,
    grad_cy: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    workspace: torch.Tensor,
    has_bias: bool,
):
    logger.debug("GEMS_KUNLUNXIN _THNN_FUSED_LSTM_CELL_BACKWARD_IMPL")

    batch_size, hidden_size = cx.shape

    grad_hy = grad_hy.contiguous()
    grad_cy = grad_cy.contiguous()
    cx = cx.contiguous()
    cy = cy.contiguous()
    workspace = workspace.contiguous()

    grad_input_gates = torch.empty(
        (batch_size, 4 * hidden_size), device=cx.device, dtype=cx.dtype
    )
    grad_cx = torch.empty((batch_size, hidden_size), device=cx.device, dtype=cx.dtype)
    if has_bias:
        grad_biases = torch.empty((4 * hidden_size,), device=cx.device, dtype=cx.dtype)
    else:
        grad_biases = torch.zeros(0, dtype=cx.dtype, device=cx.device)

    N = batch_size * hidden_size
    use_guard = torch_device_fn.current_device() != cx.device.index
    with torch_device_fn.device(cx.device) if use_guard else contextlib.nullcontext():
        # For batch_size == 1 the bias is just grad_input_gates row 0, so fuse the
        # per-element backward and the bias copy into a single launch (saves a launch).
        fuse_b1 = has_bias and batch_size == 1
        # fp32 masked loads skip the `other=0.0` fill (bit-identical outputs) and
        # use the 1024-lane tile; 16-bit keeps the zero fill and the 256-lane tile,
        # which is what the earlier validation covered.
        is_fp32 = cx.dtype == torch.float32
        use_other = not is_fp32
        if N > 0:
            if fuse_b1:
                # A 256-lane masked tile measured cheaper than 512 on this backend.
                BLOCK = 256
                grid = (triton.cdiv(N, BLOCK),)
                _lstm_cell_bwd_b1_kernel[grid](
                    grad_hy,
                    grad_cy,
                    cx,
                    cy,
                    workspace,
                    grad_input_gates,
                    grad_cx,
                    grad_biases,
                    N,
                    hidden_size,
                    BLOCK,
                    use_other,
                    num_warps=4,
                )
            else:
                # A 1024-lane masked tile is the cheapest across every benchmark
                # shape on this backend once the masked loads drop the `other=0.0`
                # fill (measured 6.3-6.7us vs 7.1-7.3us for the unmasked exact tile).
                BLOCK = 1024 if is_fp32 else 256
                grid = (triton.cdiv(N, BLOCK),)
                _lstm_cell_bwd_kernel[grid](
                    grad_hy,
                    grad_cy,
                    cx,
                    cy,
                    workspace,
                    grad_input_gates,
                    grad_cx,
                    N,
                    hidden_size,
                    BLOCK,
                    use_other,
                    num_warps=4,
                )
        # batch_size == 0 still needs grad_biases filled (ATen returns zeros);
        # the bias kernel reduces an empty batch to a zero accumulator.
        if has_bias and not fuse_b1:
            # One 256-column masked program (no `other=0.0` fill) is fastest for
            # every (B, 4H) pair on this backend.
            BLOCK_M = 256
            grid = (triton.cdiv(4 * hidden_size, BLOCK_M),)
            _bias_grad_kernel[grid](
                grad_input_gates,
                grad_biases,
                batch_size,
                4 * hidden_size,
                BLOCK_M,
                use_other,
                num_warps=4,
            )

    return grad_input_gates, grad_cx, grad_biases
