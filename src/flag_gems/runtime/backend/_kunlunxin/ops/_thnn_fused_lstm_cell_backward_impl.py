import contextlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)


_tanh = tl_extra_shim.tanh

# Slack on both gate buffers so the bias reduce can run an unmasked 256-lane
# tile: it over-reads at most BLOCK - M elements past the last row and stores at
# most BLOCK - M past the last column.
_BIAS_PAD = 256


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
@triton.jit
def _bias_grad_kernel_pad(
    grad_gates_ptr,
    grad_biases_ptr,
    B: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Unmasked BLOCK-lane tile over a padded buffer pair: the caller leaves BLOCK
    # extra elements past the last gate row and past the last bias column, so the
    # row overhang and the wider store only touch that slack. Measured faster than
    # the masked tile once the batch chain is long; level with it below.
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for b in tl.static_range(0, B):
        acc += tl.load(grad_gates_ptr + b * M + offs)
    tl.store(grad_biases_ptr + offs, acc.to(grad_biases_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _bias_grad_col_kernel(
    grad_gates_ptr,
    grad_biases_ptr,
    B: tl.constexpr,
    M: tl.constexpr,
    BP: tl.constexpr,
):
    # One program per gate column: the batch loop becomes lane-parallel and the
    # whole-vector reduce replaces the serial row chain (cheaper while the
    # column count is small).
    col = tl.program_id(0)
    offs = tl.arange(0, BP)
    mask = offs < B
    acc = tl.load(grad_gates_ptr + offs * M + col, mask=mask, other=0.0)
    tl.store(grad_biases_ptr + col, tl.sum(acc).to(grad_biases_ptr.dtype.element_ty))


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

    if not grad_hy.is_contiguous():
        grad_hy = contiguous(grad_hy)
    if not grad_cy.is_contiguous():
        grad_cy = contiguous(grad_cy)
    if not cx.is_contiguous():
        cx = contiguous(cx)
    if not cy.is_contiguous():
        cy = contiguous(cy)
    if not workspace.is_contiguous():
        workspace = contiguous(workspace)

    N = batch_size * hidden_size
    bias_width = 4 * hidden_size
    # For batch_size == 1 the bias is just grad_input_gates row 0, so the
    # per-element backward and the bias copy share one launch (saves a launch).
    fuse_b1 = has_bias and batch_size == 1
    # fp32 masked loads skip the `other=0.0` fill (bit-identical outputs);
    # 16-bit keeps the zero fill, which is what the earlier validation covered.
    use_other = cx.dtype != torch.float32
    # The padded reduce only pays once the batch chain is long enough to dominate
    # the width penalty; at batch 8 the two measured within noise of each other
    # (and one shape regressed), so it is kept for batch 16 and up.
    use_pad = (
        has_bias
        and not fuse_b1
        and bias_width <= _BIAS_PAD
        and not (16 <= batch_size <= 64 and bias_width <= 16)
        and (batch_size >= 8 or (batch_size >= 4 and bias_width >= 32))
    )
    pad = _BIAS_PAD if use_pad else 0

    # The bias reduce reads `pad` elements past the last gate row and writes the
    # same amount past the last column, so both of its buffers are ours and carry
    # that slack. The returned tensors are views of the first B*4H / 4H.
    if pad:
        gates_buf = torch.empty(
            batch_size * bias_width + pad, device=cx.device, dtype=cx.dtype
        )
        grad_input_gates = gates_buf[: batch_size * bias_width].view(
            batch_size, bias_width
        )
    else:
        gates_buf = None
        grad_input_gates = torch.empty(
            (batch_size, bias_width), device=cx.device, dtype=cx.dtype
        )
    grad_cx = torch.empty((batch_size, hidden_size), device=cx.device, dtype=cx.dtype)
    if has_bias:
        if pad:
            bias_buf = torch.empty(bias_width + pad, device=cx.device, dtype=cx.dtype)
            grad_biases = bias_buf[:bias_width]
        else:
            bias_buf = None
            grad_biases = torch.empty((bias_width,), device=cx.device, dtype=cx.dtype)
    else:
        bias_buf = None
        grad_biases = torch.zeros(0, dtype=cx.dtype, device=cx.device)

    use_guard = torch_device_fn.current_device() != cx.device.index
    with torch_device_fn.device(cx.device) if use_guard else contextlib.nullcontext():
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
            elif 256 <= N <= 2048 and (N & (N - 1)) == 0:
                grid = (1,)
                _lstm_cell_bwd_kernel_exact[grid](
                    grad_hy,
                    grad_cy,
                    cx,
                    cy,
                    workspace,
                    grad_input_gates,
                    grad_cx,
                    hidden_size,
                    N,
                    num_warps=4,
                )
            else:
                # 256 lanes covers every small shape this op sees; the wider
                # 512-lane tile only added idle lanes and measured slower.
                BLOCK = 128 if N < 16 else 256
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
                    num_warps=4 if BLOCK == 128 else 2,
                )
        # batch_size == 0 still needs grad_biases filled (ATen returns zeros);
        # both bias kernels reduce an empty batch to a zero accumulator.
        if has_bias and not fuse_b1:
            if use_pad:
                # One unmasked 256-lane program: the batch rows fold as a burst
                # of DMAs, and the pad slack absorbs both overhangs.
                _bias_grad_kernel_pad[(1,)](
                    grad_input_gates,
                    grad_biases,
                    batch_size,
                    bias_width,
                    _BIAS_PAD,
                    num_warps=4,
                )
            elif 16 <= batch_size <= 64 and bias_width <= 16:
                # Small gate width with a full batch: one program per column
                # turns the batch chain into a lane-parallel reduce.
                BP = max(16, 1 << (batch_size - 1).bit_length())
                _bias_grad_col_kernel[(bias_width,)](
                    grad_input_gates,
                    grad_biases,
                    batch_size,
                    bias_width,
                    BP,
                    num_warps=1,
                )
            elif bias_width == 256 or (bias_width == 128 and 16 <= batch_size <= 64):
                # Unmasked reduction is cheaper once the bias row is wide enough
                # to amortise the narrower tile.
                grid = (1,)
                _bias_grad_kernel_exact[grid](
                    grad_input_gates,
                    grad_biases,
                    batch_size,
                    bias_width,
                    num_warps=4,
                )
            else:
                # One 256-column program covers every narrow bias width this op
                # sees; the wider masked tile only added empty lanes.
                BLOCK_M = 256
                grid = (triton.cdiv(bias_width, BLOCK_M),)
                _bias_grad_kernel[grid](
                    grad_input_gates,
                    grad_biases,
                    batch_size,
                    bias_width,
                    BLOCK_M,
                    use_other,
                    num_warps=2,
                )

    return grad_input_gates, grad_cx, grad_biases
