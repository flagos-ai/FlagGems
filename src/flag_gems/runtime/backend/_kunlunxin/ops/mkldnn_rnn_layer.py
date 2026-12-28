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

"""Single-layer LSTM with separate input and recurrent projections.

Save gate values during training for the backward recurrence.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.lstm import _lstm_step_hh_kernel, _lstm_step_ih_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim

from .contiguous import contiguous
from .copy import copy_
from .linear import _fma_linear, _fused_linear, _use_fma_fp32
from .sum import sum_dim
from .to import to_copy

_tanh = tl_extra_shim.tanh
logger = logging.getLogger(__name__)

# Each projection tile spans batch rows and hidden columns.
_BLOCK_B = 8
_BLOCK_H_MIN = 16
_BLOCK_H_MAX = 32
_BLOCK_K = 64


def _ceil_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


@triton.jit
def _gate_value(Gi, Gh, Bi, Bh, off, col, HAS_BIAS: tl.constexpr):
    value = tl.load(Gi + off) + tl.load(Gh + off)
    if HAS_BIAS:
        value += tl.load(Bi + col) + tl.load(Bh + col)
    return value


@triton.jit
def _lstm_gates_kernel(
    Gi,
    Gh,
    Bi,
    Bh,
    HPrev,
    CPrev,
    HNext,
    CNext,
    Out,
    Cache,
    HHistory,
    n,
    hidden,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = lane < n
    idx = tl.minimum(lane, n - 1)
    col = idx % hidden
    off = (idx // hidden) * (4 * hidden) + col
    i = tl.sigmoid(_gate_value(Gi, Gh, Bi, Bh, off, col, HAS_BIAS))
    f = tl.sigmoid(_gate_value(Gi, Gh, Bi, Bh, off + hidden, col + hidden, HAS_BIAS))
    g = _tanh(_gate_value(Gi, Gh, Bi, Bh, off + 2 * hidden, col + 2 * hidden, HAS_BIAS))
    o = tl.sigmoid(
        _gate_value(Gi, Gh, Bi, Bh, off + 3 * hidden, col + 3 * hidden, HAS_BIAS)
    )
    prev = tl.load(CPrev + idx).to(tl.float32)
    c = f * prev + i * g
    tanh_c = _tanh(c)
    h = o * tanh_c
    tl.store(HNext + lane, h, mask)
    tl.store(CNext + lane, c, mask)
    tl.store(Out + lane, h, mask)
    if Cache is not None:
        tl.store(Cache + lane, i, mask)
        tl.store(Cache + n + lane, f, mask)
        tl.store(Cache + 2 * n + lane, g, mask)
        tl.store(Cache + 3 * n + lane, o, mask)
        tl.store(Cache + 4 * n + lane, prev, mask)
        tl.store(Cache + 5 * n + lane, tanh_c, mask)
    if HHistory is not None:
        tl.store(HHistory + lane, tl.load(HPrev + idx).to(tl.float32), mask)


@triton.jit
def _lstm_gates_backward_kernel(
    Cache,
    DY,
    DH,
    DC,
    DGates,
    DCPrev,
    n,
    hidden,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = lane < n
    idx = tl.minimum(lane, n - 1)
    i = tl.load(Cache + idx)
    f = tl.load(Cache + n + idx)
    g = tl.load(Cache + 2 * n + idx)
    o = tl.load(Cache + 3 * n + idx)
    prev = tl.load(Cache + 4 * n + idx)
    tanh_c = tl.load(Cache + 5 * n + idx)
    dh = tl.load(DY + idx).to(tl.float32) + tl.load(DH + idx).to(tl.float32)
    dc = tl.load(DC + idx).to(tl.float32) + dh * o * (1.0 - tanh_c * tanh_c)
    off = (lane // hidden) * (4 * hidden) + lane % hidden
    tl.store(DGates + off, dc * g * i * (1.0 - i), mask)
    tl.store(DGates + off + hidden, dc * prev * f * (1.0 - f), mask)
    tl.store(DGates + off + 2 * hidden, dc * i * (1.0 - g * g), mask)
    tl.store(DGates + off + 3 * hidden, dh * tanh_c * o * (1.0 - o), mask)
    tl.store(DCPrev + lane, dc * f, mask)


def _mkldnn_rnn_layer_forward(
    input,
    w_ih,
    w_hh,
    b_ih,
    b_hh,
    hx,
    cx,
    reverse,
    hidden_size,
    has_biases,
    cache,
    h_history,
):
    seq_len, batch_size, input_size = input.shape
    output = torch.empty(
        (seq_len, batch_size, hidden_size), dtype=input.dtype, device=input.device
    )
    if not output.numel():
        return output, copy_(torch.empty_like(hx), hx), copy_(torch.empty_like(cx), cx)

    # Ping-pong between private buffers. Never write to the initial states,
    # which may be the same tensor or the outputs of an earlier layer.
    h_work, c_work = hx, cx
    h_next, c_next = torch.empty_like(hx), torch.empty_like(cx)
    block_h = min(max(_ceil_power_of_2(hidden_size), _BLOCK_H_MIN), _BLOCK_H_MAX)
    grid = (triton.cdiv(batch_size, _BLOCK_B), triton.cdiv(hidden_size, block_h))
    n = batch_size * hidden_size
    gh = torch.empty(
        (batch_size, 4 * hidden_size), dtype=torch.float32, device=input.device
    )
    gi = torch.empty_like(gh) if input_size else torch.zeros_like(gh)

    with torch_device_fn.device(input.device):
        for step in range(seq_len):
            # reverse=True consumes the sequence back-to-front.
            seq_idx = seq_len - 1 - step if reverse else step
            if input_size != 0:
                _lstm_step_ih_kernel[grid](
                    input,
                    w_ih,
                    gi,
                    seq_idx,
                    input_size,
                    hidden_size,
                    batch_size,
                    input.stride(0),
                    input.stride(1),
                    input.stride(2),
                    w_ih.stride(0),
                    w_ih.stride(1),
                    gi.stride(0),
                    gi.stride(1),
                    BLOCK_B=_BLOCK_B,
                    BLOCK_H=block_h,
                    BLOCK_K=_BLOCK_K,
                )
            _lstm_step_hh_kernel[grid](
                h_work,
                w_hh,
                gh,
                hidden_size,
                batch_size,
                h_work.stride(0),
                h_work.stride(1),
                w_hh.stride(0),
                w_hh.stride(1),
                gh.stride(0),
                gh.stride(1),
                BLOCK_B=_BLOCK_B,
                BLOCK_H=block_h,
                BLOCK_K=_BLOCK_K,
            )
            _lstm_gates_kernel[(triton.cdiv(n, 256),)](
                gi,
                gh,
                b_ih,
                b_hh,
                h_work,
                c_work,
                h_next,
                c_next,
                output[seq_idx],
                cache[seq_idx] if cache is not None else None,
                h_history[seq_idx] if h_history is not None else None,
                n,
                hidden_size,
                HAS_BIAS=has_biases,
                BLOCK=256,
            )
            if step == 0 and seq_len > 1:
                h_work, c_work = torch.empty_like(hx), torch.empty_like(cx)
            h_work, h_next = h_next, h_work
            c_work, c_next = c_next, c_work
    return output, h_work, c_work


def _cast(x, dtype):
    return x if x.dtype == dtype else to_copy(x, dtype=dtype)


def _project(a, b):
    """FP32 a @ b, using the backend's small and tiled linear kernels."""
    m, k = a.shape
    n = b.shape[1]
    kernel = _fma_linear if _use_fma_fp32(m, n, k, a.dtype) else _fused_linear
    return kernel(a, b.t(), None)


class _MkldnnRnnLayerFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        hx,
        cx,
        reverse,
        hidden_size,
        has_biases,
        grad_enabled,
    ):
        input, w_ih, w_hh = contiguous(input), contiguous(w_ih), contiguous(w_hh)
        hx, cx = contiguous(hx), contiguous(cx)
        if has_biases:
            b_ih, b_hh = contiguous(b_ih), contiguous(b_hh)
        else:
            b_ih = b_hh = None

        # Keep one edge per argument, not one per distinct tensor. Autograd
        # sums partial derivatives for shared inputs exactly once.
        needs = list(ctx.needs_input_grad[:7])
        if not has_biases:
            needs[3] = needs[4] = False
        cache = h_history = None
        if grad_enabled and any(needs):
            t, b, _ = input.shape
            cache = torch.empty(
                (t, 6, b, hidden_size), dtype=torch.float32, device=input.device
            )
            if needs[2]:
                h_history = torch.empty(
                    (t, b, hidden_size), dtype=torch.float32, device=input.device
                )
        output, hy, cy = _mkldnn_rnn_layer_forward(
            input,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            hx,
            cx,
            reverse,
            hidden_size,
            has_biases,
            cache,
            h_history,
        )
        ctx.save_for_backward(input, w_ih, w_hh, cache, h_history)
        ctx.needs = needs
        ctx.reverse = reverse
        workspace = torch.empty(0, dtype=input.dtype, device=input.device)
        ctx.mark_non_differentiable(workspace)
        return output, hy, cy, workspace

    @staticmethod
    def backward(ctx, grad_output, grad_hy, grad_cy, grad_workspace):
        grads = [None] * len(ctx.needs_input_grad)
        needs = ctx.needs
        if not any(needs):
            return tuple(grads)
        x, w_ih, w_hh, cache, h_history = ctx.saved_tensors
        hidden = w_hh.shape[1]
        if not grad_output.numel():
            # The recurrence is the identity on (hx, cx) and independent of
            # the parameters. No empty reductions or zero-grid launches.
            if needs[0]:
                grads[0] = torch.zeros_like(x)
            if needs[1]:
                grads[1] = torch.zeros_like(w_ih)
            if needs[2]:
                grads[2] = torch.zeros_like(w_hh)
            for j in (3, 4):
                if needs[j]:
                    grads[j] = torch.zeros(4 * hidden, dtype=x.dtype, device=x.device)
            grads[5] = grad_hy if needs[5] else None
            grads[6] = grad_cy if needs[6] else None
        else:
            with torch_device_fn.device(x.device):
                _backward_steps(
                    grads,
                    needs,
                    ctx.reverse,
                    x,
                    w_ih,
                    w_hh,
                    cache,
                    h_history,
                    contiguous(grad_output),
                    contiguous(grad_hy),
                    contiguous(grad_cy),
                )
        return tuple(grads)


def _backward_steps(
    grads,
    needs,
    reverse,
    x,
    w_ih,
    w_hh,
    cache,
    h_history,
    dy,
    dh,
    dc,
):
    t, b, d = x.shape
    hidden = w_hh.shape[1]
    n = b * hidden
    dg = torch.empty((t, b, 4 * hidden), dtype=torch.float32, device=x.device)
    recurrent = _cast(w_hh, torch.float32)
    # Traverse in reverse recurrence order, but index all saved values and
    # gate derivatives by physical time. This also aligns the two dW GEMMs.
    for step in range(t):
        idx = step if reverse else t - 1 - step
        dc_prev = torch.empty((b, hidden), dtype=torch.float32, device=x.device)
        _lstm_gates_backward_kernel[(triton.cdiv(n, 256),)](
            cache[idx],
            dy[idx],
            dh,
            dc,
            dg[idx],
            dc_prev,
            n,
            hidden,
            BLOCK=256,
        )
        dc = dc_prev
        if step < t - 1 or needs[5]:
            dh = _project(dg[idx], recurrent)

    dg = dg.view(t * b, 4 * hidden)
    if needs[0]:
        if d:
            dx = _project(dg, _cast(w_ih, torch.float32))
            grads[0] = _cast(dx, x.dtype).view(x.shape)
        else:
            grads[0] = torch.empty_like(x)
    # The linear kernels expect a row-major left operand. Materialize the
    # gate transpose once for both parameter gradients.
    if (needs[1] and d) or needs[2]:
        dg_t = contiguous(dg.t())
    if needs[1]:
        if d:
            dw = _project(dg_t, _cast(x.view(t * b, d), torch.float32))
            grads[1] = _cast(dw, w_ih.dtype)
        else:
            grads[1] = torch.empty_like(w_ih)
    if needs[2]:
        grads[2] = _cast(_project(dg_t, h_history.view(t * b, hidden)), w_hh.dtype)
    if needs[3] or needs[4]:
        db = sum_dim(dg, dim=[0], dtype=x.dtype)
        grads[3] = db if needs[3] else None
        grads[4] = db if needs[4] else None
    if needs[5]:
        grads[5] = _cast(dh, x.dtype)
    if needs[6]:
        grads[6] = _cast(dc, x.dtype)


def mkldnn_rnn_layer(
    input,
    weight0,
    weight1,
    weight2,
    weight3,
    hx_,
    cx_,
    reverse,
    batch_sizes,
    mode,
    hidden_size,
    num_layers,
    has_biases,
    bidirectional,
    batch_first,
    train,
):
    """Single-layer unidirectional LSTM layer (oneDNN mkldnn_rnn_layer, mode=2).

    Mirrors ``torch.mkldnn_rnn_layer``: ``weight0/weight1`` are the input- and
    hidden-to-hidden weights ``(4H, input)`` / ``(4H, H)`` and ``weight2/weight3``
    the corresponding biases ``(4H,)``.  Returns ``(output, hy, cy, workspace)``;
    the oneDNN ``workspace`` is opaque and only consumed by the backward pass,
    so an empty placeholder is returned.  Multi-layer, bidirectional, packed
    (``batch_sizes``), ``batch_first`` and non-LSTM ``mode`` all raise
    ``NotImplementedError``.
    """
    logger.debug("GEMS_KUNLUNXIN MKLDNN_RNN_LAYER")

    if mode != 2:
        raise NotImplementedError(
            "GEMS_KUNLUNXIN MKLDNN_RNN_LAYER only supports LSTM (mode=2)"
        )
    if num_layers != 1 or bidirectional:
        raise NotImplementedError(
            "GEMS_KUNLUNXIN MKLDNN_RNN_LAYER only supports single-layer unidirectional"
        )
    if batch_first:
        raise NotImplementedError(
            "GEMS_KUNLUNXIN MKLDNN_RNN_LAYER only supports batch_first=False (T, N, *) layout"
        )
    if batch_sizes is not None and len(batch_sizes) > 0:
        raise NotImplementedError(
            "GEMS_KUNLUNXIN MKLDNN_RNN_LAYER does not support packed sequences (batch_sizes)"
        )

    # ``train`` does not change the forward result: a single-layer LSTM has no
    # dropout.
    del train

    return _MkldnnRnnLayerFunction.apply(
        input,
        weight0,
        weight1,
        weight2,
        weight3,
        hx_,
        cx_,
        reverse,
        hidden_size,
        has_biases,
        torch.is_grad_enabled(),
    )


__all__ = ["mkldnn_rnn_layer"]
