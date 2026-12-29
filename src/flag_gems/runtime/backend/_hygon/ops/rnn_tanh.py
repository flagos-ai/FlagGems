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

from flag_gems.ops.rnn_tanh import RnnTanhDataFunction, _packed_layout
from flag_gems.ops.rnn_tanh import rnn_tanh_data as _generic_tanh_data
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _packed_input(X, WI, BI, BH, PROJ, ROWS, D: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.zeros((BLOCK, 32), tl.float32)
    for k in range(0, D, 32):
        j = k + tl.arange(0, 32)
        x = tl.load(X + r[:, None] * D + j[None, :], r[:, None] < ROWS, other=0.0)
        w = tl.load(WI + h[:, None] * D + j[None, :])
        acc = tl.dot(x, tl.trans(w), acc=acc, input_precision="ieee")
    bias = tl.load(BI + h).to(tl.float32) + tl.load(BH + h).to(tl.float32)
    tl.store(PROJ + r[:, None] * D + h[None, :], acc + bias[None, :], r[:, None] < ROWS)


@libentry()
@triton.jit
def _packed_recurrence(
    PROJ, WH, HX, SIZES, OUT, PREV, HY, BATCH, STEPS, D: tl.constexpr
):
    # A tile owns the same sequence rows for the whole recurrence. When
    # a sequence finishes, its last hidden state stays live until the store.
    b = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, D)
    w = tl.load(WH + j[:, None] * D + j[None, :])
    base = b[:, None] * D + j[None, :]
    state = tl.load(HX + base, b[:, None] < BATCH, other=0.0)
    offset = 0
    for step in range(STEPS):
        active = tl.load(SIZES + step).to(tl.int32)
        idx = offset * D + base
        mask = b[:, None] < active
        x = tl.load(PROJ + idx, mask, other=0.0)
        tl.store(PREV + idx, state, mask)
        logits = tl.dot(state, tl.trans(w), acc=x, input_precision="ieee")
        next_state = tl_extra_shim.tanh(logits).to(OUT.dtype.element_ty)
        state = tl.where(mask, next_state, state)
        tl.store(OUT + idx, state, mask)
        offset += active
    tl.store(HY + base, state, b[:, None] < BATCH)


class _PackedTanh(RnnTanhDataFunction):
    """Reuse the generic packed backward with its saved row and state layout."""

    @staticmethod
    def forward(
        ctx,
        data,
        batch_sizes,
        hx,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        *params,
    ):
        sizes, offsets = _packed_layout(batch_sizes, data.shape[0])
        if hx.shape[1] != sizes[0]:
            raise RuntimeError(
                "rnn_tanh.data: hidden batch size must match batch_sizes[0]"
            )
        rows, d = data.shape
        wi, wh, bi, bh = params
        output = torch.empty_like(data)
        prev = torch.empty_like(data)
        hidden = torch.empty_like(hx)
        proj = torch.empty(data.shape, device=data.device, dtype=torch.float32)
        active = batch_sizes.to(device=data.device, non_blocking=True)
        _packed_input[(triton.cdiv(rows, 32), d // 32)](
            data,
            wi,
            bi,
            bh,
            proj,
            rows,
            d,
            32,
            num_warps=2,
            num_stages=1,
        )
        _packed_recurrence[(triton.cdiv(sizes[0], 16),)](
            proj,
            wh,
            hx,
            active,
            output,
            prev,
            hidden,
            sizes[0],
            len(sizes),
            d,
            num_warps=4 if d < 128 else 8,
            num_stages=1,
        )
        ctx.save_for_backward(data, hx, *params, output, prev)
        ctx.param_count = len(params)
        ctx.num_layers = ctx.directions = 1
        ctx.batch_sizes_host, ctx.row_offsets = sizes, offsets
        ctx.has_biases, ctx.dropout, ctx.train, ctx.bidirectional = (
            has_biases,
            dropout,
            train,
            bidirectional,
        )
        ctx.dropout_seed = ctx.dropout_offset = 0
        return output, hidden


def rnn_tanh_data(
    data, batch_sizes, hx, params, has_biases, num_layers, dropout, train, bidirectional
):
    params = tuple(params)
    if (
        data.ndim == 2
        and data.shape[1] in (32, 64, 128)
        and num_layers == 1
        and not bidirectional
        and has_biases
        and len(params) == 4
        and dropout == 0.0
        and hx.ndim == 3
        and hx.shape[0] == 1
        and hx.shape[2] == data.shape[1]
        and batch_sizes.device.type == "cpu"
        and batch_sizes.ndim == 1
        and batch_sizes.dtype == torch.long
        and batch_sizes.is_contiguous()
        and data.numel() < 2**31
        and data.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and all(
            t.is_contiguous() and t.device == data.device and t.dtype == data.dtype
            for t in (data, hx, *params)
        )
        and all(w.shape == (data.shape[1], data.shape[1]) for w in params[:2])
        and all(b.shape == (data.shape[1],) for b in params[2:])
    ):
        logger.debug("GEMS_HYGON RNN_TANH_DATA")
        with torch_device_fn.device(data.device):
            return _PackedTanh.apply(
                data,
                batch_sizes,
                hx,
                has_biases,
                num_layers,
                dropout,
                train,
                bidirectional,
                *params,
            )
    return _generic_tanh_data(
        data,
        batch_sizes,
        hx,
        params,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
    )
