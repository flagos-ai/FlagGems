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


"""Compiler-visible operation for quantile's accelerator implementation."""

import torch
from torch import Tensor

from flag_gems.ops.quantile import _DOUBLE_RANKS


@torch.library.custom_op("flag_gems_pt2::quantile_tensor", mutates_args=())
def quantile_tensor(
    inp: Tensor, q: Tensor, dim: int | None, keepdim: bool, interpolation: str
) -> Tensor:
    import flag_gems

    result = flag_gems.quantile(
        inp, q, dim=dim, keepdim=keepdim, interpolation=interpolation
    )
    if not q.ndim:
        return result.contiguous()
    return result.movedim(0, -1).contiguous().movedim(-1, 0)


@quantile_tensor.register_fake
def _quantile_meta(inp, q, dim, keepdim, interpolation):
    if dim is None:
        reduced = (1,) * inp.ndim if keepdim else ()
    elif inp.ndim:
        dim = dim % inp.ndim
        reduced = (
            tuple(1 if i == dim else n for i, n in enumerate(inp.shape))
            if keepdim
            else tuple(n for i, n in enumerate(inp.shape) if i != dim)
        )
    else:
        reduced = ()
    if q.ndim == 0:
        return inp.new_empty(reduced)
    return inp.new_empty((*reduced, q.shape[0])).movedim(-1, 0)


def _setup(ctx, inputs, output):
    inp, q, dim, keepdim, interpolation = inputs
    ctx.save_for_backward(inp, q)
    ctx.dim = dim
    ctx.interpolation = interpolation


def _backward(ctx, grad):
    inp, q = ctx.saved_tensors
    dim = ctx.dim
    if dim is None or not inp.ndim:
        rows = inp.reshape(1, -1)
    else:
        dim = dim % inp.ndim
        rows = inp.movedim(dim, -1)
    m = rows.shape[-1]
    sorted_v, order = rows.reshape(-1, m).sort(dim=-1)
    rank_type = torch.float64 if _DOUBLE_RANKS else inp.dtype
    rank = (
        (q.reshape(-1).to(rank_type) * (m - 1))
        .unsqueeze(0)
        .expand(sorted_v.shape[0], -1)
    )
    has_nan = sorted_v[:, -1:].isnan()
    rank = rank.masked_fill(has_nan, m - 1)
    mode = ctx.interpolation
    if mode in ("lower", "higher", "nearest"):
        if mode == "lower":
            rank = rank.floor()
        elif mode == "higher":
            rank = rank.ceil()
        else:
            below = rank.floor()
            fraction = rank - below
            above = (fraction > 0.5) | (
                (fraction == 0.5) & ((below.to(torch.int64) & 1) != 0)
            )
            rank = below + above.to(rank.dtype)
    lo = rank.floor().to(torch.int64)
    hi = rank.ceil().to(torch.int64)
    weight = (rank - lo).to(inp.dtype)
    if mode == "midpoint":
        weight = torch.full_like(weight, 0.5)
    g = grad.reshape(q.numel(), -1).transpose(0, 1)
    gx = None
    gq = None
    if ctx.needs_input_grad[0]:
        gx = torch.zeros_like(sorted_v).scatter_add(
            1, order.gather(1, lo), g * (1 - weight)
        )
        gx = gx.scatter_add(1, order.gather(1, hi), g * weight).reshape(rows.shape)
        if dim is not None and inp.ndim:
            gx = gx.movedim(-1, dim)
        else:
            gx = gx.reshape(inp.shape)
    if ctx.needs_input_grad[1] and mode == "linear":
        delta = sorted_v.gather(1, hi) - sorted_v.gather(1, lo)
        gq = (g * delta * (m - 1)).masked_fill(has_nan, 0).sum(0).reshape(q.shape)
    return gx, gq, None, None, None


quantile_tensor.register_autograd(_backward, setup_context=_setup)


def _is_tracing_tensor(inp):
    if type(inp) in (torch.Tensor, torch.nn.Parameter):
        return False
    from torch._subclasses.fake_tensor import is_fake
    from torch._subclasses.functional_tensor import FunctionalTensor

    return is_fake(inp) or isinstance(inp, FunctionalTensor)


def quantile_compiled(inp, q, dim, keepdim, interpolation):
    if not isinstance(q, torch.Tensor):
        if not 0 <= q <= 1:
            raise RuntimeError("quantile() q values must be in the range [0, 1]")
        q = torch.full((), q, dtype=inp.dtype, device=inp.device)
    return quantile_tensor(inp, q, dim, keepdim, interpolation)


def quantile_autograd(inp, q, dim=None, keepdim=False, interpolation="linear"):
    if (
        _is_tracing_tensor(inp)
        or (isinstance(q, torch.Tensor) and _is_tracing_tensor(q))
        or (
            torch.is_grad_enabled()
            and (inp.requires_grad or (isinstance(q, torch.Tensor) and q.requires_grad))
        )
    ):
        return quantile_compiled(inp, q, dim, keepdim, interpolation)

    import flag_gems

    return flag_gems.quantile(
        inp, q, dim=dim, keepdim=keepdim, interpolation=interpolation
    )
