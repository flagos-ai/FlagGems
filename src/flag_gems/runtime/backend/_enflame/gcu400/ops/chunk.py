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
"""Forward of ``torch.chunk``, plus the autograd node that owns its backward.

``chunk`` is a pure view op: ATen implements it as
``split(self, ceil(dim_size / chunks), dim)``, which decomposes into
``narrow`` calls and is registered as ``CompositeImplicitAutograd``. There is
no ``aten::chunk_backward`` schema -- the gradient is produced by the
``SplitBackward`` node, which concatenates the per-chunk gradients.

Wrapping the forward in an ``autograd.Function`` is what makes the Triton
backward in ``gcu400.ops.chunk_backward`` reachable: without a wrapper, a
device-key ``chunk`` override would be an opaque view factory with no autograd
formula attached, and the engine would raise "the derivative for 'chunk' is
not implemented". ``chunk_backward`` therefore has no dispatch entry of its
own; it is reached only through ``ChunkFunction.backward``.

Only the ``Autograd`` key is overridden -- the device key falls through to
ATen's composite implementation, so the eager (no-grad) path still returns
real ``narrow`` views of the input, aliasing its storage exactly as
``torch.chunk`` does.
"""

import logging

import torch

from .chunk_backward import prepare_backward, run_backward

logger = logging.getLogger(__name__)


def _chunk_offsets(dim_size, chunks):
    """``(start, length)`` for each chunk, matching ATen's split arithmetic.

    ATen splits into ``ceil(dim_size / chunks)``-sized pieces, which can yield
    *more* than ``chunks`` outputs when the size does not divide evenly, and
    stops when the tensor is exhausted -- so the last piece may be short and
    trailing empty chunks never appear.
    """
    if chunks <= 0:
        raise RuntimeError(
            f"chunk expects `chunks` to be greater than 0, got: {chunks}"
        )
    if dim_size == 0:
        # An empty dimension still produces ``chunks`` empty pieces.
        return [(0, 0)] * chunks
    step = -(-dim_size // chunks)  # ceil, without importing math
    offsets = []
    start = 0
    while start < dim_size:
        offsets.append((start, min(step, dim_size - start)))
        start += step
    return offsets


def chunk_view(inp, chunks, dim=0):
    """The chunk views themselves: no autograd, no allocation."""
    nd = inp.dim()
    dim = dim if dim >= 0 else dim + nd
    return [
        inp.narrow(dim, start, length)
        for start, length in _chunk_offsets(inp.shape[dim], chunks)
    ]


class ChunkFunction(torch.autograd.Function):
    """Autograd node for ``chunk``.

    The forward delegates to :func:`chunk_view`, so the outputs stay views of
    the input. The backward is a concatenation of the per-chunk gradients and
    runs the Triton kernel in ``chunk_backward``. ATen has no
    ``aten::chunk_backward`` schema, so that kernel is not registered with the
    dispatcher -- this node is its only entry point.

    ``forward`` must hand back views of the *detached* input. A Function's
    outputs may not be differentiable views of its input, so re-wrapping the
    live tensor makes PyTorch raise "Attempted to make a tensor into a
    differentiable view"; detaching first keeps the storage alias (the pieces
    still point into the input buffer) while this node owns the gradient.
    """

    @staticmethod
    def forward(ctx, inp, chunks, dim):
        ctx.dim = dim
        ctx.chunks = chunks
        ctx.inp_shape = tuple(inp.shape)
        nd = inp.dim()
        d = dim if dim >= 0 else dim + nd
        ctx.sizes = [length for _, length in _chunk_offsets(ctx.inp_shape[d], chunks)]
        ctx.cfg = prepare_backward(ctx.inp_shape, dim, ctx.sizes, inp.dtype)
        return tuple(chunk_view(inp.detach(), chunks, dim))

    @staticmethod
    def backward(ctx, *grads):
        if all(g is not None for g in grads):
            return run_backward(ctx.cfg, grads), None, None
        # An unused chunk arrives as ``None``. Its slice of the gradient is
        # genuinely zero, so materialise that instead of dropping the entry --
        # the offsets of the remaining chunks depend on the full size list.
        nd = len(ctx.inp_shape)
        dim = ctx.dim if ctx.dim >= 0 else ctx.dim + nd
        reference = next((g for g in grads if g is not None), None)
        filled = []
        for grad, length in zip(grads, ctx.sizes):
            if grad is None:
                shape = list(ctx.inp_shape)
                shape[dim] = length
                grad = torch.zeros(
                    shape, dtype=reference.dtype, device=reference.device
                )
            filled.append(grad)
        return run_backward(ctx.cfg, filled), None, None


def chunk(inp, chunks, dim=0):
    """Split ``inp`` into ``chunks`` pieces along ``dim``, as ``torch.chunk``."""
    logger.debug("GEMS_ENFLAME_GCU400 CHUNK")
    if torch.is_grad_enabled() and inp.requires_grad:
        return ChunkFunction.apply(inp, chunks, dim)
    return tuple(chunk_view(inp, chunks, dim))
