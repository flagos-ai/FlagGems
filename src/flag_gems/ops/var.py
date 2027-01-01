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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["correction", "M", "N"])
def var_welford_kernel(
    X,
    Var,
    M,
    N,
    correction,
    BLOCK_N: tl.constexpr,
):
    # The backend grid limit can be smaller than the number of output rows.
    for row in range(ext.program_id(0), M, ext.num_programs(0)):
        row_x = X + row * N
        _sum = tl.zeros([BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(row_x + cols, mask, other=0.0).to(tl.float32)
            _sum += x
        mean = tl.sum(_sum) / N

        _acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(row_x + cols, mask, other=0.0).to(tl.float32)
            diff = tl.where(mask, x - mean, 0.0)
            _acc += diff * diff
        var = tl.sum(_acc) / (N - correction)
        tl.store(Var + row, var)


@libentry()
@triton.jit
def var_kernel_1(
    X,
    Acc,
    Average,
    Count,
    N,
    BLOCK_N: tl.constexpr,
):
    for block in range(ext.program_id(0), tl.cdiv(N, BLOCK_N), ext.num_programs(0)):
        offset = block * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offset < N
        x = tl.load(X + offset, mask, other=0.0).to(tl.float32)

        count = tl.sum(mask.to(tl.float32))
        average = tl.sum(x) / count
        diff = tl.where(mask, x - average, 0.0)
        acc = tl.sum(diff * diff)

        tl.store(Average + block, average)
        tl.store(Acc + block, acc)
        tl.store(Count + block, count)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("var_mean"))
@triton.jit(do_not_specialize=["correction"])
def var_kernel_2(
    Acc,
    Average,
    Count,
    Var,
    N,
    correction,
    BLOCK_NUM,
    BLOCK_N: tl.constexpr,
):
    # Bound the live partials even when the full reduction spans many blocks.
    # Ascend cannot fit a vector covering every block in its unified buffer.
    TILE: tl.constexpr = 1024 if BLOCK_N > 1024 else BLOCK_N
    cols = tl.arange(0, TILE)
    weighted_sum = tl.zeros([TILE], dtype=tl.float32)
    for start in range(0, BLOCK_NUM, TILE):
        offsets = start + cols
        mask = offsets < BLOCK_NUM
        average = tl.load(Average + offsets, mask, other=0.0).to(tl.float32)
        count = tl.load(Count + offsets, mask, other=0.0).to(tl.float32)
        weighted_sum += average * count
    mean = tl.sum(weighted_sum, axis=0) / N

    # Merge centered block sums using single-input reductions. The final
    # block can be shorter, so weight each squared offset by its count.
    partials = tl.zeros([TILE], dtype=tl.float32)
    for start in range(0, BLOCK_NUM, TILE):
        offsets = start + cols
        mask = offsets < BLOCK_NUM
        acc = tl.load(Acc + offsets, mask, other=0.0).to(tl.float32)
        average = tl.load(Average + offsets, mask, other=0.0).to(tl.float32)
        count = tl.load(Count + offsets, mask, other=0.0).to(tl.float32)
        delta = average - mean
        partials += acc + count * delta * delta
    nvar = tl.sum(partials, axis=0)

    var = nvar / (N - correction)
    tl.store(Var, var)


class VarFunction(torch.autograd.Function):
    """Autograd bridge for ``var``.

    ``_FULL_CONFIG`` overrides the device key of ``aten::var`` but leaves the
    Autograd key to ATen's ``VarBackward0``. Without a bridge the Triton
    ``var_backward`` kernel would never run, so the differentiable path is
    routed through this Function, whose ``backward`` calls
    ``flag_gems.ops.var_backward``.
    """

    @staticmethod
    def forward(ctx, x, dim, correction, keepdim):
        ctx.dim = dim
        ctx.correction = correction
        ctx.keepdim = keepdim
        ctx.save_for_backward(x)
        return _var_forward(x, dim, correction=correction, keepdim=keepdim)

    @staticmethod
    def backward(ctx, grad_output):
        from flag_gems.ops.var_backward import var_backward

        (x,) = ctx.saved_tensors
        correction = 1.0 if ctx.correction is None else ctx.correction
        return (
            var_backward(grad_output, x, ctx.dim, correction, ctx.keepdim),
            None,
            None,
            None,
        )


def var(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR")
    if torch.is_grad_enabled() and x.requires_grad:
        return VarFunction.apply(x, dim, correction, keepdim)
    return _var_forward(x, dim, correction=correction, keepdim=keepdim)


def var_default(x, unbiased: bool = True):
    """``aten::var(Tensor self, bool unbiased=True)`` — always a full reduction.

    The second positional argument is ``unbiased``, not ``dim``: the overload
    has no ``dim`` at all, so ``torch.ops.aten.var.default(x, False)`` reduces
    every dimension and ``unbiased=False`` means ``correction=0``. Routing it
    through the generic ``var`` wrapper instead would read ``False`` as
    ``dim=0`` and return a per-column variance.
    """
    logger.debug("GEMS VAR_DEFAULT")
    return var(x, dim=None, correction=0.0 if not unbiased else 1.0, keepdim=False)


def _var_forward(x, dim=None, *, correction=None, keepdim=False):
    if correction is None:
        correction = 1.0

    # ``dim`` arrives as an int from the ``var.dim`` overload and as a list
    # from ``var.correction``; normalise so the extent check below is uniform.
    if isinstance(dim, int):
        dim = [dim]

    max_programs = get_codegen_config().max_grid_size[0]
    if not dim or len(dim) == x.ndim:
        dim = list(range(x.ndim))
        shape = [1] * x.ndim
        N = x.numel()
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK_N = 1024
        BLOCK_NUM = triton.cdiv(N, BLOCK_N)
        acc = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        average = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        count = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)

        with torch_device_fn.device(x.device):
            grid = (min(BLOCK_NUM, max_programs),)
            var_kernel_1[grid](x, acc, average, count, N, BLOCK_N=BLOCK_N)
            var_kernel_2[(1,)](acc, average, count, var, N, correction, BLOCK_NUM)
    else:
        shape = list(x.shape)
        dim = [d % x.ndim for d in dim]
        x = dim_compress(x, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = x.numel() // N
        var = torch.empty(shape, dtype=x.dtype, device=x.device)

        BLOCK_N = 1024
        grid = (min(M, max_programs),)
        with torch_device_fn.device(x.device):
            var_welford_kernel[grid](x, var, M, N, correction, BLOCK_N=BLOCK_N)

    if not keepdim:
        var = var.squeeze(dim=dim)
    return var


def var_dim(
    x, dim=None, unbiased: bool = True, keepdim: bool = False, *, correction=None
):
    """``aten::var.dim(Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False)``.

    ``unbiased`` is positional here, unlike ``var.correction``'s keyword-only
    ``correction``, so ``torch.ops.aten.var.dim(x, [1], False, True)`` must work.
    The keyword ``correction`` is kept for the backend variants and for callers
    that predate this routing; it wins when supplied.
    """
    logger.debug("GEMS VAR_DIM")
    if correction is None:
        correction = 0.0 if not unbiased else 1.0
    return var(x, dim=dim, correction=correction, keepdim=keepdim)


def var_correction(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_CORRECTION")
    return var(x, dim=dim, correction=correction, keepdim=keepdim)


# Let the registrar drop the fallthrough for forward-only overrides installed
# after the dispatch configuration was built.
var_default.attaches_autograd = True
var_dim.attaches_autograd = True
var_correction.attaches_autograd = True
