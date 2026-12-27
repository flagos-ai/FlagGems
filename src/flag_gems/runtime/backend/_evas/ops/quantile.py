"""EVAS F32 quantile with existing radix sort and flat interpolation ownership."""

import logging

import torch
import triton
import triton.language as tl
from torch import Tensor

from flag_gems.ops.quantile import quantile as _generic_quantile
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sort import sort as _sort

logger = logging.getLogger(__name__)
INTERPOLATION_METHOD = ["linear", "lower", "higher", "nearest", "midpoint"]


@triton.jit
def _quantile_lerp(lo, hi, weight):
    difference = hi - lo
    # Match PyTorch lerp's choice of endpoint, including infinities and zeros.
    from_lower = tl.fma(weight, difference, lo)
    from_upper = tl.fma(-(1.0 - weight), difference, hi)
    return tl.where(weight < 0.5, from_lower, from_upper)


@libentry()
@triton.jit
def _quantile_flat(
    inp,
    q,
    out,
    N: tl.constexpr,
    M: tl.constexpr,
    Q: tl.constexpr,
    interpolation: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = position < N * Q
    safe = tl.where(active, position, 0)
    row, quantile = safe // Q, safe % Q
    rank = tl.load(q + quantile, active, other=0).to(tl.float32) * (M - 1)
    lower = tl.floor(rank).to(tl.int32)
    upper = tl.ceil(rank).to(tl.int32)
    lo = tl.load(inp + row * M + lower, active, other=0)
    hi = tl.load(inp + row * M + upper, active, other=0)
    if interpolation == "linear":
        result = _quantile_lerp(lo, hi, rank - lower)
    elif interpolation == "lower":
        result = lo
    elif interpolation == "higher":
        result = hi
    elif interpolation == "nearest":
        fraction = rank - lower
        pick_upper = (fraction > 0.5) | ((fraction == 0.5) & ((lower & 1) != 0))
        result = tl.where(pick_upper, hi, lo)
    else:
        result = _quantile_lerp(lo, hi, tl.where(lower == upper, 0.0, 0.5))
    # A row containing NaN has NaN quantiles regardless of the selected rank.
    last = tl.load(inp + row * M + M - 1, active, other=0)
    result = tl.where(last != last, last, result)
    tl.store(out + position, result, active)


def quantile(
    inp, q, dim=None, keepdim=False, interpolation="linear", out=None
) -> Tensor:
    logger.debug("GEMS_EVAS QUANTILE")
    if inp.dtype != torch.float32:
        return _generic_quantile(
            inp, q, dim=dim, keepdim=keepdim, interpolation=interpolation, out=out
        )
    if out is not None:
        return quantile_out(
            inp, q, dim=dim, keepdim=keepdim, interpolation=interpolation, out=out
        )
    if not inp.numel():
        raise RuntimeError("quantile() input tensor must be non-empty")
    if inp.numel() > 1 << 24:
        raise RuntimeError("quantile() input tensor is too large")
    if interpolation not in INTERPOLATION_METHOD:
        raise RuntimeError(
            "quantile() interpolation must be one of linear, lower, higher, nearest or midpoint"
        )
    assert dim is None or isinstance(dim, int)
    assert isinstance(q, (float, Tensor))

    endpoint = q if isinstance(q, float) and q in (0.0, 1.0) else None

    original_shape = tuple(inp.shape)
    rank = max(inp.ndim, 1)
    if dim is None:
        result_shape = (1,) * inp.ndim if keepdim else ()
        inp = inp.ravel()
        dim = 0
    else:
        if not -rank <= dim < rank:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {dim})"
            )
        dim %= rank
        if inp.ndim:
            result_shape = (
                original_shape[:dim] + (1,) + original_shape[dim + 1 :]
                if keepdim
                else original_shape[:dim] + original_shape[dim + 1 :]
            )
        else:
            result_shape = ()
            inp = inp.reshape(1)

    scalar_q = isinstance(q, float) or q.ndim == 0
    if isinstance(q, Tensor):
        if q.ndim > 1:
            raise RuntimeError("quantile() q must be a scalar or 1D tensor")
        if q.dtype != inp.dtype:
            raise RuntimeError(
                "quantile() q tensor must be same dtype as the input tensor"
            )
        if q.device != inp.device:
            raise RuntimeError(
                "quantile() q tensor must be on the same device as the input tensor"
            )
    else:
        q = torch.tensor(q, device=inp.device, dtype=inp.dtype)
    Q = q.numel()
    q_ge_zero = torch.all(q >= 0.0)  # allow-torch-compute: dispatched via FlagGems
    q_le_one = torch.all(q <= 1.0)  # allow-torch-compute: dispatched via FlagGems
    if not (q_ge_zero and q_le_one):
        raise RuntimeError("quantile() q values must be in the range [0, 1]")
    if not scalar_q:
        result_shape = (Q,) + result_shape
    if not Q:
        return torch.empty(result_shape, dtype=inp.dtype, device=inp.device)

    # Finite endpoint queries retain the reduction fast path. Non-finite rows
    # need lerp's IEEE behavior even when the requested rank is an endpoint.
    if endpoint is not None:
        inp_finite = torch.isfinite(inp)  # allow-torch-compute: dispatched via FlagGems
        if torch.all(inp_finite):  # allow-torch-compute: dispatched via FlagGems
            reduce_fn = torch.amin if endpoint == 0.0 else torch.amax
            return reduce_fn(inp, dim=dim, keepdim=False).reshape(result_shape)

    if dim != inp.ndim - 1:
        inp = torch.movedim(inp, dim, -1).contiguous()
    else:
        inp = inp.contiguous()
    M = inp.size(-1)
    N = inp.numel() // M
    if N * Q > 2147483647:
        raise OverflowError("EVAS quantile output offsets exceed int32")
    output = torch.empty(inp.shape[:-1] + (Q,), dtype=inp.dtype, device=inp.device)
    sorted_vals, _ = _sort(inp, dim=-1)
    with torch_device_fn.device(inp.device):
        _quantile_flat[(triton.cdiv(output.numel(), 256),)](
            sorted_vals, q, output, N, M, Q, interpolation, 256
        )
    output = output.squeeze(-1) if scalar_q else output.movedim(-1, 0)
    return output.reshape(result_shape)


def quantile_out(
    inp, q, dim=None, keepdim=False, interpolation="linear", *, out
) -> Tensor:
    logger.debug("GEMS_EVAS QUANTILE_OUT")
    from torch._prims_common.wrappers import _maybe_resize_out

    if out.dtype != inp.dtype:
        raise RuntimeError(
            "quantile() out tensor must be same dtype as the input tensor"
        )
    if out.device != inp.device:
        raise RuntimeError(
            "quantile() out tensor must be on the same device as the input tensor"
        )
    result = quantile(inp, q, dim=dim, keepdim=keepdim, interpolation=interpolation)
    _maybe_resize_out(out, result.shape)
    out.copy_(result)
    return out
