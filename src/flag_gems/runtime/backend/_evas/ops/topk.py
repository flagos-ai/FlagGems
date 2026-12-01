"""EVAS topk via ``ev.topk`` (linalg/visa), not Triton radix sort."""

from __future__ import annotations

import logging
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import evas as ev

from flag_gems.ops.topk import HAS_TLE, _get_topk_radix_tle_config  # noqa: F401
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

_MAX_TOPK_N = 32768


def pad_k(n, k):
    if k > n:
        raise RuntimeError(f"selected index k out of range: k={k} n={n}")
    k_pad = triton.next_power_of_2(k)
    block = min(triton.next_power_of_2(n), _MAX_TOPK_N)
    if block < k_pad:
        raise NotImplementedError(
            f"evas topk: k={k} needs BLOCK>={k_pad} > {_MAX_TOPK_N}"
        )
    n_chunks = triton.cdiv(n, block)
    if n_chunks > 1 and 2 * k_pad > _MAX_TOPK_N:
        raise NotImplementedError(
            f"evas topk: merging two chunks needs 2*{k_pad} > {_MAX_TOPK_N} on chip"
        )
    return block, k_pad, n_chunks


@libentry()
@triton.jit
def topk_kernel(
    x_ptr,
    vals_ptr,
    idx_ptr,
    starts_ptr,
    ends_ptr,
    stride0,
    stride1,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    LARGEST: tl.constexpr,
    WRITE_VALS: tl.constexpr,
    WINDOWED: tl.constexpr,
):
    pid = ext.program_id(0)
    pad = float("-inf") if LARGEST else float("inf")
    if WINDOWED:
        start = tl.load(starts_ptr + pid)
        end = tl.load(ends_ptr + pid)
    else:
        start = 0
        end = N

    for c in tl.static_range(NUM_CHUNKS):
        off = c * BLOCK
        o = off + tl.arange(0, BLOCK)
        x = tl.load(
            x_ptr + pid * stride0 + o * stride1,
            mask=(o < N) & (o >= start) & (o < end),
            other=pad,
        )
        # Indexed EVAS TopK supports FP32 values; FP16/BF16 promotion is exact.
        if x.dtype == tl.bfloat16 or x.dtype == tl.float16:
            x = x.to(tl.float32)
        if not LARGEST:
            x = -x
        v, i = ev.topk(x, k=K_PAD, axis=0, largest=True)
        i = (i + off).to(tl.int32)
        if c == 0:
            vals, idxs = v, i
        else:
            # 2*K_PAD candidates on chip; interleave keeps value/index paired
            cand_v = tl.interleave(vals, v)
            cand_i = tl.interleave(idxs, i)
            vals, pick = ev.topk(cand_v, k=K_PAD, axis=0, largest=True)
            idxs = tl.gather(cand_i, pick, 0)

    k = tl.arange(0, K_PAD)
    m = k < K
    if WRITE_VALS:
        if not LARGEST:
            vals = -vals
        tl.store(vals_ptr + pid * K + k, vals.to(vals_ptr.dtype.element_ty), mask=m)
    tl.store(idx_ptr + pid * K + k, (idxs - start).to(tl.int32), mask=m)


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS EVAS TOPK (ev.topk)")
    if dim < 0:
        dim = dim + x.ndim
    assert dim == x.ndim - 1, "Currently only support topk in last dimension"

    if k == 0:
        out_shape = list(x.shape[:-1]) + [0]
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    n = x.shape[dim]
    batch = math.prod(x.shape) // n
    out_shape = x.shape[:-1] + (k,)
    y_vals = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    y_idx = torch.empty(out_shape, device=x.device, dtype=torch.int32)

    block, k_pad, n_chunks = pad_k(n, k)

    x_2d = x.reshape(batch, n).contiguous()
    y_vals_2d = y_vals.reshape(batch, k)
    y_idx_2d = y_idx.reshape(batch, k)

    with torch_device_fn.device(x.device):
        topk_kernel[(batch,)](
            x_2d,
            y_vals_2d,
            y_idx_2d,
            None,
            None,
            n,
            1,
            N=n,
            K=k,
            K_PAD=k_pad,
            BLOCK=block,
            NUM_CHUNKS=n_chunks,
            LARGEST=largest,
            WRITE_VALS=True,
            WINDOWED=False,
        )
    return y_vals, y_idx.to(torch.int64)
