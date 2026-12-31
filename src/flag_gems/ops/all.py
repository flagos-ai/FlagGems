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
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    compress_dims,
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)

logger = logging.getLogger(__name__)

# torch.all: Tests if all elements in input evaluate to True. If the dtype of input
#            is not BOOL, then test if all elements in input evaluate to non-zero value
# In triton function, test if all elements in input evaluate to non-zero value is ok.


@triton.jit
def reduce_all(a, b):
    return a and b


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def all_kernel_dim(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of inp it should compute.
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inp = inp + rows * N
    out = out + rows
    row_mask = rows < M

    _all = tl.full([BLOCK_M, BLOCK_N], value=1, dtype=tl.int1)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(inp + cols, mask, other=1.0)
        _all = _all and (a != 0)
    all = tl.reduce(_all, axis=1, combine_fn=reduce_all)
    tl.store(out, all[:, None], row_mask)


@libentry()
@triton.jit
def all_kernel_1(
    inp,
    mid,
    n_elements,
    mid_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < n_elements
    inp_val = tl.load(inp_ptrs, mask=mask, other=1.0)
    all_val = tl.reduce(inp_val != 0, axis=0, combine_fn=reduce_all)
    mid_ptr = mid + pid
    tl.store(mid_ptr, all_val)


@libentry()
@triton.jit
def all_kernel_2(mid, out, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < MID_SIZE
    mid_val = tl.load(mid_ptrs, mask=mask, other=1).to(tl.int1)
    all_val = tl.reduce(mid_val, axis=0, combine_fn=reduce_all)
    tl.store(out, all_val)


# (device, numel, input dtype, output dtype) -> pre-bound compiled launchers.
# Repeated small reductions (model checks, masks) are launch-bound, and
# re-binding the Triton kernel arguments on every call dominates their cost.
_ALL_LAUNCHERS = {}
_ALL_LAUNCHERS_MAX = 64


def _all_aligned(*tensors):
    for tensor in tensors:
        if tensor.data_ptr() % 16 != 0:
            return False
    return True


def all(inp):
    logger.debug("GEMS ALL")
    # all_kernel_1 walks flat offsets over the full element count, so a
    # non-contiguous view would reduce the wrong elements instead of the view's
    # own. The dim/dims variants already normalize through `dim_compress`.
    # See Issue #6961.
    if not inp.is_contiguous():
        inp = inp.contiguous()
    n_elements = inp.numel()
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool

    if n_elements == 0:
        return fill_scalar_(torch.empty((), dtype=dtype, device=inp.device), 1)

    inp = contiguous_cast(inp)
    is_nvidia = runtime.device.vendor_name == "nvidia"
    if is_nvidia and n_elements <= 4096:
        block_size = triton.next_power_of_2(n_elements)
        out = torch.empty(
            [],
            dtype=dtype,
            device=inp.device,
        )
        cache_key = (inp.device, n_elements, inp.dtype, dtype)
        cacheable = _all_aligned(inp, out)
        launchers = _ALL_LAUNCHERS.get(cache_key) if cacheable else None
        if launchers is not None:
            with torch_device_fn.device(inp.device):
                launchers[0](inp, out, n_elements, 1, block_size)
            return out
        with torch_device_fn.device(inp.device):
            kernel = all_kernel_1[(1,)](inp, out, n_elements, 1, block_size)
        if cacheable:
            if len(_ALL_LAUNCHERS) >= _ALL_LAUNCHERS_MAX:
                _ALL_LAUNCHERS.clear()
            _ALL_LAUNCHERS[cache_key] = (kernel[0][(1, 1, 1)],)
        return out

    block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
    if is_nvidia:
        block_size = max(2048, min(16384, block_size))
    mid_size = triton.cdiv(n_elements, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    mid = torch.empty((mid_size,), dtype=torch.bool, device=inp.device)
    out = torch.empty(
        [],
        dtype=dtype,
        device=inp.device,
    )

    if is_nvidia:
        cache_key = (inp.device, n_elements, inp.dtype, dtype)
        cacheable = _all_aligned(inp, mid, out)
        launchers = _ALL_LAUNCHERS.get(cache_key) if cacheable else None
        if launchers is not None:
            with torch_device_fn.device(inp.device):
                launchers[0](inp, mid, n_elements, mid_size, block_size)
                launchers[1](mid, out, mid_size, block_mid)
            return out
        with torch_device_fn.device(inp.device):
            k1 = all_kernel_1[(mid_size, 1)](inp, mid, n_elements, mid_size, block_size)
            k2 = all_kernel_2[(1, 1)](mid, out, mid_size, block_mid)
        if cacheable:
            if len(_ALL_LAUNCHERS) >= _ALL_LAUNCHERS_MAX:
                _ALL_LAUNCHERS.clear()
            _ALL_LAUNCHERS[cache_key] = (
                k1[0][(mid_size, 1, 1)],
                k2[0][(1, 1, 1)],
            )
        return out

    with torch_device_fn.device(inp.device):
        all_kernel_1[(mid_size, 1)](inp, mid, n_elements, mid_size, block_size)
        all_kernel_2[(1, 1)](mid, out, mid_size, block_mid)

    return out


@triton.jit
def _dense_logic_reduction(
    X,
    Out,
    N: tl.constexpr,
    INNER: tl.constexpr,
    BI: tl.constexpr,
    BR: tl.constexpr,
    CHUNK: tl.constexpr,
    WIDE: tl.constexpr,
):
    column = tl.program_id(0) * BI + tl.arange(0, BI)
    outer = tl.program_id(1)
    if WIDE:
        outer = outer.to(tl.int64)
    part = tl.program_id(2)
    row = tl.arange(0, BR)
    base = X + outer * N * INNER + column[None, :]
    result = tl.full((BR, BI), 1, tl.int1)
    for start in range(part * CHUNK, tl.minimum(N, (part + 1) * CHUNK), BR):
        r = start + row
        data = tl.load(
            base + r[:, None] * INNER,
            (r[:, None] < N) & (column[None, :] < INNER),
            1,
        )
        result = reduce_all(result, data != 0)
    reduced = tl.min(result.to(tl.int32), 0)
    tl.store(
        Out + (outer * tl.num_programs(2) + part) * INNER + column,
        reduced,
        column < INNER,
    )


@triton.jit
def _dense_logic_rows(
    X, Out, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, WIDE: tl.constexpr
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    row = pid * BM + tl.arange(0, BM)
    col = tl.arange(0, BN)
    values = tl.load(
        X + row[:, None] * N + col[None, :], (row[:, None] < M) & (col[None, :] < N), 1
    )
    reduced = tl.min((values != 0).to(tl.int32), 1)
    tl.store(Out + row, reduced, row < M)


def _all_dense_nvidia_dim(inp, out, dim):
    shape = list(inp.shape)
    n = shape[dim]
    inner = math.prod(shape[dim + 1 :])
    outer = math.prod(shape[:dim])
    with torch_device_fn.device(inp.device):
        if inner == 1 and 0 < n <= 8192:
            bn = triton.next_power_of_2(n)
            bm = max(1, min(32, 1024 // bn))
            _dense_logic_rows[(triton.cdiv(outer, bm),)](
                inp, out, outer, n, bm, bn, inp.numel() >= 2**31, num_warps=4
            )
        else:
            bi = min(128, triton.next_power_of_2(inner))
            columns = triton.cdiv(inner, bi)
            chunk = min(max(n, 1), 8192 if inner == 1 else 128)
            parts = max(1, triton.cdiv(n, chunk))
            if parts > 65535:
                chunk = triton.next_power_of_2(triton.cdiv(n, 65535))
                parts = triton.cdiv(n, chunk)
            br = min(triton.next_power_of_2(chunk), max(16, 8192 // bi))
            if parts > 1:
                partial = torch.empty(
                    (outer, parts, inner), dtype=torch.bool, device=inp.device
                )
            else:
                partial = out
            _dense_logic_reduction[(columns, outer, parts)](
                inp,
                partial,
                n,
                inner,
                bi,
                br,
                chunk,
                inp.numel() >= 2**31,
                num_warps=4,
            )
            if parts > 1:
                _dense_logic_reduction[(columns, outer, 1)](
                    partial,
                    out,
                    parts,
                    inner,
                    bi,
                    min(triton.next_power_of_2(parts), max(16, 2048 // bi)),
                    parts,
                    partial.numel() >= 2**31,
                    num_warps=4,
                )
    return out


def all_dim(inp, dim=None, keepdim=False):
    return all_dims(inp, dim=dim, keepdim=keepdim)


def all_dims(inp, dim=None, keepdim=False):
    logger.debug("GEMS ALL_DIMS")
    if dim is None:
        result = all(inp)
        return result.reshape([1] * inp.ndim) if keepdim else result
    # Unlike sum/mean, all(dim=[]) applies the truth test elementwise.
    dims = [] if dim == [] or dim == () else normalize_dims(inp, dim)
    if inp.ndim == 0:
        return all(inp)
    shape = [1 if d in dims else size for d, size in enumerate(inp.shape)]
    final_shape = (
        shape if keepdim else [s for d, s in enumerate(shape) if d not in dims]
    )
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    out = torch.empty(final_shape, dtype=dtype, device=inp.device)
    N = math.prod(inp.shape[d] for d in dims)
    M = out.numel()
    if M == 0:
        return out
    if N == 0:
        return fill_scalar_(out, 1)
    if (
        len(dims) == 1
        and runtime.device.vendor_name == "nvidia"
        and inp.is_contiguous()
        and not inp.is_complex()
        and math.prod(inp.shape[: dims[0]]) <= 65535
    ):
        return _all_dense_nvidia_dim(inp, out, dims[0])
    inp = compress_dims(inp, dims)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        all_kernel_dim[grid](inp, out, M, N)
    return out
