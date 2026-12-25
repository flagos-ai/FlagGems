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
from flag_gems.utils import dim_compress, libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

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


def all(inp):
    logger.debug("GEMS ALL")
    n_elements = inp.numel()

    if n_elements == 0:
        return torch.tensor(
            True,
            dtype=torch.uint8 if inp.dtype == torch.uint8 else torch.bool,
            device=inp.device,
        )

    inp = inp.contiguous()
    if runtime.device.vendor_name == "nvidia" and n_elements <= 4096:
        out = torch.empty(
            [],
            dtype=torch.uint8 if inp.dtype == torch.uint8 else torch.bool,
            device=inp.device,
        )
        with torch_device_fn.device(inp.device):
            all_kernel_1[(1,)](
                inp, out, n_elements, 1, triton.next_power_of_2(n_elements)
            )
        return out
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
    if runtime.device.vendor_name == "nvidia":
        block_size = max(2048, min(16384, block_size))
    mid_size = triton.cdiv(n_elements, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    mid = torch.empty((mid_size,), dtype=torch.bool, device=inp.device)
    out = torch.empty(
        [],
        dtype=torch.uint8 if inp.dtype == torch.uint8 else torch.bool,
        device=inp.device,
    )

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


def all_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS ALL_DIM")
    shape = list(inp.shape)
    if dim is None:
        out = all(inp)
        if keepdim:
            out = torch.reshape(out, [1] * inp.ndim)
    else:
        assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
        dim = dim % inp.ndim
        if (
            runtime.device.vendor_name == "nvidia"
            and inp.is_contiguous()
            and not inp.is_complex()
            and math.prod(shape[:dim]) <= 65535
        ):
            n = shape[dim]
            inner = math.prod(shape[dim + 1 :])
            outer = math.prod(shape[:dim])
            shape[dim] = 1
            out = torch.empty(
                shape,
                dtype=torch.uint8 if inp.dtype == torch.uint8 else torch.bool,
                device=inp.device,
            )
            if out.numel():
                with torch_device_fn.device(inp.device):
                    if inner == 1 and 0 < n <= 8192:
                        bn = triton.next_power_of_2(n)
                        bm = max(1, min(32, 1024 // bn))
                        _dense_logic_rows[(triton.cdiv(outer, bm),)](
                            inp,
                            out,
                            outer,
                            n,
                            bm,
                            bn,
                            inp.numel() >= 2**31,
                            num_warps=4,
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
                                (outer, parts, inner),
                                dtype=torch.bool,
                                device=inp.device,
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
            return out if keepdim else out.squeeze(dim)
        inp = dim_compress(inp, dim)
        N = shape[dim]
        shape[dim] = 1
        M = inp.numel() // N

        # Cast to bool to avoid float16/bfloat16 comparison issues in kernel
        if inp.dtype != torch.bool:
            inp = inp.bool()

        out = torch.empty(shape, dtype=torch.bool, device=inp.device)

        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
        with torch_device_fn.device(inp.device):
            all_kernel_dim[grid](inp, out, M, N)
        if not keepdim:
            out = out.squeeze(dim=dim)
    return out


def all_dims(inp, dim=None, keepdim=False):
    logger.debug("GEMS ALL_DIMS")

    if dim is None or isinstance(dim, int):
        return all_dim(inp, dim=dim, keepdim=keepdim)
    assert ((i >= -inp.ndim and i < inp.ndim) for i in dim), "Invalid dim"

    shape = list(inp.shape)
    dim = [d % inp.ndim for d in dim]
    inp = dim_compress(inp, dim)
    N = 1
    for i in dim:
        N *= shape[i]
        shape[i] = 1
    M = inp.numel() // N

    # Cast to bool to avoid float16/bfloat16 comparison issues in kernel
    if inp.dtype != torch.bool:
        inp = inp.bool()

    out = torch.empty(shape, dtype=torch.bool, device=inp.device)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        all_kernel_dim[grid](inp, out, M, N)
    if not keepdim:
        out = out.squeeze(dim=dim)
    return out
