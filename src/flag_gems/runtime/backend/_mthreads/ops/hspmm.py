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

from flag_gems.ops.hspmm import hspmm as default_hspmm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)


@libentry()
@triton.jit
def _hspmm_tile_kernel(
    col_ptr,
    val_ptr,
    mat2_ptr,
    out_ptr,
    nnz,
    col_stride,
    val_stride,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
):
    pid = tl.program_id(0)
    k = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    k64 = k.to(tl.int32)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n64 = n.to(tl.int32)

    if EVEN_K:
        v = tl.load(val_ptr + k * val_stride)
        col = tl.load(col_ptr + k64 * col_stride).to(tl.int32)
        src = mat2_ptr + col[:, None] * S0 + n64[None, :] * S1
        dst = out_ptr + k64[:, None] * N + n[None, :]
        if EVEN_N:
            x = tl.load(src)
            tl.store(dst, v[:, None] * x)
        else:
            nm = (n < N)[None, :]
            x = tl.load(src, mask=nm, other=0.0)
            tl.store(dst, v[:, None] * x, mask=nm)
    else:
        km = k < nnz
        v = tl.load(val_ptr + k * val_stride, mask=km, other=0.0)
        col = tl.load(col_ptr + k64 * col_stride, mask=km, other=0).to(tl.int32)
        src = mat2_ptr + col[:, None] * S0 + n64[None, :] * S1
        dst = out_ptr + k64[:, None] * N + n[None, :]
        m = km[:, None]
        if EVEN_N:
            x = tl.load(src, mask=m, other=0.0)
            tl.store(dst, v[:, None] * x, mask=m)
        else:
            m = m & (n < N)[None, :]
            x = tl.load(src, mask=m, other=0.0)
            tl.store(dst, v[:, None] * x, mask=m)


_CFG_CACHE = {}

_TILE_ELEMS = 1024
_SMALL_ELEMS = 65536


def _make_cfg(key):
    nnz, n_cols, s0, s1 = key
    bn = min(256, triton.next_power_of_2(n_cols))

    if nnz * bn <= _SMALL_ELEMS:
        # Tiny problem: launch-bound, maximize the number of CTAs.
        bk = 1
    else:
        bk = _TILE_ELEMS // bn
        if bk < 1:
            bk = 1
        elif bk > 64:
            bk = 64

    # tl.arange requires power-of-two extents; every choice above is one.
    warps = (bk * bn) // 256
    if warps < 1:
        warps = 1
    elif warps > 8:
        warps = 8

    cfg = (
        bk,
        bn,
        n_cols % bn == 0,
        (nnz % bk) == 0,
        (nnz + bk - 1) // bk,
        warps,
    )
    _CFG_CACHE[key] = cfg
    return cfg


def _run(mat1, mat2):
    values = mat1._values()
    indices = mat1._indices()
    nnz = values.numel()
    n_cols = mat2.shape[1]
    rows = mat1.shape[0]

    out_values = torch.empty((nnz, n_cols), dtype=mat2.dtype, device=mat2.device)

    if nnz > 0 and n_cols > 0:
        s0 = mat2.stride(0)
        s1 = mat2.stride(1)
        key = (nnz, n_cols, s0, s1)
        cfg = _CFG_CACHE.get(key)
        if cfg is None:
            cfg = _make_cfg(key)
        bk, bn, even_n, even_k, grid, warps = cfg
        cols = indices[1]
        _hspmm_tile_kernel[(grid, triton.cdiv(n_cols, bn))](
            cols,
            values,
            mat2,
            out_values,
            nnz,
            cols.stride(0),
            values.stride(0),
            N=n_cols,
            BLOCK_N=bn,
            BLOCK_K=bk,
            EVEN_N=even_n,
            EVEN_K=even_k,
            S0=s0,
            S1=s1,
            num_warps=warps,
        )

    out_indices = indices[0].unsqueeze(0)
    return torch.sparse_coo_tensor(
        out_indices,
        out_values,
        (rows, n_cols),
        dtype=mat2.dtype,
        device=mat2.device,
        check_invariants=False,
    )


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def hspmm(mat1, mat2):
    logger.debug("GEMS_MTHREADS HSPMM")
    if (
        mat1.device.type != "musa"
        or mat2.device != mat1.device
        or mat1.layout != torch.sparse_coo
        or mat1.ndim != 2
        or mat2.ndim != 2
        or mat1.sparse_dim() != 2
        or mat1.dense_dim() != 0
        or mat1.dtype not in _SUPPORTED_DTYPES
        or mat2.dtype != mat1.dtype
        or mat1.shape[1] != mat2.shape[0]
        or mat2.numel() == 0
        or mat2.numel() >= 2**31
        or mat1._nnz() * mat2.shape[1] >= 2**31
    ):
        return default_hspmm(mat1, mat2)
    with torch_device_fn.device(mat1.device):
        return _run(mat1, mat2)
