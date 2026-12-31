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
"""Kunlunxin (XPU) implementation of ``aten::_gather_sparse_backward``.

The generic implementation unravelled every flat coordinate with per-element
int64 ``//`` / ``%``.  XPU has no vector integer divide, so those per-lane
divisions scalarised the kernel and dominated its runtime (~4x slower than the
vendor kernel on the large cases).  Here the flat range is split into
``(row, col)`` tiles of the innermost extent: the y grid axis walks the inner
columns (a plain ``arange`` plus mask) while the x grid axis carries the scalar
row id, which is unravelled once per program.  No per-element division remains.
"""

import importlib
import logging
from typing import Any, Dict, Tuple

import torch
import triton

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

from .sparse_coo_tensor_with_dims_and_tensors import _coo_with_tensors

logger = logging.getLogger(__name__)

# (rank, grad_ndim, dim_key, single, use_i64) -> compiled LibEntry kernel
_KERNELS: Dict[Tuple[int, int, int, bool, bool], Any] = {}
# (grad_ndim, dim_key) -> compiled flat-kernel LibEntry kernel
_FLAT_KERNELS: Dict[Tuple[int, int], Any] = {}
_FLAT_BLOCK_MAX = 16384


def _gen_kernel_source(
    rank: int, grad_ndim: int, dim_key: int, single: bool, use_i64: bool
) -> str:
    buf = IndentedBuffer()
    buf.writeline("import triton")
    buf.writeline("import triton.language as tl")
    buf.newline()
    buf.writeline("from flag_gems.utils import libentry")
    buf.writeline("from flag_gems.utils import triton_lang_extension as ext")
    buf.newline()
    buf.newline()
    buf.writeline("@libentry()")
    buf.writeline("@triton.jit")
    buf.writeline("def _gather_sparse_backward_kernel(")
    with buf.indent():
        args = "index_ptr, out_ptr, nnz, row_len, "
        args += "".join(f"dim_size{i}, " for i in range(grad_ndim - 1))
        args += "BLOCK: tl.constexpr, "
        buf.writeline(args)
    buf.writeline("):")
    with buf.indent():
        buf.writeline("pid_q = ext.program_id(0)")
        buf.writeline("pid_r = ext.program_id(1)")
        if use_i64:
            buf.writeline("r = pid_r * BLOCK + tl.arange(0, BLOCK).to(tl.int64)")
            buf.writeline("nnz_e = nnz.to(tl.int64)")
            buf.writeline("row_len_e = row_len.to(tl.int64)")
            for i in range(grad_ndim - 1):
                buf.writeline(f"ds{i} = dim_size{i}.to(tl.int64)")
        else:
            buf.writeline("pid_q = pid_q.to(tl.int32)")
            buf.writeline("pid_r = pid_r.to(tl.int32)")
            buf.writeline("r = pid_r * BLOCK + tl.arange(0, BLOCK)")
            buf.writeline("nnz_e = nnz")
            buf.writeline("row_len_e = row_len")
            for i in range(grad_ndim - 1):
                buf.writeline(f"ds{i} = dim_size{i}")
        buf.writeline("mask = r < row_len_e")
        buf.writeline("offs = pid_q * row_len_e + r")

        if dim_key >= 0:
            if single:
                buf.writeline(
                    "idx_vec = tl.zeros((BLOCK,), dtype=tl.int64) + tl.load(index_ptr)"
                )
            else:
                buf.writeline("idx_vec = tl.load(index_ptr + offs, mask=mask, other=0)")

        # Unravel the scalar row id over the outer extents once per program.
        buf.writeline("cur = pid_q")
        for d in range(grad_ndim - 2, -1, -1):
            buf.writeline(f"c{d} = cur % ds{d}")
            buf.writeline(f"cur = cur // ds{d}")

        last_d = grad_ndim - 1
        for d in range(rank):
            if d == dim_key:
                val = "idx_vec"
            elif d == last_d:
                val = "r.to(tl.int64)"
            else:
                val = f"(tl.zeros((BLOCK,), dtype=tl.int64) + c{d}.to(tl.int64))"
            if d == 0:
                ptr = "out_ptr + offs"
            else:
                ptr = f"out_ptr + {d} * nnz_e + offs"
            buf.writeline(f"tl.store({ptr}, {val}, mask=mask)")
    return buf.getvalue()


def _get_kernel(rank: int, grad_ndim: int, dim_key: int, single: bool, use_i64: bool):
    key = (rank, grad_ndim, dim_key, single, use_i64)
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel
    source = _gen_kernel_source(rank, grad_ndim, dim_key, single, use_i64)
    tag = f"r{rank}_g{grad_ndim}_d{dim_key}_s{int(single)}_i{int(use_i64)}"
    file_name = f"_gather_sparse_backward_kunlunxin_{tag}.py"
    file_path = code_cache_dir() / file_name
    write_atomic(file_path, source)
    spec = importlib.util.spec_from_file_location(
        f"_gather_sparse_backward_kunlunxin_gen_{tag}", file_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = module._gather_sparse_backward_kernel
    _KERNELS[key] = kernel
    return kernel


def _gen_flat_kernel_source(grad_ndim: int, dim_key: int) -> str:
    """Flat block-per-program kernel for power-of-two grad extents.

    The flat range is unravelled with a single running ``cur`` tile from the
    innermost extent outwards: each row is ``cur & (size_d - 1)`` (a runtime
    scalar bitmask) followed by ``cur >>= log2(size_d)`` (a runtime scalar
    shift).  No per-element integer divide/modulo remains and only the running
    tile stays live across rows.
    """
    buf = IndentedBuffer()
    buf.writeline("import triton")
    buf.writeline("import triton.language as tl")
    buf.newline()
    buf.writeline("from flag_gems.utils import libentry")
    buf.writeline("from flag_gems.utils import triton_lang_extension as ext")
    buf.newline()
    buf.newline()
    buf.writeline("@libentry()")
    buf.writeline("@triton.jit")
    buf.writeline("def _gather_sparse_backward_flat_kernel(")
    with buf.indent():
        args = "index_ptr, out_ptr, nnz, "
        for d in range(1, grad_ndim):
            args += f"m{d}, "
        for d in range(1, grad_ndim):
            args += f"sh{d}, "
        args += "BLOCK: tl.constexpr, EVEN: tl.constexpr, "
        buf.writeline(args)
    buf.writeline("):")
    with buf.indent():
        buf.writeline("pid = ext.program_id(0)")
        buf.writeline("offs = pid * BLOCK + tl.arange(0, BLOCK)")
        buf.writeline("if EVEN:")
        with buf.indent():
            _emit_flat_body(buf, grad_ndim, dim_key, masked=False)
        buf.writeline("else:")
        with buf.indent():
            buf.writeline("mask = offs < nnz")
            _emit_flat_body(buf, grad_ndim, dim_key, masked=True)
    return buf.getvalue()


def _emit_flat_body(buf, grad_ndim: int, dim_key: int, masked: bool) -> None:
    buf.writeline("cur = offs")
    for d in range(grad_ndim - 1, -1, -1):
        ptr = "out_ptr + offs" if d == 0 else f"out_ptr + {d} * nnz + offs"
        mask_arg = ", mask=mask" if masked else ""
        if d == dim_key:
            if masked:
                buf.writeline("idx_val = tl.load(index_ptr + offs, mask=mask, other=0)")
            else:
                buf.writeline("idx_val = tl.load(index_ptr + offs)")
            val = "idx_val"
        elif d == 0:
            val = "cur.to(tl.int64)"
        else:
            val = f"(cur & m{d}).to(tl.int64)"
        buf.writeline(f"tl.store({ptr}, {val}{mask_arg})")
        if d > 0:
            buf.writeline(f"cur = cur >> sh{d}")


def _get_flat_kernel(grad_ndim: int, dim_key: int):
    key = (grad_ndim, dim_key)
    kernel = _FLAT_KERNELS.get(key)
    if kernel is not None:
        return kernel
    source = _gen_flat_kernel_source(grad_ndim, dim_key)
    tag = f"r{grad_ndim}_d{dim_key}"
    file_name = f"_gather_sparse_backward_flat_kunlunxin_{tag}.py"
    file_path = code_cache_dir() / file_name
    write_atomic(file_path, source)
    spec = importlib.util.spec_from_file_location(
        f"_gather_sparse_backward_flat_kunlunxin_gen_{tag}", file_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = module._gather_sparse_backward_flat_kernel
    _FLAT_KERNELS[key] = kernel
    return kernel


def _fast_block(nnz: int) -> int:
    block = triton.next_power_of_2(nnz)
    if block < 64:
        block = 64
    if block > _FLAT_BLOCK_MAX:
        block = _FLAT_BLOCK_MAX
    return block


def _launch_fast_flat(
    index_flat,
    sparse_indices,
    nnz,
    ndim,
    grad_ndim,
    dim_sizes,
    dim_key,
):
    """Return True when the power-of-two flat kernel handled the launch."""
    if ndim != grad_ndim or grad_ndim < 1 or grad_ndim > 4:
        return False
    if not (0 <= dim_key < grad_ndim):
        return False
    if nnz >= (1 << 31) - _FLAT_BLOCK_MAX or nnz * grad_ndim >= (1 << 31):
        return False
    for s in dim_sizes:
        if s <= 0 or (s & (s - 1)) != 0:
            return False
    block = _fast_block(nnz)
    even = (nnz % block) == 0
    kernel = _get_flat_kernel(grad_ndim, dim_key)
    masks = tuple(s - 1 for s in dim_sizes[1:])
    shifts = tuple(s.bit_length() - 1 for s in dim_sizes[1:])
    grid = (triton.cdiv(nnz, block),)
    with torch_device_fn.device(index_flat.device):
        kernel[grid](index_flat, sparse_indices, nnz, *masks, *shifts, block, even)
    return True


def _pick_block(row_len: int) -> int:
    block = triton.next_power_of_2(row_len)
    if block < 256:
        block = 256
    if block > 4096:
        block = 4096
    return block


def _assemble_coo(sparse_indices, values, size, device):
    """Assemble the COO container through the captured native constructor."""
    return _coo_with_tensors(
        sparse_indices.shape[0],
        0,
        sparse_indices,
        values,
        list(size),
        values.dtype,
        device,
        False,
        None,
    )


def _gather_sparse_backward(self, dim, index, grad):
    logger.debug("GEMS_KUNLUNXIN _GATHER_SPARSE_BACKWARD")

    ndim = self.ndim

    # Same ATen scalar paths as the generic implementation (kept verbatim; the
    # two native paths are deliberately asymmetric).
    if ndim == 0:
        sparse_indices = torch.empty(
            (0, grad.numel()), dtype=torch.int64, device=index.device
        )
        return torch.sparse_coo_tensor(
            sparse_indices, grad, self.size(), device=self.device
        )

    if grad.ndim == 0:
        sparse_indices = index.reshape(1, 1)
        if sparse_indices.dtype != torch.int64:
            sparse_indices = sparse_indices.to(torch.int64)
        return torch.sparse_coo_tensor(
            sparse_indices, grad, self.size(), device=self.device
        )

    nnz = grad.numel()

    values = grad.reshape(-1)

    if nnz == 0:
        sparse_indices = torch.empty((ndim, 0), dtype=torch.int64, device=index.device)
        return torch.sparse_coo_tensor(
            sparse_indices, values, self.size(), device=self.device
        )

    if grad.ndim < ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-grad.ndim}, {grad.ndim - 1}], but got {grad.ndim})"
        )

    index_flat = index.reshape(-1)
    if not index_flat.is_contiguous():
        index_flat = index_flat.contiguous()
    index_numel = index_flat.numel()
    if index_numel == 1:
        single = True
    elif index_numel == nnz:
        single = False
    else:
        raise IndexError(
            f"index must have 1 or {nnz} elements to match the gradient, "
            f"got {index_numel}"
        )
    if index_flat.dtype != torch.int64:
        index_flat = index_flat.to(torch.int64)

    if dim < 0:
        dim += ndim
    dim_key = dim if 0 <= dim < ndim else -1

    grad_ndim = grad.ndim
    dim_sizes = tuple(int(s) for s in grad.shape)
    sparse_indices = torch.empty((ndim, nnz), dtype=torch.int64, device=index.device)

    if not single and _launch_fast_flat(
        index_flat, sparse_indices, nnz, ndim, grad_ndim, dim_sizes, dim_key
    ):
        return _assemble_coo(sparse_indices, values, self.size(), self.device)

    row_len = dim_sizes[-1]
    n_rows = nnz // row_len
    use_i64 = (nnz * max(ndim, 1)) >= (1 << 31) or n_rows >= (1 << 31)

    block = _pick_block(row_len)
    n_r_tiles = (row_len + block - 1) // block

    kernel = _get_kernel(ndim, grad_ndim, dim_key, single, use_i64)
    with torch_device_fn.device(index.device):
        kernel[(n_rows, n_r_tiles)](
            index_flat,
            sparse_indices,
            nnz,
            row_len,
            *dim_sizes[:-1],
            block,
        )

    return _assemble_coo(sparse_indices, values, self.size(), self.device)
