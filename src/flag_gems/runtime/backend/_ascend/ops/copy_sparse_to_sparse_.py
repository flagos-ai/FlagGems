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

"""Ascend TLE implementation of copy_sparse_to_sparse_."""

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .copy import copy_

logger = logging.getLogger(__name__)

_CORE_CACHE = {}
_TINY_STREAM_BYTES = 2048
_SMALL_TOTAL_BYTES = 131072
_SMALL_BLOCK_BYTES = 8192
_LARGE_BLOCK_BYTES = 32768
_SMALL_MIN_BYTES_PER_CORE = 16384
_LARGE_MIN_BYTES_PER_CORE = 98304


def _vector_core_num(device_index):
    """Query Ascend vector core count at runtime without hardcoding."""
    cached = _CORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    num = 0
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        num = int(props.get("num_vectorcore") or 0)
    except Exception:
        num = 0
    if num <= 0:
        try:
            num = int(
                torch.npu.get_device_limit(device_index).get("vector_core_num") or 0
            )
        except Exception:
            num = 0
    if num <= 0:
        num = 1
    _CORE_CACHE[device_index] = num
    return num


def _device_index(tensor):
    idx = tensor.device.index
    if idx is not None:
        return idx
    try:
        return int(torch.npu.current_device())
    except Exception:
        return 0


@libentry()
@triton.jit(do_not_specialize=["ni", "nv"])
def _copy_sparse_small_kernel(
    si_ptr,
    di_ptr,
    sv_ptr,
    dv_ptr,
    ni,
    nv,
    BLOCK_I: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SAME_DTYPE: tl.constexpr,
):
    """Two-program parallel copy for tiny COO indices and values buffers."""
    pid = tl.program_id(0)
    if pid == 0:
        if ni > 0:
            lanes = tl.arange(0, BLOCK_I)
            mask = lanes < ni
            tl.store(di_ptr + lanes, tl.load(si_ptr + lanes, mask=mask), mask=mask)
    else:
        if nv > 0:
            lanes = tl.arange(0, BLOCK_V)
            mask = lanes < nv
            vals = tl.load(sv_ptr + lanes, mask=mask)
            if not SAME_DTYPE:
                vals = vals.to(dv_ptr.dtype.element_ty)
            tl.store(dv_ptr + lanes, vals, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["ni", "nv", "nfull_i", "nfull_v"])
def _copy_sparse_tle_kernel(
    si_ptr,
    di_ptr,
    sv_ptr,
    dv_ptr,
    ni,
    nv,
    nfull_i,
    nfull_v,
    BLOCK_I: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SAME_DTYPE: tl.constexpr,
):
    """Persistent dual-stream TLE pipelined copy for COO indices and values."""
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    nfi = nfull_i.to(tl.int64)
    nfv = nfull_v.to(tl.int64)
    total_tiles = nfi + nfv

    q = total_tiles // nprog
    r = total_tiles - q * nprog
    t_start = pid * q + tl.minimum(pid, r)
    t_end = t_start + q + tl.where(pid < r, 1, 0)

    i_start = tl.minimum(t_start, nfi)
    i_end = tl.minimum(t_end, nfi)
    nit_i = (i_end - i_start).to(tl.int32)

    v_start = tl.maximum(t_start, nfi) - nfi
    v_end = tl.maximum(t_end, nfi) - nfi
    nit_v = (v_end - v_start).to(tl.int32)

    if nit_i > 0:
        lanes_i = tl.arange(0, BLOCK_I)
        si_base = si_ptr + i_start * BLOCK_I
        di_base = di_ptr + i_start * BLOCK_I
        for k in tle.dsa.pipeline(0, nit_i, 1, num_stages=2):
            offs = k * BLOCK_I + lanes_i
            idx_tile = tl.load(si_base + offs)
            ub_i = tle.dsa.to_buffer(idx_tile, space=tle.dsa.ascend.UB)
            tle.dsa.copy(ub_i, di_base + offs, [BLOCK_I])

    if nit_v > 0:
        lanes_v = tl.arange(0, BLOCK_V)
        sv_base = sv_ptr + v_start * BLOCK_V
        dv_base = dv_ptr + v_start * BLOCK_V
        for k in tle.dsa.pipeline(0, nit_v, 1, num_stages=2):
            offs = k * BLOCK_V + lanes_v
            val_tile = tl.load(sv_base + offs)
            if not SAME_DTYPE:
                val_tile = val_tile.to(dv_ptr.dtype.element_ty)
            ub_v = tle.dsa.to_buffer(val_tile, space=tle.dsa.ascend.UB)
            tle.dsa.copy(ub_v, dv_base + offs, [BLOCK_V])

    rem_i = ni.to(tl.int64) - nfi * BLOCK_I
    if (pid == 0) and (rem_i > 0):
        lanes_i = tl.arange(0, BLOCK_I)
        offs = nfi * BLOCK_I + lanes_i
        mask = lanes_i < rem_i
        tl.store(di_ptr + offs, tl.load(si_ptr + offs, mask=mask), mask=mask)

    rem_v = nv.to(tl.int64) - nfv * BLOCK_V
    if (pid == nprog - 1) and (rem_v > 0):
        lanes_v = tl.arange(0, BLOCK_V)
        offs = nfv * BLOCK_V + lanes_v
        mask = lanes_v < rem_v
        val_rem = tl.load(sv_ptr + offs, mask=mask)
        if not SAME_DTYPE:
            val_rem = val_rem.to(dv_ptr.dtype.element_ty)
        tl.store(dv_ptr + offs, val_rem, mask=mask)


def _is_same_view(dst: torch.Tensor, src: torch.Tensor) -> bool:
    return (
        torch._C._is_alias_of(dst, src)
        and dst.data_ptr() == src.data_ptr()
        and dst.shape == src.shape
        and dst.stride() == src.stride()
        and dst.dtype == src.dtype
    )


def _has_partial_overlap(dst: torch.Tensor, src: torch.Tensor) -> bool:
    if not torch._C._is_alias_of(dst, src):
        return False
    return not _is_same_view(dst, src)


def _can_widen_int64(src: torch.Tensor, dst: torch.Tensor, numel: int) -> bool:
    if src.dtype != dst.dtype:
        return False
    elem_bytes = src.element_size()
    if elem_bytes > 8 or (numel * elem_bytes) % 8 != 0:
        return False
    return (src.data_ptr() % 8 == 0) and (dst.data_ptr() % 8 == 0)


def _copy_buffers(
    s_idx: torch.Tensor,
    d_idx: torch.Tensor,
    s_val: torch.Tensor,
    d_val: torch.Tensor,
    non_blocking: bool,
) -> None:
    skip_idx = _is_same_view(d_idx, s_idx)
    skip_val = _is_same_view(d_val, s_val)
    if skip_idx and skip_val:
        return

    ni = 0 if skip_idx else s_idx.numel()
    nv = 0 if skip_val else s_val.numel()
    if ni == 0 and nv == 0:
        return

    if ni > 0 and _has_partial_overlap(d_idx, s_idx):
        tmp_idx = torch.empty(s_idx.shape, dtype=s_idx.dtype, device=s_idx.device)
        copy_(tmp_idx, s_idx, non_blocking)
        s_idx = tmp_idx
    if nv > 0 and _has_partial_overlap(d_val, s_val):
        tmp_val = torch.empty(s_val.shape, dtype=s_val.dtype, device=s_val.device)
        copy_(tmp_val, s_val, non_blocking)
        s_val = tmp_val

    need_fallback = (
        (ni > 0 and (not s_idx.is_contiguous() or not d_idx.is_contiguous()))
        or (nv > 0 and (not s_val.is_contiguous() or not d_val.is_contiguous()))
        or s_val.is_complex()
        or d_val.is_complex()
        or (
            s_val.dtype != d_val.dtype
            and (
                s_val.dtype in (torch.float64, torch.bool)
                or d_val.dtype in (torch.float64, torch.bool)
            )
        )
    )
    if need_fallback:
        if ni > 0:
            copy_(d_idx, s_idx, non_blocking)
        if nv > 0:
            copy_(d_val, s_val, non_blocking)
        return

    si_use = s_idx.reshape(-1)
    di_use = d_idx.reshape(-1)
    same_dtype = s_val.dtype == d_val.dtype
    if nv > 0 and _can_widen_int64(s_val, d_val, nv):
        sv_use = s_val.reshape(-1).view(torch.int64)
        dv_use = d_val.reshape(-1).view(torch.int64)
        nv_use = sv_use.numel()
        v_esize = 8
    elif same_dtype and s_val.dtype == torch.bool:
        sv_use = s_val.reshape(-1).view(torch.uint8)
        dv_use = d_val.reshape(-1).view(torch.uint8)
        nv_use = nv
        v_esize = 1
    else:
        sv_use = s_val.reshape(-1)
        dv_use = d_val.reshape(-1)
        nv_use = nv
        v_esize = max(s_val.element_size(), d_val.element_size())

    idx_bytes = ni * si_use.element_size()
    val_bytes = nv_use * v_esize
    total_bytes = idx_bytes + val_bytes

    with torch_device_fn.device(d_val.device):
        if idx_bytes <= _TINY_STREAM_BYTES and val_bytes <= _TINY_STREAM_BYTES:
            block_i = _TINY_STREAM_BYTES // si_use.element_size()
            block_v = max(64, _TINY_STREAM_BYTES // v_esize)
            _copy_sparse_small_kernel[(2,)](
                si_use,
                di_use,
                sv_use,
                dv_use,
                ni,
                nv_use,
                BLOCK_I=block_i,
                BLOCK_V=block_v,
                SAME_DTYPE=same_dtype,
            )
            return

        if total_bytes <= _SMALL_TOTAL_BYTES:
            block_bytes = _SMALL_BLOCK_BYTES
            min_bytes_per_core = _SMALL_MIN_BYTES_PER_CORE
        else:
            block_bytes = _LARGE_BLOCK_BYTES
            min_bytes_per_core = _LARGE_MIN_BYTES_PER_CORE

        block_i = max(64, block_bytes // si_use.element_size())
        block_v = max(64, block_bytes // v_esize)
        nfull_i = ni // block_i
        nfull_v = nv_use // block_v
        total_tiles = nfull_i + nfull_v
        has_tail_i = 1 if ni > nfull_i * block_i else 0
        has_tail_v = 1 if nv_use > nfull_v * block_v else 0

        num_vcores = _vector_core_num(_device_index(d_val))
        target_cores = (total_bytes + min_bytes_per_core - 1) // min_bytes_per_core
        tile_cap = (
            total_tiles + has_tail_i + has_tail_v
            if total_bytes <= _SMALL_TOTAL_BYTES
            else max(total_tiles, 1)
        )
        nprog = max(1, min(tile_cap, target_cores, num_vcores))

        _copy_sparse_tle_kernel[(nprog,)](
            si_use,
            di_use,
            sv_use,
            dv_use,
            ni,
            nv_use,
            nfull_i,
            nfull_v,
            BLOCK_I=block_i,
            BLOCK_V=block_v,
            SAME_DTYPE=same_dtype,
        )


def copy_sparse_to_sparse_(self, src, non_blocking=False):
    """Copy COO indices, values, and coalesced metadata into a sparse destination in place."""
    logger.debug("GEMS_ASCEND COPY_SPARSE_TO_SPARSE_")
    if self.layout != torch.sparse_coo or src.layout != torch.sparse_coo:
        raise RuntimeError("copy_sparse_to_sparse_ expects sparse COO tensors")
    if self.device != src.device:
        raise RuntimeError("source and destination must be on the same device")
    if torch.is_grad_enabled() and self.is_leaf and self.requires_grad:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation"
        )
    if self is src:
        return self

    s_idx = src._indices()
    s_val = src._values()

    if (
        self._nnz() != src._nnz()
        or self.shape != src.shape
        or self.sparse_dim() != src.sparse_dim()
        or self.dense_dim() != src.dense_dim()
    ):
        # A non-empty sparse tensor cannot be resized across sparse/dense
        # dimensionality.  Checking only shared shape coordinates would let a
        # (2,) COO source replace a (2, 2) destination before ATen rejects it.
        if self._nnz() != 0 and (
            self.sparse_dim() != src.sparse_dim()
            or self.dense_dim() != src.dense_dim()
        ):
            raise RuntimeError(
                "sparse and dense dimensions must match for a non-empty "
                "sparse destination"
            )
        if self._nnz() != 0 and any(
            src.shape[d] < self.shape[d] for d in range(min(self.dim(), src.dim()))
        ):
            raise RuntimeError(
                "shrinking the size of sparse dimensions (from %s to %s) on a "
                "non-empty sparse tensor is not supported."
                % (list(self.shape), list(src.shape))
            )
        new_i = torch.empty(s_idx.shape, dtype=s_idx.dtype, device=self.device)
        new_v = torch.empty(s_val.shape, dtype=self.dtype, device=self.device)
        _copy_buffers(s_idx, new_i, s_val, new_v, non_blocking)
        new_sp = torch.sparse_coo_tensor(
            new_i,
            new_v,
            tuple(src.shape),
            device=self.device,
            is_coalesced=src.is_coalesced(),
        )
        self.data = new_sp
        self._coalesced_(src.is_coalesced())
        return self

    d_idx = self._indices()
    d_val = self._values()
    _copy_buffers(s_idx, d_idx, s_val, d_val, non_blocking)
    self._coalesced_(src.is_coalesced())
    return self
