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

"""Ascend TLE/Triton implementation of ``aten::embedding_renorm_``."""

import logging
import math

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_UB_2D_ELEM_BUDGET = 8192
_MAX_2D_BN = 1024
_MIN_BN = 16
_MARK_CHUNK = 64
_GENERAL_F_CHUNK = 256
_GENERAL_MAX_TILE_N = 4096

_NORM_L2 = 0
_NORM_L1 = 1
_NORM_L0 = 2
_NORM_LINF = 3
_NORM_LNEGINF = 4
_NORM_GENERAL = 5


def _get_num_vector_cores(device) -> int:
    """Query Ascend vector core count from the active Triton runtime."""
    dev_idx = device.index if device.index is not None else 0
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        n = int(props.get("num_vectorcore", 0) or props.get("num_aicore", 0))
        if n > 0:
            return n
    except Exception:
        pass
    return 1


def _classify_norm_mode(norm_type: float) -> int:
    if norm_type == 2.0:
        return _NORM_L2
    if norm_type == 1.0:
        return _NORM_L1
    if norm_type == 0.0:
        return _NORM_L0
    if math.isinf(norm_type):
        return _NORM_LINF if norm_type > 0 else _NORM_LNEGINF
    return _NORM_GENERAL


@libentry()
@triton.jit(do_not_specialize=["num_idx", "idx_stride", "num_emb"])
def _mark_indices_tle_kernel(
    idx_ptr,
    flags_ptr,
    norm_idx_ptr,
    num_idx,
    idx_stride,
    num_emb,
    CHUNK: tl.constexpr,
    WRITE_NORM: tl.constexpr,
):
    """Validate, wrap negative indices, and deduplicate into a zeroed int32 flag array."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = num_idx // nprog
    extra = num_idx % nprog
    start = pid * base + tl.minimum(pid, extra)
    cnt = base + tl.where(pid < extra, 1, 0)

    if idx_stride == 1:
        nfull = cnt // CHUNK
        rem = cnt - nfull * CHUNK
        ub = tle.dsa.alloc(
            [CHUNK],
            dtype=idx_ptr.dtype.element_ty,
            mem_addr_space=tle.dsa.ascend.UB,
        )
        offs0 = tl.arange(0, CHUNK)
        for c in range(0, nfull):
            base_i = start + c * CHUNK
            tle.dsa.copy(idx_ptr + base_i + offs0, ub, [CHUNK])
            idx_t = tle.dsa.to_tensor(ub)
            for k in range(0, CHUNK):
                raw = tle.dsa.extract_element(idx_t, [k]).to(tl.int64)
                r = tl.where(raw < 0, raw + num_emb, raw)
                if (r >= 0) and (r < num_emb):
                    tl.store(flags_ptr + r, 1)
                    if WRITE_NORM:
                        tl.store(norm_idx_ptr + base_i + k, r)
                else:
                    tl.store(flags_ptr + num_emb, 1)
        tail_base = start + nfull * CHUNK
        for k in range(0, rem):
            raw = tl.load(idx_ptr + tail_base + k).to(tl.int64)
            r = tl.where(raw < 0, raw + num_emb, raw)
            if (r >= 0) and (r < num_emb):
                tl.store(flags_ptr + r, 1)
                if WRITE_NORM:
                    tl.store(norm_idx_ptr + tail_base + k, r)
            else:
                tl.store(flags_ptr + num_emb, 1)
    else:
        for k in range(0, cnt):
            idx_pos = (start + k).to(tl.int64)
            raw = tl.load(idx_ptr + idx_pos * idx_stride).to(tl.int64)
            r = tl.where(raw < 0, raw + num_emb, raw)
            if (r >= 0) and (r < num_emb):
                tl.store(flags_ptr + r, 1)
                if WRITE_NORM:
                    tl.store(norm_idx_ptr + idx_pos, r)
            else:
                tl.store(flags_ptr + num_emb, 1)


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_emb",
        "N",
        "stride_row",
        "max_norm",
        "norm_type",
    ]
)
def _renorm_2d_dense_tle_kernel(
    w_ptr,
    flags_ptr,
    num_emb,
    N,
    stride_row,
    max_norm,
    norm_type,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NORM_MODE: tl.constexpr,
):
    """Pipelined 2D row-batched renormalization for row-contiguous tables."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nfull = num_emb // BM
    base = nfull // nprog
    extra = nfull % nprog
    b0 = pid * base + tl.minimum(pid, extra)
    cnt = base + tl.where(pid < extra, 1, 0)

    r_offs = tl.arange(0, BM)
    c_offs = tl.arange(0, BN)
    cmask = c_offs < N
    stride_row64 = stride_row.to(tl.int64)

    if cnt > 0:
        for i in tle.dsa.pipeline(0, cnt, 1, num_stages=2):
            rows = (b0 + i) * BM + r_offs
            ptrs = w_ptr + rows[:, None].to(tl.int64) * stride_row64 + c_offs[None, :]
            x = tl.load(ptrs, mask=cmask[None, :], other=0.0).to(tl.float32)
            active = tl.load(flags_ptr + rows) != 0

            if NORM_MODE == 0:
                norms = tl.sqrt(tl.sum(x * x, axis=1))
            elif NORM_MODE == 1:
                norms = tl.sum(tl.abs(x), axis=1)
            elif NORM_MODE == 2:
                norms = tl.sum((x != 0.0).to(tl.float32), axis=1)
            elif NORM_MODE == 3:
                norms = tl.max(tl.abs(x), axis=1)
            elif NORM_MODE == 4:
                abs_x = tl.where(cmask[None, :], tl.abs(x), float("inf"))
                norms = tl.min(abs_x, axis=1)
            else:
                abs_x = tl.abs(x)
                if norm_type > 0.0:
                    powed = tl.where(
                        (abs_x > 0.0) & cmask[None, :],
                        tl.exp(norm_type * tl.log(abs_x)),
                        0.0,
                    )
                    sum_p = tl.sum(powed, axis=1)
                    norms = tl.where(
                        sum_p > 0.0, tl.exp((1.0 / norm_type) * tl.log(sum_p)), 0.0
                    )
                else:
                    powed = tl.where(
                        cmask[None, :],
                        tl.where(
                            abs_x > 0.0,
                            tl.exp(norm_type * tl.log(abs_x)),
                            float("inf"),
                        ),
                        0.0,
                    )
                    sum_p = tl.sum(powed, axis=1)
                    norms = tl.where(
                        sum_p > 0.0, tl.exp((1.0 / norm_type) * tl.log(sum_p)), 0.0
                    )

            need = active & (norms > max_norm)
            if tl.sum(need.to(tl.int32), axis=0) > 0:
                scale = max_norm / (norms + 1e-7)
                y = (x * scale[:, None]).to(w_ptr.dtype.element_ty)
                tl.store(ptrs, y, mask=need[:, None] & cmask[None, :])

    # Remainder rows outside the pipelined loop.
    rem_r = num_emb - nfull * BM
    if (pid == 0) and (rem_r > 0):
        rows = nfull * BM + r_offs
        rmask = rows < num_emb
        active = (tl.load(flags_ptr + rows, mask=rmask, other=0) != 0) & rmask
        if tl.sum(active.to(tl.int32), axis=0) > 0:
            ptrs = w_ptr + rows[:, None].to(tl.int64) * stride_row64 + c_offs[None, :]
            mask2d = rmask[:, None] & cmask[None, :]
            x = tl.load(ptrs, mask=mask2d, other=0.0).to(tl.float32)

            if NORM_MODE == 0:
                norms = tl.sqrt(tl.sum(x * x, axis=1))
            elif NORM_MODE == 1:
                norms = tl.sum(tl.abs(x), axis=1)
            elif NORM_MODE == 2:
                norms = tl.sum((x != 0.0).to(tl.float32), axis=1)
            elif NORM_MODE == 3:
                norms = tl.max(tl.abs(x), axis=1)
            elif NORM_MODE == 4:
                abs_x = tl.where(cmask[None, :], tl.abs(x), float("inf"))
                norms = tl.min(abs_x, axis=1)
            else:
                abs_x = tl.abs(x)
                if norm_type > 0.0:
                    powed = tl.where(
                        (abs_x > 0.0) & cmask[None, :],
                        tl.exp(norm_type * tl.log(abs_x)),
                        0.0,
                    )
                    sum_p = tl.sum(powed, axis=1)
                    norms = tl.where(
                        sum_p > 0.0, tl.exp((1.0 / norm_type) * tl.log(sum_p)), 0.0
                    )
                else:
                    powed = tl.where(
                        cmask[None, :],
                        tl.where(
                            abs_x > 0.0,
                            tl.exp(norm_type * tl.log(abs_x)),
                            float("inf"),
                        ),
                        0.0,
                    )
                    sum_p = tl.sum(powed, axis=1)
                    norms = tl.where(
                        sum_p > 0.0, tl.exp((1.0 / norm_type) * tl.log(sum_p)), 0.0
                    )

            need = active & (norms > max_norm)
            if tl.sum(need.to(tl.int32), axis=0) > 0:
                scale = max_norm / (norms + 1e-7)
                y = (x * scale[:, None]).to(w_ptr.dtype.element_ty)
                tl.store(ptrs, y, mask=need[:, None] & cmask[None, :])


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_emb",
        "N",
        "stride_row",
        "stride_col",
        "max_norm",
        "norm_type",
    ]
)
def _renorm_general_tle_kernel(
    w_ptr,
    flags_ptr,
    num_emb,
    N,
    stride_row,
    stride_col,
    max_norm,
    norm_type,
    F_CHUNK: tl.constexpr,
    TILE_N: tl.constexpr,
    NORM_MODE: tl.constexpr,
    IS_ROW_CONTIG: tl.constexpr,
):
    """Sparse, wide-N, and arbitrary-strided renormalization kernel with TLE UB staging."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_fchunks = (num_emb + F_CHUNK - 1) // F_CHUNK
    base = n_fchunks // nprog
    extra = n_fchunks % nprog
    fc0 = pid * base + tl.minimum(pid, extra)
    fc_cnt = base + tl.where(pid < extra, 1, 0)

    f_offs0 = tl.arange(0, F_CHUNK)
    c_offs0 = tl.arange(0, TILE_N)
    n_full_cols = N // TILE_N
    rem_cols = N - n_full_cols * TILE_N
    stride_row64 = stride_row.to(tl.int64)
    stride_col64 = stride_col.to(tl.int64)

    if IS_ROW_CONTIG:
        row_ub = tle.dsa.alloc(
            [TILE_N],
            dtype=w_ptr.dtype.element_ty,
            mem_addr_space=tle.dsa.ascend.UB,
        )

    for fc_i in range(0, fc_cnt):
        r_base = (fc0 + fc_i) * F_CHUNK
        f_rows = r_base + f_offs0
        f_mask = f_rows < num_emb
        f_vals = tl.load(flags_ptr + f_rows, mask=f_mask, other=0)
        if tl.sum(f_vals, axis=0) > 0:
            r_end = tl.minimum(r_base + F_CHUNK, num_emb)
            for r in range(r_base, r_end):
                f_r = tl.load(flags_ptr + r)
                if f_r != 0:
                    row_base = w_ptr + r.to(tl.int64) * stride_row64
                    # Single-tile fast path when the entire row fits in TILE_N.
                    if (n_full_cols == 1) and (rem_cols == 0) and IS_ROW_CONTIG:
                        ptrs = row_base + c_offs0
                        tle.dsa.copy(ptrs, row_ub, [TILE_N])
                        x = tle.dsa.to_tensor(row_ub).to(tl.float32)
                        if NORM_MODE == 0:
                            norm = tl.sqrt(tl.sum(x * x, axis=0))
                        elif NORM_MODE == 1:
                            norm = tl.sum(tl.abs(x), axis=0)
                        elif NORM_MODE == 2:
                            norm = tl.sum((x != 0.0).to(tl.float32), axis=0)
                        elif NORM_MODE == 3:
                            norm = tl.max(tl.abs(x), axis=0)
                        elif NORM_MODE == 4:
                            norm = tl.min(tl.abs(x), axis=0)
                        else:
                            abs_x = tl.abs(x)
                            if norm_type > 0.0:
                                powed = tl.where(
                                    abs_x > 0.0,
                                    tl.exp(norm_type * tl.log(abs_x)),
                                    0.0,
                                )
                                sum_p = tl.sum(powed, axis=0)
                                norm = tl.where(
                                    sum_p > 0.0,
                                    tl.exp((1.0 / norm_type) * tl.log(sum_p)),
                                    0.0,
                                )
                            else:
                                powed = tl.where(
                                    abs_x > 0.0,
                                    tl.exp(norm_type * tl.log(abs_x)),
                                    float("inf"),
                                )
                                sum_p = tl.sum(powed, axis=0)
                                norm = tl.where(
                                    sum_p > 0.0,
                                    tl.exp((1.0 / norm_type) * tl.log(sum_p)),
                                    0.0,
                                )
                        if norm > max_norm:
                            scale = max_norm / (norm + 1e-7)
                            out_ub = tle.dsa.to_buffer(
                                (x * scale).to(w_ptr.dtype.element_ty),
                                bind_buffer=row_ub,
                            )
                            tle.dsa.copy(out_ub, ptrs, [TILE_N])
                    else:
                        # Pass 1: accumulate row norm across column tiles.
                        if NORM_MODE == 4:
                            acc = float("inf")
                        else:
                            acc = 0.0

                        if IS_ROW_CONTIG:
                            for c_idx in range(0, n_full_cols):
                                p = row_base + c_idx * TILE_N + c_offs0
                                tle.dsa.copy(p, row_ub, [TILE_N])
                                x = tle.dsa.to_tensor(row_ub).to(tl.float32)
                                if NORM_MODE == 0:
                                    acc += tl.sum(x * x, axis=0)
                                elif NORM_MODE == 1:
                                    acc += tl.sum(tl.abs(x), axis=0)
                                elif NORM_MODE == 2:
                                    acc += tl.sum((x != 0.0).to(tl.float32), axis=0)
                                elif NORM_MODE == 3:
                                    acc = tl.maximum(acc, tl.max(tl.abs(x), axis=0))
                                elif NORM_MODE == 4:
                                    acc = tl.minimum(acc, tl.min(tl.abs(x), axis=0))
                                else:
                                    abs_x = tl.abs(x)
                                    if norm_type > 0.0:
                                        powed = tl.where(
                                            abs_x > 0.0,
                                            tl.exp(norm_type * tl.log(abs_x)),
                                            0.0,
                                        )
                                    else:
                                        powed = tl.where(
                                            abs_x > 0.0,
                                            tl.exp(norm_type * tl.log(abs_x)),
                                            float("inf"),
                                        )
                                    acc += tl.sum(powed, axis=0)
                            if rem_cols > 0:
                                col_offs = n_full_cols * TILE_N + c_offs0
                                cmask = col_offs < N
                                x = tl.load(
                                    row_base + col_offs, mask=cmask, other=0.0
                                ).to(tl.float32)
                                if NORM_MODE == 0:
                                    acc += tl.sum(x * x, axis=0)
                                elif NORM_MODE == 1:
                                    acc += tl.sum(tl.abs(x), axis=0)
                                elif NORM_MODE == 2:
                                    acc += tl.sum((x != 0.0).to(tl.float32), axis=0)
                                elif NORM_MODE == 3:
                                    acc = tl.maximum(acc, tl.max(tl.abs(x), axis=0))
                                elif NORM_MODE == 4:
                                    abs_x = tl.where(cmask, tl.abs(x), float("inf"))
                                    acc = tl.minimum(acc, tl.min(abs_x, axis=0))
                                else:
                                    abs_x = tl.abs(x)
                                    if norm_type > 0.0:
                                        powed = tl.where(
                                            (abs_x > 0.0) & cmask,
                                            tl.exp(norm_type * tl.log(abs_x)),
                                            0.0,
                                        )
                                    else:
                                        powed = tl.where(
                                            cmask,
                                            tl.where(
                                                abs_x > 0.0,
                                                tl.exp(norm_type * tl.log(abs_x)),
                                                float("inf"),
                                            ),
                                            0.0,
                                        )
                                    acc += tl.sum(powed, axis=0)
                        else:
                            n_col_tiles = (N + TILE_N - 1) // TILE_N
                            for c_idx in range(0, n_col_tiles):
                                col_offs = c_idx * TILE_N + c_offs0
                                cmask = col_offs < N
                                p = row_base + col_offs.to(tl.int64) * stride_col64
                                x = tl.load(p, mask=cmask, other=0.0).to(tl.float32)
                                if NORM_MODE == 0:
                                    acc += tl.sum(x * x, axis=0)
                                elif NORM_MODE == 1:
                                    acc += tl.sum(tl.abs(x), axis=0)
                                elif NORM_MODE == 2:
                                    acc += tl.sum((x != 0.0).to(tl.float32), axis=0)
                                elif NORM_MODE == 3:
                                    acc = tl.maximum(acc, tl.max(tl.abs(x), axis=0))
                                elif NORM_MODE == 4:
                                    abs_x = tl.where(cmask, tl.abs(x), float("inf"))
                                    acc = tl.minimum(acc, tl.min(abs_x, axis=0))
                                else:
                                    abs_x = tl.abs(x)
                                    if norm_type > 0.0:
                                        powed = tl.where(
                                            (abs_x > 0.0) & cmask,
                                            tl.exp(norm_type * tl.log(abs_x)),
                                            0.0,
                                        )
                                    else:
                                        powed = tl.where(
                                            cmask,
                                            tl.where(
                                                abs_x > 0.0,
                                                tl.exp(norm_type * tl.log(abs_x)),
                                                float("inf"),
                                            ),
                                            0.0,
                                        )
                                    acc += tl.sum(powed, axis=0)

                        if NORM_MODE == 0:
                            norm = tl.sqrt(acc)
                        elif NORM_MODE == 5:
                            norm = tl.where(
                                acc > 0.0,
                                tl.exp((1.0 / norm_type) * tl.log(acc)),
                                0.0,
                            )
                        else:
                            norm = acc

                        # Pass 2: rescale and store only when norm > max_norm.
                        if norm > max_norm:
                            scale = max_norm / (norm + 1e-7)
                            if IS_ROW_CONTIG:
                                for c_idx in range(0, n_full_cols):
                                    p = row_base + c_idx * TILE_N + c_offs0
                                    tle.dsa.copy(p, row_ub, [TILE_N])
                                    x = tle.dsa.to_tensor(row_ub).to(tl.float32)
                                    out_ub = tle.dsa.to_buffer(
                                        (x * scale).to(w_ptr.dtype.element_ty),
                                        bind_buffer=row_ub,
                                    )
                                    tle.dsa.copy(out_ub, p, [TILE_N])
                                if rem_cols > 0:
                                    col_offs = n_full_cols * TILE_N + c_offs0
                                    cmask = col_offs < N
                                    x = tl.load(
                                        row_base + col_offs, mask=cmask, other=0.0
                                    ).to(tl.float32)
                                    tl.store(
                                        row_base + col_offs,
                                        (x * scale).to(w_ptr.dtype.element_ty),
                                        mask=cmask,
                                    )
                            else:
                                n_col_tiles = (N + TILE_N - 1) // TILE_N
                                for c_idx in range(0, n_col_tiles):
                                    col_offs = c_idx * TILE_N + c_offs0
                                    cmask = col_offs < N
                                    p = row_base + col_offs.to(tl.int64) * stride_col64
                                    x = tl.load(p, mask=cmask, other=0.0).to(tl.float32)
                                    tl.store(
                                        p,
                                        (x * scale).to(w_ptr.dtype.element_ty),
                                        mask=cmask,
                                    )


def _embedding_renorm_impl(
    weight, indices, max_norm, norm_type, *, return_normalized_indices=False
):
    """In-place renormalization of indexed rows of a 2D embedding weight matrix."""
    logger.debug("GEMS_ASCEND EMBEDDING_RENORM_")
    assert weight.dim() == 2, "embedding_renorm_ expects a 2D weight matrix"

    num_embeddings, N = weight.shape
    flat_indices = indices.reshape(-1)
    num_idx = flat_indices.numel()

    if num_idx == 0:
        if return_normalized_indices:
            return weight, flat_indices
        return weight

    if num_embeddings == 0:
        raise IndexError("embedding_renorm_ index is out of range")

    max_norm_f = float(max_norm)
    norm_type_f = float(norm_type)
    norm_mode = _classify_norm_mode(norm_type_f)
    stride_row, stride_col = weight.stride(0), weight.stride(1)
    idx_stride = flat_indices.stride(0)
    num_vcores = _get_num_vector_cores(weight.device)

    with torch_device_fn.device(weight.device):
        # Stage 1: validate bounds, wrap negative indices, and deduplicate into
        # a compact int32 flag array (flags[num_embeddings] records OOB status).
        flags = torch.zeros(num_embeddings + 1, dtype=torch.int32, device=weight.device)
        if return_normalized_indices:
            norm_indices = torch.empty(num_idx, dtype=torch.int64, device=weight.device)
        else:
            norm_indices = flags
        mark_grid = (min(num_vcores, num_idx),)
        _mark_indices_tle_kernel[mark_grid](
            flat_indices,
            flags,
            norm_indices,
            num_idx,
            idx_stride,
            num_embeddings,
            CHUNK=_MARK_CHUNK,
            WRITE_NORM=return_normalized_indices,
        )
        if int(flags[num_embeddings].item()) != 0:
            raise IndexError("embedding_renorm_ index is out of range")

        if N == 0:
            if return_normalized_indices:
                return weight, norm_indices.reshape(indices.shape)
            return weight

        # Stage 2: dispatch strictly by hardware UB capacity, contiguity, and density.
        use_dense_2d = (
            (stride_col == 1)
            and (N <= _MAX_2D_BN)
            and (num_embeddings >= 8)
            and (num_idx * 8 >= num_embeddings)
        )
        if use_dense_2d:
            BN = max(_MIN_BN, triton.next_power_of_2(N))
            BM = min(64, max(1, _UB_2D_ELEM_BUDGET // BN))
            # Scale BM down within power-of-2 UB tiers so small tables still saturate cores.
            while BM > 8 and (num_embeddings // BM) < num_vcores:
                BM //= 2
            nfull = num_embeddings // BM
            renorm_grid = (min(num_vcores, max(1, nfull)),)
            _renorm_2d_dense_tle_kernel[renorm_grid](
                weight,
                flags,
                num_embeddings,
                N,
                stride_row,
                max_norm_f,
                norm_type_f,
                BM=BM,
                BN=BN,
                NORM_MODE=norm_mode,
            )
        else:
            tile_n = min(_GENERAL_MAX_TILE_N, max(_MIN_BN, triton.next_power_of_2(N)))
            n_fchunks = (num_embeddings + _GENERAL_F_CHUNK - 1) // _GENERAL_F_CHUNK
            renorm_grid = (min(num_vcores, max(1, n_fchunks)),)
            _renorm_general_tle_kernel[renorm_grid](
                weight,
                flags,
                num_embeddings,
                N,
                stride_row,
                stride_col,
                max_norm_f,
                norm_type_f,
                F_CHUNK=_GENERAL_F_CHUNK,
                TILE_N=tile_n,
                NORM_MODE=norm_mode,
                IS_ROW_CONTIG=(stride_col == 1),
            )

    if return_normalized_indices:
        return weight, norm_indices.reshape(indices.shape)
    return weight


class _AscendEmbeddingRenormFunction(torch.autograd.Function):
    """Preserve the differentiable bridge for in-place renormalization."""

    @staticmethod
    def forward(ctx, weight, indices, max_norm, norm_type):
        # The backward VJP needs pre-mutation values and normalized indices.
        pre_weight = weight.clone()
        out, norm_indices = _embedding_renorm_impl(
            weight,
            indices,
            max_norm,
            norm_type,
            return_normalized_indices=True,
        )
        ctx.save_for_backward(pre_weight, norm_indices)
        ctx.max_norm = max_norm
        ctx.norm_type = norm_type
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        from flag_gems.ops.embedding_renorm_backward import embedding_renorm_backward

        weight, indices = ctx.saved_tensors
        grad = embedding_renorm_backward(
            grad_output, weight, indices, ctx.max_norm, ctx.norm_type
        )
        return grad, None, None, None


def embedding_renorm_(weight, indices, max_norm, norm_type):
    logger.debug("GEMS_ASCEND EMBEDDING_RENORM_")
    if weight.requires_grad and torch.is_grad_enabled():
        return _AscendEmbeddingRenormFunction.apply(
            weight, indices, max_norm, norm_type
        )
    return _embedding_renorm_impl(weight, indices, max_norm, norm_type)
