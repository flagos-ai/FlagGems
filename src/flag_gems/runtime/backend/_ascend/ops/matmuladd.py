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
"""Fused matrix multiplication and broadcast bias on Ascend."""

import logging
from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to

logger = logging.getLogger(__name__)

_RUNTIME_SHAPE = (
    "m",
    "n",
    "k",
    "stride_am",
    "stride_ak",
    "stride_bk",
    "stride_bn",
    "stride_cm",
    "stride_cn",
)


@triton.jit(
    do_not_specialize=_RUNTIME_SHAPE, do_not_specialize_on_alignment=("a", "b", "bias")
)
def _matmuladd_vector(
    a,
    b,
    bias,
    out,
    m,
    n,
    k,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PACK: tl.constexpr = False,
    REFLOW: tl.constexpr = False,
    NEGATE: tl.constexpr = False,
):
    if REFLOW:
        # Crop a padded FP32 accumulator while adding the bias. The only
        # low-precision conversion is the store to the public output.
        cols = tl.cdiv(n, BLOCK_N)
        for tile in range(
            tl.program_id(0), tl.cdiv(m, BLOCK_K) * cols, tl.num_programs(0)
        ):
            row = tile // cols * BLOCK_K
            col = tile % cols * BLOCK_N
            src = tl.make_block_ptr(
                a, (m, n), (stride_am, 1), (row, col), (BLOCK_K, BLOCK_N), (1, 0)
            )
            dst = tl.make_block_ptr(
                out, (m, n), (n, 1), (row, col), (BLOCK_K, BLOCK_N), (1, 0)
            )
            rn = col + tl.arange(0, BLOCK_N)
            cv = tl.load(bias + rn, rn < n, 0)
            acc = tl.load(src, boundary_check=(0, 1), padding_option="zero")
            result = (acc + cv[None, :].to(tl.float32)).to(out.dtype.element_ty)
            tl.store(dst, result, boundary_check=(0, 1))
    elif PACK and BLOCK_K != 0:
        # Deinterleave adjacent pairs in UB. The last odd lane may be
        # outside the view, so the DMA stops at the last even element.
        cols = tl.cdiv(n.to(tl.int64), BLOCK_N)
        for tile in range(
            tl.program_id(0),
            tl.cdiv(m.to(tl.int64), BLOCK_K) * cols,
            tl.num_programs(0),
        ):
            ri = tile // cols * BLOCK_K + tl.arange(0, BLOCK_K)
            rj = tile % cols * BLOCK_N * 2 + tl.arange(0, BLOCK_N * 2)
            src = bias + ri[:, None].to(tl.int64) * stride_cm + rj[None, :]
            values = tl.load(
                src, (ri[:, None] < m) & (rj[None, :] < n.to(tl.int64) * 2 - 1), 0
            )
            even, _ = tl.split(tl.reshape(values, (BLOCK_K, BLOCK_N, 2)))
            col = tile % cols * BLOCK_N + tl.arange(0, BLOCK_N)
            tl.store(
                out + ri[:, None].to(tl.int64) * n + col[None, :],
                even,
                (ri[:, None] < m) & (col[None, :] < n),
            )
    elif BLOCK_K == 0:
        elements = m.to(tl.int64) * n
        for tile in range(
            tl.program_id(0), tl.cdiv(elements, BLOCK_N), tl.num_programs(0)
        ):
            offsets = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            safe = tl.minimum(offsets, elements - 1)
            bv = tl.load(bias + (safe // n) * stride_cm + (safe % n) * stride_cn)
            if PACK:
                result = -bv if NEGATE else bv
            else:
                # An empty sum contributes positive zero, even for -0 bias.
                bits = bv.to(tl.float32).to(tl.uint32, bitcast=True)
                result = tl.where(bits == 0x80000000, 0, bits).to(
                    tl.float32, bitcast=True
                )
            tl.store(out + offsets, result, offsets < elements)
    elif BLOCK_N == 1:
        # When both reductions are contiguous, assign one dot per program.
        index = tl.program_id(0)
        row = index // n
        col = index % n
        rk = tl.arange(0, BLOCK_K)
        av = tl.load(a + row.to(tl.int64) * stride_am + rk, rk < k, 0)
        bv = tl.load(b + col.to(tl.int64) * stride_bn + rk, rk < k, 0)
        cv = tl.load(bias + row.to(tl.int64) * stride_cm + col.to(tl.int64) * stride_cn)
        acc = tl.sum(av.to(tl.float32) * bv.to(tl.float32), 0)
        tl.store(out + index, acc + cv.to(tl.float32))
    else:
        # One vector program per short row. Read the entire RHS panel once,
        # then reduce along K without gathering or transposing columns.
        row = tl.program_id(0)
        rk = tl.arange(0, BLOCK_K)
        rn = tl.arange(0, BLOCK_N)
        av = tl.load(a + row.to(tl.int64) * stride_am + rk, rk < k, 0)
        bv = tl.load(
            b + rk[:, None] * stride_bk + rn[None, :],
            (rk[:, None] < k) & (rn[None, :] < n),
            0,
        )
        cv = tl.load(bias + row.to(tl.int64) * stride_cm + rn, rn < n, 0)
        acc = tl.sum(av[:, None].to(tl.float32) * bv.to(tl.float32), 0)
        tl.store(out + row * n + rn, acc + cv.to(tl.float32), rn < n)


@triton.jit(do_not_specialize=_RUNTIME_SHAPE)
def _matmuladd_dense_cube(
    a,
    b,
    bias,
    out,
    ones,
    zeros,
    m,
    n,
    k,
    stride_am,
    stride_bk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLUMN_MAJOR: tl.constexpr,
    MASK_M: tl.constexpr,
    SPLIT_N: tl.constexpr,
    STAGE: tl.constexpr,
):
    # A short reduction can keep its output on Cube if each write starts
    # on an aligned column. Process complete narrow strips without shifting
    # the last wide strip or reading a bias outside the selected columns.
    WIDTHS: tl.constexpr = (BLOCK_N, 64)
    if not COLUMN_MAJOR and not STAGE:
        stride_am = tl.multiple_of(stride_am, 16)
        stride_bk = tl.multiple_of(stride_bk, 16)
    if STAGE:
        pitch = tl.cdiv(n, BLOCK_N) * BLOCK_N
    else:
        pitch = tl.multiple_of(n, 16)
    for part in tl.static_range(0, 2 if SPLIT_N else 1):
        if part == 0:
            tiles_n = pitch // BLOCK_N
            origin = 0
        else:
            origin = pitch // BLOCK_N * BLOCK_N
            tiles_n = (pitch - origin) // WIDTHS[part]
        tiles = tl.cdiv(m, BLOCK_M) * tiles_n
        for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
            row = (tile // tiles_n * BLOCK_M).to(tl.int64)
            col = (tile % tiles_n * WIDTHS[part] + origin).to(tl.int64)
            rows = tl.arange(0, BLOCK_M)
            cols = tl.arange(0, WIDTHS[part])
            rk = tl.arange(0, BLOCK_K)
            if COLUMN_MAJOR or STAGE:
                # Read each contiguous axis in its original layout. These
                # paths have one K panel, so there is no partial sum to spill.
                rm = row + rows
                rn = col + cols
                if COLUMN_MAJOR:
                    lhs = a + rm[:, None] + rk[None, :] * stride_am
                    rhs = b + rk[:, None] + rn[None, :] * stride_bk
                else:
                    lhs = a + rm[:, None] * stride_am + rk[None, :]
                    rhs = b + rk[:, None] * stride_bk + rn[None, :]
                if STAGE:
                    av = tl.load(lhs, (rm[:, None] < m) & (rk[None, :] < k), 0)
                    bv = tl.load(rhs, (rk[:, None] < k) & (rn[None, :] < n), 0)
                elif MASK_M:
                    av = tl.load(lhs, (rm[:, None] < m) & (rk[None, :] < k), 0)
                    bv = tl.load(rhs, rk[:, None] < k, 0)
                else:
                    av = tl.load(lhs, rk[None, :] < k, 0)
                    bv = tl.load(rhs, rk[:, None] < k, 0)
                acc = tl.dot(av, bv, allow_tf32=False)
            else:
                lhs_ptr = a + row * stride_am + rows[:, None] * stride_am + rk[None, :]
                rhs_ptr = b + col + rk[:, None] * stride_bk + cols[None, :]
                acc = tl.zeros((BLOCK_M, WIDTHS[part]), tl.float32)
                for _ in range(k // BLOCK_K):
                    if MASK_M:
                        av = tl.load(lhs_ptr, row + rows[:, None] < m, 0)
                    else:
                        av = tl.load(lhs_ptr)
                    acc = tl.dot(av, tl.load(rhs_ptr), acc, allow_tf32=False)
                    lhs_ptr += BLOCK_K
                    rhs_ptr += BLOCK_K * stride_bk

            if not STAGE:
                # A rank-one Cube update adds the row bias without an FP16/BF16
                # intermediate store or a Cube-to-Vector accumulator handoff.
                rank_a = tle.dsa.alloc(
                    [BLOCK_M, 32],
                    dtype=a.dtype.element_ty,
                    mem_addr_space=tle.dsa.ascend.L1,
                )
                rank_b = tle.dsa.alloc(
                    [32, WIDTHS[part]],
                    dtype=b.dtype.element_ty,
                    mem_addr_space=tle.dsa.ascend.L1,
                )
                ones_block = tl.make_block_ptr(
                    ones, (BLOCK_M, 32), (32, 1), (0, 0), (BLOCK_M, 32), (1, 0)
                )
                zeros_block = tl.make_block_ptr(
                    zeros,
                    (32, WIDTHS[part]),
                    (WIDTHS[part], 1),
                    (0, 0),
                    (32, WIDTHS[part]),
                    (1, 0),
                )
                bias_block = tl.make_block_ptr(
                    bias + col,
                    (1, WIDTHS[part]),
                    (WIDTHS[part], 1),
                    (0, 0),
                    (1, WIDTHS[part]),
                    (1, 0),
                )
                tle.dsa.copy(ones_block, rank_a, [BLOCK_M, 32])
                tle.dsa.copy(zeros_block, rank_b, [32, WIDTHS[part]])
                bias_row = tle.dsa.subview(rank_b, (0, 0), (1, WIDTHS[part]), (1, 1))
                tle.dsa.copy(bias_block, bias_row, [1, WIDTHS[part]])
                acc = tl.dot(
                    tle.dsa.to_tensor(rank_a, writable=False),
                    tle.dsa.to_tensor(rank_b, writable=False),
                    acc,
                    allow_tf32=False,
                )
            out_ptr = out + row * pitch + col + rows[:, None] * pitch + cols[None, :]
            if MASK_M:
                tl.store(out_ptr, acc, row + rows[:, None] < m)
            else:
                tl.store(out_ptr, acc)


@triton.jit(
    do_not_specialize=_RUNTIME_SHAPE,
    do_not_specialize_on_alignment=("a", "b", "bias"),
)
def _matmuladd_strided_cube(
    a,
    b,
    bias,
    out,
    m,
    n,
    k,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COLUMN_MAJOR: tl.constexpr,
    SINGLE_PANEL: tl.constexpr,
    ROW_BIAS: tl.constexpr,
    REUSE_B: tl.constexpr,
):
    if BLOCK_K == 1 and REUSE_B:
        # Each Vector core owns consecutive rows. Keep one strip of both
        # RHS and bias in UB, then issue contiguous stores one row at a time.
        cols = tl.arange(0, BLOCK_N)
        for stripe in range(tl.cdiv(n, BLOCK_N)):
            rn = stripe * BLOCK_N + cols
            bv = tl.load(b + rn, rn < n, 0).to(tl.float32)
            cv = tl.load(bias + rn, rn < n, 0).to(tl.float32)
            chunk = tl.cdiv(m, tl.num_programs(0))
            first = chunk * tl.program_id(0)
            for r in range(first, tl.minimum(m, first + chunk)):
                av = tl.load(a + r.to(tl.int64) * stride_am).to(tl.float32)
                tl.store(out + r.to(tl.int64) * n + rn, av * bv + cv, rn < n)
        return

    tiles_n = tl.cdiv(n, BLOCK_N)
    tiles = tl.cdiv(m, BLOCK_M) * tiles_n
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        if REUSE_B:
            # Adjacent cores consume the same B stripe before moving right.
            tiles_m = tl.cdiv(m, BLOCK_M)
            row = (tile % tiles_m) * BLOCK_M
            col = (tile // tiles_m) * BLOCK_N
        else:
            row = (tile // tiles_n) * BLOCK_M
            col = (tile % tiles_n) * BLOCK_N
        rm = row + tl.arange(0, BLOCK_M)
        rn = col + tl.arange(0, BLOCK_N)
        rm_safe = tl.minimum(rm, m - 1)
        rn_safe = tl.minimum(rn, n - 1)
        m_valid = rm < m
        n_valid = rn < n
        valid = m_valid[:, None] & n_valid[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        if BLOCK_K == 1:
            # Outer product: no reduction or Cube padding is required.
            av = tl.load(
                a + row.to(tl.int64) * stride_am + tl.arange(0, BLOCK_M) * stride_am,
                m_valid,
                0,
            )
            bv = tl.load(b + rn, n_valid, 0)
            acc = av[:, None].to(tl.float32) * bv[None, :].to(tl.float32)
        elif SINGLE_PANEL and COLUMN_MAJOR:
            lhs = tl.make_block_ptr(
                b, (n, k), (stride_bn, 1), (col, 0), (BLOCK_N, BLOCK_K), (1, 0)
            )
            rhs = tl.make_block_ptr(
                a, (k, m), (stride_ak, 1), (0, row), (BLOCK_K, BLOCK_M), (1, 0)
            )
            av = tl.load(lhs, boundary_check=(0, 1), padding_option="zero")
            bv = tl.load(rhs, boundary_check=(0, 1), padding_option="zero")
            acc = tl.trans(tl.dot(av, bv, allow_tf32=False))
        else:
            # Each block pointer has a physically contiguous axis. Express
            # that invariant directly so the backend can lower the DMA.
            if COLUMN_MAJOR:
                a_strides = (1, stride_ak)
                b_strides = (1, stride_bn)
            else:
                a_strides = (stride_am, 1)
                b_strides = (stride_bk, 1)
            lhs = tl.make_block_ptr(
                a,
                (m, k),
                a_strides,
                (row, 0),
                (BLOCK_M, BLOCK_K),
                (0, 1) if COLUMN_MAJOR else (1, 0),
            )
            rhs = tl.make_block_ptr(
                b,
                (k, n),
                b_strides,
                (0, col),
                (BLOCK_K, BLOCK_N),
                (0, 1) if COLUMN_MAJOR else (1, 0),
            )
            if SINGLE_PANEL:
                av = tl.load(lhs, boundary_check=(0, 1), padding_option="zero")
                bv = tl.load(rhs, boundary_check=(0, 1), padding_option="zero")
                acc = tl.dot(av, bv, allow_tf32=False)
            else:
                for _ in range(tl.cdiv(k, BLOCK_K)):
                    av = tl.load(lhs, boundary_check=(0, 1), padding_option="zero")
                    bv = tl.load(rhs, boundary_check=(0, 1), padding_option="zero")
                    acc = tl.dot(av, bv, acc, allow_tf32=False)
                    lhs = tl.advance(lhs, (0, BLOCK_K))
                    rhs = tl.advance(rhs, (BLOCK_K, 0))
        # Widen scalar global bases while keeping offsets inside a tile small.
        dr = rm_safe - row
        dc = rn_safe - col
        bias_base = bias + row.to(tl.int64) * stride_cm + col.to(tl.int64) * stride_cn
        if ROW_BIAS:
            bv = tl.load(bias + rn, n_valid, 0)[None, :]
        else:
            cv = (
                dr[:, None].to(tl.int64) * stride_cm
                + dc[None, :].to(tl.int64) * stride_cn
            )
            bv = tl.load(bias_base + cv, valid, 0)
        dest = tl.make_block_ptr(
            out, (m, n), (n, 1), (row, col), (BLOCK_M, BLOCK_N), (1, 0)
        )
        result = (acc + bv.to(tl.float32)).to(out.dtype.element_ty)
        tl.store(dest, result, boundary_check=(0, 1))


@lru_cache
def _device_cores(device):
    properties = torch_device_fn.get_device_properties(device)
    if min(properties.cube_core_num, properties.vector_core_num) <= 0:
        raise RuntimeError("Invalid Ascend core count")
    return properties.cube_core_num, properties.vector_core_num


_RANK_TEMPLATES = {}


def _rank_templates(device, dtype, bm, bn):
    key = (device, dtype, bm, bn)
    if key not in _RANK_TEMPLATES:
        if torch_device_fn.is_current_stream_capturing():
            return None
        # Publish read-only templates only once their host-to-device copy is
        # complete, so streams never depend on the stream that created them.
        left = bm * 32
        host = torch.zeros(left + 32 * bn, dtype=dtype, device="cpu")
        host[:left].fill_(1)
        data = host.to(device=device, non_blocking=False)
        _RANK_TEMPLATES.setdefault(key, (data[:left], data[left:]))
    return _RANK_TEMPLATES[key]


def _dense_tiles(m, n, k, itemsize, cores):
    # Two 128 KiB operand panels and a 128 KiB FP32 accumulator fit on Cube.
    # Score the busiest core's work and prefer one populated wave to idle cores
    # when several geometries have the same transfer cost.
    if m <= 32 and n % 32 == 0 and k % 256 == 0:
        return 16 if m <= 16 else 32, 32, 512 if k % 512 == 0 else 256
    candidates = []
    for bm, bn in (
        (64, 64),
        (64, 128),
        (64, 256),
        (128, 64),
        (128, 128),
        (128, 256),
        (256, 128),
    ):
        if m % bm or n % bn:
            continue
        blocks = (m // bm) * (n // bn)
        waves = triton.cdiv(blocks, cores)
        for bk in (256, 128, 64):
            if k % bk == 0 and itemsize * max(bm, bn) * bk <= 128 * 1024:
                transfer = waves * (bm + bn) * k * itemsize
                panels = waves * (k // bk)
                # A panel transition costs roughly a 64x128 half tile of DMA.
                cost = transfer + panels * 16384
                if itemsize == 4:
                    # FP32 is compute bound. Minimize the busiest core's
                    # accumulator work, charging four 16x16 tiles per epilogue.
                    cost = waves * (bm * bn + 1024)
                candidates.append((cost, -min(cores, blocks), -bn, bm, bn, bk))
                break
    if not candidates:
        return None
    _, _, _, bm, bn, bk = min(candidates)
    # On short reductions, the final rank-one update dominates repeated
    # narrow tiles. Beyond a wave of 64 KiB accumulators, require full
    # 128 KiB output tiles to amortize that update.
    if k <= 128 and m * n > cores * 128 * 128 and bm * bn < 128 * 256:
        return None
    return bm, bn, bk


def _materialize_negative(x):
    """Read the logical value of a lazy negative view without mutating storage."""
    if not x.is_neg() or not x.numel():
        return x
    # Triton receives the storage pointer, without PyTorch's negative bit.
    # Represent scalars and vectors as one row for the strided copy.
    rows, cols = (1,) * (2 - x.ndim) + tuple(x.shape)
    sm, sn = (0,) * (2 - x.ndim) + x.stride()
    packed = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _, vectors = _device_cores(x.device)
        grid = (min(vectors, triton.cdiv(x.numel(), 512)),)
        _matmuladd_vector[grid](
            x,
            x,
            x,
            packed,
            rows,
            cols,
            0,
            sm,
            sn,
            sm,
            sn,
            sm,
            sn,
            512,
            0,
            PACK=True,
            NEGATE=True,
        )
    return packed


def matmuladd(input, other, bias):
    """Return input @ other + bias as a fresh contiguous Ascend tensor.

    The two matrices have shapes (M, K) and (K, N). Accumulate in FP32,
    broadcast bias to (M, N), then round once to the input dtype.
    """
    logger.debug("GEMS_ASCEND MATMULADD")
    if input.ndim != 2 or other.ndim != 2 or input.shape[1] != other.shape[0]:
        raise AssertionError("Incompatible dimensions")
    m, k = input.shape
    n = other.shape[1]
    if not broadcastable_to(bias.shape, (m, n)):
        raise AssertionError("Incompatible input shape")
    out = torch.empty((m, n), device=input.device, dtype=input.dtype)
    if m == 0 or n == 0:
        return out

    if k:
        input = _materialize_negative(input)
        other = _materialize_negative(other)
    bias = _materialize_negative(bias)
    bias_shape = (1,) * (2 - bias.ndim) + tuple(bias.shape)
    bias_strides = (0,) * (2 - bias.ndim) + bias.stride()
    stride_cm, stride_cn = (
        0 if size == 1 else stride for size, stride in zip(bias_shape, bias_strides)
    )
    stride_am, stride_ak = input.stride()
    stride_bk, stride_bn = other.stride()
    args = (
        input,
        other,
        bias,
        out,
        m,
        n,
        k,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
    )
    with torch_device_fn.device(input.device):
        cubes, vectors = _device_cores(input.device)
        short_rows = (
            m <= vectors
            and n <= 64
            and k <= 128
            and stride_ak == stride_bn == 1
            and (stride_cn == 1 or n == 1)
            and stride_bk >= n
        )
        dots = m * n <= vectors and k <= 64 and stride_ak == stride_bk == 1
        if k == 0 or short_rows or dots:
            if k == 0:
                block_out, block_k = 1024, 0
            elif dots:
                block_out, block_k = 1, 64
            else:
                # Small rows share one reduction panel to avoid switching
                # binaries as the contiguous row crosses a DMA line.
                block_out = 32 if n <= 32 else 64
                block_k = 64 if k <= 64 else 128
            grid = (
                min(vectors, triton.cdiv(m * n, block_out)) if k == 0 or dots else m,
            )
            _matmuladd_vector[grid](
                *args,
                BLOCK_N=block_out,
                BLOCK_K=block_k,
                enable_fp_fusion=False,
            )
        else:
            _launch_cube(args, cubes)
    return out


def _row_panel(x):
    """Pack a non-row operand once, respecting both input strides."""
    m, n = x.shape
    sm, sn = x.stride()
    if sn == 1 and sm >= n:
        return x
    packed = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _, vectors = _device_cores(x.device)
    # Use more Vector cores if a short gather fits in one wave.
    if sn == 2 and sm >= 2 * n - 1:
        rows, chunk = 8, 128
        tiles = triton.cdiv(m, rows) * triton.cdiv(n, chunk)
    else:
        rows, chunk = 0, 256 if m * n <= vectors * 256 else 512
        tiles = triton.cdiv(m * n, chunk)
    grid = (min(vectors, tiles),)
    _matmuladd_vector[grid](
        x, x, x, packed, m, n, 0, sm, sn, sm, sn, sm, sn, chunk, rows, PACK=True
    )
    return packed


def _cube_layout(m, n, k, sam, sak, sbk, sbn, itemsize, cubes):
    """Choose a physically aligned Cube layout or a bounded staging area."""
    column = sam == sbk == 1 and sak >= m and sbn >= k
    row = sak == sbn == 1 and sam >= k and sbk >= n
    short = itemsize == 2 and 1 < k <= 128
    split = stage = False
    tile = None
    if row and sam % 16 == sbk % 16 == 0 and (k > 128 or (short and k % 64 == 0)):
        tile = _dense_tiles(m, n, k, itemsize, cubes)
        if short and tile is None and m >= 64 and n % 64 == 0:
            bk = 64 if k <= 64 else 128
            if m % 64 and m * n <= cubes * 128 * 256:
                # Cover partial rows with one masked transfer per tile.
                if n % 256 == 0:
                    tile = (64, 256, bk)
                elif n % 128 == 0:
                    tile = (128, 128, bk)
                else:
                    tile = (64, 64, bk)
            elif m % 128 == 0 and n >= 256 and n % 128:
                tile = (128, 256, bk)
                split = True
    elif short and column and m >= 64 and n % 64 == 0:
        tile = (128 if m % 128 == 0 else 64, 64, 128)
    if tile is None and short and n % 64 and m >= 64 and n >= 64:
        # A single wave bounds the FP32 workspace and eliminates the
        # mixed-kernel transpose or unaligned partial-column write.
        if column:
            tile = (64, 64, 128)
        elif row and sam == k and sbk == n:
            if triton.cdiv(m, 64) * triton.cdiv(n, 64) <= cubes:
                # Merge adjacent output blocks when the original mixed
                # kernel would spend a single wave on the handoff.
                tile = (64, 128, 128)
            elif n >= 2 * 512:
                # Wider rows amortize the extra pass over two full strips.
                tile = (128, 128, 128) if k % 64 == 0 else (64, 256, 128)
        if tile is not None:
            bm, bn, bk = tile
            stage = triton.cdiv(m, bm) * triton.cdiv(n, bn) <= cubes
            if not stage:
                tile = None
    return tile, column, split, stage


def _launch_cube(args, cubes):
    a, b, bias, out, m, n, k, sam, sak, sbk, sbn, scm, scn = args
    itemsize = a.element_size()
    # Only contiguous row bias can use the rank-one Cube update.
    if (
        scm == 0
        and scn == 1
        and a.dtype == b.dtype == bias.dtype
        and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        tile, column, split, stage = _cube_layout(
            m, n, k, sam, sak, sbk, sbn, itemsize, cubes
        )
        if tile is not None:
            bm, bn, bk = tile
            templates = (a, b) if stage else _rank_templates(a.device, a.dtype, bm, bn)
            if templates is not None:
                tm = triton.cdiv(m, bm)
                tn = triton.cdiv(n, bn) if stage else n // bn
                dest = (
                    torch.empty(
                        (tm * bm, tn * bn), device=a.device, dtype=torch.float32
                    )
                    if stage
                    else out
                )
                long_k = k >= 4 * bk or bm <= 32
                _matmuladd_dense_cube[(min(cubes, tm * tn),)](
                    a,
                    b,
                    bias,
                    dest,
                    *templates,
                    m,
                    n,
                    k,
                    sak if column else sam,
                    sbn if column else sbk,
                    bm,
                    bn,
                    bk,
                    column,
                    not stage and (bm <= 32 or m % bm != 0),
                    split,
                    stage,
                    num_stages=3 if long_k else 2,
                    sync_solver=False if itemsize == 4 or long_k else None,
                    unit_flag=True if long_k else None,
                )
                if stage:
                    if column:
                        vm, vn = 32, 128
                    elif bm == 64 and bn == 128:
                        vm, vn = 16, 256
                    else:
                        vm, vn = 8, 512
                    vectors = _device_cores(a.device)[1]
                    grid = (min(vectors, triton.cdiv(m, vm) * triton.cdiv(n, vn)),)
                    _matmuladd_vector[grid](
                        dest,
                        dest,
                        bias,
                        out,
                        m,
                        n,
                        k,
                        tn * bn,
                        1,
                        0,
                        0,
                        0,
                        1,
                        vn,
                        vm,
                        REFLOW=True,
                        num_stages=2,
                    )
                return

    # Mixed physical orders can be lowered incorrectly for rectangular
    # block pointers. Keep a matched column pair, or pack only the operands
    # that need it so both operands use row panels for every K iteration.
    column = sam == sbk == 1 and sak >= m and sbn >= k
    if not column:
        a = _row_panel(a)
        b = _row_panel(b)
    sam, sak = a.stride()
    sbk, sbn = b.stride()
    args = (a, b, bias, out, m, n, k, sam, sak, sbk, sbn, scm, scn)
    row_bias = scm == 0 and scn == 1
    bm, bn, bk = (16, 32, 64) if m <= 16 else (64, 64, 128)
    capacity = cubes
    reuse_b = False
    if k == 1 and sbn == 1 and row_bias:
        capacity = _device_cores(a.device)[1]
        # In one wave a small 2D panel amortizes the scalar loads. For
        # repeated waves partition by rows so each core keeps B resident.
        bm, bn, bk = 4, 2048, 1
        reuse_b = m >= capacity * bm
        if not reuse_b:
            bn = min(bn, max(256, triton.next_power_of_2(n)))
    elif (
        row_bias and m <= 16 and not column and k <= bk and triton.cdiv(n, 256) >= cubes
    ):
        bm, bn = 128, 128
    elif m > 16 and k <= 256:
        # A 2D strided bias epilogue materializes int64 offsets in UB,
        # capping tile area to 8192 (fp16/bf16) or 4096 (fp32) elements.
        if k > bk and (row_bias or itemsize == 2):
            bn, bk = 128, 256
        if column and k <= 128 and itemsize == 2:
            # The transposed product reads M along the contiguous axis.
            if m % 128 == 0 or triton.cdiv(m, 128) * triton.cdiv(n, 64) >= cubes:
                bm = 128
        elif (
            row_bias and not column and triton.cdiv(m, 64) * triton.cdiv(n, 64) > cubes
        ):
            bk = max(64, triton.next_power_of_2(k))
            if itemsize * bk * 256 <= 128 * 1024:
                # Full K rows make square tiles cheaper at a partial N edge.
                bm, bn = (128, 128) if k == bk and n % 256 else (64, 256)
                reuse_b = sbk * itemsize % 32 != 0 or sam * itemsize % 32 != 0
    tiles = m if bk == 1 and reuse_b else triton.cdiv(m, bm) * triton.cdiv(n, bn)
    grid = (min(capacity, tiles),)
    _matmuladd_strided_cube[grid](
        *args,
        bm,
        bn,
        bk,
        column,
        k <= bk,
        row_bias,
        reuse_b,
        num_stages=2,
    )
