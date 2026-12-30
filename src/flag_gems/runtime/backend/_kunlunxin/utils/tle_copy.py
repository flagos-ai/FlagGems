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

"""tle implementation of the pure-copy operators.

Two kernels cover the copies tle can express:

* `_tle_tile_copy_kernel` -- both sides contiguous, same dtype: one flat TMA
  tile GM -> LM -> GM on the `tle.gpu` cluster path. This is the throughput path
  (1.5-1.7x the pointwise kernel up to ~16M elements on KL3, level with
  `aten::copy_` above that), and with `_tile_launch` reusing the compiled kernel
  it is also what small copies ride on, where the host side of a launch is the
  whole cost.
* `_tle_dsa_row_copy_kernel` -- everything else, on the `tle.dsa` SDNN path. It
  moves rows of a contiguous run through a uni_sram buffer, with independent
  src/dst row strides: the shape the DMA engine actually has, and the same one
  the hand-written `memcpy_2d_sdnn.xpu` uses (`dma_cfg_2d(loop, dst_stride,
  src_stride)`). Broadcast rows (src row stride 0) and overlapping reads come
  for free, and `CONVERT` casts on the tensor side between the two transfers, so
  a dtype-changing `copy_` stays on the same kernel. It replaced a `tle.gpu`
  element-wise gather, which moved the same bytes ~200x slower than the fallback
  did (4096x4096 f32 strided window: 32.8ms, against 157us for `aten::copy_` and
  114us here).

Anything outside that envelope makes `tle_copy` return False and the caller
keeps its own fallback. Measured on KL3, the dsa path is out when:

* the copy needs a dtype `tle.dsa` cannot handle. A pure move goes as a 1-, 2- or
  4-byte bit pattern (`_DSA_MOVE_DTYPE`), with an 8-byte element split into two
  4-byte ones, which needs `stride(-1) == 1`; a converting copy needs the real
  element types on both sides (`_DSA_BUF_DTYPE` / `_DSA_VAL_DTYPE`) and cannot
  widen an integer into a float, which the SDNN cast turns into zeros
* the innermost dimension is not unit-stride on *both* sides. A stride inside
  the row would need a third DMA level; asking for it moves the wrong elements
  without any diagnostic. A real transpose lands here, as does a destination
  like `y[::2]`
* the layout still needs more than `MAX_COPY_RANK` dimensions after collapsing
"""

import logging
import math
import os

import torch
import triton
import triton.language as tl
from triton.runtime import driver

logger = logging.getLogger(__name__)

try:
    # `.language` carries both surfaces: `tle.gpu` for the cluster/LM path and
    # `tle.dsa` for the SDNN one.
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    # Importing `.language` succeeds even on triton builds that expose only a
    # subset of the tile-language surface: a submodule can be present yet still
    # be missing the specific symbols a kernel body uses (submodules/attrs
    # resolve lazily). The copy kernels reference the symbols probed below; if
    # any is absent, Triton would not fail until it walks the kernel body for its
    # cache key at warmup -- e.g. `AttributeError: module '...tle.language.dsa'
    # has no attribute 'UNI_SRAM'`. Probe them up front so tle_copy() returns
    # False and the caller keeps its aten fallback instead of raising.
    _HAS_TLE = (
        hasattr(tle, "gpu")
        and hasattr(tle, "dsa")
        and all(hasattr(tle.gpu, a) for a in ("alloc", "lmem", "copy"))
        and all(hasattr(tle.dsa, a) for a in ("UNI_SRAM", "alloc", "copy", "to_tensor"))
    )
except ImportError:  # triton without the XPU tile-language extension
    _HAS_TLE = False

# tritonxpu-tle-core-tiling hands each of the 64 cores whole rows of the tile.
CORE_NUM = 64
# LM per core for the tile path. triton/docs/xpu3/tle_user_guide.md quotes ~2KB
# as the budget and test/tle/test_tle_copy_1d.py sizes its block that way, but
# 4KB still compiles and is measurably better on large tensors (fp16 2**28:
# 630us -> 577us, i.e. level with aten::copy_); 8KB fails to allocate.
LM_BYTES_PER_CORE = 4096
# uni_sram per program on the dsa path, and the bytes per row inside that tile.
# The row is what one DMA descriptor moves, so it wants to be a few KB; the tile
# is the on-chip buffer, which the multi-buffer allocator replicates.
DSA_TILE_BYTES = 32768
DSA_ROW_BYTES = 4096
# Square tile for the on-chip transpose. 2048x2048 f16 on KL3: 64 -> 34us,
# 128 -> 15.3us, 256 -> 12.9us, 512 -> 23us, so 256 is the sweet spot and
# beats `aten::copy_` (13.9us). The f32 curve is flat from 128 (22.4us) to 256
# (21.5us), also ahead of `aten::copy_` (24.1us). 1-byte elements (i8, which
# also carries bool) fault the SDNN trans kernel itself (error 719), so the
# transpose branch keeps them out and the caller's pointwise fallback runs.
DSA_TRANS_TILE = 256
# Dimensions the copy addresses: two in the tile, the rest in the grid.
MAX_COPY_RANK = 5

# dtypes verified on KL3. torch.bool is absent on purpose: i1 is packed in LM and
# comes back corrupted, so bool tensors move through an int8 view (_byte_view).
_TL_DTYPE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
}

# What the SDNN DMA moves. A pure move only cares about the width, and the
# widths that work are 1, 2 and 4 bytes -- with the 4-byte transfer spelled f32,
# because int32 compiles and then faults with an illegal access and int64 is
# rejected as "Unsupported dma dst data type". Both do so for a plain
# `tl.load`/`tl.store` kernel launched with `is_sdnn=True`, so they are backend
# gaps rather than something this kernel could spell differently; viewing the
# bits as f32 sidesteps them, since a copy never does arithmetic on the value.
_DSA_MOVE_DTYPE = {1: torch.int8, 2: torch.int16, 4: torch.float32}

# A converting copy does look at the element type: the buffer holds real `SRC`
# values and the cast produces real `DST` ones. bf16 is missing from the buffer
# side because a bf16 uni_sram buffer fails to build ("element types do not
# match" on `bufferization.to_tensor`); as a cast *target* it is fine, since that
# is a store rather than a buffer.
_DSA_BUF_DTYPE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
}
_DSA_VAL_DTYPE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
}


@triton.jit
def _tle_tile_copy_kernel(src_desc, dst_desc, BLOCK: tl.constexpr, DTYPE: tl.constexpr):
    """Flat TMA tile: the descriptor lowering clamps the tail block itself."""
    pid = tl.program_id(0)
    buf = tle.gpu.alloc([BLOCK], dtype=DTYPE, layout=None, scope=tle.gpu.lmem)
    tle.gpu.copy(src_desc, buf, [BLOCK], [pid * BLOCK])
    tle.gpu.copy(buf, dst_desc, [BLOCK], [pid * BLOCK])


@triton.jit(
    # None of these change the code, only the data it moves, so specializing on
    # them buys nothing and costs a kernel per class. That matters because the
    # callers allocate a fresh `out` per call and the XPU allocator hands back
    # pointers from varying divisibility classes: with specialization on, a
    # repeated call keeps reloading a kernel. Measured over one sweep of six
    # strided copies, 482s of wall clock against 12s, and the two worst shapes
    # went from 14.7ms and 25.0ms per call to 334us and 199us.
    do_not_specialize=[
        "src_ptr",
        "dst_ptr",
        "rows",
        "cols",
        "s_row",
        "t_row",
        "s_col",
        "row_blocks",
        "d2",
        "d3",
        "d4",
        "s2",
        "s3",
        "s4",
        "t2",
        "t3",
        "t4",
    ]
)
def _tle_dsa_row_copy_kernel(
    src_ptr,
    dst_ptr,
    rows,
    cols,
    s_row,
    t_row,
    s_col,
    row_blocks,
    d2,
    d3,
    d4,
    s2,
    s3,
    s4,
    t2,
    t3,
    t4,
    OUTER_RANK: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    COL_STRIDED: tl.constexpr,
    SRC_DTYPE: tl.constexpr,
    DST_DTYPE: tl.constexpr,
    CONVERT: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    """Rows of a run through a uni_sram buffer.

    `cols` is the innermost dimension and `rows` the next one out, with
    `s_row` / `t_row` its src and dst strides -- one 2D DMA in and one out, which
    is what the engine does natively. Everything further out (`d2..d4` with
    strides `s2..s4` / `t2..t4`) is a scalar base offset picked from the program
    id, so it costs nothing in the transfer.

    The destination run is always contiguous. The source one is too unless
    COL_STRIDED, which reads it with `s_col` -- that is a per-element transfer,
    so the caller pairs it with `ROWS == 1`: a 2D tile whose rows also carry a
    column stride needs a third DMA level and moves the wrong elements instead.

    Tails use `sizes` rather than a mask: a masked load hides its extent in a
    view of the staging buffer that the dsa rewrite drops, and the compiler
    rejects that. On the way out the same `sizes` becomes the store mask.

    With CONVERT the value is cast on the tensor side between the two transfers,
    which is how a dtype-changing `copy_` is served; TO_BOOL reproduces
    PyTorch's "nonzero becomes True" rule.
    """
    pid = tl.program_id(0)
    row0 = (pid % row_blocks) * ROWS
    outer = pid // row_blocks
    col0 = tl.program_id(1) * COLS

    src_base = 0
    dst_base = 0
    if OUTER_RANK > 0:
        i = outer % d2
        outer = outer // d2
        src_base += i * s2
        dst_base += i * t2
    if OUTER_RANK > 1:
        i = outer % d3
        outer = outer // d3
        src_base += i * s3
        dst_base += i * t3
    if OUTER_RANK > 2:
        i = outer % d4
        src_base += i * s4
        dst_base += i * t4

    r = row0 + tl.arange(0, ROWS)
    c = col0 + tl.arange(0, COLS)
    row_tail = tl.minimum(rows - row0, ROWS)
    col_tail = tl.minimum(cols - col0, COLS)

    buf = tle.dsa.alloc([ROWS, COLS], SRC_DTYPE, tle.dsa.UNI_SRAM)
    if COL_STRIDED:
        src = src_ptr + src_base + r[:, None] * s_row + c[None, :] * s_col
    else:
        src = src_ptr + src_base + r[:, None] * s_row + c[None, :]
    tle.dsa.copy(src, buf, sizes=[row_tail, col_tail])

    dst = dst_ptr + dst_base + r[:, None] * t_row + c[None, :]
    if CONVERT:
        val = tle.dsa.to_tensor(buf)
        if TO_BOOL:
            val = (val != 0).to(DST_DTYPE)
        else:
            val = val.to(DST_DTYPE)
        tle.dsa.copy(val, dst, sizes=[row_tail, col_tail])
    else:
        tle.dsa.copy(buf, dst, sizes=[row_tail, col_tail])


@triton.jit(
    do_not_specialize=[
        "src_ptr",
        "dst_ptr",
        "rows",
        "cols",
        "s_col",
        "t_row",
        "col_blocks",
        "d2",
        "d3",
        "d4",
        "s2",
        "s3",
        "s4",
        "t2",
        "t3",
        "t4",
    ]
)
def _tle_dsa_trans_copy_kernel(
    src_ptr,
    dst_ptr,
    rows,
    cols,
    s_col,
    t_row,
    col_blocks,
    d2,
    d3,
    d4,
    s2,
    s3,
    s4,
    t2,
    t3,
    t4,
    OUTER_RANK: tl.constexpr,
    TILE: tl.constexpr,
    SRC_DTYPE: tl.constexpr,
    DST_DTYPE: tl.constexpr,
    CONVERT: tl.constexpr,
    TO_BOOL: tl.constexpr,
):
    """A square tile transposed on chip, for layouts whose two sides disagree.

    When the destination's contiguous run is the source's strided one and vice
    versa -- a transpose, or `unfold` along an inner axis -- neither side can be
    read and written as the same run. Reading one of them per element is what the
    row kernel would do, and it is an order of magnitude off: `transpose_021_sdnn_bsp`
    in the XDNN kernel library never does that. It moves a tile in with a 2D DMA
    (contiguous rows, row stride only), transposes it on chip with the DS
    shuffle, and writes it out with another 2D DMA. This is that, with `tl.trans`
    standing in for `ds_shuffle_coa_1d`.

    So `rows` is the extent the source is contiguous along, `cols` the extent the
    destination is, and both DMAs stay contiguous inside a row. TILE is square
    because the transposed tile has to fit the same buffer.
    """
    pid = tl.program_id(0)
    col0 = (pid % col_blocks) * TILE
    outer = pid // col_blocks
    row0 = tl.program_id(1) * TILE

    src_base = 0
    dst_base = 0
    if OUTER_RANK > 0:
        i = outer % d2
        outer = outer // d2
        src_base += i * s2
        dst_base += i * t2
    if OUTER_RANK > 1:
        i = outer % d3
        outer = outer // d3
        src_base += i * s3
        dst_base += i * t3
    if OUTER_RANK > 2:
        i = outer % d4
        src_base += i * s4
        dst_base += i * t4

    c = col0 + tl.arange(0, TILE)
    r = row0 + tl.arange(0, TILE)
    col_tail = tl.minimum(cols - col0, TILE)
    row_tail = tl.minimum(rows - row0, TILE)

    buf = tle.dsa.alloc([TILE, TILE], SRC_DTYPE, tle.dsa.UNI_SRAM)
    src = src_ptr + src_base + c[:, None] * s_col + r[None, :]
    tle.dsa.copy(src, buf, sizes=[col_tail, row_tail])

    val = tl.trans(tle.dsa.to_tensor(buf))
    if CONVERT:
        if TO_BOOL:
            val = (val != 0).to(DST_DTYPE)
        else:
            val = val.to(DST_DTYPE)
    dst = dst_ptr + dst_base + r[:, None] * t_row + c[None, :]
    tle.dsa.copy(val, dst, sizes=[row_tail, col_tail])


# The env checks below are process-static, and this runs on every tle_copy call;
# caching one bool keeps the hot path off `os.environ` (a few us per lookup).
_TLE_DMA_AVAILABLE = None


def tle_dma_available():
    """tle.gpu exists only on the xpu3 (KL3) cluster pipeline."""
    global _TLE_DMA_AVAILABLE
    if _TLE_DMA_AVAILABLE is None:
        if not _HAS_TLE:
            _TLE_DMA_AVAILABLE = False
        elif os.environ.get("TRITON_ENABLE_XCN_BACKEND"):
            _TLE_DMA_AVAILABLE = False
        else:
            _TLE_DMA_AVAILABLE = os.environ.get("TRITON_XPU_ARCH", "3") == "3"
    return _TLE_DMA_AVAILABLE


def _byte_view(t: torch.Tensor) -> torch.Tensor:
    """bool has no LM representation (i1 is packed), so move it as int8."""
    return t.view(torch.int8) if t.dtype == torch.bool else t


def _collapse(shape, src_stride, dst_stride):
    """Fold the copy into as few dimensions as the two stride sets allow.

    Returns (dims, src_strides, dst_strides) innermost-first and padded to
    MAX_COPY_RANK, plus the real rank; None if it does not fit.
    """
    dims = [
        (int(n), int(ss), int(ds))
        for n, ss, ds in zip(shape, src_stride, dst_stride)
        if n != 1
    ]
    if not dims:
        dims = [(1, 0, 0)]
    # Innermost = fastest varying in the destination, so the scatter stays as
    # close to sequential as the layout allows.
    dims.sort(key=lambda dim: abs(dim[2]))
    merged = []
    for n, ss, ds in dims:
        if merged:
            pn, pss, pds = merged[-1]
            if ss == pss * pn and ds == pds * pn:
                merged[-1] = (pn * n, pss, pds)
                continue
        merged.append((n, ss, ds))
    rank = len(merged)
    if rank > MAX_COPY_RANK:
        return None
    pad = [(1, 0, 0)] * (MAX_COPY_RANK - rank)
    merged += pad
    return (
        [m[0] for m in merged],
        [m[1] for m in merged],
        [m[2] for m in merged],
        rank,
    )


def _tile_launch(src: torch.Tensor, dst: torch.Tensor, numel: int, dtype, block: int):
    """Launch the tile kernel, going through `JITFunction.run` only once.

    A small copy is host-bound: a 16KB move takes ~8us on device while `fn[grid]`
    spends ~20us re-deriving what cannot change once the kernel is compiled. The
    first call binds the kernel with the driver's launcher cache, later ones hand it
    the kernel ABI directly: each descriptor already split into base pointer,
    `.shape` (i32) and `.strides` (i64).

    The kernel's only shape-dependent argument is that `.shape`, passed at launch,
    so one binding serves every size that shares a grid -- and every copy below
    64K-256K elements (dtype-dependent) has `grid == 1`.
    """
    grid = triton.cdiv(numel, block)
    launchers = getattr(driver.active, "flat_launchers", None)
    if launchers is None:
        # triton without the launcher cache: correct, just slower every call.
        _tle_tile_copy_kernel[(grid,)](
            TensorDescriptor.from_tensor(src.view(-1), [block]),
            TensorDescriptor.from_tensor(dst.view(-1), [block]),
            block,
            _TL_DTYPE[dtype],
        )
        return

    key = (dtype, grid)
    launch, stream = launchers.acquire(_tle_tile_copy_kernel, key)
    if launch is None:
        kernel = _tle_tile_copy_kernel[(grid,)](
            TensorDescriptor.from_tensor(src.view(-1), [block]),
            TensorDescriptor.from_tensor(dst.view(-1), [block]),
            block,
            _TL_DTYPE[dtype],
        )
        launchers.bind(_tle_tile_copy_kernel, key, kernel, (grid,))
        return

    launch(stream, src.data_ptr(), numel, 1, dst.data_ptr(), numel, 1)


def _dsa_tile(rows: int, cols: int, element_size: int):
    """(ROWS, COLS) for the on-chip tile: full rows first, then as many as fit."""
    cols_block = min(
        triton.next_power_of_2(cols), max(DSA_ROW_BYTES // element_size, 1)
    )
    rows_block = min(
        triton.next_power_of_2(rows),
        max(DSA_TILE_BYTES // (cols_block * element_size), 1),
    )
    return rows_block, cols_block


_TRANS_PLAN_CACHE = {}


def _trans_plan_key(src_v: torch.Tensor, dst_v: torch.Tensor):
    return (
        driver.active.get_current_device(),
        src_v.shape,
        src_v.stride(),
        dst_v.stride(),
        src_v.dtype,
        dst_v.dtype,
    )


def _trans_launch(plan_key, build, src_v, dst_v):
    """Launch (building once on demand) a compiled transpose kernel."""
    plan = _TRANS_PLAN_CACHE.get(plan_key)
    if plan is None:
        plan = build()
        _TRANS_PLAN_CACHE[plan_key] = plan
    kernel, grid, inner = plan
    # plan_key[0] is the device the key was built for; re-fetching it here would
    # be a second `current_device` round-trip on every call.
    stream = driver.active.get_current_stream(plan_key[0])
    kernel.run(
        grid[0],
        grid[1],
        1,
        stream,
        kernel.function,
        kernel.packed_metadata,
        None,
        None,
        None,
        src_v.data_ptr(),
        dst_v.data_ptr(),
        *inner,
    )


def tle_copy(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Copy `src` into `dst` with tle; False if tle cannot express it."""
    if not tle_dma_available():
        return False
    if src.device != dst.device or src.numel() != dst.numel() or src.numel() == 0:
        return False

    src_v, dst_v = _byte_view(src), _byte_view(dst)
    numel = src.numel()
    convert = src.dtype != dst.dtype

    # A layout seen before is the transpose case: the plan holds the compiled
    # kernel, the grid and the inner strides, so the rest of the analysis is
    # skipped and only the two data pointers are new.
    plan_key = _trans_plan_key(src_v, dst_v)
    if plan_key in _TRANS_PLAN_CACHE:
        _trans_launch(plan_key, None, src_v, dst_v)
        return True

    if not convert and src_v.is_contiguous() and dst_v.is_contiguous():
        tile_ty = _TL_DTYPE.get(src_v.dtype)
        if tile_ty is None:
            return False
        # The TMA descriptor in `_tile_launch` requires a 16-byte-aligned
        # base. A contiguous view can still start off-alignment (e.g. the
        # rightmost block view in block_diag, whose storage offset is
        # (row*total_cols + col) * itemsize), so let the caller's pointwise
        # fallback handle it instead of crashing in from_tensor.
        if src_v.data_ptr() % 16 != 0 or dst_v.data_ptr() % 16 != 0:
            return False
        block = LM_BYTES_PER_CORE // src_v.element_size() * CORE_NUM
        # _tle_tile_copy_kernel faults (-714) on partial tail blocks where
        # numel % block != 0 on Kunlunxin XPU; launch the tile path only for
        # full blocks and let any remaining tail fall through to the DSA row
        # copy path (which clamps extents explicitly via `sizes`).
        full = (numel // block) * block
        if full:
            _tile_launch(
                src_v.view(-1)[:full], dst_v.view(-1)[:full], full, src_v.dtype, block
            )
        if full == numel:
            return True
        src_v = src_v.view(-1)[full:]
        dst_v = dst_v.view(-1)[full:]

    if convert:
        src_ty = _DSA_BUF_DTYPE.get(src_v.dtype)
        dst_ty = _DSA_VAL_DTYPE.get(dst_v.dtype)
        if src_ty is None or dst_ty is None:
            return False
        # int -> float comes back all zeros, and does so for a plain
        # `tl.load(...).to(tl.float32)` under `is_sdnn=True` as well, so it is the
        # SDNN cast rather than this kernel. float -> int and int -> int are fine.
        if not src_v.dtype.is_floating_point and dst_v.dtype.is_floating_point:
            return False
    else:
        # Same dtype on both sides, so the transfer is just bits: move them as
        # whatever width the DMA has.
        move = _DSA_MOVE_DTYPE.get(src_v.element_size())
        if move is None:
            # 8 bytes has no transfer width, so move each element as two 4-byte
            # ones. `view` does exactly that -- doubling the last extent and
            # every stride -- and refuses unless `stride(-1) == 1`, which is the
            # same run the row path needs contiguous anyway.
            try:
                src_v = src_v.view(torch.float32)
                dst_v = dst_v.view(torch.float32)
            except RuntimeError:
                return False
            move = torch.float32
        src_v = src_v if src_v.dtype == move else src_v.view(move)
        dst_v = dst_v if dst_v.dtype == move else dst_v.view(move)
        src_ty = dst_ty = _DSA_BUF_DTYPE[move]

    if src_v.shape != dst_v.shape:
        return False
    collapsed = _collapse(src_v.shape, src_v.stride(), dst_v.stride())
    if collapsed is None:
        return False
    dims, src_strides, dst_strides, rank = collapsed

    cols = dims[0]
    s_col = src_strides[0]
    # The destination run is what the DMA writes back to back, so it has to be
    # contiguous; there is no level left for a stride on that side and the
    # transfer would go out packed without a diagnostic. An extent of 1 never
    # indexes the stride at all.
    if cols > 1 and dst_strides[0] != 1:
        return False
    # A strided source run is read per element, which the engine does do -- but
    # only on its own: combining it with a row stride would need that missing
    # third level, so the tile keeps a single row and the rows ride the grid.
    # Stride 0 is not one of the strides it does: an innermost run broadcast from
    # a single element comes back as consecutive elements instead, so that layout
    # stays with the caller.
    if cols > 1 and s_col == 0:
        return False
    # Batched transpose: the source-contiguous axis can sit among the outer
    # dims (its destination stride is the largest of the three), not at the
    # "rows" slot the on-chip transpose branch expects. Promote it there so a
    # layout like a 3-D ``transpose(0, 2)`` flattened to 1-D is served by the
    # transpose kernel instead of the per-element row fallback. Each dim tuple
    # keeps its own (size, src stride, dst stride), and the outer dims only
    # need a bijective program-id -> index mapping, so the reorder is exact.
    if cols > 1 and s_col != 1:
        for k in range(2, rank):
            if src_strides[k] == 1:
                dims[1], dims[k] = dims[k], dims[1]
                src_strides[1], src_strides[k] = src_strides[k], src_strides[1]
                dst_strides[1], dst_strides[k] = dst_strides[k], dst_strides[1]
                break
    rows, s_row, t_row = (
        (dims[1], src_strides[1], dst_strides[1]) if rank > 1 else (1, 0, 0)
    )
    outer_rank = max(rank - 2, 0)
    outer_numel = math.prod(dims[2:])

    # The two sides disagree about which run is contiguous: transpose the tile on
    # chip rather than reading one side per element.
    if cols > 1 and s_col != 1 and rows > 1 and s_row == 1:
        if src_v.element_size() == 1:
            # 1-byte elements fault the SDNN trans kernel (i8, and bool moved
            # as int8); keep them on the caller's pointwise fallback.
            return False
        if convert:
            # A dtype cast on the transposed tile raises an XDNN dtype check
            # ("data type not matched"); the caller's pointwise fallback is
            # correct for converting copies.
            return False
        # Avoid padding a small dense transpose to a full tile. Check the
        # original rank and dtype before relying on the collapsed layout.
        tile = DSA_TRANS_TILE
        if (
            rank == 2
            and src.ndim == 2
            and max(rows, cols) <= 128
            and s_col == rows
            and t_row == cols
            and dst.is_contiguous()
            and src.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            tile = min(tile, max(64, triton.next_power_of_2(max(rows, cols))))
        col_blocks = triton.cdiv(cols, tile)
        grid = (col_blocks * outer_numel, triton.cdiv(rows, tile))
        to_bool = dst.dtype == torch.bool
        inner = (
            rows,
            cols,
            s_col,
            t_row,
            col_blocks,
            *dims[2:],
            *src_strides[2:],
            *dst_strides[2:],
        )

        def build():
            kernel = _tle_dsa_trans_copy_kernel.warmup(
                src_v,
                dst_v,
                *inner,
                grid=grid,
                OUTER_RANK=outer_rank,
                TILE=tile,
                SRC_DTYPE=src_ty,
                DST_DTYPE=dst_ty,
                CONVERT=convert,
                TO_BOOL=to_bool,
                is_sdnn=True,
                num_stages=2,
            )
            return (kernel, grid, inner)

        _trans_launch(plan_key, build, src_v, dst_v)
        logger.debug(
            "GEMS_KUNLUNXIN TLE_COPY dsa transpose rows=%d cols=%d tile=%d rank=%d "
            "convert=%s",
            rows,
            cols,
            tile,
            rank,
            convert,
        )
        return True

    # A strided source run is otherwise read per element, which the engine does
    # do -- but only on its own: combining it with a row stride would need that
    # missing third level, so the tile keeps a single row and the rows ride the
    # grid.
    col_strided = cols > 1 and s_col != 1

    rows_block, cols_block = _dsa_tile(rows, cols, src_v.element_size())
    if col_strided:
        rows_block = 1
    row_blocks = triton.cdiv(rows, rows_block)
    grid = (row_blocks * outer_numel, triton.cdiv(cols, cols_block))
    _tle_dsa_row_copy_kernel[grid](
        src_v,
        dst_v,
        rows,
        cols,
        s_row,
        t_row,
        s_col,
        row_blocks,
        *dims[2:],
        *src_strides[2:],
        *dst_strides[2:],
        outer_rank,
        rows_block,
        cols_block,
        col_strided,
        src_ty,
        dst_ty,
        convert,
        dst.dtype == torch.bool,
        is_sdnn=True,
        num_stages=2,
    )
    logger.debug(
        "GEMS_KUNLUNXIN TLE_COPY dsa rows=%d cols=%d tile=%dx%d rank=%d convert=%s "
        "col_strided=%s",
        rows,
        cols,
        rows_block,
        cols_block,
        rank,
        convert,
        col_strided,
    )
    return True
