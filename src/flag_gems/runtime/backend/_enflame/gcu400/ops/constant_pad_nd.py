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
from triton import knobs
from triton.runtime import driver as _triton_driver

from flag_gems.runtime import torch_device_fn  # noqa: F401
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Fixed Grid on GCU400 (48 CTAs). The generic pointwise_dynamic
# codegen launches cdiv(out_numel, BLOCK_SIZE) CTAs, which exceeds the
# 65535 grid.x hardware limit for large outputs (e.g. 16x7x57x32x29 ->
# >200k CTAs -> OutOfResources). A fixed grid keeps every launch within
# the limit.
_GRID_SIZE = 48


# Persistent-grid programs for the flat high-rank pad path.  grid.x must stay
# <= 65535 on GCU400; a strided loop covers the remaining tiles.
_MAX_PROGRAMS = 2048

# Compiled launcher handles keyed by every factor Triton specialises on; the
# tensors and scalars are still passed fresh on each call.
_LAUNCH_CACHE = {}
_LAUNCH_CACHE_MAX = 256


def _launch_cached(cache_key, build, grid_x, args):
    runtime = knobs.runtime
    if runtime.launch_enter_hook.calls or runtime.launch_exit_hook.calls:
        return False
    entry = _LAUNCH_CACHE.get(cache_key)
    if entry is None:
        entry = build()
        if entry is None:
            return False
        if len(_LAUNCH_CACHE) >= _LAUNCH_CACHE_MAX:
            _LAUNCH_CACHE.clear()
        _LAUNCH_CACHE[cache_key] = entry
    run, function, packed = entry
    driver = _triton_driver.active
    stream = driver.get_current_stream(driver.get_current_device())
    run(grid_x, 1, 1, stream, function, packed, None, None, None, *args)
    return True


@triton.jit(do_not_specialize=["value"])
def _pad_flat_kernel(
    in_ptr,
    out_ptr,
    value,
    N,
    meta_ptr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    NPROG: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    for base in tl.range(tl.program_id(0) * BLOCK, N, NPROG * BLOCK):
        offs = base + cols
        mask = offs < N
        valid = mask
        src_off = tl.full((BLOCK,), 0, tl.int32)
        for d in tl.static_range(NDIM):
            osh = tl.load(meta_ptr + d)
            ostr = tl.load(meta_ptr + NDIM + d)
            istr = tl.load(meta_ptr + 2 * NDIM + d)
            vst = tl.load(meta_ptr + 3 * NDIM + d)
            ven = tl.load(meta_ptr + 4 * NDIM + d)
            coord = (offs // ostr) % osh
            valid = valid & (coord >= vst) & (coord < ven)
            src_off = src_off + (coord - vst) * istr
        val = tl.load(in_ptr + src_off, mask=valid, other=value)
        tl.store(out_ptr + offs, val, mask=mask)


# Row-batch pad kernel for rank <= 3 (the hot path).  Each work item is one
# (row, col-block) pair; the row base is a *scalar* decomposition over the
# leading dims, and every load/store stays a 1D affine ``base + arange``
# vector -- 2D strided tiles (``row[:, None] + col[None, :]``) degrade to
# per-lane gathers on GCU400 and are an order of magnitude slower.  Loads and
# stores are issued in UNROLL-sized batches (all loads of a batch are in
# flight before the first store consumes them) so the per-segment latency is
# amortized; this is the dominant term for large shapes (measured: (1024^3)
# fp16 56ms -> 3.8ms vs the old 2D-tile kernel).
@libentry()
@triton.jit(
    do_not_specialize=[
        "value",
        "n_rows",
        "out1",
        "n0",
        "n1",
        "in_last",
        "out_last",
        "pad_left",
        "vs0",
        "ve0",
        "vs1",
        "ve1",
        "n_col_blocks",
    ]
)
def constant_pad_nd_rows_kernel(
    in_ptr,
    out_ptr,
    value,
    n_rows,
    out1,
    n0,
    n1,
    in_last,
    out_last,
    pad_left,
    vs0,
    ve0,
    vs1,
    ve1,
    n_col_blocks,
    RANK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    NCB1: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    total = n_rows * n_col_blocks
    cols = tl.arange(0, BLOCK_C)
    for base in tl.range(pid * UNROLL, total, GRID_SIZE * UNROLL):
        xs = ()
        for k in tl.static_range(UNROLL):
            chunk = base + k
            ok = chunk < total
            if RANK == 1:
                row = 0
                cb = chunk
                src_base = 0
                keep = (cb * BLOCK_C + cols >= pad_left) & (
                    cb * BLOCK_C + cols < pad_left + in_last
                )
            else:
                if NCB1:
                    row = chunk
                    cb = 0
                else:
                    row = chunk // n_col_blocks
                    cb = chunk - row * n_col_blocks
                if RANK == 3:
                    d0 = row // out1
                    d1 = row - d0 * out1
                    s0 = tl.minimum(tl.maximum(d0 - vs0, 0), n0 - 1)
                    s1 = tl.minimum(tl.maximum(d1 - vs1, 0), n1 - 1)
                    row_valid = (d0 >= vs0) & (d0 < ve0) & (d1 >= vs1) & (d1 < ve1)
                    src_base = (s0 * n1 + s1) * in_last
                else:
                    s0 = tl.minimum(tl.maximum(row - vs0, 0), n0 - 1)
                    row_valid = (row >= vs0) & (row < ve0)
                    src_base = s0 * in_last
                keep = (cols >= pad_left) & (cols < pad_left + in_last) & row_valid
            xs = xs + (
                tl.load(
                    in_ptr + src_base + (cb * BLOCK_C + cols - pad_left),
                    mask=keep & ok,
                    other=value,
                ),
            )
        for k in tl.static_range(UNROLL):
            chunk = base + k
            ok = chunk < total
            if RANK == 1:
                row = 0
                cb = chunk
            else:
                if NCB1:
                    row = chunk
                    cb = 0
                else:
                    row = chunk // n_col_blocks
                    cb = chunk - row * n_col_blocks
            tl.store(
                out_ptr + row * out_last + cb * BLOCK_C + cols,
                xs[k],
                mask=((cb * BLOCK_C + cols) < out_last) & ok,
            )


def _contig_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def _build_rows_plan(in_shape, out_shape, valid_start, valid_end):
    ndim = len(in_shape)
    in_last = in_shape[-1]
    out_last = out_shape[-1]
    pad_left = valid_start[-1]
    if ndim == 1:
        n_rows = 1
        n0, n1, o1 = 1, 1, 1
        vs0, ve0, vs1, ve1 = 0, 1, 0, 1
        rank = 1
    elif ndim == 2:
        n_rows = out_shape[0]
        n0, n1, o1 = in_shape[0], 1, 1
        vs0, ve0, vs1, ve1 = valid_start[0], valid_end[0], 0, 1
        rank = 2
    else:
        n_rows = out_shape[0] * out_shape[1]
        n0, n1, o1 = in_shape[0], in_shape[1], out_shape[1]
        vs0, ve0, vs1, ve1 = (
            valid_start[0],
            valid_end[0],
            valid_start[1],
            valid_end[1],
        )
        rank = 3
    if rank == 1:
        # Small 1D outputs are launch-bound, so cap the block at what the row
        # actually needs instead of a fixed 8192-wide tile.
        block_c = min(8192, max(256, triton.next_power_of_2(out_last)))
        unroll = 4
    else:
        block_c = min(2048, triton.next_power_of_2(out_last))
        unroll = 8
    ncb = triton.cdiv(out_last, block_c)
    total = n_rows * ncb
    nprog = min(_GRID_SIZE, triton.cdiv(total, unroll))
    return (
        rank,
        n_rows,
        o1,
        n0,
        n1,
        in_last,
        out_last,
        pad_left,
        vs0,
        ve0,
        vs1,
        ve1,
        ncb,
        block_c,
        unroll,
        nprog,
    )


# Derived launch geometry is pure metadata (shapes / pad), so it is cached per
# (input shape, pad) to skip repeated Python shape walks; every element-wise
# copy still runs inside the Triton kernel and outputs are freshly allocated.
_PLAN_CACHE = {}
_META_CACHE = {}


def _build_plan(in_shape, pad_list):
    ndim = len(in_shape)
    pad_pairs = len(pad_list) // 2
    if pad_pairs == 0 or not any(pad_list):
        return ("clone",)
    out_shape = list(in_shape)
    valid_start = [0] * ndim
    valid_end = list(in_shape)
    # aten pad order: [left_last, right_last, left_prev, right_prev, ...].
    # Negative pads crop; the same valid_start/valid_end formulas cover both.
    for i in range(pad_pairs):
        dim = ndim - 1 - i
        if dim < 0:
            break
        left = pad_list[2 * i]
        right = pad_list[2 * i + 1]
        out_shape[dim] = in_shape[dim] + left + right
        valid_start[dim] = left
        valid_end[dim] = left + in_shape[dim]
    out_numel = 1
    for d in out_shape:
        out_numel *= d
    if out_numel == 0:
        return ("empty", out_shape)
    out_strides = _contig_strides(out_shape)
    if ndim >= 4:
        # High-rank path: persistent flat kernel with tensor metadata packed
        # into one buffer (each tiny H2D carries a fixed per-copy cost).
        block = 1024
        nprog = min(triton.cdiv(out_numel, block), _MAX_PROGRAMS)
        meta = (
            out_shape
            + out_strides
            + _contig_strides(in_shape)
            + valid_start
            + valid_end
        )
        return ("flat", out_shape, out_numel, block, nprog, meta)
    in_numel = 1
    for d in in_shape:
        in_numel *= d
    # The rank <= 3 kernel indexes in int32; guard the address space.
    meta_max = max(
        [out_numel, in_numel]
        + [abs(s) for s in _contig_strides(in_shape)]
        + list(out_shape)
        + list(valid_end)
    )
    if meta_max >= 2**31:
        return ("generic", out_shape)
    rows = _build_rows_plan(in_shape, out_shape, valid_start, valid_end)
    return ("rows", out_shape, rows)


def _constant_pad_nd_impl(inp, pad_list, value=0):
    logger.debug("GEMS_ENFLAME_GCU400 CONSTANT_PAD_ND")
    if inp.ndim == 0 or not inp.dtype.is_floating_point or inp.dtype == torch.float64:
        from flag_gems.ops.pad import pad as common_pad

        return common_pad(inp, pad_list, mode="constant", value=value)

    in_shape = tuple(inp.shape)
    pad_key = tuple(int(x) for x in pad_list)
    key = (in_shape, pad_key)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = _build_plan(in_shape, pad_key)
        _PLAN_CACHE[key] = plan
    kind = plan[0]
    if kind == "clone":
        return inp.clone()
    out_shape = plan[1]
    if kind == "empty":
        return torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    if kind == "generic":
        from flag_gems.ops.pad import pad as _generic_pad

        return _generic_pad(inp, pad_list, mode="constant", value=value)
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    src = inp.contiguous()
    aligned = (src.data_ptr() % 16 == 0, out.data_ptr() % 16 == 0)
    if kind == "flat":
        _, _, out_numel, block, nprog, meta_host = plan
        mkey = (in_shape, pad_key, str(inp.device))
        meta = _META_CACHE.get(mkey)
        if meta is None:
            meta = torch.tensor(meta_host, dtype=torch.int32, device=inp.device)
            _META_CACHE[mkey] = meta
        lkey = (
            "flat",
            key,
            inp.dtype,
            inp.device.index,
            aligned,
            type(value),
            meta.data_ptr() % 16 == 0,
        )
        args = (
            src.data_ptr(),
            out.data_ptr(),
            value,
            out_numel,
            meta.data_ptr(),
            len(in_shape),
            block,
            nprog,
        )

        def build_flat():
            compiled = _pad_flat_kernel[(nprog,)](
                src,
                out,
                value,
                out_numel,
                meta,
                NDIM=len(in_shape),
                BLOCK=block,
                NPROG=nprog,
                num_warps=4,
            )
            inner = compiled[0] if isinstance(compiled, tuple) else compiled
            if inner is None:
                return None
            return (inner.run, inner.function, inner.packed_metadata)

        if _launch_cached(lkey, build_flat, nprog, args):
            return out
        _pad_flat_kernel[(nprog,)](
            src,
            out,
            value,
            out_numel,
            meta,
            NDIM=len(in_shape),
            BLOCK=block,
            NPROG=nprog,
            num_warps=4,
        )
        return out
    # kind == "rows": rank <= 3 hot path, scalar metadata and affine 1D
    # loads/stores with batched load-ahead.
    _, _, rows = plan
    (
        rank,
        n_rows,
        o1,
        n0,
        n1,
        in_last,
        out_last,
        pad_left,
        vs0,
        ve0,
        vs1,
        ve1,
        ncb,
        block_c,
        unroll,
        nprog,
    ) = rows
    lkey = ("rows", key, inp.dtype, inp.device.index, aligned, type(value))
    args = (
        src.data_ptr(),
        out.data_ptr(),
        value,
        n_rows,
        o1,
        n0,
        n1,
        in_last,
        out_last,
        pad_left,
        vs0,
        ve0,
        vs1,
        ve1,
        ncb,
        rank,
        block_c,
        nprog,
        ncb == 1,
        unroll,
    )

    def build_rows():
        compiled = constant_pad_nd_rows_kernel.fn[(nprog, 1, 1)](
            src,
            out,
            value,
            n_rows,
            o1,
            n0,
            n1,
            in_last,
            out_last,
            pad_left,
            vs0,
            ve0,
            vs1,
            ve1,
            ncb,
            rank,
            block_c,
            nprog,
            ncb == 1,
            unroll,
            num_warps=2,
        )
        inner = compiled[0] if isinstance(compiled, tuple) else compiled
        if inner is None:
            return None
        return (inner.run, inner.function, inner.packed_metadata)

    if _launch_cached(lkey, build_rows, nprog, args):
        return out
    constant_pad_nd_rows_kernel[(nprog,)](
        src,
        out,
        value,
        n_rows,
        o1,
        n0,
        n1,
        in_last,
        out_last,
        pad_left,
        vs0,
        ve0,
        vs1,
        ve1,
        ncb,
        RANK=rank,
        BLOCK_C=block_c,
        GRID_SIZE=nprog,
        NCB1=(ncb == 1),
        UNROLL=unroll,
        num_warps=2,
    )
    return out


# aten::constant_pad_nd has no standalone backward, so the differentiable path
# is owned here; its backward runs the local Triton gather kernel.
class _ConstantPadNdFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, pad_list, value):
        # Stash the input and pad directly: SavedVariable unpack runs on the
        # autograd engine worker thread, where every extra step adds latency.
        ctx.inp = inp
        ctx.pad_list = pad_list
        return _constant_pad_nd_impl(inp, pad_list, value)

    @staticmethod
    def backward(ctx, grad_output):
        from .constant_pad_nd_backward import constant_pad_nd_backward

        return constant_pad_nd_backward(grad_output, ctx.inp, ctx.pad_list), None, None


def constant_pad_nd(inp, pad_list, value=0):
    logger.debug("GEMS_ENFLAME_GCU400 CONSTANT_PAD_ND")
    if torch.is_grad_enabled() and inp.requires_grad:
        return _ConstantPadNdFunction.apply(inp, pad_list, value)
    return _constant_pad_nd_impl(inp, pad_list, value)
