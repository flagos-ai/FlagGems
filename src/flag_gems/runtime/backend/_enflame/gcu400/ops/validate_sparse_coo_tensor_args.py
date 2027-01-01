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

"""GCU400 specialization of aten::_validate_sparse_coo_tensor_args.

The device part is a single scan over the stored coordinates that reduces the
per-dimension extrema and flags coalesced-ordering violations.  On GCU400 the
tile grid is capped to a persistent set of programs (4 DIEs x 6 SIPs x 2
sub-threads) so the launch never runs into the 65535 grid limit and each
program amortises its atomic updates over several tiles, while the verdict is
still read back with a single device-to-host transfer.
"""

import logging
import threading
import warnings

import torch
import triton
import triton.language as tl
from triton.runtime.driver import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
# The dispatch regression test of this operator asserts on this exact logger
# name and message, so the GCU400 override keeps emitting the common record.
_dispatch_logger = logging.getLogger("flag_gems.ops.validate_sparse_coo_tensor_args")

# One tile spans 1024 stored coordinates; masks cover empty/tail entries.
_BLOCK = 1024
_NUM_WARPS = 4
# Small scans use a narrow tile so the launch stays near the dispatch floor.
_SMALL_BLOCK = 256
_SMALL_NUM_WARPS = 2
_SMALL_NNZ = 4096
# Fixed program count matched to GCU400 topology (4 DIEs x 6 SIPs x 2
# sub-threads); programs stride over the tile grid.
_NUM_PROGRAMS = 48
_INT64 = torch.int64
_TENSOR = torch.Tensor
_STRIDED = torch.strided
_SIZE_TYPES = (list, tuple, torch.Size)
_DEBUG = logging.DEBUG
# Compiled launch metadata keyed by constexpr/alignment/device class.
_LAUNCHERS = {}
# Pinned verdict buffer is reusable because every program rewrites its slice.
_PINNED_STATS = threading.local()


def _pinned_state():
    state = _PINNED_STATS.__dict__.get("state")
    if state is None:
        state = {"events": {}, "views": {}, "stream": None, "stream_key": None}
        _PINNED_STATS.state = state
    return state


def _resolve_launcher(launch_key, grid, launch_args, num_warps):
    resolved = _validate_coo_kernel.fn[(grid, 1, 1)](*launch_args, num_warps=num_warps)
    raw_launch = getattr(getattr(resolved, "run", None), "launch", None)
    if raw_launch is None or not hasattr(resolved, "launch_metadata"):
        launcher = (None, resolved[(grid, 1, 1)])
    else:
        # Cache the C launcher so warm launches skip the Triton Python runner.
        launcher = (raw_launch, resolved)
    if len(_LAUNCHERS) >= 256:
        _LAUNCHERS.pop(next(iter(_LAUNCHERS)))
    _LAUNCHERS[launch_key] = launcher
    return launcher


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["nnz", "stride0", "stride1", "num_tiles"])
def _validate_coo_kernel(
    idx_ptr,
    stats_ptr,
    nnz,
    stride0,
    stride1,
    num_tiles,
    DO_COALESCED: tl.constexpr,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Reduce coordinate extrema and flag invalid coalesced ordering.

    Bounds: every stored coordinate must lie in ``[0, size[d])``.

    Ordering (``is_coalesced``): column ``k`` must precede column ``k + 1`` in
    last-dim-fastest lexicographic order, so the first dimension where the two
    columns differ decides, and two identical columns are a duplicate and hence
    also a violation.  Comparing ``cols`` against ``cols + 1`` also covers the
    pair that straddles a tile boundary, which is why the strided tile loop
    below stays correct.

    Sparse rank is a constexpr loop bound, with no fixed-rank extent buffer.
    Each program stores its own partial extrema and flag into a disjoint row
    of ``stats_ptr`` (row stride ``2 * R + 1``) so the scan needs neither an
    initialization launch nor atomics; the host folds the rows together.
    """
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    dims = tl.arange(0, R_PAD)
    out_stride = 2 * R + 1
    out_base = pid * out_stride
    dim_min = tl.full((R_PAD,), 9223372036854775807, tl.int64)
    dim_max = tl.full((R_PAD,), -9223372036854775808, tl.int64)
    any_bad = tl.full((), 0, tl.int32)
    for tile in range(pid, num_tiles, NUM_PROGRAMS):
        cols = tile * BLOCK + lanes
        mask = cols < nnz
        if DO_COALESCED:
            cols1 = cols + 1
            mask1 = cols1 < nnz
            unresolved = mask & mask1
            bad = tl.zeros((BLOCK,), dtype=tl.int1)
        for d in tl.static_range(R):
            a = tl.load(idx_ptr + d * stride0 + cols * stride1, mask=mask, other=0)
            tile_min = tl.min(tl.where(mask, a, 9223372036854775807), axis=0)
            tile_max = tl.max(tl.where(mask, a, -9223372036854775808), axis=0)
            active = dims == d
            dim_min = tl.where(active, tl.minimum(dim_min, tile_min), dim_min)
            dim_max = tl.where(active, tl.maximum(dim_max, tile_max), dim_max)
            if DO_COALESCED:
                b = tl.load(
                    idx_ptr + d * stride0 + cols1 * stride1, mask=mask1, other=0
                )
                diff = unresolved & (a != b)
                bad = bad | (diff & (a > b))
                unresolved = unresolved & (a == b)
        if DO_COALESCED:
            any_bad = any_bad | tl.sum((bad | unresolved).to(tl.int32), axis=0)
    stat_offs = out_base + 2 * dims
    stat_mask = dims < R
    tl.store(stats_ptr + stat_offs, dim_min, mask=stat_mask)
    tl.store(stats_ptr + stat_offs + 1, dim_max, mask=stat_mask)
    if DO_COALESCED:
        tl.store(stats_ptr + out_base + 2 * R, any_bad)


def validate_sparse_coo_tensor_args(
    indices, values, size, is_coalesced=None, check_pinning=None
):
    if logger.isEnabledFor(_DEBUG):
        logger.debug("GEMS_ENFLAME_GCU400 VALIDATE_SPARSE_COO_TENSOR_ARGS")
    if _dispatch_logger.isEnabledFor(_DEBUG):
        _dispatch_logger.debug("GEMS_ENFLAME_GCU400 VALIDATE_SPARSE_COO_TENSOR_ARGS")
    # ---- Layer 1: descriptor-only preconditions, checked before any launch ----
    if not isinstance(indices, _TENSOR):
        raise TypeError(
            "aten::validate_sparse_coo_tensor_args(): argument 'indices' must be "
            "a Tensor"
        )
    if not isinstance(values, _TENSOR):
        raise TypeError(
            "aten::validate_sparse_coo_tensor_args(): argument 'values' must be "
            "a Tensor"
        )

    if is_coalesced is not None and not isinstance(is_coalesced, bool):
        raise RuntimeError(
            "is_coalesced must be an Optional[bool], but got "
            + type(is_coalesced).__name__
        )

    ishape = indices.shape
    if len(ishape) != 2:
        raise RuntimeError(
            "indices must be sparse_dim x nnz, but got: " + str(list(ishape))
        )
    if indices.layout is not _STRIDED:
        raise RuntimeError(
            "expected indices to be a dense tensor, but got indices of layout Sparse"
        )

    if not isinstance(size, _SIZE_TYPES):
        raise RuntimeError("size must be a list of ints")

    extents = size
    for extent in size:
        if type(extent) is not int:
            if isinstance(extent, bool) or not isinstance(extent, int):
                raise RuntimeError(
                    "size must be a list of ints, but got an entry of type "
                    + type(extent).__name__
                )
            extents = [int(item) for item in size]
            break

    sparse_dim = ishape[0]
    vshape = values.shape
    vlen = len(vshape)
    dense_dim = vlen - 1 if vlen else 0
    if len(size) != sparse_dim + dense_dim:
        raise RuntimeError(
            "'len(size) == sparse_dim + dense_dim' is not satisfied: len(size) = "
            + str(len(size))
            + ", sparse_dim = "
            + str(sparse_dim)
            + ", dense_dim = "
            + str(dense_dim)
        )
    nnz = ishape[1]

    if check_pinning is not False:
        pinned_dev = indices.get_device()
        if pinned_dev < 0 or pinned_dev != values.get_device():
            if indices.is_pinned() != values.is_pinned():
                raise RuntimeError(
                    f"memory pinning of indices (={int(indices.is_pinned())}) must match "
                    f"memory pinning of values (={int(values.is_pinned())})"
                )
    # With no sparse dimension there is no stored coordinate to validate, and with
    # no stored column there is nothing to read, so neither needs a launch.
    if sparse_dim == 0 or nnz == 0:
        return None
    do_coalesced = is_coalesced is True and vlen > 0 and vshape[0] > 1
    if indices.dtype != _INT64:
        # ATen's int64 accessor checks dtype after the metadata checks above.
        scalar_names = {
            torch.bool: "Bool",
            torch.uint8: "Byte",
            torch.int8: "Char",
            torch.int16: "Short",
            torch.int32: "Int",
            torch.float16: "Half",
            torch.bfloat16: "BFloat16",
            torch.float32: "Float",
            torch.float64: "Double",
        }
        name = scalar_names.get(indices.dtype, str(indices.dtype))
        raise RuntimeError(f"expected scalar type Long but found {name}")

    # ---- Layer 2: coordinate validation on the target device ----
    device_index = indices.device.index
    if nnz <= _SMALL_NNZ:
        block, num_warps = _SMALL_BLOCK, _SMALL_NUM_WARPS
    else:
        block, num_warps = _BLOCK, _NUM_WARPS
    num_tiles = (nnz + block - 1) // block
    grid = min(_NUM_PROGRAMS, num_tiles)
    stats_width = 2 * sparse_dim + 1
    stats_count = grid * stats_width
    state = _PINNED_STATS.__dict__.get("state")
    if state is None:
        state = _pinned_state()
    stats = state["views"].get(stats_count)
    if stats is None:
        buf = _PINNED_STATS.__dict__.get("buf")
        if buf is None or buf.numel() < stats_count:
            buf = torch.empty(stats_count, dtype=_INT64, pin_memory=True)
            _PINNED_STATS.buf = buf
            state["views"].clear()
        stats = buf[:stats_count]
        state["views"][stats_count] = stats
    launch_key = (
        device_index,
        do_coalesced,
        sparse_dim,
        grid,
        block,
        num_warps,
        indices.data_ptr() & 15 == 0,
    )
    launch = _LAUNCHERS.get(launch_key)
    stride0, stride1 = indices.stride()
    launch_args = (
        indices,
        stats,
        nnz,
        stride0,
        stride1,
        num_tiles,
        do_coalesced,
        sparse_dim,
        1 << (sparse_dim - 1).bit_length(),
        block,
        _NUM_PROGRAMS,
    )
    is_current = torch_device_fn.current_device() == device_index
    event = state["events"].get(device_index)
    if event is None:
        if is_current:
            event = torch.gcu.Event()
        else:
            with torch_device_fn.device(indices.device):
                event = torch.gcu.Event()
        state["events"][device_index] = event
    if launch is None:
        launch = _resolve_launcher(launch_key, grid, launch_args, num_warps)
    raw_launch, resolved = launch
    raw_stream = None
    if raw_launch is None:
        if is_current:
            resolved(*launch_args)
        else:
            with torch_device_fn.device(indices.device):
                resolved(*launch_args)
    else:
        enter_hook = triton.knobs.runtime.launch_enter_hook
        exit_hook = triton.knobs.runtime.launch_exit_hook
        hooked = bool(
            getattr(enter_hook, "calls", None) or getattr(exit_hook, "calls", None)
        )
        in_hook = enter_hook if hooked else None
        out_hook = exit_hook if hooked else None
        kernel_fn = resolved.function
        packed_meta = resolved.packed_metadata
        if is_current:
            stream = driver.active.get_current_stream(device_index)
            metadata = (
                resolved.launch_metadata((grid, 1, 1), stream, *launch_args)
                if hooked
                else None
            )
            raw_launch(
                grid,
                1,
                1,
                stream,
                kernel_fn,
                packed_meta,
                metadata,
                in_hook,
                out_hook,
                *launch_args,
            )
        else:
            with torch_device_fn.device(indices.device):
                stream = driver.active.get_current_stream(device_index)
                metadata = (
                    resolved.launch_metadata((grid, 1, 1), stream, *launch_args)
                    if hooked
                    else None
                )
                raw_launch(
                    grid,
                    1,
                    1,
                    stream,
                    kernel_fn,
                    packed_meta,
                    metadata,
                    in_hook,
                    out_hook,
                    *launch_args,
                )
        raw_stream = stream
    if raw_stream is None:
        raw_stream = driver.active.get_current_stream(device_index)
    stream_key = (device_index, raw_stream)
    stream_obj = state["stream"] if state["stream_key"] == stream_key else None
    if stream_obj is None:
        stream_obj = torch.gcu.current_stream(device_index)
        state["stream"] = stream_obj
        state["stream_key"] = stream_key
    event.record(stream_obj)
    event.synchronize()

    # One device-to-host transfer supplies both the verdict and exact native
    # error details; no PyTorch reduction participates in validation.
    result = stats.tolist()
    flags = result[2 * sparse_dim :: stats_width]
    if grid == 1:
        for dim in range(sparse_dim):
            minimum = result[2 * dim]
            maximum = result[2 * dim + 1]
            if minimum < 0:
                raise RuntimeError(f"found negative index {minimum} for dim {dim}")
            if maximum >= extents[dim]:
                raise RuntimeError(
                    f"size is inconsistent with indices: for dim {dim}, "
                    f"size is {extents[dim]} but found index {maximum}"
                )
    else:
        for dim in range(sparse_dim):
            minimum = min(result[2 * dim :: stats_width])
            maximum = max(result[2 * dim + 1 :: stats_width])
            if minimum < 0:
                raise RuntimeError(f"found negative index {minimum} for dim {dim}")
            if maximum >= extents[dim]:
                raise RuntimeError(
                    f"size is inconsistent with indices: for dim {dim}, "
                    f"size is {extents[dim]} but found index {maximum}"
                )
    if do_coalesced and nnz == 1:
        # Native coalescing reaches an empty diff reduction for this descriptor.
        raise RuntimeError(
            "min(): Expected reduction dim to be specified for input.numel() == 0. "
            "Specify the reduction dim with the 'dim' argument."
        )
    if do_coalesced and any(flags):
        raise RuntimeError(
            "cannot set is_coalesced to true if indices correspond to uncoalesced COO tensor"
        )

    return None


def _validate_sparse_coo_tensor_args(
    indices, values, size, is_coalesced=None, check_pinning=None
):
    warnings.warn(
        "_validate_sparse_coo_tensor_args is deprecated "
        "and will be removed in a future release; "
        "use validate_sparse_coo_tensor_args instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return validate_sparse_coo_tensor_args(
        indices, values, size, is_coalesced, check_pinning
    )
