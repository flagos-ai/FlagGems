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

"""Logical-coordinate indexing with a bounded, tensor-free structural cache."""

import functools
import importlib.util
import math

import torch
import triton

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic


def selection_layout(shape, axes, index_shape):
    basic = [d for d in range(len(shape)) if d not in axes]
    adjacent = bool(axes) and axes[-1] - axes[0] + 1 == len(axes)
    before = axes[0] if adjacent else 0
    order = basic[:before] + [None] * len(index_shape) + basic[before:]
    result = tuple(
        index_shape[d - before] if axis is None else shape[axis]
        for d, axis in enumerate(order)
    )
    return result, order, before


def normalize_indices(inp, indices):
    from flag_gems import nonzero

    normalized = []
    for idx in indices:
        axis = len(normalized)
        if idx is None:
            normalized.append(None)
            continue
        if not isinstance(idx, torch.Tensor):
            raise IndexError("indices must be tensors or None")
        if idx.dtype not in (torch.int32, torch.int64, torch.uint8, torch.bool):
            raise IndexError("indices must be int32, int64, byte or bool tensors")
        if idx.device != inp.device:
            if idx.device.type != "cpu":
                raise RuntimeError("indices must be on CPU or the input device")
            idx = idx.to(device=inp.device)
        if idx.dtype in (torch.bool, torch.uint8):
            if idx.ndim == 0:
                inp = inp.unsqueeze(axis)
                idx = idx.unsqueeze(0)
            if tuple(idx.shape) != tuple(inp.shape[axis : axis + idx.ndim]):
                raise IndexError("boolean mask shape does not match indexed dimensions")
            if idx.numel() == 0:
                # There is no last prefix sum for nonzero to read. Keep all
                # mask axes so subsequent index/value broadcasts are checked.
                empty = torch.empty(0, dtype=torch.int64, device=idx.device)
                normalized.extend([empty] * idx.ndim)
            elif idx.device.type == "npu":
                # Let the Ascend backend write split coordinate buffers when
                # possible. Its generic mask path can still return interleaved
                # columns, including singletons with a nonzero storage offset.
                from flag_gems import nonzero_numpy

                for coord in nonzero_numpy(idx):
                    if coord.storage_offset() or not coord.is_contiguous():
                        coord = coord.clone(memory_format=torch.contiguous_format)
                    normalized.append(coord)
            else:
                nz = nonzero(idx)
                normalized.extend(nz.select(1, d) for d in range(idx.ndim))
        else:
            normalized.append(clone_strided(idx) if idx.is_neg() else idx)
    if len(normalized) > inp.ndim:
        raise IndexError("too many indices for tensor")
    normalized.extend([None] * (inp.ndim - len(normalized)))
    axes = tuple(i for i, idx in enumerate(normalized) if idx is not None)
    tensors = [normalized[i] for i in axes]
    try:
        bshape = tuple(torch.broadcast_shapes(*(t.shape for t in tensors)))
    except RuntimeError as error:
        raise IndexError("index tensors could not be broadcast together") from error
    tensors = [t.expand(bshape) for t in tensors]
    shape, _, _ = selection_layout(inp.shape, axes, bshape)
    return inp, axes, tensors, shape


def _emit_update_value(code, scalar, mask, negate, accumulate):
    if scalar:
        code.writeline("value = tl.load(other)")
    else:
        code.writeline(f"value = tl.load(other + other_offset, {mask}, 0)")
    if negate:
        code.writeline("value = -value")
    if accumulate:
        code.writeline("value = value.to(base.dtype.element_ty)")


def _emit_kunlun_ordered_add(
    code, order, before, axes, index_rank, negative, scalar, negate
):
    """The XPU row-ordered 1-D accumulation schedule over a logical selection.

    Each program owns disjoint unindexed coordinates. It visits index
    positions in their logical order, as in the XPU index_put specialization.
    The caller already checked every index synchronously on XPU.
    """
    slice_dims = [d for d, axis in enumerate(order) if axis is not None]
    index_dims = list(range(before, before + index_rank))
    slice_volume = " * ".join(f"dim{d}" for d in slice_dims)
    index_volume = " * ".join(f"dim{d}" for d in index_dims) or "1"
    code.writeline(f"slice_volume = {slice_volume}")
    code.writeline(f"index_volume = {index_volume}")
    code.writeline("n_tiles = tl.cdiv(slice_volume, BLOCK)")
    code.writeline("pid = tl.program_id(0).to(tl.int64)")
    code.writeline("n_progs = tl.num_programs(0).to(tl.int64)")
    code.writeline("n_owned = tl.cdiv(tl.maximum(n_tiles - pid, 0), n_progs)")
    code.writeline("lane = tl.arange(0, BLOCK).to(tl.int64)")
    code.writeline("for step in range(0, n_owned * index_volume):")
    with code.indent():
        code.writeline("tile = pid + (step // index_volume).to(tl.int64) * n_progs")
        code.writeline("linear = tile * BLOCK + lane")
        code.writeline("active = linear < slice_volume")
        code.writeline("rem = linear")
        for d in reversed(slice_dims):
            code.writeline(f"coord{d} = rem % dim{d}")
            code.writeline(f"rem = rem // dim{d}")
        code.writeline("idx_rem = (step % index_volume).to(tl.int64)")
        for d in reversed(index_dims):
            code.writeline(f"coord{d} = idx_rem % dim{d}")
            code.writeline(f"idx_rem = idx_rem // dim{d}")
        code.writeline("base_offset = tl.full((BLOCK,), 0, tl.int64)")
        for d in slice_dims:
            code.writeline(f"base_offset += coord{d} * stride{order[d]}")
        for i, axis in enumerate(axes):
            expr = (
                " + ".join(f"coord{before + d} * is{i}_{d}" for d in range(index_rank))
                or "0"
            )
            code.writeline(f"idx{i} = tl.load(index{i} + ({expr})).to(tl.int64)")
            if negative:
                code.writeline(
                    f"idx{i} = tl.where(idx{i} < 0, idx{i} + size{axis}, idx{i})"
                )
            code.writeline(f"base_offset += idx{i} * stride{axis}")
        expr = " + ".join(f"coord{d} * other_stride{d}" for d in range(len(order)))
        code.writeline(f"other_offset = {expr}")
        _emit_update_value(code, scalar, "active", negate, True)
        # The XPU atomic predicate must be a single range comparison. Bounds
        # were checked before launch; no padding lane writes even a zero.
        code.writeline(
            "tl.atomic_add(base + base_offset, value, active, sem='relaxed')"
        )


def _kernel_source(
    rank, axes, index_rank, mode, negative, *, kunlun=False, ascend=False, negate=False
):
    out_rank = rank - len(axes) + index_rank
    _, order, before = selection_layout([1] * rank, axes, [1] * index_rank)
    sizes = [f"size{d}" for d in range(rank)]
    strides = [f"stride{d}" for d in range(rank)]
    dims = [f"dim{d}" for d in range(out_rank)]
    other_strides = [f"other_stride{d}" for d in range(out_rank)]
    index_strides = [f"is{i}_{d}" for i in range(len(axes)) for d in range(index_rank)]
    runtime_args = sizes + strides + dims + other_strides + index_strides + ["n"]
    pointers = ["base", "other"] + [f"index{i}" for i in range(len(axes))]
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("@libentry()")
    # Other backends assert on device. XPU uses its synchronous scalar
    # assertion before launch and cannot link the Triton device assertion.
    code.writeline(
        f"@triton.jit(debug={not kunlun}, do_not_specialize={runtime_args!r})"
    )
    args = (
        pointers
        + [f"{arg}: tl.int64" for arg in runtime_args]
        + ["BLOCK: tl.constexpr"]
    )
    code.writeline(f"def kernel({', '.join(args)}):")
    if (
        kunlun
        and mode in ("add", "add_scalar")
        and any(axis is not None for axis in order)
    ):
        with code.indent():
            _emit_kunlun_ordered_add(
                code,
                order,
                before,
                axes,
                index_rank,
                negative,
                mode == "add_scalar",
                negate,
            )
        return code.getvalue()
    with code.indent():
        code.writeline("start = tl.program_id(0).to(tl.int64) * BLOCK")
        code.writeline("step = tl.num_programs(0).to(tl.int64) * BLOCK")
        code.writeline("for block in range(start, n, step):")
        with code.indent():
            code.writeline("linear = block + tl.arange(0, BLOCK).to(tl.int64)")
            code.writeline("active = linear < n")
            # Ascend may form scalar base addresses even for masked lanes.
            # Keep padded coordinates on an actual logical element before
            # any index or data address is calculated.
            code.writeline(
                "rem = tl.where(active, linear, 0)" if ascend else "rem = linear"
            )
            for d in reversed(range(out_rank)):
                code.writeline(f"coord{d} = rem % dim{d}")
                code.writeline(f"rem = rem // dim{d}")
            code.writeline("base_offset = tl.full((BLOCK,), 0, tl.int64)")
            for d, axis in enumerate(order):
                if axis is not None:
                    code.writeline(f"base_offset += coord{d} * stride{axis}")
            code.writeline("valid = active")
            for i, axis in enumerate(axes):
                expr = (
                    " + ".join(
                        f"coord{before + d} * is{i}_{d}" for d in range(index_rank)
                    )
                    or "linear * 0"
                )
                code.writeline(
                    f"idx{i} = tl.load(index{i} + ({expr}), active, 0).to(tl.int64)"
                )
                if negative:
                    code.writeline(
                        f"idx{i} = tl.where(idx{i} < 0, idx{i} + size{axis}, idx{i})"
                    )
                code.writeline(f"ok{i} = (idx{i} >= 0) & (idx{i} < size{axis})")
                if ascend:
                    # A vector assertion on every valid tile can fault after
                    # repeated Ascend launches. Only enter the assertion path
                    # when an active lane is invalid, as in Ascend index.
                    code.writeline(
                        f"if tl.sum((active & ~ok{i}).to(tl.int32), 0) != 0:"
                    )
                    with code.indent():
                        code.writeline("tl.device_assert(False, 'index out of bounds')")
                elif not kunlun:
                    code.writeline(
                        f"tl.device_assert((~active) | ok{i}, 'index out of bounds')"
                    )
                code.writeline(f"valid &= ok{i}")
                if ascend:
                    # Preserve the checked bounds assertion and mask, but
                    # never construct an invalid indirect scalar address.
                    code.writeline(f"idx{i} = tl.where(active & ok{i}, idx{i}, 0)")
                code.writeline(f"base_offset += idx{i} * stride{axis}")
            expr = (
                " + ".join(f"coord{d} * other_stride{d}" for d in range(out_rank))
                or "linear * 0"
            )
            code.writeline(f"other_offset = {expr}")
            if ascend:
                code.writeline("base_offset = tl.where(valid, base_offset, 0)")
                code.writeline("other_offset = tl.where(active, other_offset, 0)")
            if mode in ("gather", "predicate"):
                code.writeline("value = tl.load(base + base_offset, valid, 0)")
                if mode == "predicate":
                    code.writeline("value = value != 0")
                elif negate:
                    code.writeline("value = -value")
                code.writeline("tl.store(other + other_offset, value, active)")
            elif mode == "or":
                code.writeline("value = tl.load(base + base_offset, valid, 0) != 0")
                code.writeline("previous = tl.load(other + other_offset, active, 0)")
                code.writeline(
                    "tl.store(other + other_offset, value | previous, active)"
                )
            else:
                accumulate = mode in ("add", "add_scalar")
                scalar = mode in ("put_scalar", "add_scalar")
                _emit_update_value(code, scalar, "valid", negate, accumulate)
                if accumulate:
                    atomic_mask = "active" if kunlun else "valid"
                    code.writeline(
                        f"tl.atomic_add(base + base_offset, value, {atomic_mask}, sem='relaxed')"
                    )
                else:
                    code.writeline("tl.store(base + base_offset, value, valid)")
    return code.getvalue()


@functools.lru_cache(maxsize=128)
def _index_kernel(
    rank, axes, index_rank, mode, negative, *, kunlun=False, ascend=False, negate=False
):
    code = _kernel_source(
        rank,
        axes,
        index_rank,
        mode,
        negative,
        kunlun=kunlun,
        ascend=ascend,
        negate=negate,
    )
    key = f"{rank}_{'_'.join(map(str, axes))}_{index_rank}_{mode}_{int(negative)}"
    if negate:
        key += "_negate"
    if kunlun:
        key += "_kunlun"
    if ascend:
        # Do not reuse cached unsanitized device code.
        key += "_ascend_checked"
    path = code_cache_dir() / f"logical_index_v3_{key}.py"
    write_atomic(path, code)
    spec = importlib.util.spec_from_file_location(f"logical_index_v3_{key}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def _check_kunlun_indices(base, axes, indices, negative):
    # XPU cannot link the Triton device assertion. Check the same bounds
    # before writing through the backend's existing scalar assertion path.
    import flag_gems
    from flag_gems.ops.ge import ge_scalar
    from flag_gems.ops.lt import lt_scalar

    # The Kunlunxin comparison overrides narrow integer operands to fp32.
    # Bounds checks cannot round an index or a bound: just below a large
    # positive bound this can reject a legal index, and at the negative
    # boundary it can accept an illegal one. Reuse the shared comparisons'
    # exact signed integer path rather than the performance override.
    for axis, index in zip(axes, indices):
        size = base.shape[axis]
        lower = -size if negative else 0
        if index.dtype == torch.int32 and size > torch.iinfo(torch.int32).max:
            index = index.to(torch.int64)
        valid = flag_gems.logical_and(ge_scalar(index, lower), lt_scalar(index, size))
        flag_gems._assert_async(flag_gems.all(valid), "index out of bounds")


def launch_index(base, axes, indices, other, mode="gather", negative=True):
    n = other.numel()
    if n == 0:
        return other
    result = other
    rank = indices[0].ndim if indices else 0
    if indices and rank == 0:
        # A scalar coordinate is one update. Restore a singleton at the
        # advanced block for the kernel, leaving the public selection rank
        # unchanged. This avoids constant vector pointer offsets on Ascend.
        _, _, before = selection_layout(base.shape, axes, ())
        other = other.unsqueeze(before)
        indices = [index.reshape(1) for index in indices]
        rank = 1
    kunlun = bool(axes) and device.vendor_name == "kunlunxin"
    if kunlun:
        _check_kunlun_indices(base, axes, indices, negative)
    if base.device.type == "npu" and mode in ("put", "add") and not any(other.stride()):
        # Read a broadcast scalar once instead of issuing a zero-stride gather.
        mode += "_scalar"
    kernel = _index_kernel(
        base.ndim,
        tuple(axes),
        rank,
        mode,
        negative,
        kunlun=kunlun,
        ascend=base.device.type == "npu",
        # Raw pointers expose physical values. Opposite lazy negative bits
        # require one sign inversion for copies, overwrites and additions.
        negate=base.is_neg() != other.is_neg(),
    )
    args = [
        base,
        other,
        *indices,
        *base.shape,
        *base.stride(),
        *other.shape,
        *other.stride(),
    ]
    for index in indices:
        args.extend(index.stride())
    block = 256
    grid = min(triton.cdiv(n, block), 65535)
    if kunlun and mode in ("add", "add_scalar"):
        if len(axes) == base.ndim:
            # Flat atomic updates preserve the XPU single-program schedule.
            block = min(256, triton.next_power_of_2(n))
            grid = 1
        else:
            # One owner per unindexed slice tile visits all indexed positions
            # in order. The shared layout determines the slice, not axis names.
            slice_volume = math.prod(
                base.shape[d] for d in range(base.ndim) if d not in axes
            )
            block = min(1024, triton.next_power_of_2(slice_volume))
            grid = min(triton.cdiv(slice_volume, block), 65535)
    with torch_device_fn.device(base.device):
        kernel[(grid,)](*args, n, BLOCK=block)
    return result


def copy_strided(src, dst):
    if src.shape != dst.shape:
        src = src.expand(dst.shape)
    mode = (
        "predicate" if dst.dtype == torch.bool and src.dtype != torch.bool else "gather"
    )
    return launch_index(src, (), [], dst, mode=mode)


def clone_strided(inp, dtype=None):
    out = torch.empty_like(
        inp, dtype=dtype or inp.dtype, memory_format=torch.preserve_format
    )
    return copy_strided(inp, out)
