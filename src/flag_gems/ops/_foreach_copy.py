# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, metadata-free executor for aten::_foreach_copy_."""

import functools
import importlib.util
from threading import Lock

import torch
import triton
import triton.language as tl
from torch.autograd.graph import increment_version
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import write_atomic

_SLOTS = 16
_BLOCK = 1024
_MAX_BLOCKS = 65535
_MAX_LAUNCH_ENTRIES = 128
_LAUNCH_ENTRIES = {}
_LAUNCH_LOCK = Lock()
_TRITON_HAS_TYPED_LAUNCH = triton.__version__.split(".")[:2] == ["3", "6"]
_FLAT_DTYPES = frozenset(
    (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
)


@triton.jit
def _foreach_copy_body(
    dsts, srcs, sizes, tiles, PAIRS: tl.constexpr, BLOCK: tl.constexpr
):
    first = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    for tile in range(first, tiles, step):
        dst = dsts[0]
        src = srcs[0]
        n = sizes[0]
        local_tile = tile
        end = tl.cdiv(n, BLOCK)
        for pair in tl.static_range(1, PAIRS):
            use_pair = tile >= end
            dst = tl.where(use_pair, dsts[pair], dst)
            src = tl.where(use_pair, srcs[pair], src)
            n = tl.where(use_pair, sizes[pair], n)
            local_tile = tl.where(use_pair, tile - end, local_tile)
            end += tl.cdiv(sizes[pair], BLOCK)

        offsets = local_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < n
        value = tl.load(src + offsets, mask=mask, other=0)
        target = dst.dtype.element_ty
        if target == tl.int1:
            value = value != 0
        elif target == tl.int8 or target == tl.uint8 or target == tl.int16:
            if value.dtype.is_floating():
                # Match copy_: truncate at int32 width before narrowing.
                value = value.to(tl.int32)
        elif target == tl.float16 or target == tl.bfloat16:
            if value.dtype == tl.float64:
                value = value.to(tl.float32)
        tl.store(dst + offsets, value, mask=mask)


@functools.lru_cache(maxsize=_SLOTS.bit_length())
def _group_kernel(pairs):
    """Generate a fixed ABI for each power-of-two capacity."""
    if not 1 <= pairs <= _SLOTS or pairs & (pairs - 1):
        raise ValueError("invalid foreach copy group size")
    names = [f"n{i}" for i in range(pairs)]
    pointers = [f"{operand}{i}" for i in range(pairs) for operand in ("dst", "src")]
    signature = ", ".join(f"dst{i}, src{i}, n{i}: tl.int64" for i in range(pairs))
    dsts = ", ".join(f"dst{i}" for i in range(pairs)) + ","
    srcs = ", ".join(f"src{i}" for i in range(pairs)) + ","
    sizes = ", ".join(names) + ","
    alignment = (
        f", do_not_specialize_on_alignment={pointers!r}"
        if _TRITON_HAS_TYPED_LAUNCH
        else ""
    )
    source = (
        "import triton\nimport triton.language as tl\n"
        "from flag_gems.ops._foreach_copy import _foreach_copy_body\n"
        f"@triton.jit(do_not_specialize={names + ['tiles']!r}{alignment})\n"
        f"def kernel({signature}, tiles: tl.int64, BLOCK: tl.constexpr):\n"
        f"    _foreach_copy_body(({dsts}), ({srcs}), ({sizes}), tiles, {pairs}, BLOCK)\n"
    )
    path = code_cache_dir() / f"foreach_copy_balanced_{pairs}.py"
    if not path.is_file() or path.read_text() != source:
        write_atomic(path, source)
    spec = importlib.util.spec_from_file_location(
        f"foreach_copy_balanced_{pairs}", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def _same_view(dst, src):
    return (
        torch._C._is_alias_of(dst, src)
        and dst.dtype == src.dtype
        and dst.device == src.device
        and dst.size() == src.size()
        and dst.stride() == src.stride()
        and dst.storage_offset() == src.storage_offset()
        and dst.is_conj() == src.is_conj()
        and dst.is_neg() == src.is_neg()
    )


def _has_partial_contiguous_overlap(dst, src):
    if not src.is_contiguous() or not torch._C._is_alias_of(dst, src):
        return False
    dst_size = dst.element_size()
    src_size = src.element_size()
    dst_start = dst.storage_offset() * dst_size
    src_start = src.storage_offset() * src_size
    dst_end = dst_start + dst.numel() * dst_size
    src_end = src_start + src.numel() * src_size
    if dst_start == src_start and dst_end == src_end:
        return False
    return max(dst_start, src_start) < min(dst_end, src_end)


def _validate_pairs(dsts, srcs):
    """Validate every pair's metadata before any destination is changed."""
    if not isinstance(dsts, (list, tuple)) or not isinstance(srcs, (list, tuple)):
        raise TypeError("_foreach_copy_: expected two tensor lists")
    if len(dsts) != len(srcs):
        raise RuntimeError("Tensor lists must have the same number of tensors")
    if not dsts:
        raise RuntimeError("Tensor list must have at least one tensor")
    pairs = list(zip(dsts, srcs))
    for dst, src in pairs:
        if not isinstance(dst, torch.Tensor) or not isinstance(src, torch.Tensor):
            raise TypeError("_foreach_copy_: expected tensors in both lists")
        if dst.layout != torch.strided or src.layout != torch.strided:
            continue  # Existing copy_ owns layout-specific validation.
        if dst.shape != src.shape:
            shape = torch.broadcast_shapes(dst.shape, src.shape)
            if shape != dst.shape:
                raise RuntimeError(
                    f"output shape {tuple(dst.shape)} does not match broadcast shape {shape}"
                )
        if dst._is_zerotensor():
            raise RuntimeError("ZeroTensors are immutable. Call clone() before copy_.")
        if dst.is_contiguous():
            if _has_partial_contiguous_overlap(dst, src):
                raise RuntimeError("_foreach_copy_: source and destination overlap")
        elif torch._debug_has_internal_overlap(dst) == 1 and not _same_view(dst, src):
            raise RuntimeError("_foreach_copy_: destination has internal overlap")
    return pairs


def _has_inter_pair_alias(pairs):
    """Conservatively keep list order when storage is shared across pairs."""
    reads, writes = set(), set()
    for dst, src in pairs:
        if dst.layout != torch.strided or src.layout != torch.strided:
            return True
        dst_storage = _get_storage_id(dst)
        src_storage = _get_storage_id(src)
        if dst_storage in reads or dst_storage in writes or src_storage in writes:
            return True
        reads.add(src_storage)
        writes.add(dst_storage)
    return False


def _flat_eligible(dst, src):
    return (
        dst.layout == torch.strided
        and src.layout == torch.strided
        and dst.device == src.device
        and dst.device.type not in ("cpu", "meta")
        and dst.dtype in _FLAT_DTYPES
        and src.dtype in _FLAT_DTYPES
        and dst.shape == src.shape
        and dst.is_contiguous()
        and src.is_contiguous()
        and not dst.is_conj()
        and not src.is_conj()
        and not dst.is_neg()
        and not src.is_neg()
        and not dst._is_zerotensor()
        and not src._is_zerotensor()
        and not torch._C._is_alias_of(dst, src)
    )


def _launch_group(pairs, block_for_size=None):
    first_dst, first_src, _ = pairs[0]
    device = first_dst.device
    # FlagTree 3.6 CUDA and MUSA use the same typed CompiledKernel launcher.
    use_compiled = _TRITON_HAS_TYPED_LAUNCH and (
        device.type == "musa" or (device.type == "cuda" and torch.version.hip is None)
    )
    cohort = device, first_dst.dtype, first_src.dtype
    with torch_device_fn.device(device):
        for offset in range(0, len(pairs), _SLOTS):
            chunk = pairs[offset : offset + _SLOTS]
            active = len(chunk)
            capacity = 1 << (active - 1).bit_length()
            block = _BLOCK
            if block_for_size is not None:
                block = block_for_size(max(n for _, _, n in chunk))
            args = []
            tiles = 0
            for dst, src, n in chunk:
                args.extend((dst, src, n))
                tiles += (n + block - 1) // block
            grid = (min(tiles, _MAX_BLOCKS), 1, 1)
            args.extend((first_dst, first_src, 0) * (capacity - active))
            args.append(tiles)
            if use_compiled:
                _launch_typed(cohort, capacity, block, grid, args)
            else:
                _group_kernel(capacity)[grid](*args, BLOCK=block)
            increment_version([dst for dst, _, _ in chunk])


def _launch_typed(cohort, capacity, block, grid, args):
    # With typed int64 counts and alignment specialization disabled, only the
    # cohort, generated capacity, and tile alter this launcher's binary ABI.
    key = (*cohort, capacity, block)
    compiled = _LAUNCH_ENTRIES.get(key)
    if compiled is not None:
        # CompiledKernel's normal launcher uses the current stream and hooks.
        stream = driver.active.get_current_stream(cohort[0].index)
        compiled[grid](*args, block, stream=stream)
        return

    compiled = _group_kernel(capacity)[grid](*args, BLOCK=block)
    if compiled is not None:
        with _LAUNCH_LOCK:
            if len(_LAUNCH_ENTRIES) >= _MAX_LAUNCH_ENTRIES:
                _LAUNCH_ENTRIES.pop(next(iter(_LAUNCH_ENTRIES)))
            _LAUNCH_ENTRIES[key] = compiled


def _storage_id(tensor):
    return tensor.untyped_storage()._cdata


_get_storage_id = getattr(torch._C, "_storage_id", _storage_id)


def _try_dense_copy(dsts, srcs, *, block_for_size=None):
    if not isinstance(dsts, (list, tuple)) or not isinstance(srcs, (list, tuple)):
        return False
    count = len(dsts)
    if count == 0 or count != len(srcs):
        return False
    if not isinstance(dsts[0], torch.Tensor) or not isinstance(srcs[0], torch.Tensor):
        return False
    device = dsts[0].device
    src_dtype = srcs[0].dtype
    dst_dtype = dsts[0].dtype
    if (
        device.type in ("cpu", "meta")
        or src_dtype not in _FLAT_DTYPES
        or dst_dtype not in _FLAT_DTYPES
    ):
        return False

    pairs = []
    empty = []
    reads, writes = set(), set()
    for dst, src in zip(dsts, srcs):
        if not isinstance(dst, torch.Tensor) or not isinstance(src, torch.Tensor):
            return False
        if (
            dst.device != device
            or src.device != device
            or dst.dtype != dst_dtype
            or src.dtype != src_dtype
            or dst.layout != torch.strided
            or src.layout != torch.strided
            or not dst.is_contiguous()
            or not src.is_contiguous()
            or dst.shape != src.shape
            or dst.is_neg()
            or src.is_neg()
            or dst._is_zerotensor()
            or src._is_zerotensor()
        ):
            return False
        n = dst.numel()
        if n == 0:
            empty.append(dst)
            continue
        dst_storage = _get_storage_id(dst)
        src_storage = _get_storage_id(src)
        if (
            dst_storage == src_storage
            or dst_storage in reads
            or dst_storage in writes
            or src_storage in writes
        ):
            return False
        reads.add(src_storage)
        writes.add(dst_storage)
        pairs.append((dst, src, n))
    if pairs:
        _launch_group(pairs, block_for_size)
    if empty:
        increment_version(empty)
    return True


def foreach_copy_(dsts, srcs, non_blocking=False):
    if _try_dense_copy(dsts, srcs):
        return None
    return _copy_validated_pairs(_validate_pairs(dsts, srcs), non_blocking)


def _copy_validated_pairs(pairs, non_blocking):
    from flag_gems.ops.copy import copy_

    def copy_one(dst, src):
        if dst.is_inference():
            copy_(dst, src, non_blocking=non_blocking)
        else:
            version = dst._version
            copy_(dst, src, non_blocking=non_blocking)
            if dst._version == version:
                increment_version(dst)

    if _has_inter_pair_alias(pairs):
        for dst, src in pairs:
            copy_one(dst, src)
        return None

    groups = {}
    for dst, src in pairs:
        if dst.layout == torch.strided and src.layout == torch.strided:
            if _same_view(dst, src) or dst.numel() == 0:
                increment_version(dst)
                continue
        if _flat_eligible(dst, src):
            group = groups.setdefault((dst.device, dst.dtype, src.dtype), [])
            group.append((dst, src, dst.numel()))
        else:
            # Broadcasting, independent strides, aliases and device transfers use
            # the existing FlagGems single-tensor contract, including non_blocking.
            copy_one(dst, src)
    for group in groups.values():
        _launch_group(group)
    return None
