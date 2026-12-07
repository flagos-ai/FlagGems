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
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.index_add import (
    _normalize_dim,
    _normalize_index_add_alpha,
    _resolve_kernel_tensor,
    _validate_index_add_args,
)
from flag_gems.ops.index_add import index_add as _common_index_add
from flag_gems.ops.index_add import index_add_ as _common_index_add_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

from ._index_add_grouped import (
    _can_prepare_groups,
    _prepare_grouped_suffix,
    _run_grouped_suffix,
)

logger = logging.getLogger(__name__)

# C550 sweeps favor flat below the smallest configured 32-column tile.
# Recheck the crossover when changing the MetaX compiler/config pool.
_CONTIGUOUS_SUFFIX_TILE_MIN = 32
_INDEX_CHECK_BLOCK_LIMIT = 1024
_INT32_MAX = torch.iinfo(torch.int32).max


def _prune_flat_configs(configs, named_args, **kwargs):
    # Retain the validated FP16 source layout while changing accumulation
    # precision. Broaden this pool only after a separate compiler/timing sweep.
    if named_args["src"].dtype == torch.float16:
        return [config for config in configs if config.kwargs["BLOCK_SIZE"] == 128]
    return configs


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("index_add_contiguous_suffix_flat"),
    key=["total_count", "suffix_size"],
    strategy=["log", "log"],
    prune_configs_by={"early_config_prune": _prune_flat_configs},
    restore_value=["out"],
    benchmark_mode="event",
    warmup=5,
    rep=10,
)
@triton.jit
def _index_add_suffix_flat_kernel(
    out,
    index,
    src,
    total_count: tl.int64,
    index_len: tl.int64,
    out_dim: tl.int64,
    suffix_size: tl.int64,
    alpha,
    BLOCK_SIZE: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    # Cast before multiplication: MetaX pointer lowering must not wrap at the
    # signed 32-bit byte boundary even when all tensor dimensions fit int32.
    offsets = ext.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_count
    rows = offsets // suffix_size
    edge = rows % index_len
    prefix = rows // index_len
    cols = offsets % suffix_size
    receiver = tl.load(index + edge, mask=mask, other=0).to(tl.int64)
    out_offsets = (prefix * out_dim + receiver) * suffix_size + cols
    values = tl.load(src + offsets, mask=mask, other=0)
    if ACCUMULATE_FP32:
        values = values.to(tl.float32)
    tl.atomic_add(out + out_offsets, values * alpha, mask=mask, sem="relaxed")


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("index_add_contiguous_suffix_tile"),
    key=["row_count", "suffix_size"],
    strategy=["log", "log"],
    restore_value=["out"],
    benchmark_mode="event",
    warmup=5,
    rep=10,
)
@triton.jit
def _index_add_suffix_tile_kernel(
    out,
    index,
    src,
    row_count: tl.int64,
    index_len: tl.int64,
    out_dim: tl.int64,
    suffix_size: tl.int64,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    rows = ext.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols = ext.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    row_mask = rows < row_count
    mask = row_mask & (cols < suffix_size)
    edge = rows % index_len
    prefix = rows // index_len
    receiver = tl.load(index + edge, mask=row_mask, other=0).to(tl.int64)
    src_offsets = rows * suffix_size + cols
    out_offsets = (prefix * out_dim + receiver) * suffix_size + cols
    values = tl.load(src + src_offsets, mask=mask, other=0)
    if ACCUMULATE_FP32:
        values = values.to(tl.float32)
    tl.atomic_add(out + out_offsets, values * alpha, mask=mask, sem="relaxed")


def _can_use_suffix_path(inp, dim, index, src):
    # Only dim is normalized here; validate other arguments before launching.
    # Fallbacks perform their own validation in the common implementation.
    return (
        src.numel() > 0
        and inp.ndim > 0
        and index.ndim == 1
        and math.prod(src.shape[dim + 1 :]) > 1
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.is_contiguous()
        and src.is_contiguous()
        and not inp.is_neg()
        and not src.is_neg()
        and not torch._C._is_alias_of(inp, src)
        and not torch._C._is_alias_of(inp, index)
    )


@libentry()
@triton.jit
def _check_index_bounds_kernel(
    index,
    invalid,
    size,
    upper_bound,
    BLOCK: tl.constexpr,
    SINGLE_PROGRAM: tl.constexpr,
    CHECK_UPPER_BOUND: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    if not SINGLE_PROGRAM:
        offsets = ext.program_id(0).to(tl.int64) * BLOCK + offsets
    mask = offsets < size
    values = tl.load(index + offsets, mask=mask, other=0)
    out_of_bounds = values < 0
    if CHECK_UPPER_BOUND:
        out_of_bounds |= values >= tl.cast(upper_bound, values.dtype)
    block_invalid = tl.max((mask & out_of_bounds).to(tl.int32), 0)
    if SINGLE_PROGRAM:
        tl.store(invalid, block_invalid)
    else:
        tl.atomic_max(invalid, block_invalid, mask=block_invalid != 0, sem="relaxed")


def _checked_index(index, upper_bound):
    index = _resolve_kernel_tensor(index)
    # Validate each call before any output write. Tensor version counters do
    # not detect all external/.data mutations and are not a bounds contract.
    size = index.numel()
    single_program = size <= _INDEX_CHECK_BLOCK_LIMIT
    block = triton.next_power_of_2(size) if single_program else _INDEX_CHECK_BLOCK_LIMIT
    # A larger extent exceeds every representable nonnegative int32 index.
    check_upper_bound = index.dtype != torch.int32 or upper_bound <= _INT32_MAX
    with torch_device_fn.device(index.device):
        if single_program:
            invalid = torch.empty((), dtype=torch.int32, device=index.device)
        else:
            invalid = torch.zeros((), dtype=torch.int32, device=index.device)
        _check_index_bounds_kernel[(triton.cdiv(size, block),)](
            index,
            invalid,
            size,
            upper_bound,
            BLOCK=block,
            SINGLE_PROGRAM=single_program,
            CHECK_UPPER_BOUND=check_upper_bound,
        )
    if invalid.item() != 0:
        raise AssertionError("0 <= index < self.size(dim)")
    return index


def _run_suffix_path(out, dim, index, src, alpha):
    suffix = math.prod(src.shape[dim + 1 :])
    rows = math.prod(src.shape[:dim]) * index.numel()
    accumulate_fp32 = src.dtype in (torch.float16, torch.bfloat16)
    with torch_device_fn.device(out.device):
        if dim == 0 or suffix < _CONTIGUOUS_SUFFIX_TILE_MIN:
            total = rows * suffix
            grid = lambda meta: (triton.cdiv(total, meta["BLOCK_SIZE"]),)
            _index_add_suffix_flat_kernel[grid](
                out,
                index,
                src,
                total,
                index.numel(),
                out.size(dim),
                suffix,
                alpha,
                ACCUMULATE_FP32=accumulate_fp32,
            )
        else:
            grid = lambda meta: (
                triton.cdiv(rows, meta["BLOCK_M"]),
                triton.cdiv(suffix, meta["BLOCK_N"]),
            )
            _index_add_suffix_tile_kernel[grid](
                out,
                index,
                src,
                rows,
                index.numel(),
                out.size(dim),
                suffix,
                alpha,
                ACCUMULATE_FP32=accumulate_fp32,
            )
    return out


def _run_ordered_fp32(inp, dim, index, src, alpha, inplace):
    if (
        inp.dtype != torch.float32
        or not torch.are_deterministic_algorithms_enabled()  # allow-torch-compute: reads a runtime flag
        or not _can_prepare_groups(index.numel(), inp.size(dim))
    ):
        return None
    with torch_device_fn.device(inp.device):
        index = _resolve_kernel_tensor(index)
        grouping = _prepare_grouped_suffix(
            index,
            inp.size(dim),
            math.prod(src.shape[:dim]),
            math.prod(src.shape[dim + 1 :]),
        )
        if grouping is None:
            return None
        # Metadata preparation validates all indices before any output write.
        out = inp if inplace else inp.clone()
        _run_grouped_suffix(out, dim, index, src, alpha, grouping)
        return out


def index_add(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_METAX INDEX_ADD")
    # Last-dimension calls have suffix=1 and cannot enter these kernels. Keep
    # the common-only region cheap, including its own argument validation.
    if type(dim) is int and dim in (-1, inp.ndim - 1):
        return _common_index_add(inp, dim, index, src, alpha)
    dim = _normalize_dim(inp, dim)
    if not _can_use_suffix_path(inp, dim, index, src):
        return _common_index_add(inp, dim, index, src, alpha)
    dim = _validate_index_add_args(inp, dim, index, src)
    alpha = _normalize_index_add_alpha(inp, alpha)
    ordered = _run_ordered_fp32(inp, dim, index, src, alpha, inplace=False)
    if ordered is not None:
        return ordered
    index = _checked_index(index, inp.size(dim))
    # FP16 atomic writeback loses small updates under contention; BF16
    # atomics are also not reliably supported. Load either source directly
    # into FP32 accumulation and convert the destination only once.
    low_precision = inp.dtype in (torch.float16, torch.bfloat16)
    out = inp.float() if low_precision else inp.clone()
    _run_suffix_path(out, dim, index, src, alpha)
    return out.to(inp.dtype) if low_precision else out


def index_add_(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_METAX INDEX_ADD_")
    if type(dim) is int and dim in (-1, inp.ndim - 1):
        return _common_index_add_(inp, dim, index, src, alpha)
    dim = _normalize_dim(inp, dim)
    if not _can_use_suffix_path(inp, dim, index, src):
        return _common_index_add_(inp, dim, index, src, alpha)
    dim = _validate_index_add_args(inp, dim, index, src)
    alpha = _normalize_index_add_alpha(inp, alpha)
    ordered = _run_ordered_fp32(inp, dim, index, src, alpha, inplace=True)
    if ordered is not None:
        return ordered
    index = _checked_index(index, inp.size(dim))
    low_precision = inp.dtype in (torch.float16, torch.bfloat16)
    out = inp.float() if low_precision else inp
    _run_suffix_path(out, dim, index, src, alpha)
    if low_precision:
        inp.copy_(out)
    return inp
