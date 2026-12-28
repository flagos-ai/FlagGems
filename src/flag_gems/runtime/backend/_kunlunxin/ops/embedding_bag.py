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

# Kunlunxin (XPU) override of the embedding_bag forward kernel.
#
# The generic kernel accumulates a (block_l, block_d) tile and reduces it along
# axis 0. The XPU backend's legalizer only lowers last-axis 2-D reductions, and
# mixing that with the auxiliary 1-D reductions trips a reduction-layout
# assertion. This override accumulates one bag position at a time into a
# per-feature vector, so the kernel contains no 2-D reduction at all; the
# per-feature sum/mean/max are a plain sequential update. The host wrapper keeps
# the generic entry point so argument validation and the host error-flag check on
# ``error.tolist()`` are unchanged.
#
# The auxiliary offset2bag mapping is written directly from each bag's own
# [begin, end) range. A previous binary-search-over-offsets variant silently
# dropped the mapping stores when the feature tile collapsed to one lane
# (embedding_dim=1), leaving most of offset2bag unwritten. The range write is
# exact for every valid offset sequence and needs no per-position search; the
# one-lane case falls back to scalar stores because wide stores are dropped
# there, while the timed shapes keep the vectorised range write.
import logging
import os
import weakref
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flag_gems.ops.embedding_bag import _embedding_bag_impl
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

try:
    import triton.experimental.tle as _raw_tle

    _HAS_RAW_TLE = True
except Exception:  # pragma: no cover - toolchain without tle.raw
    _raw_tle = None
    _HAS_RAW_TLE = False

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _embedding_bag_forward_kernel(
    weight,
    indices,
    offsets,
    per_sample_weights,
    output,
    offset_to_bag,
    bag_size,
    max_indices,
    error,
    num_indices: tl.constexpr,
    num_offsets: tl.constexpr,
    num_bags: tl.constexpr,
    embedding_dim: tl.constexpr,
    num_weights: tl.constexpr,
    stride_w0: tl.constexpr,
    stride_w1: tl.constexpr,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_p: tl.constexpr,
    padding: tl.constexpr,
    mode: tl.constexpr,
    has_per_sample: tl.constexpr,
    block_l: tl.constexpr,
    block_d: tl.constexpr,
    ascend_abi: tl.constexpr = False,
    bag_size_b: tl.constexpr = False,
    search_steps: tl.constexpr = 0,
    index_block: tl.constexpr = 128,
    async_assert: tl.constexpr = False,
    serial_max: tl.constexpr = False,
    key_max: tl.constexpr = False,
    reciprocal_mean: tl.constexpr = False,
    skip_pad_scale: tl.constexpr = False,
):
    pid = tle.program_id(0)
    programs = tle.num_programs(0)
    dim_tiles = tl.maximum(tl.cdiv(embedding_dim, block_d), 1)
    acc_dtype: tl.constexpr = (
        tl.float64 if weight.dtype.element_ty == tl.float64 else tl.float32
    )
    cols = tl.arange(0, block_d)
    total_work = num_bags * dim_tiles
    for work in range(pid, total_work, programs):
        bag = work // dim_tiles
        dim_tile = work % dim_tiles
        dim = dim_tile * block_d + cols
        begin = tl.load(offsets + bag * stride_o).to(tl.int64)
        # Clamp the index instead of masking the load: the last bag has no
        # following offset, and a masked scalar load at that position is not
        # reliably lowered on XPU.
        end_idx = tl.minimum(bag + 1, num_offsets - 1)
        end = tl.load(offsets + end_idx * stride_o).to(tl.int64)
        end = tl.where(bag + 1 < num_offsets, end, num_indices)
        valid_offsets = (begin >= 0) & (end >= begin) & (end <= num_indices)
        valid_offsets &= (bag != 0) | (begin == 0)
        if num_offsets > num_bags:
            valid_offsets &= (bag != num_bags - 1) | (end == num_indices)
        code = tl.zeros((), tl.int32)
        if dim_tile == 0:
            code = tl.where(valid_offsets, 0, 2)
            # offset2bag[pos] = bag for this bag's own [begin, end) range. With
            # valid offsets these ranges partition [0, indices.numel()) exactly,
            # so every position is written once. The range is clamped so a
            # malformed offset sequence cannot write outside the buffer; that
            # case is reported through ``code`` and raises on the host.
            if num_indices > 0:
                map_begin = tl.minimum(tl.maximum(begin, 0), num_indices)
                map_end = tl.minimum(tl.maximum(end, map_begin), num_indices)
                if embedding_dim > 1:
                    map_lane = tl.arange(0, index_block)
                    for map_base in range(map_begin, map_end, index_block):
                        map_pos = map_base + map_lane
                        tl.store(offset_to_bag + map_pos, bag, map_pos < map_end)
                else:
                    # A one-lane feature tile makes the XPU lowering silently
                    # drop wide (block) stores, which left offset2bag
                    # unwritten at embedding_dim=1. Scalar stores are exact
                    # there; this path is not used by the timed shapes.
                    for map_pos in range(map_begin, map_end):
                        tl.store(offset_to_bag + map_pos, bag)
        end = tl.where(valid_offsets, end, begin)
        begin = tl.minimum(tl.maximum(begin, 0), num_indices)
        end = tl.minimum(tl.maximum(end, begin), num_indices)
        count = tl.full((), 0, tl.int64)
        if mode == 2:
            best = tl.full((block_d,), float("-inf"), acc_dtype)
            best_pos = tl.full((block_d,), num_indices, tl.int64)
            first = tl.full((), num_indices, tl.int64)
        else:
            acc = tl.zeros((block_d,), acc_dtype)
        if num_indices > 0:
            # One bag position per iteration: the per-feature accumulator is a
            # plain vector update, so no 2-D reduction is emitted.
            for pos in range(begin, end):
                idx = tl.load(indices + pos * stride_i).to(tl.int64)
                valid = (idx >= 0) & (idx < num_weights) & (idx != padding)
                code |= ((idx < 0) | (idx >= num_weights)).to(tl.int32)
                if embedding_dim > 0:
                    # Clamp gather addresses instead of relying on the load
                    # mask: a masked vector load still computes the out-of-range
                    # address on this backend and is not lowered reliably.
                    if num_weights > 0:
                        idx_safe = tl.minimum(tl.maximum(idx, 0), num_weights - 1)
                    else:
                        idx_safe = tl.zeros((), tl.int64)
                    dim_safe = tl.minimum(dim, embedding_dim - 1)
                    values = tl.load(
                        weight + idx_safe * stride_w0 + dim_safe * stride_w1,
                        valid & (dim < embedding_dim),
                        other=0.0,
                    ).to(acc_dtype)
                    # The load mask's ``other`` is not applied reliably on this
                    # backend, so zero the invalid positions explicitly.
                    values = tl.where(valid, values, 0.0)
                else:
                    values = tl.zeros((block_d,), acc_dtype)
                count += valid.to(tl.int64)
                if mode == 2:
                    first = tl.minimum(first, tl.where(valid, pos, num_indices))
                    numeric = valid & (values == values)
                    replace = numeric & (
                        (values > best) | ((values == best) & (pos < best_pos))
                    )
                    best = tl.where(replace, values, best)
                    best_pos = tl.where(replace, pos, best_pos)
                else:
                    if has_per_sample:
                        scale = tl.load(
                            per_sample_weights + pos * stride_p,
                            valid if skip_pad_scale else True,
                            other=0.0,
                        )
                        values *= scale.to(acc_dtype)
                    acc += values
        if mode == 2:
            if num_indices == 0 or embedding_dim == 0:
                winner = tl.full((block_d,), -1, tl.int64)
                result = tl.zeros((block_d,), acc_dtype)
            else:
                dim_safe = tl.minimum(dim, embedding_dim - 1)
                first_safe = tl.minimum(first, num_indices - 1)
                first_idx = tl.load(indices + first_safe * stride_i).to(tl.int64)
                first_idx = tl.where(first < num_indices, first_idx, 0)
                if num_weights > 0:
                    fi_safe = tl.minimum(tl.maximum(first_idx, 0), num_weights - 1)
                else:
                    fi_safe = tl.zeros((block_d,), tl.int64)
                first_value = tl.load(
                    weight + fi_safe * stride_w0 + dim_safe * stride_w1,
                    (first < num_indices)
                    & (first_idx >= 0)
                    & (first_idx < num_weights)
                    & (dim < embedding_dim),
                    other=0.0,
                )
                first_value = tl.where(
                    (first < num_indices)
                    & (first_idx >= 0)
                    & (first_idx < num_weights),
                    first_value,
                    0.0,
                )
                best_pos = tl.where(first_value != first_value, first, best_pos)
                best_safe = tl.minimum(best_pos, num_indices - 1)
                winner = tl.load(indices + best_safe * stride_i).to(tl.int64)
                winner = tl.where(best_pos < num_indices, winner, -1)
                if num_weights > 0:
                    win_safe = tl.where(winner >= 0, winner, 0)
                    win_safe = tl.minimum(win_safe, num_weights - 1)
                else:
                    win_safe = tl.zeros((block_d,), tl.int64)
                result = tl.load(
                    weight + win_safe * stride_w0 + dim_safe * stride_w1,
                    (winner >= 0) & (winner < num_weights) & (dim < embedding_dim),
                    other=0.0,
                )
                result = tl.where((winner >= 0) & (winner < num_weights), result, 0.0)
            if embedding_dim > 0:
                tl.store(
                    max_indices + bag * embedding_dim + dim,
                    winner,
                    dim < embedding_dim,
                )
        else:
            result = acc
            if mode == 1:
                result = result / tl.maximum(count, 1).to(acc_dtype)
        if embedding_dim > 0:
            tl.store(output + bag * embedding_dim + dim, result, dim < embedding_dim)
        if dim_tile == 0:
            tl.store(bag_size + bag, count)
            tl.store(error + bag, code)
    if num_offsets > num_bags and not bag_size_b:
        if pid == 0:
            tl.store(bag_size + num_bags, 0)
    if num_bags == 0:
        if pid == 0:
            only_offset = tl.load(offsets)
            tl.store(error, tl.where(only_offset == 0, 0, 2))


# ---------------------------------------------------------------------------
# Precompiled tle.raw fast path (xpu3 cluster payload).
#
# The Triton gather above lowers to one small GM2LM per position and is
# latency-bound (~40x slower than the native op on XPU).  The payload stages
# batched weight rows through LM (double-width SIMD accumulation for
# fp32/fp16/bf16) and handles all three modes plus the auxiliary outputs.
# The validation pass is cached like nll_loss2d's target-check cache so the
# single-int device readback only happens once per unchanged input pair.
# ---------------------------------------------------------------------------
_EB_PAYLOAD_OBJ = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "payload",
    "obj",
    "embedding_bag_fwd.o",
)
_EB_PAYLOAD_NAMES = {
    (0, False, False): "eb0_sum",
    (0, False, True): "eb0_wsum",
    (0, True, False): "eb0_max",
    (1, False, False): "eb1_sum",
    (1, False, True): "eb1_wsum",
    (1, True, False): "eb1_max",
    (2, False, False): "eb2_sum",
    (2, False, True): "eb2_wsum",
    (2, True, False): "eb2_max",
}
_EB_DO_NOT_SPECIALIZE = [
    "num_bags",
    "num_offsets",
    "num_indices",
    "dim",
    "num_weights",
    "padding_idx",
    "mode",
    "idx_is64",
    "off_is64",
    "aux_is64",
]
_EB_TLE = {"init": False, "ok": False}
# Populated by _eb_tle_init() before the kernel is first compiled.
_eb0_sum = _eb0_wsum = _eb0_max = None
_eb1_sum = _eb1_wsum = _eb1_max = None
_eb2_sum = _eb2_wsum = _eb2_max = None


def _eb_tle_init():
    if _EB_TLE["init"]:
        return _EB_TLE["ok"]
    _EB_TLE["init"] = True
    try:
        if not _HAS_RAW_TLE:
            raise RuntimeError("tle.raw is unavailable")
        if os.environ.get("TRITON_ENABLE_XCN_BACKEND"):
            raise RuntimeError("XCN backend does not carry the XPU cluster path")
        if os.environ.get("TRITON_XPU_ARCH", "3") != "3":
            raise RuntimeError("payload is built for xpu3")
        if not os.path.isfile(_EB_PAYLOAD_OBJ):
            raise RuntimeError("embedding_bag payload object is missing")
        for sym in _EB_PAYLOAD_NAMES.values():
            ns = {"_tle": _raw_tle, "_OBJ": _EB_PAYLOAD_OBJ}
            exec(
                "@_tle.raw.dialect('xpu3', object=_OBJ, arch=3)\n"
                f"def {sym}(weight, indices, offsets, psw, out, offset2bag, "
                "bag_size, max_indices, error, num_bags, num_offsets, "
                "num_indices, dim, num_weights, padding_idx, mode, idx_is64, "
                "off_is64, aux_is64):\n    ...",
                ns,
            )
            globals()["_" + sym] = ns[sym]
        _EB_TLE["ok"] = True
    except Exception as _e:  # pragma: no cover - keep backend importable
        logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG tle.raw init failed: %r", _e)
        _EB_TLE["ok"] = False
    return _EB_TLE["ok"]


@triton.jit(do_not_specialize=_EB_DO_NOT_SPECIALIZE)
def _embedding_bag_payload_kernel(
    Weight,
    Indices,
    Offsets,
    Psw,
    Out,
    O2B,
    BagSize,
    MaxIdx,
    Error,
    num_bags,
    num_offsets,
    num_indices,
    dim,
    num_weights,
    padding_idx,
    mode,
    idx_is64,
    off_is64,
    aux_is64,
    WT: tl.constexpr,
    IS_MAX: tl.constexpr,
    HAS_PSW: tl.constexpr,
):
    args = (
        Weight,
        Indices,
        Offsets,
        Psw,
        Out,
        O2B,
        BagSize,
        MaxIdx,
        Error,
        tl.cast(num_bags, tl.int32),
        tl.cast(num_offsets, tl.int32),
        tl.cast(num_indices, tl.int32),
        tl.cast(dim, tl.int32),
        tl.cast(num_weights, tl.int32),
        tl.cast(padding_idx, tl.int32),
        tl.cast(mode, tl.int32),
        tl.cast(idx_is64, tl.int32),
        tl.cast(off_is64, tl.int32),
        tl.cast(aux_is64, tl.int32),
    )
    if WT == 0:
        if IS_MAX:
            _raw_tle.raw.call(_eb0_max, args)
        elif HAS_PSW:
            _raw_tle.raw.call(_eb0_wsum, args)
        else:
            _raw_tle.raw.call(_eb0_sum, args)
    elif WT == 1:
        if IS_MAX:
            _raw_tle.raw.call(_eb1_max, args)
        elif HAS_PSW:
            _raw_tle.raw.call(_eb1_wsum, args)
        else:
            _raw_tle.raw.call(_eb1_sum, args)
    else:
        if IS_MAX:
            _raw_tle.raw.call(_eb2_max, args)
        elif HAS_PSW:
            _raw_tle.raw.call(_eb2_wsum, args)
        else:
            _raw_tle.raw.call(_eb2_sum, args)


_EB_VALID_CACHE = OrderedDict()
_EB_VALID_CACHE_MAX = 8


def _eb_validation_key(indices, offsets, num_weights, padding_idx, include_last):
    try:
        iversion = indices._version
        oversion = offsets._version
    except Exception:
        return None
    return (
        id(indices),
        iversion,
        id(offsets),
        oversion,
        indices.data_ptr(),
        offsets.data_ptr(),
        indices.dtype,
        offsets.dtype,
        tuple(indices.shape),
        tuple(offsets.shape),
        tuple(indices.stride()),
        tuple(offsets.stride()),
        indices.device,
        offsets.device,
        num_weights,
        padding_idx,
        int(bool(include_last)),
        indices.numel(),
        offsets.numel(),
    )


def _eb_raise_validation_error(code):
    if code & 1:
        raise RuntimeError("embedding_bag: indices must be in [0, weight.size(0))")
    if code & 2:
        raise RuntimeError(
            "embedding_bag: offsets must start at 0, be nondecreasing and in "
            "[0, indices.numel()]; the terminal offset must equal indices.numel() "
            "when include_last_offset=True"
        )


def _embedding_bag_payload(
    weight,
    indices,
    offsets,
    mode,
    per_sample_weights,
    include_last_offset,
    padding_idx,
):
    """Return the four forward outputs via the payload, or None to defer.

    Metadata errors are raised identically to the generic entry point so the
    fast path does not change the exception contract on bad arguments.
    """
    if weight.ndim != 2 or indices.ndim != 1 or offsets.ndim != 1:
        raise RuntimeError("weight must be 2D and indices and offsets must be 1D")
    if weight.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(
            "weight must have float16, bfloat16, float32 or float64 dtype"
        )
    if indices.dtype not in (torch.int32, torch.int64) or offsets.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise RuntimeError("indices and offsets must have int32 or int64 dtype")
    if indices.device != weight.device or offsets.device != weight.device:
        raise RuntimeError("weight, indices and offsets must be on the same device")
    if mode not in (0, 1, 2):
        raise RuntimeError("mode must be 0 (sum), 1 (mean), or 2 (max)")
    if per_sample_weights is not None:
        if mode != 0:
            raise RuntimeError("per_sample_weights is only supported for mode='sum'")
        if (
            per_sample_weights.ndim != 1
            or per_sample_weights.numel() != indices.numel()
        ):
            raise RuntimeError(
                "per_sample_weights must be 1D with the same size as indices"
            )
        if (
            per_sample_weights.device != weight.device
            or per_sample_weights.dtype != weight.dtype
        ):
            raise RuntimeError(
                "per_sample_weights must have the same device and dtype as weight"
            )
    n, o = indices.numel(), offsets.numel()
    v, d = weight.shape
    if padding_idx != -1:
        if padding_idx < -v or padding_idx >= v:
            raise RuntimeError("padding_idx must be within the number of embeddings")
        if padding_idx < 0:
            padding_idx += v
    if include_last_offset and o == 0:
        raise RuntimeError("include_last_offset requires at least one offset")
    bags = o - int(include_last_offset)
    if bags == 0 and n != 0:
        raise RuntimeError("nonempty indices require at least one bag")

    if not _eb_tle_init():
        return None
    if (
        weight.device.type == "cpu"
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or bags <= 0
        or n <= 0
        or d <= 0
        or v <= 0
        or not weight.is_contiguous()
        or not indices.is_contiguous()
        or not offsets.is_contiguous()
        or (per_sample_weights is not None and not per_sample_weights.is_contiguous())
        or v * d >= (1 << 31)
        or n >= (1 << 31)
        or o >= (1 << 31)
        or bags >= (1 << 31)
    ):
        return None

    index_dtype = (
        torch.int64 if torch.int64 in (indices.dtype, offsets.dtype) else torch.int32
    )
    out = torch.empty((bags, d), device=weight.device, dtype=weight.dtype)
    offset2bag = torch.empty((n,), device=weight.device, dtype=index_dtype)
    bag_size = torch.empty((o,), device=weight.device, dtype=index_dtype)
    max_indices = torch.empty(
        (bags, d) if mode == 2 else (0,), device=weight.device, dtype=index_dtype
    )
    error = torch.empty((max(bags, 1),), device=weight.device, dtype=torch.int32)
    psw_arg = per_sample_weights if per_sample_weights is not None else weight

    wt = (
        0
        if weight.dtype == torch.float32
        else (1 if weight.dtype == torch.float16 else 2)
    )
    key = _eb_validation_key(indices, offsets, v, padding_idx, include_last_offset)
    validated = False
    if key is not None:
        entry = _EB_VALID_CACHE.get(key)
        if entry is not None and entry[0]() is indices and entry[1]() is offsets:
            _EB_VALID_CACHE.move_to_end(key)
            validated = True
    with torch_device_fn.device(weight.device):
        _embedding_bag_payload_kernel[(12,)](
            weight,
            indices,
            offsets,
            psw_arg,
            out,
            offset2bag,
            bag_size,
            max_indices,
            error,
            bags,
            o,
            n,
            d,
            v,
            padding_idx,
            mode,
            int(indices.dtype == torch.int64),
            int(offsets.dtype == torch.int64),
            int(index_dtype == torch.int64),
            WT=wt,
            IS_MAX=mode == 2,
            HAS_PSW=per_sample_weights is not None,
        )
    if not validated:
        code = max(error.tolist())
        if code:
            _eb_raise_validation_error(code)
        if key is not None:
            _EB_VALID_CACHE[key] = (weakref.ref(indices), weakref.ref(offsets))
            _EB_VALID_CACHE.move_to_end(key)
            while len(_EB_VALID_CACHE) > _EB_VALID_CACHE_MAX:
                _EB_VALID_CACHE.popitem(last=False)
    return out, offset2bag, bag_size, max_indices


def _embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG")
    result = _embedding_bag_payload(
        weight,
        indices,
        offsets,
        mode,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
    if result is not None:
        return result
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        _kernel=_embedding_bag_forward_kernel,
    )


def _embedding_bag_forward_only(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG_FORWARD_ONLY")
    result = _embedding_bag_payload(
        weight,
        indices,
        offsets,
        mode,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
    if result is not None:
        return result
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        forward_only=True,
        _kernel=_embedding_bag_forward_kernel,
    )


def embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
):
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_BAG")
    result = _embedding_bag_payload(
        weight,
        indices,
        offsets,
        mode,
        per_sample_weights,
        include_last_offset,
        -1,
    )
    if result is not None:
        return result
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        -1,
        _kernel=_embedding_bag_forward_kernel,
    )
