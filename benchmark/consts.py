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

import itertools
import os
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import List, Optional, Tuple

import torch

import flag_gems

# Re-export the case types alongside the existing benchmark report types.
from .cases import BenchmarkCaseList, BenchmarkCasePlan, BenchmarkCaseSpec  # noqa: F401

FLOAT_DTYPES = [torch.float16, torch.float32, torch.bfloat16]
INT_DTYPES = [torch.int16, torch.int32]
BOOL_DTYPES = [torch.bool]
COMPLEX_DTYPES = [torch.complex64]
# int64 is gated on the backend: on targets that only emulate it (gcu300, where
# the topsaten path aborts the process rather than raising) generating int64
# cases would kill the whole benchmark run.
EXTRA_INT_DTYPES = [torch.int8, torch.uint8]
if flag_gems.runtime.device.support_int64:
    EXTRA_INT_DTYPES.append(torch.int64)


def get_fp8_dtype():
    if flag_gems.device != "cuda" or not torch.cuda.is_available():
        return None

    major, _ = torch.cuda.get_device_capability()

    if major > 8 and hasattr(torch, "float8_e4m3fn"):
        return torch.float8_e4m3fn

    if major == 8 and hasattr(torch, "float8_e5m2"):
        return torch.float8_e5m2

    return None


FP8_DTYPES = [get_fp8_dtype()]

DEFAULT_WARMUP_TIME = 1000
DEFAULT_ITER_TIME = 100
DEFAULT_WARMUP_TIMES = 5
DEFAULT_REPET_TIMES = 15

# LEGACY_SHAPES are maintained for legacy benchmark SIZE settings and may be removed in the future.
# Do not reference this elsewhere.
LEGACY_SHAPES = [i * 64 for i in range(1, 22, 5)]
LEGACY_NON_BLAS_SHAPES = [(1024, shape) for shape in LEGACY_SHAPES]
LEGACY_BLAS_SHAPES = [(16, shape, shape, shape) for shape in LEGACY_SHAPES]

# Default shapes settings
DEFAULT_SHAPES = [
    (1024 * 1024 * 1024,),  # from perf
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1024, 1024, 1024),  # from perf
]

# Maximum number of elements allowed per shape in backward benchmarks.
# Backward passes retain computation graphs and allocate gradient tensors,
# consuming roughly 3-4x more VRAM than forward.  Capping at 2**27 (~128M)
# elements keeps float32 backward well within the budget of a 40 GB card
# (128M * 4 bytes * ~4 buffers ≈ 2 GB per shape).
MAX_BACKWARD_ELEMENTS = 2**27  # ~128M elements


def model_shapes():
    # batch sizes * seq lengths
    BS = [1, 2, 3, 4, 8, 98, 256, 8192]
    # attn: wqkv, wo; ffn: w13, w2
    NK = [
        # extract from llama3-8b
        (1024, 4096),
        (128256, 4096),
        (14336, 4096),
        (4096, 14336),
        (4096, 4096),
        (6144, 4096),
        (28672, 4096),
        # extract from qwen2.5-7b
        (3584, 3584),
        (18944, 3584),
        (3584, 18944),
        (152064, 3584),
        (37888, 3584),
        (512, 3584),
        (4608, 3584),
    ]

    return [(4, bs, n, k) for bs, (n, k) in itertools.product(BS, NK)]


@dataclass
class BenchmarkMetrics:
    case_id: Optional[str] = None
    candidate_source: Optional[str] = None
    # Legacy shape information for backward compatibility
    # This field corresponds to the 'size' field in the previous version's benchmark.
    legacy_shape: Optional[int] = None
    # Detailed size info
    shape_detail: Optional[Tuple[int, ...]] = None
    # Latency base in ms
    latency_base: Optional[float] = None
    # Latency in ms
    latency: Optional[float] = None
    gbps_base: Optional[float] = None
    gbps: Optional[float] = None
    # Speedup over baseline
    speedup: Optional[float] = None
    # Accuracy over baseline (not implemented yet)
    accuracy: Optional[float] = None
    # TFLOPS (not implemented yet)
    tflops: Optional[float] = None
    # Utilization (not implemented yet)
    utilization: Optional[float] = None
    # Speedup compared to base data
    compared_speedup: Optional[float] = None
    # Why the baseline comparison was skipped (op/shape/dtype missing).
    # None means "matched" or "--base-data not enabled". Excluded from metrics.
    base_miss_reason: Optional[str] = None
    # Set when the reference baseline itself recorded this shape as out of
    # scope (e.g. the NV native skips RoPE for padded rows). Such a shape is
    # reported as SKIPPED and is not scored. Excluded from metrics.
    unsupported_reason: Optional[str] = None
    # GPU time share from model profiling YAML (--model-profile).
    # Format: {"prefill": {"pct": 2.60, "calls": 4696}, "decode": {...}}
    # None when --model-profile is not provided.
    time_share: Optional[dict] = None
    # Error message
    error_msg: Optional[str] = None
    case_metadata: Optional[dict] = None


ALL_AVAILABLE_METRICS = set(map(lambda x: x.name, fields(BenchmarkMetrics))) - {
    "case_id",
    "candidate_source",
    "case_metadata",
    "legacy_shape",
    "shape_detail",
    "base_miss_reason",
    "unsupported_reason",
    "time_share",
}

DEFAULT_METRICS = [
    metric
    for metric in ["latency_base", "latency", "speedup"]
    if metric in ALL_AVAILABLE_METRICS
]


def check_metric_dependencies(
    requested_metrics: Optional[List[str]],
) -> Optional[List[str]]:
    """
    Checks if the requested metrics satisfy their dependencies.
    Returns True if the dependencies are satisfied, otherwise False.
    """
    # Predefined dependencies between metrics
    buildin_dependencies = {
        "speedup": ["latency", "latency_base"],
        "utilization": ["latency", "tflops"],
    }
    unsatisfied_metrics = []
    if requested_metrics is None:
        return unsatisfied_metrics

    satisfied_metrics = set()
    for metric in requested_metrics:
        if metric not in buildin_dependencies:
            # If the metric has no dependencies, it's automatically satisfied
            satisfied_metrics.add(metric)
        else:
            required_metrics = buildin_dependencies[metric]
            # Check if all dependencies are in the satisfied metrics list
            if not all(req in satisfied_metrics for req in required_metrics):
                unsatisfied_metrics.append(metric)
            else:
                satisfied_metrics.add(metric)
    return unsatisfied_metrics


def get_recommended_shapes(
    op_name: str, op_specified_shapes: Optional[List[Tuple[int, ...]]]
):
    def _shapes_sort(shapes):
        shapes = [shape if isinstance(shape, tuple) else (shape,) for shape in shapes]
        return sorted(shapes, key=lambda x: torch.tensor(x).prod().item())

    if op_specified_shapes:
        # TODO: handle situation that list as the basic element in shape.
        return _shapes_sort(op_specified_shapes)
    return _shapes_sort(DEFAULT_SHAPES)


class BenchMode(Enum):
    KERNEL = "kernel"
    OPERATOR = "operator"
    WRAPPER = "wrapper"
    CUDAGRAPH = "cudagraph"


class BenchLevel(Enum):
    COMPREHENSIVE = "comprehensive"
    CORE = "core"


@dataclass
class OperationAttribute:
    op_name: str
    # Recommended core benchmark shapes for the given operation
    recommended_core_shapes: List[Tuple[int, ...]]
    shape_desc: str

    def __str__(self) -> str:
        return (
            f"{'Operator name':<40} |  {self.op_name}\n"
            f"{'Recommended Core Shapes[' + self.shape_desc + ']':<40} |  {self.recommended_core_shapes}\n"
        )

    def to_dict(self) -> dict:
        return self.__dict__


def custom_json_encoder(obj):
    if isinstance(obj, torch.dtype):
        return str(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


_DTYPE_TO_SF_KEY = {
    "torch.bfloat16": "bf16",
    "torch.float16": "fp16",
    "torch.float32": "fp32",
    "torch.float64": "fp64",
    "torch.int8": "int8",
    "torch.float8_e4m3fn": "fp8",
    "torch.float8_e5m2": "fp8",
}

# baseline bottleneck unit -> scaling-factor resource group. mem is
# dtype-independent (memory bandwidth); tensor/cuda pick a per-dtype compute
# factor (Tensor Core vs CUDA Core/vector).
_BOTTLENECK_TO_SF = {"mem": "bandwidth_gbps", "tensor": "tensor", "cuda": "vector"}


def _first_tensor_shape(shape_detail):
    """Return the first tensor shape found in a record_shapes() result as a
    plain list of ints, or None if there is no tensor shape.

    record_shapes() encodes tensors as torch.Size and may nest them inside
    lists/tuples/dicts (and wrap args+kwargs in a top-level tuple), so walk the
    structure depth-first and return the first torch.Size we hit.
    """
    stack = [shape_detail]
    while stack:
        item = stack.pop(0)
        if isinstance(item, torch.Size):
            return list(item)
        if isinstance(item, dict):
            stack[:0] = list(item.values())
        elif isinstance(item, (list, tuple)):
            stack[:0] = list(item)
    return None


def _all_tensor_shapes_from_record(shape_detail):
    """Collect every tensor shape from a record_shapes() result as a sorted tuple.

    Unlike _first_tensor_shape, this walks the whole structure (args+kwargs
    nested lists/tuples/dicts) and records every torch.Size. The multiset of
    tensor shapes almost always identifies one collection point, so it can be
    used as a signature even when the baseline key_shape is a semantic composite
    key that differs from the first tensor shape (see lookup_base_record_ex).
    """
    shapes = []
    stack = [shape_detail]
    while stack:
        item = stack.pop(0)
        if isinstance(item, torch.Size):
            shapes.append(tuple(item))
        elif isinstance(item, dict):
            stack[:0] = list(item.values())
        elif isinstance(item, (list, tuple)):
            stack[:0] = list(item)
    return tuple(sorted(shapes))


def _all_scalars_from_record(shape_detail):
    """Collect scalars (int/float/str/bool) from record_shapes() as a sorted tuple.

    Used only as a tie-breaker when several records share a tensor signature
    (for example per_token_group_quant_fp8's use_ue8m0 or persistent_topk's
    max_seq_len). torch.Size is handled above; this only collects loose
    scalars. Check bool before int because isinstance(True, int) is true.
    """
    scalars = []
    stack = [shape_detail]
    while stack:
        item = stack.pop(0)
        if isinstance(item, torch.Size):
            continue
        if isinstance(item, dict):
            stack[:0] = list(item.values())
        elif isinstance(item, (list, tuple)):
            stack[:0] = list(item)
        elif isinstance(item, bool):
            scalars.append(repr(item))
        elif isinstance(item, (int, float, str)):
            scalars.append(repr(item))
    return tuple(sorted(scalars))


def _iter_base_input_specs(cfg):
    """Yield flat tensor/scalar spec dicts from a baseline record's inputs.

    Baseline collectors use two layouts: a name -> {"shape": ...} mapping and
    {"args": [...], "kwargs": {...}}. Walk both so the signature fallback sees
    the same tensors as ``record_shapes()``. Raw scalar arguments (for example
    an ``output_size`` list) are not specs and are ignored here.
    """
    if not isinstance(cfg, dict):
        return
    inputs = cfg.get("inputs")
    if not isinstance(inputs, dict):
        return
    stack = [inputs]
    while stack:
        item = stack.pop(0)
        if isinstance(item, dict):
            if "shape" in item or "scalar" in item:
                yield item
            else:
                stack[:0] = list(item.values())
        elif isinstance(item, (list, tuple)):
            stack[:0] = list(item)


def _base_shapes_from_config(cfg):
    """Collect all tensor shapes from a baseline record's config.inputs.

    Symmetric with _all_tensor_shapes_from_record: every input tensor is
    recorded as {"shape": [...]}. Returns None when config/inputs is missing,
    meaning the record cannot be matched by signature and only its raw key can
    be used.
    """
    if not isinstance(cfg, dict) or not isinstance(cfg.get("inputs"), dict):
        return None
    shapes = [
        tuple(spec["shape"])
        for spec in _iter_base_input_specs(cfg)
        if isinstance(spec.get("shape"), list)
    ]
    return tuple(sorted(shapes))


def _base_scalars_from_config(cfg):
    """Collect scalar values from config.inputs as a sorted tuple, symmetric with the record side."""
    scalars = []
    inputs = (cfg or {}).get("inputs")
    if not isinstance(inputs, dict):
        return ()
    stack = [inputs]
    while stack:
        item = stack.pop(0)
        if isinstance(item, dict):
            if "shape" in item:
                if "scalar" in item:
                    scalars.append(repr(item["scalar"]))
                continue
            if "scalar" in item:
                scalars.append(repr(item["scalar"]))
                continue
            stack[:0] = list(item.values())
        elif isinstance(item, (list, tuple)):
            stack[:0] = list(item)
        elif isinstance(item, bool):
            scalars.append(repr(item))
        elif isinstance(item, (int, float, str)):
            scalars.append(repr(item))
    return tuple(sorted(scalars))


# Per (base_data, op_name) cache of {tensor signature -> shape key}, keyed by
# base_data id so each collection point does not rebuild it.
# Value: {dtype: {tensor_sig: [shape_key, ...]}}.
_SIG_INDEX_CACHE = {}


def _resolve_op_entry(base_data, op_name, variant=None):
    """Return the baseline entry for ``op_name``.

    A kanban operator may merge several weight precisions under one name (e.g.
    fused_marlin_moe_w4a16 = INT4 + MXFP4). Their shapes and tensor signatures
    are identical, so the entry keeps one sub-entry per precision under
    ``variants`` and the benchmark selects it with ``variant``.
    """
    op_entry = base_data.get(op_name)
    if variant is not None and isinstance(op_entry, dict) and "variants" in op_entry:
        return op_entry["variants"].get(variant)
    return op_entry


def _build_signature_index(base_data, op_name, variant=None):
    """Build a cached {dtype: {tensor_sig: [shape_key, ...]}} index for an operator."""
    cache_key = (id(base_data), op_name, variant)
    cached = _SIG_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    index = {}
    op_entry = _resolve_op_entry(base_data, op_name, variant) or {}
    for shape_key, per_dtype in op_entry.get("shapes", {}).items():
        if not isinstance(per_dtype, dict):
            continue
        for dtype_str, rec in per_dtype.items():
            if not isinstance(rec, dict):
                continue
            sig = _base_shapes_from_config(rec.get("config"))
            if not sig:
                continue
            index.setdefault(dtype_str, {}).setdefault(sig, []).append(shape_key)
    _SIG_INDEX_CACHE[cache_key] = index
    return index


def _match_by_signature(base_data, op_name, dtype, shape_detail, variant=None):
    """Tensor-signature fallback: return (record, matched_shape_key) or (None, None).

    Called when direct lookup by str(first_shape) misses. Searches within this
    (op, dtype) using the multiset of all tensor shapes; if several shape keys
    share the same tensor signature (rare), breaks the tie with the scalar set.
    If the match is still not unique, returns None and lets the caller report a
    miss rather than guessing.
    """
    index = _build_signature_index(base_data, op_name, variant)
    per_dtype = index.get(str(dtype))
    if not per_dtype:
        return None, None
    sig = _all_tensor_shapes_from_record(shape_detail)
    keys = per_dtype.get(sig)
    if not keys:
        return None, None
    op_shapes = _resolve_op_entry(base_data, op_name, variant)["shapes"]
    if len(keys) == 1:
        return op_shapes[keys[0]].get(str(dtype)), keys[0]
    # Tensor-signature collision: break the tie with the scalar set.
    rec_scalars = _all_scalars_from_record(shape_detail)
    for k in keys:
        rec = op_shapes[k].get(str(dtype))
        if rec is None:
            continue
        base_scalars = _base_scalars_from_config(rec.get("config"))
        # Baseline scalars should be a subset of the record scalars (records
        # often carry extra scattered ints such as strides).
        if base_scalars and set(base_scalars) <= set(rec_scalars):
            return rec, k
    return None, None


def _unsupported_baseline_reason(rec):
    """Return the recorded reason when a baseline row is explicitly unsupported."""
    if isinstance(rec, dict) and rec.get("status") == "unsupported":
        return rec.get("reason") or "no reason recorded"
    return None


def lookup_base_record_ex(base_data, op_name, dtype, shape_detail, variant=None):
    """Look up the NVIDIA baseline record, three levels deep:
    op_name -> shape -> dtype. Returns a (record, miss_reason) tuple:

    - (record_dict, None)  when every level matched;
    - (None, reason_str)   when any level is missing, where reason_str names
                           exactly which level failed so callers can print a
                           precise diagnostic and persist it.

    Never raises: an unmatched entry just yields a reason. Baseline layout
    (see tools/collect_baseline_nvidia.py):
        base_data[op_name]["shapes"][str([d0, d1, ...])][str(dtype)]
    A shape_detail dictionary may provide baseline_key to match the collector's
    semantic key_shape directly. Otherwise use the first tensor's dimensions,
    then fall back to the complete tensor-shape signature in config.inputs.
    """
    try:
        op_entry = _resolve_op_entry(base_data, op_name, variant)
        if not op_entry:
            return None, f"operator '{op_name}' not found in baseline"
        shapes = op_entry.get("shapes", {})
        # Complex workloads may expose an explicit semantic key shared with
        # baseline.key_shape(), preserving cache/chunk/sequence distinctions.
        if isinstance(shape_detail, dict) and "baseline_key" in shape_detail:
            key = str(shape_detail["baseline_key"])
            per_dtype = shapes.get(key)
            if per_dtype is None:
                return (
                    None,
                    f"operator '{op_name}' shape key {key!r} not found in baseline",
                )
            rec = per_dtype.get(str(dtype))
            if rec is None:
                return (
                    None,
                    f"operator '{op_name}' shape key {key!r} has no matching dtype {dtype}",
                )
            # A placeholder row (e.g. the collector bound this legacy case to
            # another dtype) has no latency; report it as unsupported instead
            # of returning a record without a measurement.
            reason = _unsupported_baseline_reason(rec)
            if reason:
                return None, f"baseline row is marked unsupported: {reason}"
            return rec, None
        first_shape = _first_tensor_shape(shape_detail)
        if first_shape is None:
            return None, (
                f"operator '{op_name}' shape cannot be expressed as tensor "
                f"dims (shape_detail={shape_detail})"
            )
        # Prefer the raw key str(first tensor shape): simple operators use that
        # as key_shape, so the hit rate is high and unambiguous.
        per_dtype = shapes.get(str(first_shape))
        if per_dtype:
            rec = per_dtype.get(str(dtype))
            if rec is not None:
                reason = _unsupported_baseline_reason(rec)
                if reason:
                    return None, f"baseline row is marked unsupported: {reason}"
                return rec, None
        # KLX: some collectors key multi-tensor operators by the full tensor
        # signature (e.g. "[[64, 64], [64, 64]]") rather than the first
        # tensor shape and store that exact string as the shape key.  Try it
        # directly before the generic signature index, which additionally
        # requires the collector's config.inputs to be flat.  Kept
        # vendored-scoped so other platforms keep their existing lookup
        # behaviour.
        if flag_gems.vendor_name == "kunlunxin":
            signature_key = str(
                [list(shape) for shape in _all_tensor_shapes_from_record(shape_detail)]
            )
            per_dtype = shapes.get(signature_key)
            if per_dtype:
                rec = per_dtype.get(str(dtype))
                if rec is not None:
                    reason = _unsupported_baseline_reason(rec)
                    if reason:
                        return None, f"baseline row is marked unsupported: {reason}"
                    return rec, None
        # Direct lookup missed: most complex operators use a semantic composite
        # key (for example flash_mla's [B,S_q,H_q,D,seqlen]) or a string key
        # (for example t1_e8_h4096...), which differs from the first tensor
        # shape. Fall back to the multiset of all tensor shapes, symmetric with
        # the collector's config.inputs.
        rec, matched_key = _match_by_signature(
            base_data, op_name, dtype, shape_detail, variant
        )
        if rec is not None:
            reason = _unsupported_baseline_reason(rec)
            if reason:
                return None, f"baseline row is marked unsupported: {reason}"
            return rec, None
        # Still no match: distinguish "shape signature absent from baseline"
        # from "shape present but dtype missing" for a precise diagnostic.
        if (
            str(first_shape) in shapes
            and shapes[str(first_shape)].get(str(dtype)) is None
        ):
            return None, (
                f"operator '{op_name}' shape {first_shape} has no matching "
                f"dtype {dtype} in baseline"
            )
        return None, (
            f"operator '{op_name}' has no matching shape in baseline "
            f"(first tensor={first_shape}, tensor-signature fallback tried)"
        )
    except (AttributeError, TypeError) as e:
        return None, f"error looking up '{op_name}' in baseline: {e}"


def lookup_base_record(base_data, op_name, dtype, shape_detail, variant=None):
    """Backward-compatible wrapper: returns just the record dict, or None.

    Prefer lookup_base_record_ex when the miss reason is needed.
    """
    rec, _ = lookup_base_record_ex(base_data, op_name, dtype, shape_detail, variant)
    return rec


def _normalized_chip_name(name):
    """Lowercase, separator-free chip/device name ("MTT-S5000" -> "mtts5000")."""
    return "".join(ch for ch in str(name or "").lower() if ch.isalnum())


def _detect_self_chip():
    """Best-effort name of the chip this benchmark runs on, e.g. "NVIDIA H800".

    Used to pick the right scaling factor when one vendor has several chips
    (H800 vs H100) and to recognize when we're running on the baseline's own
    reference chip. Every torch device namespace a vendor backend may own is
    tried -- NVIDIA/MetaX/Hygon patch ``torch.cuda``, MUSA adds ``torch.musa``,
    Ascend adds ``torch.npu``, Kunlunxin ``torch.xpu`` -- because
    ``torch.cuda.get_device_name()`` raises on a backend that does not patch it
    (``"Invalid device id"`` on MUSA). Returns "" when no namespace answers;
    callers then fall back to vendor-only matching.
    """
    for backend in ("cuda", "musa", "npu", "xpu"):
        getter = getattr(getattr(torch, backend, None), "get_device_name", None)
        if getter is None:
            continue
        try:
            name = getter()
        except TypeError:
            try:
                name = getter(0)
            except Exception:
                continue
        except Exception:
            continue
        if name:
            return name
    return ""


# Device-level achievable bandwidth ratio vs the baseline reference, measured
# with the same 512 MiB copy kernel on both chips (do_bench, 2026-11-20):
# C550 1396.4 GB/s, H800-class H100 3001.4 GB/s.  The peak-to-peak ratio
# (0.4725) describes the memory system's theoretical gap; this one describes
# what a streaming workload actually reaches, and wins for mem records.
_ACHIEVABLE_BW_RATIO = {"metax C550": 0.46525}


# Cache the device name once; it doesn't change within a run.
_SELF_CHIP = _detect_self_chip()


def _chip_matches(chip_name, device_name):
    """True if a spec's chip name (e.g. "H800") identifies this device
    (e.g. "NVIDIA H800 80GB").

    Case- and separator-insensitive substring match: spec files spell SKUs like
    "MTT-S5000" while the device reports "MTT S5000", and the match must survive
    that difference as well as the vendor prefix / memory suffix that
    get_device_name() adds.
    """
    if not chip_name or not device_name:
        return False
    if flag_gems.vendor_name == "hygon" and device_name.strip().upper() == "BW":
        # Some DTK versions expose only the family name, even on BW1000.
        model = os.getenv("HYGON_CHIP_MODEL", "").strip()
        return chip_name.casefold() == model.casefold()
    chip = _normalized_chip_name(chip_name)
    return bool(chip) and chip in _normalized_chip_name(device_name)


def chip_scaling_factor(chip, bottle_neck_unit, dtype):
    """Read the bottleneck-specific factor from an already selected chip record."""
    resource = _BOTTLENECK_TO_SF.get(bottle_neck_unit)
    if not resource:
        return None
    for prefer in ("achievable", "measured", "nominal"):
        block = chip.get(prefer)
        if not block:
            continue
        if resource == "bandwidth_gbps":
            val = block.get("bandwidth_gbps")
        else:
            val = block.get(resource, {}).get(_DTYPE_TO_SF_KEY.get(str(dtype)))
        if val:
            return val
    return None


def lookup_scaling_factor(base_data, vendor, bottle_neck_unit, dtype, self_chip=None):
    """Return this chip's hardware scaling factor (chip_peak / reference_peak)
    for the resource that bottlenecks the baseline record, or None.

    Factor comes from base_data["_scaling_factors"] (written by the collector
    into the same file as the latencies). Matching is by vendor AND concrete
    chip model, so that e.g. nvidia H800 and H100 don't collide. Prefers
    measured-achievable over nominal. A chip entry may also carry an
    ``achievable`` block with device-level measurements (e.g. a copy
    kernel's streaming bandwidth), which is consulted first. Returns None when the vendor / chip / resource /
    dtype isn't covered, so the caller falls back to the raw latency ratio.

    The reference chip (e.g. the H800 the baseline was collected on) is itself
    listed under "chips" with all factors equal to 1.0, so it matches by model
    like any other chip.
    """
    try:
        sf = base_data.get("_scaling_factors")
        if not sf:
            return None
        if self_chip is None:
            self_chip = _SELF_CHIP
        candidates = [c for c in sf.get("chips", []) if c.get("vendor") == vendor]
        if not candidates:
            return None
        # Prefer the candidate whose chip model matches this device; only when a
        # single vendor chip exists do we accept it without a model match.
        chip = next(
            (c for c in candidates if _chip_matches(c.get("chip"), self_chip)), None
        )
        if chip is None:
            chip = candidates[0] if len(candidates) == 1 else None
        if chip is None:
            return None
        # This calibration was measured relative to the H800 reference. A
        # collection normalized to H100 carries its own bandwidth ratios.
        if bottle_neck_unit == "mem" and sf.get("reference_chip", "H800") == "H800":
            key = f"{chip.get('vendor')} {chip.get('chip')}"
            if key in _ACHIEVABLE_BW_RATIO:
                return _ACHIEVABLE_BW_RATIO[key]
        return chip_scaling_factor(chip, bottle_neck_unit, dtype)
    except (AttributeError, TypeError):
        return None


@dataclass
class BenchmarkResult:
    """Record the benchmark result for each operator."""

    # Unique name of the operator
    op_name: str
    dtype: str
    mode: str
    level: str
    # Benchmark results
    result: List[BenchmarkMetrics]

    def __str__(self) -> str:
        header_title = (
            f"\nOperator: {self.op_name}  Performance Test (dtype={self.dtype}, mode={self.mode},"
            f"level={self.level})\n"
        )
        if not self.result:
            return header_title + "No benchmark results were collected.\n"
        native_baseline_skip_reason = getattr(self, "native_baseline_skip_reason", None)
        if native_baseline_skip_reason:
            header_title += f"Native baseline: N/A ({native_baseline_skip_reason})\n"
        col_names = [
            f"{'Status':<10}",
            f"{'Torch Latency (ms)':>20}",
            f"{'Gems Latency (ms)':>20}",
            f"{'Gems Speedup':>20}",
        ]
        # Only surface the baseline column when baseline data was actually
        # matched for this op; otherwise the output stays identical to before.
        show_vs_base = any(m.compared_speedup is not None for m in self.result)
        if show_vs_base:
            col_names.append(f"{'vs Base':>20}")
        if self.result[0].tflops and self.result[0].tflops != 0.0:
            col_names.append(f"{'TFLOPS':>20}")
        if self.result[0].gbps is not None:
            col_names.append(f"{'Torch GBPS ':>20}")
            col_names.append(f"{'Gems GBPS ':>20}")
        # Show Time Share column only when profiling data is attached.
        show_time_share = any(m.time_share is not None for m in self.result)
        if show_time_share:
            col_names.append(f"{'Time Share (prefill/decode)':>30}")
        col_names.append(f"{'Size Detail':>20}\n")
        header_col_names = " ".join(col_names)
        header_break = "-" * len(header_col_names) + "\n"
        header = header_title + header_col_names + header_break

        metrics_lines = "".join(
            self._format_metrics(ele, show_vs_base, show_time_share)
            for ele in self.result
        )
        return header + metrics_lines

    def _format_metrics(
        self,
        metrics: BenchmarkMetrics,
        show_vs_base: bool = False,
        show_time_share: bool = False,
    ) -> str:
        # self.gen_legacy_shape(metrics)
        # legacy_shape_str = (
        #     metrics.legacy_shape if metrics.legacy_shape is not None else "N/A"
        # )
        latency_base_str = (
            f"{metrics.latency_base:.6f}" if metrics.latency_base is not None else "N/A"
        )
        latency_str = f"{metrics.latency:.6f}" if metrics.latency is not None else "N/A"
        speedup_str = f"{metrics.speedup:.3f}" if metrics.speedup is not None else "N/A"
        compared_speedup_str = (
            f"{metrics.compared_speedup:.3f}"
            if metrics.compared_speedup is not None
            else "N/A"
        )
        torch_gbps_str = (
            f"{metrics.gbps_base:.3f}" if metrics.gbps_base is not None else "N/A"
        )
        gems_gbps_str = f"{metrics.gbps:.3f}" if metrics.gbps is not None else "N/A"
        if metrics.tflops and metrics.tflops != 0.0:
            tflops_str = (
                f"{metrics.tflops:.3f}" if metrics.tflops is not None else "N/A"
            )
        shape_detail_str = (
            metrics.shape_detail if metrics.shape_detail is not None else "N/A"
        )
        if metrics.error_msg is not None:
            status = "FAILED"
        elif getattr(metrics, "unsupported_reason", None) is not None:
            status = "SKIPPED"
        else:
            status = "SUCCESS"
        data_line = (
            f"{status:<10}"
            f"{latency_base_str:>20}"
            f"{latency_str:>20}"
            f"{speedup_str:>20}"
        )
        if show_vs_base:
            data_line += f"{compared_speedup_str:>20}"
        if metrics.tflops and metrics.tflops != 0.0:
            data_line += f"{tflops_str:>20}"
        if metrics.gbps is not None:
            data_line += f"{torch_gbps_str:>20}{gems_gbps_str:>20}"
        if show_time_share:
            data_line += f"{self._format_time_share(metrics.time_share):>30}"
        data_line += " " * 10
        data_line += f"{shape_detail_str}\n"
        return data_line

    @staticmethod
    def _format_time_share(time_share: Optional[dict]) -> str:
        """Render profiling metadata as 'pf {pct}%/{calls}x | dc {pct}%/{calls}x'.

        A missing phase shows '-' for both fields.
        """
        if not time_share:
            return "N/A"

        def _phase(key):
            block = time_share.get(key)
            if not isinstance(block, dict):
                return "-", "-"
            pct = block.get("pct")
            calls = block.get("calls")
            pct_s = f"{pct:.2f}%" if isinstance(pct, (int, float)) else "-"
            calls_s = f"{int(calls)}x" if isinstance(calls, (int, float)) else "-"
            return pct_s, calls_s

        pf_pct, pf_calls = _phase("prefill")
        dc_pct, dc_calls = _phase("decode")
        return f"pf {pf_pct}/{pf_calls} | dc {dc_pct}/{dc_calls}"

    def gen_legacy_shape(self, metrics: BenchmarkMetrics) -> Optional[int]:
        first_shape = (
            metrics.shape_detail[0] if isinstance(metrics.shape_detail, list) else None
        )
        to_record_shape = (
            tuple(first_shape) if isinstance(first_shape, torch.Size) else None
        )

        if to_record_shape in LEGACY_NON_BLAS_SHAPES:
            metrics.legacy_shape = to_record_shape[-1]
        elif (
            isinstance(to_record_shape, tuple)
            and len(to_record_shape) == 2
            and to_record_shape[0] == 1024
        ):
            metrics.legacy_shape = to_record_shape[-1]
        else:
            metrics.legacy_shape = None

    def to_json(self) -> str:
        import json

        # Convert to dict and handle tuple serialization for shape_detail
        result_dict = asdict(self)
        native_baseline_skip_reason = getattr(self, "native_baseline_skip_reason", None)
        if native_baseline_skip_reason:
            result_dict["native_baseline_skip_reason"] = native_baseline_skip_reason
        return json.dumps(result_dict, default=custom_json_encoder)

    def to_dict(self) -> dict:
        return self.__dict__


# Subset dtypes for specific operators
FP16_BF16_DTYPES = [torch.float16, torch.bfloat16]
