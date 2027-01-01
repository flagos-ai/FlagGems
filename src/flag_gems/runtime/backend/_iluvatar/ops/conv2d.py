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
"""Iluvatar Conv2D operator with pure-Triton paths and optional FlagTree TLE-SME.

Set ``FLAG_GEMS_ILUVATAR_CONV2D_TLE`` to ``auto`` (default), ``0``/``off``
(pure Triton), or an explicit SME mode (``sme``, ``sme_only``, ``1``).
"""

import logging
import math
import os
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from subprocess import CalledProcessError
from tempfile import TemporaryFile
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.compiler import errors as compiler_errors

try:
    from triton.knobs import autotuning as _autotuning_knobs
except ImportError:
    _autotuning_knobs = None

from flag_gems import runtime
from flag_gems.ops.pad import pad as gems_pad
from flag_gems.utils import libentry

__all__ = ["conv2d"]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Runtime & Triton Kernel Utilities
# ---------------------------------------------------------------------------
_AABS_AVAILABLE = _autotuning_knobs is not None and hasattr(
    _autotuning_knobs, "adjust_block_size"
)


class _DisableAabs:
    """Keep tuned block sizes fixed by disabling FlagTree AABS during launches."""

    __slots__ = ("_prev",)

    def __enter__(self):
        if _AABS_AVAILABLE:
            self._prev = _autotuning_knobs.adjust_block_size
            _autotuning_knobs.adjust_block_size = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if _AABS_AVAILABLE:
            _autotuning_knobs.adjust_block_size = self._prev
        return False


_disable_aabs = _DisableAabs


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def conv2d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    return (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


@triton.jit
def _swizzle_2d(pid_0, pid_1, num_pid_co: tl.constexpr):
    """L2-friendly GROUP_M=8 swizzle over (pid_m, pid_co) program grids."""
    if num_pid_co > 1:
        num_pid_m = tl.num_programs(0)
        GROUP_M: tl.constexpr = 8
        pid_flat = pid_0 * num_pid_co + pid_1
        num_pid_in_group = GROUP_M * num_pid_co
        group_id = pid_flat // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid_flat % num_pid_in_group) % group_size_m)
        pid_co = (pid_flat % num_pid_in_group) // group_size_m
    else:
        pid_m = pid_0
        pid_co = pid_1
    return pid_m, pid_co


# ---------------------------------------------------------------------------
# 2. Optional FlagTree TLE-SME Discovery & Cached Compile Probe
# ---------------------------------------------------------------------------
try:
    import triton.experimental.tle.language as tle
except ImportError:
    try:
        import triton.experimental.tle as tle
    except ImportError:
        tle = None

try:
    from triton.experimental.tle.language.gpu.iluvatar import copy as _tle_iluvatar_copy
except ImportError:
    _tle_iluvatar_copy = None

try:
    from triton.experimental.tle.language.gpu.iluvatar import (
        layout as _tle_iluvatar_layout,
    )
except ImportError:
    _tle_iluvatar_layout = None


def _has_attr_path(obj, path: str) -> bool:
    cur = obj
    for part in path.split("."):
        if cur is None or not hasattr(cur, part):
            return False
        cur = getattr(cur, part)
    return cur is not None


def _has_tle_attrs(*paths: str) -> bool:
    return tle is not None and all(_has_attr_path(tle, p) for p in paths)


_HAS_TLE_GPU_ALLOC = _has_tle_attrs("gpu.alloc", "gpu.local_ptr", "gpu.smem")
_HAS_TLE_GPU_COPY = _has_tle_attrs("gpu.copy")
_HAS_TLE_ILUVATAR_COPY = _tle_iluvatar_copy is not None and callable(
    getattr(_tle_iluvatar_copy, "copy", None)
)
_HAS_TLE_ILUVATAR_LAYOUT = _tle_iluvatar_layout is not None and callable(
    getattr(_tle_iluvatar_layout, "is_tcu_eligible", None)
)
_HAS_TLE_SME = _HAS_TLE_GPU_ALLOC and (_HAS_TLE_ILUVATAR_COPY or _HAS_TLE_GPU_COPY)

_tle_copy_mod = (
    _tle_iluvatar_copy
    if _HAS_TLE_ILUVATAR_COPY
    else (getattr(tle, "gpu", None) if tle is not None else None)
)

_TLE_MODE_ENV = "FLAG_GEMS_ILUVATAR_CONV2D_TLE"
_VALID_TLE_MODES = frozenset({"auto", "0", "off", "1", "sme", "sme_only"})

_COMPILER_ERRORS = (
    compiler_errors.CompilationError,
    getattr(compiler_errors, "MLIRCompilationError", compiler_errors.CompilationError),
    triton.OutOfResources,
    CalledProcessError,
    RuntimeError,
    ValueError,
    AttributeError,
    TypeError,
)

_TLE_PROBES = {}
_TLE_PROBE_LOCK = Lock()


def _get_tle_mode() -> str:
    mode = os.environ.get(_TLE_MODE_ENV, "auto").strip().lower()
    if mode not in _VALID_TLE_MODES:
        raise ValueError(
            f"{_TLE_MODE_ENV} must be one of {sorted(_VALID_TLE_MODES)}, got {mode!r}"
        )
    return mode


def get_tle_capabilities() -> dict:
    """Report detected FlagTree TLE-SME primitives on this machine."""
    return {
        "tle_module": tle is not None,
        "tle_gpu_alloc_local_ptr": _HAS_TLE_GPU_ALLOC,
        "tle_gpu_copy": _HAS_TLE_GPU_COPY,
        "tle_iluvatar_copy_stride": _HAS_TLE_ILUVATAR_COPY,
        "tle_iluvatar_layout": _HAS_TLE_ILUVATAR_LAYOUT,
        "tle_sme_ready": _HAS_TLE_SME,
        "tle_mode_env": _get_tle_mode(),
    }


def _unwrap_jit(kernel):
    """Unwrap @libentry / @triton.autotune wrappers down to JITFunction."""
    jit_cls = getattr(getattr(triton, "runtime", None), "JITFunction", None)
    fn = kernel
    seen = set()
    while fn is not None and id(fn) not in seen:
        if (jit_cls is not None and isinstance(fn, jit_cls)) or (
            hasattr(fn, "warmup") and hasattr(fn, "src")
        ):
            return fn
        seen.add(id(fn))
        fn = getattr(fn, "fn", None)
    return kernel


def _probe_tle_kernel_quiet(kernel, grid, args, kwargs):
    """Run one quiet FD-1/FD-2 `.warmup()` probe for a TLE-SME kernel."""
    error = None
    with TemporaryFile() as captured:
        try:
            with ExitStack() as stack:
                for stream, fd in ((sys.stdout, 1), (sys.stderr, 2)):
                    stream.flush()
                    saved_fd = os.dup(fd)
                    stack.callback(os.close, saved_fd)
                    stack.callback(os.dup2, saved_fd, fd)
                    os.dup2(captured.fileno(), fd)
                with redirect_stdout(captured), redirect_stderr(captured):
                    with _disable_aabs():
                        fn = _unwrap_jit(kernel)
                        compiled = fn.warmup(*args, grid=grid, **kwargs)
            if compiled is not None:
                return None
        except _COMPILER_ERRORS as exc:
            error = exc
        captured.seek(0)
        detail = captured.read().decode(errors="replace").strip()
        if error is not None:
            last = detail.splitlines()[-1] if detail else ""
            if last and last not in str(error):
                return f"{type(error).__name__}: {error} | {last}"
            return f"{type(error).__name__}: {error}"
        return detail.splitlines()[-1] if detail else "TLE warmup returned None"


def _can_use_tle_sme_cached(mode: str, probe_key, probe_fn) -> bool:
    """Fast-path cached compile probe: invokes `probe_fn()` only on first miss."""
    if mode in ("0", "off"):
        return False
    strict = mode == "1"
    if not _HAS_TLE_SME:
        if strict:
            raise RuntimeError("FlagTree does not expose tle.gpu.alloc / tle.gpu.copy")
        return False

    if probe_key in _TLE_PROBES:
        cached_err = _TLE_PROBES[probe_key]
    else:
        with _TLE_PROBE_LOCK:
            if probe_key not in _TLE_PROBES:
                _TLE_PROBES[probe_key] = probe_fn()
            cached_err = _TLE_PROBES[probe_key]

    if cached_err is None:
        return True
    if strict:
        raise RuntimeError(f"conv2d TLE-SME probe failed: {cached_err}")
    logger.debug("conv2d TLE-SME fallback to pure Triton: %s", cached_err)
    return False


# ---------------------------------------------------------------------------
# 3. Autotune Configuration Tables & Pruners
# ---------------------------------------------------------------------------
_LAYOUT_NCHW = 0
_LAYOUT_W = 1
_JIT_LAYOUT_NCHW = tl.constexpr(_LAYOUT_NCHW)


def _make_configs(keys, specs):
    k0, k1, k2 = keys
    return [
        triton.Config({k0: a, k1: b, k2: c}, num_warps=w, num_stages=s)
        for a, b, c, w, s in specs
    ]


_FORWARD_CONFIGS = _make_configs(
    ("BLOCK_NI_HO_WO", "BLOCK_CO", "BLOCK_CI"),
    [
        (16, 16, 16, 4, 1),
        (32, 32, 16, 4, 1),
        (32, 32, 16, 4, 2),
        (32, 32, 32, 4, 1),
        (32, 32, 32, 4, 2),
        (64, 16, 16, 4, 2),
        (64, 32, 16, 4, 1),
        (64, 32, 16, 4, 2),
        (64, 32, 16, 4, 3),
        (64, 32, 16, 8, 1),
        (64, 32, 16, 8, 2),
        (128, 32, 16, 4, 2),
        (128, 32, 16, 8, 1),
        (128, 32, 16, 8, 2),
        (128, 32, 16, 8, 3),
        (256, 32, 16, 8, 1),
        (256, 32, 16, 8, 2),
        (64, 32, 32, 4, 2),
        (64, 32, 32, 8, 2),
        (64, 32, 64, 4, 2),
        (64, 32, 64, 8, 2),
        (64, 32, 64, 8, 3),
        (64, 64, 32, 4, 2),
        (64, 64, 32, 8, 2),
        (64, 64, 64, 8, 2),
        (128, 32, 32, 4, 2),
        (128, 32, 32, 8, 2),
        (128, 32, 32, 8, 3),
        (128, 32, 64, 8, 1),
        (128, 32, 64, 8, 2),
        (128, 64, 32, 4, 2),
        (128, 64, 32, 8, 1),
        (128, 64, 32, 8, 2),
        (128, 64, 32, 8, 3),
        (128, 64, 64, 8, 1),
        (128, 64, 64, 8, 2),
        (128, 128, 32, 8, 1),
        (128, 128, 32, 8, 2),
        (256, 32, 32, 8, 1),
        (256, 32, 32, 8, 2),
        (256, 64, 32, 8, 1),
        (256, 64, 32, 8, 2),
        (256, 128, 32, 8, 1),
        (256, 128, 32, 8, 2),
    ],
)

_WINOGRAD1D_CONFIGS = _make_configs(
    ("BLOCK_W", "BLOCK_CO", "BLOCK_CI"),
    [
        (32, 16, 16, 4, 1),
        (32, 32, 16, 4, 1),
        (32, 32, 32, 4, 1),
        (64, 32, 16, 4, 1),
        (64, 32, 16, 8, 1),
        (128, 32, 16, 8, 1),
        (128, 32, 16, 8, 2),
        (64, 32, 32, 4, 1),
        (64, 32, 32, 8, 2),
        (64, 32, 64, 8, 1),
        (64, 32, 64, 8, 2),
        (128, 32, 32, 4, 1),
        (128, 32, 32, 8, 1),
        (128, 32, 32, 8, 2),
        (128, 32, 64, 8, 1),
        (128, 32, 64, 8, 2),
        (64, 64, 32, 8, 1),
        (128, 64, 32, 8, 1),
    ],
)

_DUAL_ROW_CONFIGS = _make_configs(
    ("BLOCK_M", "BLOCK_CO", "BLOCK_CI"),
    [
        (32, 32, 32, 4, 1),
        (32, 64, 32, 4, 1),
        (64, 32, 32, 4, 1),
        (64, 32, 32, 8, 2),
        (64, 64, 32, 4, 1),
        (64, 64, 32, 4, 2),
        (64, 64, 32, 8, 1),
        (64, 64, 32, 8, 2),
        (128, 32, 32, 4, 1),
        (128, 32, 32, 8, 1),
        (128, 32, 32, 8, 2),
        (128, 64, 32, 4, 1),
        (128, 64, 32, 4, 2),
        (128, 64, 32, 8, 1),
        (128, 64, 32, 8, 2),
        (256, 32, 32, 4, 1),
        (256, 32, 32, 8, 1),
        (64, 64, 64, 8, 1),
    ],
)

_KMERGED_CONFIGS = _make_configs(
    ("BLOCK_M", "BLOCK_CO", "BLOCK_K"),
    [
        (32, 32, 32, 4, 1),
        (32, 32, 32, 4, 2),
        (32, 32, 64, 4, 1),
        (32, 32, 64, 4, 2),
        (64, 32, 32, 4, 1),
        (64, 32, 32, 4, 2),
        (64, 32, 32, 8, 2),
        (64, 32, 64, 4, 1),
        (64, 32, 64, 4, 2),
        (64, 32, 64, 8, 1),
        (64, 32, 64, 8, 2),
        (64, 32, 64, 8, 3),
        (128, 32, 32, 4, 2),
        (128, 32, 32, 8, 2),
        (128, 32, 64, 4, 1),
        (128, 32, 64, 4, 2),
        (128, 32, 64, 8, 1),
        (128, 32, 64, 8, 2),
        (128, 32, 64, 8, 3),
        (256, 32, 32, 8, 2),
        (256, 32, 64, 8, 1),
        (256, 32, 64, 8, 2),
        (64, 64, 32, 4, 2),
        (64, 64, 64, 4, 1),
        (64, 64, 64, 8, 1),
        (64, 64, 64, 8, 2),
        (128, 64, 32, 8, 1),
        (128, 64, 32, 8, 2),
        (128, 64, 64, 4, 1),
        (128, 64, 64, 8, 1),
        (128, 64, 64, 8, 2),
        (256, 64, 32, 8, 1),
        (256, 64, 64, 8, 1),
    ],
)

_DUAL_ROW_KMERGED_CONFIGS = _make_configs(
    ("BLOCK_M", "BLOCK_CO", "BLOCK_K"),
    [
        (32, 32, 32, 4, 1),
        (32, 32, 64, 4, 1),
        (32, 64, 64, 4, 1),
        (64, 32, 64, 4, 1),
        (64, 32, 64, 8, 1),
        (64, 64, 32, 4, 1),
        (64, 64, 32, 4, 2),
        (64, 64, 64, 4, 1),
        (64, 64, 64, 4, 2),
        (64, 64, 64, 8, 1),
        (64, 64, 64, 8, 2),
        (128, 32, 64, 4, 1),
        (128, 32, 64, 8, 1),
        (128, 64, 32, 4, 1),
        (128, 64, 32, 4, 2),
        (128, 64, 64, 4, 1),
        (128, 64, 64, 8, 1),
    ],
)

_TLE_SME_CONFIGS = _make_configs(
    ("BLOCK_W", "BLOCK_CO", "BLOCK_K"),
    [
        (32, 32, 32, 4, 2),
        (32, 32, 32, 4, 3),
        (32, 32, 64, 4, 2),
        (32, 32, 64, 4, 3),
        (32, 64, 32, 4, 2),
        (32, 64, 32, 8, 2),
        (32, 64, 32, 8, 3),
        (64, 32, 32, 4, 2),
        (64, 32, 32, 8, 2),
        (64, 32, 32, 8, 3),
        (64, 32, 64, 4, 2),
        (64, 32, 64, 8, 2),
        (64, 32, 64, 8, 3),
        (64, 64, 32, 4, 2),
        (64, 64, 32, 8, 2),
        (64, 64, 32, 8, 3),
        (64, 64, 64, 8, 2),
        (128, 32, 32, 8, 2),
        (128, 32, 32, 8, 3),
        (128, 32, 64, 8, 2),
        (128, 64, 32, 8, 2),
        (128, 64, 32, 8, 3),
        (64, 64, 32, 8, 1),
        (128, 64, 32, 8, 1),
        (64, 32, 64, 8, 1),
    ],
)

_BWD_WEIGHT_CONFIGS = list(runtime.get_tuned_config("conv2d_backward_weight"))

_MAX_BLOCK_C = max(
    width
    for config in _FORWARD_CONFIGS
    for name in ("BLOCK_CO", "BLOCK_CI")
    if (width := config.kwargs.get(name)) is not None
)


def _prune_forward_configs(configs, named_args, **kwargs):
    required = ("out_c", "groups", "weight_c", "out_height", "out_width", "in_n")
    if any(k not in named_args for k in required):
        return configs
    out_c = named_args["out_c"]
    groups = named_args["groups"]
    out_per_group = out_c // groups
    weight_c = named_args["weight_c"]
    out_h = named_args["out_height"]
    out_w = named_args["out_width"]
    in_n = named_args["in_n"]
    per_image = named_args.get("PER_IMAGE", False)

    max_m = out_h * out_w if per_image else in_n * out_h * out_w
    max_co = max(16, triton.next_power_of_2(out_per_group))
    max_ci = max(16, triton.next_power_of_2(weight_c))

    pruned = []
    for cfg in configs:
        bm = cfg.kwargs["BLOCK_NI_HO_WO"]
        bco = cfg.kwargs["BLOCK_CO"]
        bci = cfg.kwargs["BLOCK_CI"]
        if bco > max_co or bci > max_ci:
            continue
        if per_image and bm > max(64, triton.next_power_of_2(max_m)):
            continue
        if max_m >= 4096 and bm < 64:
            continue
        if out_per_group >= 32 and bco < 32:
            continue
        if weight_c >= 32 and bci < 32:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:8]


def _prune_winograd1d_configs(configs, named_args, **kwargs):
    required = ("out_c", "groups", "weight_c", "out_width")
    if any(k not in named_args for k in required):
        return configs
    out_per_group = named_args["out_c"] // named_args["groups"]
    weight_c = named_args["weight_c"]
    out_width = named_args["out_width"]
    dtype_bytes = named_args.get("DTYPE_BYTES", 2)
    max_co = max(16, triton.next_power_of_2(out_per_group))
    max_ci = max(16, triton.next_power_of_2(weight_c))
    max_w = max(32, triton.next_power_of_2(out_width))
    pruned = []
    for cfg in configs:
        bw = cfg.kwargs["BLOCK_W"]
        bco = cfg.kwargs["BLOCK_CO"]
        bci = cfg.kwargs["BLOCK_CI"]
        if bco > max_co or bci > max_ci or bw > max_w:
            continue
        if out_per_group >= 32 and bco < 32:
            continue
        if dtype_bytes == 4 and cfg.num_stages >= 2 and bw * bci >= 8192:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:6]


def _prune_dual_row_configs(configs, named_args, **kwargs):
    required = ("out_c", "groups", "weight_c", "pair_hw")
    if any(k not in named_args for k in required):
        return configs
    out_per_group = named_args["out_c"] // named_args["groups"]
    weight_c = named_args["weight_c"]
    pair_hw = named_args["pair_hw"]
    dtype_bytes = named_args.get("DTYPE_BYTES", 2)
    max_co = max(32, triton.next_power_of_2(out_per_group))
    max_ci = max(32, triton.next_power_of_2(weight_c))
    max_m = max(32, triton.next_power_of_2(pair_hw))
    pruned = []
    for cfg in configs:
        bm = cfg.kwargs["BLOCK_M"]
        bco = cfg.kwargs["BLOCK_CO"]
        bci = cfg.kwargs["BLOCK_CI"]
        if bco > max_co or bci > max_ci or bm > max_m:
            continue
        if out_per_group >= 32 and bco < 32:
            continue
        if weight_c >= 32 and bci < 32:
            continue
        if dtype_bytes == 4 and cfg.num_stages >= 2 and bm * bci >= 4096:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:6]


def _prune_kmerged_configs(configs, named_args, **kwargs):
    required = ("out_c", "k_row", "out_height", "out_width")
    if any(k not in named_args for k in required):
        return configs
    out_c = named_args["out_c"]
    k_row = named_args["k_row"]
    out_hw = named_args["out_height"] * named_args["out_width"]
    dtype_bytes = named_args.get("DTYPE_BYTES", 2)
    max_co = max(32, triton.next_power_of_2(out_c))
    max_k = min(64, max(32, triton.next_power_of_2(k_row)))
    max_m = max(64, triton.next_power_of_2(out_hw))

    pruned = []
    for cfg in configs:
        bm = cfg.kwargs["BLOCK_M"]
        bco = cfg.kwargs["BLOCK_CO"]
        bk = cfg.kwargs["BLOCK_K"]
        if bco > max_co or bk > max_k or bm > max_m:
            continue
        if out_hw >= 4096 and bm < 64:
            continue
        if dtype_bytes == 4 and cfg.num_stages >= 2 and (bm * bk + bk * bco) >= 12288:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:8]


def _prune_dual_row_kmerged_configs(configs, named_args, **kwargs):
    required = ("out_c", "k_row", "pair_hw")
    if any(k not in named_args for k in required):
        return configs
    out_c = named_args["out_c"]
    k_row = named_args["k_row"]
    pair_hw = named_args["pair_hw"]
    dtype_bytes = named_args.get("DTYPE_BYTES", 2)
    max_co = max(32, triton.next_power_of_2(out_c))
    max_k = min(64, max(32, triton.next_power_of_2(k_row)))
    max_m = max(32, triton.next_power_of_2(pair_hw))

    pruned = []
    for cfg in configs:
        bm = cfg.kwargs["BLOCK_M"]
        bco = cfg.kwargs["BLOCK_CO"]
        bk = cfg.kwargs["BLOCK_K"]
        if bco > max_co or bk > max_k or bm > max_m:
            continue
        if dtype_bytes == 4 and cfg.num_stages >= 2 and (bm * bk + bk * bco) >= 8192:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:6]


def _prune_tle_sme_configs(configs, named_args, **kwargs):
    required = ("OUT_C", "OUT_W", "K_ROW_PAD", "MAX_BW", "DTYPE_BYTES")
    if any(k not in named_args for k in required):
        return configs
    out_c = named_args["OUT_C"]
    k_row_pad = named_args["K_ROW_PAD"]
    max_bw = named_args["MAX_BW"]
    dtype_bytes = named_args["DTYPE_BYTES"]
    max_co = min(64, max(32, triton.next_power_of_2(out_c)))

    pruned = []
    for cfg in configs:
        bw = cfg.kwargs["BLOCK_W"]
        bco = cfg.kwargs["BLOCK_CO"]
        bk = cfg.kwargs["BLOCK_K"]
        stages = cfg.num_stages
        if bw > max_bw or bco > max_co or bk > k_row_pad:
            continue
        if k_row_pad % bk != 0:
            continue
        smem_bytes = stages * (bw * bk + bk * bco) * dtype_bytes
        if smem_bytes > 57344:
            continue
        pruned.append(cfg)
    return pruned if pruned else configs[:6]


# ---------------------------------------------------------------------------
# 4. Layout Conversion & Cached Weight Packers
# ---------------------------------------------------------------------------
_CL_MIN_NUMEL = 1 << 22
_CL_MIN_TAPS = 16
_PACK_CACHE = True
_CL_BLOCK_HW = 64


def _want_channels_last(input: torch.Tensor, kh: int, kw: int) -> bool:
    return input.numel() >= _CL_MIN_NUMEL or kh * kw >= _CL_MIN_TAPS


@libentry()
@triton.jit
def _to_channels_last_pad_kernel(
    src,
    dst,
    src_n_stride,
    src_c_stride,
    src_h_stride,
    src_w_stride,
    channels: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    padded_h: tl.constexpr,
    padded_w: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    pid_c = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)

    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    out_valid = offs_hw < padded_h * padded_w
    h = offs_hw // padded_w - pad_h
    w = offs_hw % padded_w - pad_w
    in_valid = out_valid & (h >= 0) & (h < height) & (w >= 0) & (w < width)
    c_mask = offs_c < channels

    tile = tl.load(
        src
        + n * src_n_stride
        + offs_c[:, None] * src_c_stride
        + (h * src_h_stride + w * src_w_stride)[None, :],
        mask=c_mask[:, None] & in_valid[None, :],
        other=0.0,
    )
    tl.store(
        dst
        + n * channels * padded_h * padded_w
        + offs_hw[:, None] * channels
        + offs_c[None, :],
        tl.trans(tile),
        mask=out_valid[:, None] & c_mask[None, :],
    )


def to_channels_last_padded(
    input: torch.Tensor,
    pad_h: int,
    pad_w: int,
    min_padded_w: int = 0,
):
    """Returns an (N, C, H+2*pad_h, max(W+2*pad_w, min_padded_w)) NHWC tensor."""
    n, c, h, w = input.shape
    ph = h + 2 * pad_h
    pw = max(w + 2 * pad_w, min_padded_w)
    block_c = 64 if (input.element_size() == 4 and c >= 32) else 32
    output = torch.empty(
        (n, c, ph, pw),
        dtype=input.dtype,
        device=input.device,
        memory_format=torch.channels_last,
    )
    grid = (
        triton.cdiv(ph * pw, _CL_BLOCK_HW),
        triton.cdiv(c, block_c),
        n,
    )
    _to_channels_last_pad_kernel[grid](
        input,
        output,
        *input.stride(),
        c,
        h,
        w,
        pad_h,
        pad_w,
        ph,
        pw,
        BLOCK_C=block_c,
        BLOCK_HW=_CL_BLOCK_HW,
        num_warps=8,
    )
    return output


def to_channels_last(input: torch.Tensor):
    return to_channels_last_padded(input, 0, 0)


def _prepare_nhwc_input(
    input: torch.Tensor, pad_h: int, pad_w: int, weight_c: int, strict_strides: bool
) -> torch.Tensor:
    if pad_h or pad_w:
        return to_channels_last_padded(input, pad_h, pad_w)
    is_nhwc = input.is_contiguous(memory_format=torch.channels_last)
    if strict_strides:
        is_nhwc = is_nhwc and input.stride(1) == 1 and input.stride(3) == weight_c
    return input if is_nhwc else to_channels_last(input)


def _cached_pack(weight: torch.Tensor, groups: int, attr: str, pack_fn):
    if (
        not _PACK_CACHE
        or weight.is_inference()
        or (weight.requires_grad and torch.is_grad_enabled())
    ):
        return pack_fn(weight, groups)
    key = (
        weight.data_ptr(),
        weight._version,
        tuple(weight.shape),
        tuple(weight.stride()),
        weight.dtype,
        weight.device,
        groups,
    )
    cached = getattr(weight, attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    result = pack_fn(weight, groups)
    try:
        setattr(weight, attr, (key, result))
    except Exception:
        pass
    return result


@triton.jit
def _pack_weight_kernel(
    src,
    dst,
    per_group_c,
    weight_c,
    khkw,
    co_group,
    co_pad,
    tap_stride,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    off_co = tl.program_id(1) * BLOCK_CO + tl.arange(0, BLOCK_CO)
    off_ci = tl.program_id(2) * BLOCK_CI + tl.arange(0, BLOCK_CI)

    grp = off_co // co_group
    in_grp = off_co % co_group
    src_co = grp * per_group_c + in_grp

    block = tl.load(
        src + src_co[None, :] * weight_c * khkw + off_ci[:, None] * khkw + pid_hw,
        mask=(off_ci[:, None] < weight_c) & (in_grp < per_group_c)[None, :],
        other=0.0,
    )
    tl.store(
        dst + pid_hw * tap_stride + off_ci[:, None] * co_pad + off_co[None, :], block
    )


def pack_weight(weight: torch.Tensor, groups: int):
    out_c, weight_c, kh, kw = weight.shape
    ci_tile = min(_MAX_BLOCK_C, max(16, triton.next_power_of_2(weight_c)))
    ci_pad = _round_up(weight_c, ci_tile)
    per_group_c = out_c // groups
    co_alignment = max(16, 64 // weight.element_size())
    co_tile = min(
        _MAX_BLOCK_C,
        max(co_alignment, triton.next_power_of_2(per_group_c)),
    )
    co_group = _round_up(per_group_c, co_tile)
    co_pad = groups * co_group

    packed = torch.empty(
        (kh, kw, ci_pad, co_pad), dtype=weight.dtype, device=weight.device
    )
    grid = (
        kh * kw,
        triton.cdiv(co_pad, co_tile),
        triton.cdiv(ci_pad, ci_tile),
    )
    src = weight if weight.is_contiguous() else weight.contiguous()
    _pack_weight_kernel[grid](
        src,
        packed,
        per_group_c,
        weight_c,
        kh * kw,
        co_group,
        co_pad,
        ci_pad * co_pad,
        BLOCK_CO=co_tile,
        BLOCK_CI=ci_tile,
        num_warps=8,
    )
    return (
        packed,
        (1, co_pad, kw * ci_pad * co_pad, ci_pad * co_pad),
        co_group,
        ci_tile,
        co_tile,
    )


def _pack_weight_cached(weight: torch.Tensor, groups: int):
    return _cached_pack(weight, groups, "_gems_conv2d_pack", pack_weight)


@triton.jit
def _pack_weight_co_ci_kernel(
    src,
    dst,
    per_group_c,
    weight_c,
    khkw,
    co_group,
    ci_pad,
    tap_stride,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    off_co = tl.program_id(1) * BLOCK_CO + tl.arange(0, BLOCK_CO)
    off_ci = tl.program_id(2) * BLOCK_CI + tl.arange(0, BLOCK_CI)

    grp = off_co // co_group
    in_grp = off_co % co_group
    src_co = grp * per_group_c + in_grp

    block = tl.load(
        src + src_co[:, None] * weight_c * khkw + off_ci[None, :] * khkw + pid_hw,
        mask=(in_grp < per_group_c)[:, None] & (off_ci < weight_c)[None, :],
        other=0.0,
    )
    tl.store(
        dst + pid_hw * tap_stride + off_co[:, None] * ci_pad + off_ci[None, :], block
    )


def pack_weight_co_ci(weight: torch.Tensor, groups: int):
    out_c, weight_c, kh, kw = weight.shape
    ci_alignment = max(16, 64 // weight.element_size())
    ci_tile = min(
        _MAX_BLOCK_C,
        max(ci_alignment, triton.next_power_of_2(weight_c)),
    )
    ci_pad = _round_up(weight_c, ci_tile)
    per_group_c = out_c // groups
    co_tile = min(_MAX_BLOCK_C, max(16, triton.next_power_of_2(per_group_c)))
    co_group = _round_up(per_group_c, co_tile)
    co_pad = groups * co_group

    packed = torch.empty(
        (kh, kw, co_pad, ci_pad), dtype=weight.dtype, device=weight.device
    )
    grid = (
        kh * kw,
        triton.cdiv(co_pad, co_tile),
        triton.cdiv(ci_pad, ci_tile),
    )
    src = weight if weight.is_contiguous() else weight.contiguous()
    _pack_weight_co_ci_kernel[grid](
        src,
        packed,
        per_group_c,
        weight_c,
        kh * kw,
        co_group,
        ci_pad,
        co_pad * ci_pad,
        BLOCK_CO=co_tile,
        BLOCK_CI=ci_tile,
        num_warps=8,
    )
    return (
        packed,
        (ci_pad, 1, kw * co_pad * ci_pad, co_pad * ci_pad),
        co_group * ci_pad,
        ci_tile,
        co_tile,
    )


def _pack_weight_co_ci_cached(weight: torch.Tensor, groups: int):
    return _cached_pack(weight, groups, "_gems_conv2d_pack_coci", pack_weight_co_ci)


@triton.jit
def _pack_weight_winograd1d_h_kernel(
    src,
    dst,
    per_group_c,
    weight_c,
    kw: tl.constexpr,
    co_group,
    ci_pad,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    """Pure-Triton 1D Winograd F(2, 3) weight transform along H for NCHW W @ X."""
    pid_co = tl.program_id(0)
    pid_ci = tl.program_id(1)
    pid_gk = tl.program_id(2)

    pid_g = (pid_gk // kw).to(tl.int64)
    kw_idx = pid_gk % kw

    off_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    off_ci = pid_ci * BLOCK_CI + tl.arange(0, BLOCK_CI)
    src_co = pid_g * per_group_c + off_co.to(tl.int64)
    in_mask = (off_co[:, None] < per_group_c) & (off_ci[None, :] < weight_c)

    base = (
        src
        + src_co[:, None] * (weight_c * 3 * kw)
        + off_ci[None, :].to(tl.int64) * (3 * kw)
        + kw_idx
    )
    w0 = tl.load(base + 0 * kw, mask=in_mask, other=0.0).to(tl.float32)
    w1 = tl.load(base + 1 * kw, mask=in_mask, other=0.0).to(tl.float32)
    w2 = tl.load(base + 2 * kw, mask=in_mask, other=0.0).to(tl.float32)

    u_stride = co_group * ci_pad
    dst_base = (
        dst
        + pid_gk.to(tl.int64) * (4 * u_stride)
        + off_co[:, None].to(tl.int64) * ci_pad
        + off_ci[None, :]
    )
    out_dtype = dst.dtype.element_ty

    tl.store(dst_base + 0 * u_stride, w0.to(out_dtype))
    tl.store(dst_base + 1 * u_stride, (0.5 * (w0 + w1 + w2)).to(out_dtype))
    tl.store(dst_base + 2 * u_stride, (0.5 * (w0 - w1 + w2)).to(out_dtype))
    tl.store(dst_base + 3 * u_stride, w2.to(out_dtype))


def pack_weight_winograd1d_h(weight: torch.Tensor, groups: int):
    out_c, weight_c, kh, kw = weight.shape
    assert kh == 3
    per_group_c = out_c // groups
    ci_align = max(16, 64 // weight.element_size())
    ci_tile = min(_MAX_BLOCK_C, max(ci_align, triton.next_power_of_2(weight_c)))
    ci_pad = _round_up(weight_c, ci_tile)
    co_tile = min(_MAX_BLOCK_C, max(16, triton.next_power_of_2(per_group_c)))
    co_group = _round_up(per_group_c, co_tile)

    packed = torch.empty(
        (groups, kw, 4, co_group, ci_pad), dtype=weight.dtype, device=weight.device
    )
    src = weight if weight.is_contiguous() else weight.contiguous()
    grid = (
        triton.cdiv(co_group, co_tile),
        triton.cdiv(ci_pad, ci_tile),
        groups * kw,
    )
    _pack_weight_winograd1d_h_kernel[grid](
        src,
        packed,
        per_group_c,
        weight_c,
        kw,
        co_group,
        ci_pad,
        BLOCK_CO=co_tile,
        BLOCK_CI=ci_tile,
        num_warps=4,
    )
    return packed, ci_pad, co_group, ci_tile, co_tile


def _pack_weight_winograd1d_h_cached(weight: torch.Tensor, groups: int):
    return _cached_pack(
        weight, groups, "_gems_conv2d_wino1d_h", pack_weight_winograd1d_h
    )


@triton.jit
def _pack_weight_kmerged_kernel(
    src,
    dst,
    out_c,
    co_pad,
    k_row,
    k_row_pad,
    channels: tl.constexpr,
    kh: tl.constexpr,
    kw: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """Pure-Triton [out_c, ci, kh, kw] -> [kh, k_row_pad, co_pad] (K = kw * ci)."""
    pid_kh = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    co = tl.program_id(2) * BLOCK_CO + tl.arange(0, BLOCK_CO)

    k_ok = k < k_row
    kw_idx = k // channels
    ci = k % channels
    src_off = (
        co[None, :].to(tl.int64) * (channels * kh * kw)
        + ci[:, None].to(tl.int64) * (kh * kw)
        + pid_kh * kw
        + kw_idx[:, None]
    )
    block = tl.load(
        src + src_off,
        mask=k_ok[:, None] & (co[None, :] < out_c),
        other=0.0,
    )
    tl.store(
        dst
        + pid_kh.to(tl.int64) * (k_row_pad * co_pad)
        + k[:, None].to(tl.int64) * co_pad
        + co[None, :],
        block,
        mask=(k[:, None] < k_row_pad) & (co[None, :] < co_pad),
    )


def _pack_weight_kmerged(
    weight: torch.Tensor, *, allow_k32: bool, pad_co_to_tile: bool
):
    """Pack groups==1 weight to [kh, k_row_pad, co_pad] (K = kw * ci)."""
    out_c, channels, kh, kw = weight.shape
    k_row = kw * channels
    k_align = 32 if (allow_k32 and k_row % 32 == 0 and k_row < 64) else 64
    k_row_pad = _round_up(k_row, k_align)
    co_align = max(32, 64 // weight.element_size())
    co_tile = min(64, max(co_align, triton.next_power_of_2(out_c)))
    co_pad = _round_up(out_c, co_tile if pad_co_to_tile else co_align)

    packed = torch.empty(
        (kh, k_row_pad, co_pad), dtype=weight.dtype, device=weight.device
    )
    src = weight if weight.is_contiguous() else weight.contiguous()
    block_k, block_co = 32, 32
    grid = (kh, triton.cdiv(k_row_pad, block_k), triton.cdiv(co_pad, block_co))
    _pack_weight_kmerged_kernel[grid](
        src,
        packed,
        out_c,
        co_pad,
        k_row,
        k_row_pad,
        channels,
        kh,
        kw,
        BLOCK_K=block_k,
        BLOCK_CO=block_co,
        num_warps=4,
    )
    return packed, k_row, k_row_pad, co_pad, co_tile


def pack_weight_kmerged(weight: torch.Tensor, groups: int = 1):
    assert groups == 1
    return _pack_weight_kmerged(weight, allow_k32=False, pad_co_to_tile=True)


def _pack_weight_kmerged_cached(weight: torch.Tensor):
    return _cached_pack(weight, 1, "_gems_conv2d_pack_kmerged", pack_weight_kmerged)


def pack_weight_tle_sme(weight: torch.Tensor, groups: int = 1):
    assert groups == 1
    packed, k_row, k_row_pad, co_pad, _ = _pack_weight_kmerged(
        weight, allow_k32=True, pad_co_to_tile=False
    )
    return packed, k_row, k_row_pad, co_pad


def _pack_weight_tle_sme_cached(weight: torch.Tensor):
    return _cached_pack(weight, 1, "_gems_conv2d_pack_tle_sme", pack_weight_tle_sme)


# ---------------------------------------------------------------------------
# 5. Forward Triton Kernels
# ---------------------------------------------------------------------------


@libentry()
@triton.autotune(
    configs=_WINOGRAD1D_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "out_c",
        "out_height",
        "out_width",
        "weight_width",
        "padding_height",
        "padding_width",
        "groups",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_winograd1d_configs},
)
@triton.jit
def conv2d_winograd1d_h_nchw_kernel(
    input_pointer,
    u_pointer,
    output_pointer,
    bias_pointer,
    in_n: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    th_total: tl.constexpr,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    u_group_stride,
    u_kw_stride,
    u_u_stride,
    u_co_stride,
    output_n_stride,
    output_c_stride,
    weight_c: tl.constexpr,
    weight_width: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    PACKED_CI_TILE: tl.constexpr,
    PACKED_CO_TILE: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """Zero-copy NCHW 1D Winograd F(2, 3) along H + direct conv along W.

    Computes 2 output rows (ho0=2*th, ho1=2*th+1) x BLOCK_W contiguous cols
    directly in NCHW (W @ X -> [BLOCK_CO, BLOCK_W]):
      - 33.3% fewer MACs than direct 3x3 (12 vs 18 dots per 2 rows)
      - Zero NCHW -> NHWC layout conversion and zero epilogue transpose
      - Lazy d1/d2 loading (only 2 live input tiles) & only 2 accumulators
      - FP32 transform math for BF16/FP32 preserves exact BF16 accuracy
      - Unmasked center-tap fast path when all 4 rows are in bounds
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_group = tl.program_id(2)

    out_per_group_c: tl.constexpr = out_c // groups
    num_pid_co: tl.constexpr = (out_per_group_c + BLOCK_CO - 1) // BLOCK_CO

    pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

    w_blocks: tl.constexpr = (out_width + BLOCK_W - 1) // BLOCK_W
    tile_blocks: tl.constexpr = th_total * w_blocks
    in_n_scalar = (pid_m // tile_blocks).to(tl.int64)
    rem = pid_m % tile_blocks
    th_scalar = rem // w_blocks
    wo_base = (rem % w_blocks) * BLOCK_W

    wo_offs = wo_base + tl.arange(0, BLOCK_W)
    co_offs = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    ci_local = tl.arange(0, BLOCK_CI)

    ho0 = 2 * th_scalar
    ho1 = ho0 + 1
    ih0 = ho0 - padding_height
    ih1 = ih0 + 1
    ih2 = ih0 + 2
    ih3 = ih0 + 3

    r0_ok = (ih0 >= 0) & (ih0 < input_height)
    r1_ok = (ih1 >= 0) & (ih1 < input_height)
    r2_ok = (ih2 >= 0) & (ih2 < input_height)
    r3_ok = (ih3 >= 0) & (ih3 < input_height)
    all_r_ok = (ih0 >= 0) & (ih3 < input_height)

    EVEN_C: tl.constexpr = weight_c % BLOCK_CI == 0
    EVEN_CO: tl.constexpr = out_per_group_c % BLOCK_CO == 0
    EVEN_W: tl.constexpr = out_width % BLOCK_W == 0
    CENTER_COL_OK: tl.constexpr = EVEN_W and (out_width <= input_width)
    UNMASKED_U: tl.constexpr = BLOCK_CI <= PACKED_CI_TILE and BLOCK_CO <= PACKED_CO_TILE
    IN_DTYPE = input_pointer.dtype.element_ty
    CALC_DTYPE: tl.constexpr = tl.float16 if IN_DTYPE == tl.float16 else tl.float32

    in_img_base = (
        input_pointer
        + in_n_scalar * input_n_stride
        + (pid_group * weight_c) * input_c_stride
    )
    u_base = (
        u_pointer
        + pid_group.to(tl.int64) * u_group_stride
        + (co_offs * u_co_stride)[:, None]
    )

    y0 = tl.zeros((BLOCK_CO, BLOCK_W), dtype=tl.float32)
    y1 = tl.zeros((BLOCK_CO, BLOCK_W), dtype=tl.float32)
    w_in_range = wo_offs < out_width

    for c in range(0, weight_c, BLOCK_CI):
        c_offs = c + ci_local
        c_ok = (ci_local < weight_c - c)[:, None]
        u_mask = (co_offs < out_per_group_c)[:, None] & (ci_local < weight_c - c)[
            None, :
        ]
        in_c_base = in_img_base + (c_offs * input_c_stride)[:, None]
        u_c_base = u_base + c_offs[None, :]

        for kw_idx in tl.static_range(weight_width):
            iw = wo_offs - padding_width + kw_idx
            col_ok = w_in_range & (iw >= 0) & (iw < input_width)
            in_kw_base = in_c_base + (iw * input_width_stride)[None, :]
            u_kw_base = u_c_base + kw_idx * u_kw_stride

            if UNMASKED_U:
                u1 = tl.load(u_kw_base + 1 * u_u_stride)
                u2 = tl.load(u_kw_base + 2 * u_u_stride)
            else:
                u1 = tl.load(u_kw_base + 1 * u_u_stride, mask=u_mask, other=0.0)
                u2 = tl.load(u_kw_base + 2 * u_u_stride, mask=u_mask, other=0.0)

            if EVEN_C and CENTER_COL_OK and (kw_idx == padding_width):
                if all_r_ok:
                    d1 = tl.load(in_kw_base + ih1 * input_height_stride).to(CALC_DTYPE)
                    d2 = tl.load(in_kw_base + ih2 * input_height_stride).to(CALC_DTYPE)
                    m1_val = tl.dot(u1, (d1 + d2).to(IN_DTYPE), allow_tf32=False)
                    m2_val = tl.dot(u2, (d2 - d1).to(IN_DTYPE), allow_tf32=False)
                    y0 += m1_val + m2_val
                    y1 += m1_val - m2_val

                    d0 = tl.load(in_kw_base + ih0 * input_height_stride).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride)
                    else:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride, mask=u_mask, other=0.0)
                    y0 = tl.dot(u0, (d0 - d2).to(IN_DTYPE), acc=y0, allow_tf32=False)

                    d3 = tl.load(in_kw_base + ih3 * input_height_stride).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride)
                    else:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride, mask=u_mask, other=0.0)
                    y1 = tl.dot(u3, (d3 - d1).to(IN_DTYPE), acc=y1, allow_tf32=False)
                else:
                    m1 = tl.broadcast_to((col_ok & r1_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    m2 = tl.broadcast_to((col_ok & r2_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    d1 = tl.load(
                        in_kw_base + ih1 * input_height_stride, mask=m1, other=0.0
                    ).to(CALC_DTYPE)
                    d2 = tl.load(
                        in_kw_base + ih2 * input_height_stride, mask=m2, other=0.0
                    ).to(CALC_DTYPE)
                    m1_val = tl.dot(u1, (d1 + d2).to(IN_DTYPE), allow_tf32=False)
                    m2_val = tl.dot(u2, (d2 - d1).to(IN_DTYPE), allow_tf32=False)
                    y0 += m1_val + m2_val
                    y1 += m1_val - m2_val

                    m0 = tl.broadcast_to((col_ok & r0_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    d0 = tl.load(
                        in_kw_base + ih0 * input_height_stride, mask=m0, other=0.0
                    ).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride)
                    else:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride, mask=u_mask, other=0.0)
                    y0 = tl.dot(u0, (d0 - d2).to(IN_DTYPE), acc=y0, allow_tf32=False)

                    m3 = tl.broadcast_to((col_ok & r3_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    d3 = tl.load(
                        in_kw_base + ih3 * input_height_stride, mask=m3, other=0.0
                    ).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride)
                    else:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride, mask=u_mask, other=0.0)
                    y1 = tl.dot(u3, (d3 - d1).to(IN_DTYPE), acc=y1, allow_tf32=False)
            elif EVEN_C:
                if all_r_ok:
                    m_col = tl.broadcast_to(col_ok[None, :], (BLOCK_CI, BLOCK_W))
                    d1 = tl.load(
                        in_kw_base + ih1 * input_height_stride, mask=m_col, other=0.0
                    ).to(CALC_DTYPE)
                    d2 = tl.load(
                        in_kw_base + ih2 * input_height_stride, mask=m_col, other=0.0
                    ).to(CALC_DTYPE)
                    m1_val = tl.dot(u1, (d1 + d2).to(IN_DTYPE), allow_tf32=False)
                    m2_val = tl.dot(u2, (d2 - d1).to(IN_DTYPE), allow_tf32=False)
                    y0 += m1_val + m2_val
                    y1 += m1_val - m2_val

                    d0 = tl.load(
                        in_kw_base + ih0 * input_height_stride, mask=m_col, other=0.0
                    ).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride)
                    else:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride, mask=u_mask, other=0.0)
                    y0 = tl.dot(u0, (d0 - d2).to(IN_DTYPE), acc=y0, allow_tf32=False)

                    d3 = tl.load(
                        in_kw_base + ih3 * input_height_stride, mask=m_col, other=0.0
                    ).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride)
                    else:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride, mask=u_mask, other=0.0)
                    y1 = tl.dot(u3, (d3 - d1).to(IN_DTYPE), acc=y1, allow_tf32=False)
                else:
                    m1 = tl.broadcast_to((col_ok & r1_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    m2 = tl.broadcast_to((col_ok & r2_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    d1 = tl.load(
                        in_kw_base + ih1 * input_height_stride, mask=m1, other=0.0
                    ).to(CALC_DTYPE)
                    d2 = tl.load(
                        in_kw_base + ih2 * input_height_stride, mask=m2, other=0.0
                    ).to(CALC_DTYPE)
                    m1_val = tl.dot(u1, (d1 + d2).to(IN_DTYPE), allow_tf32=False)
                    m2_val = tl.dot(u2, (d2 - d1).to(IN_DTYPE), allow_tf32=False)
                    y0 += m1_val + m2_val
                    y1 += m1_val - m2_val

                    m0 = tl.broadcast_to((col_ok & r0_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    d0 = tl.load(
                        in_kw_base + ih0 * input_height_stride, mask=m0, other=0.0
                    ).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride)
                    else:
                        u0 = tl.load(u_kw_base + 0 * u_u_stride, mask=u_mask, other=0.0)
                    y0 = tl.dot(u0, (d0 - d2).to(IN_DTYPE), acc=y0, allow_tf32=False)

                    m3 = tl.broadcast_to((col_ok & r3_ok)[None, :], (BLOCK_CI, BLOCK_W))
                    d3 = tl.load(
                        in_kw_base + ih3 * input_height_stride, mask=m3, other=0.0
                    ).to(CALC_DTYPE)
                    if UNMASKED_U:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride)
                    else:
                        u3 = tl.load(u_kw_base + 3 * u_u_stride, mask=u_mask, other=0.0)
                    y1 = tl.dot(u3, (d3 - d1).to(IN_DTYPE), acc=y1, allow_tf32=False)
            else:
                m1 = c_ok & (col_ok & r1_ok)[None, :]
                m2 = c_ok & (col_ok & r2_ok)[None, :]
                m0 = c_ok & (col_ok & r0_ok)[None, :]
                m3 = c_ok & (col_ok & r3_ok)[None, :]
                d1 = tl.load(
                    in_kw_base + ih1 * input_height_stride, mask=m1, other=0.0
                ).to(CALC_DTYPE)
                d2 = tl.load(
                    in_kw_base + ih2 * input_height_stride, mask=m2, other=0.0
                ).to(CALC_DTYPE)
                m1_val = tl.dot(u1, (d1 + d2).to(IN_DTYPE), allow_tf32=False)
                m2_val = tl.dot(u2, (d2 - d1).to(IN_DTYPE), allow_tf32=False)
                y0 += m1_val + m2_val
                y1 += m1_val - m2_val

                d0 = tl.load(
                    in_kw_base + ih0 * input_height_stride, mask=m0, other=0.0
                ).to(CALC_DTYPE)
                if UNMASKED_U:
                    u0 = tl.load(u_kw_base + 0 * u_u_stride)
                else:
                    u0 = tl.load(u_kw_base + 0 * u_u_stride, mask=u_mask, other=0.0)
                y0 = tl.dot(u0, (d0 - d2).to(IN_DTYPE), acc=y0, allow_tf32=False)

                d3 = tl.load(
                    in_kw_base + ih3 * input_height_stride, mask=m3, other=0.0
                ).to(CALC_DTYPE)
                if UNMASKED_U:
                    u3 = tl.load(u_kw_base + 3 * u_u_stride)
                else:
                    u3 = tl.load(u_kw_base + 3 * u_u_stride, mask=u_mask, other=0.0)
                y1 = tl.dot(u3, (d3 - d1).to(IN_DTYPE), acc=y1, allow_tf32=False)

    if HAS_BIAS:
        bias_ptrs = bias_pointer + pid_group * out_per_group_c + co_offs
        if EVEN_CO:
            bias = tl.load(bias_ptrs).to(tl.float32)
        else:
            bias = tl.load(bias_ptrs, mask=co_offs < out_per_group_c, other=0.0).to(
                tl.float32
            )
        y0 += bias[:, None]
        y1 += bias[:, None]

    out_base = (
        output_pointer
        + in_n_scalar * output_n_stride
        + (pid_group * out_per_group_c + co_offs)[:, None].to(tl.int64)
        * output_c_stride
        + wo_offs[None, :]
    )
    if EVEN_W and EVEN_CO:
        if ho0 < out_height:
            tl.store(out_base + ho0 * out_width, y0)
        if ho1 < out_height:
            tl.store(out_base + ho1 * out_width, y1)
    else:
        s_mask = (co_offs < out_per_group_c)[:, None] & w_in_range[None, :]
        if ho0 < out_height:
            tl.store(out_base + ho0 * out_width, y0, mask=s_mask)
        if ho1 < out_height:
            tl.store(out_base + ho1 * out_width, y1, mask=s_mask)


@libentry()
@triton.autotune(
    configs=_FORWARD_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "input_height",
        "input_width",
        "out_c",
        "out_height",
        "out_width",
        "weight_height",
        "weight_width",
        "stride_height",
        "stride_width",
        "padding_height",
        "padding_width",
        "groups",
        "PER_IMAGE",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_forward_configs},
)
@triton.jit
def conv2d_forward_nchw_direct_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_co_stride,
    weight_ci_stride,
    weight_height_stride,
    weight_width_stride,
    weight_group_stride,
    output_n_stride,
    output_c_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PER_IMAGE: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    PACKED_CI_TILE: tl.constexpr,
    PACKED_CO_TILE: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """Zero-copy NCHW forward kernel computing Y[CO, M] = W[CO, CI] @ X[CI, M].

    Eliminates NCHW -> NHWC input copy completely:
    - Weight is packed [kh, kw, co_pad, ci_pad] (cached, unmasked SME load).
    - Input X is read directly in NCHW with unit stride along W (stride_w == 1).
    - Output Y is written directly in NCHW with unit stride along ho_wo (no trans).
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_group = tl.program_id(2)

    out_per_group_c: tl.constexpr = out_c // groups
    num_pid_co: tl.constexpr = (out_per_group_c + BLOCK_CO - 1) // BLOCK_CO

    pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    out_hw: tl.constexpr = out_height * out_width
    blocks_per_img: tl.constexpr = (out_hw + BLOCK_NI_HO_WO - 1) // BLOCK_NI_HO_WO

    in_n_scalar = (pid_m // blocks_per_img).to(tl.int64)
    hw_blk = pid_m % blocks_per_img
    ho_wo_offset = hw_blk * BLOCK_NI_HO_WO + tl.arange(0, BLOCK_NI_HO_WO)

    EVEN_M: tl.constexpr = out_hw % BLOCK_NI_HO_WO == 0
    EVEN_C: tl.constexpr = weight_c % BLOCK_CI == 0
    EVEN_CO: tl.constexpr = out_per_group_c % BLOCK_CO == 0
    SKIP_SPATIAL_MASK: tl.constexpr = padding_height == 0 and padding_width == 0
    SINGLE_CI: tl.constexpr = weight_c <= BLOCK_CI
    ROW_SINGLE: tl.constexpr = out_width % BLOCK_NI_HO_WO == 0
    row_in_range = ho_wo_offset < out_hw

    if ROW_SINGLE:
        blocks_per_row: tl.constexpr = out_width // BLOCK_NI_HO_WO
        ho_scalar = hw_blk // blocks_per_row
        wo_base = (hw_blk % blocks_per_row) * BLOCK_NI_HO_WO
        input_height_base = stride_height * ho_scalar - padding_height
        input_width_base = (
            stride_width * (wo_base + tl.arange(0, BLOCK_NI_HO_WO)) - padding_width
        )
        input_base_ptr = (
            input_pointer
            + in_n_scalar * input_n_stride
            + (pid_group * weight_c) * input_c_stride
            + input_height_base * input_height_stride
            + (input_width_base * input_width_stride)[None, :]
        )
    else:
        output_height_point_value = ho_wo_offset // out_width
        output_width_point_value = ho_wo_offset % out_width
        input_height_base = stride_height * output_height_point_value - padding_height
        input_width_base = stride_width * output_width_point_value - padding_width
        input_base_ptr = (
            input_pointer
            + in_n_scalar * input_n_stride
            + (pid_group * weight_c) * input_c_stride
            + (
                input_height_stride * input_height_base
                + input_width_stride * input_width_base
            )[None, :]
        )

    weight_base_ptr = (
        weight_pointer
        + weight_group_stride * pid_group
        + (weight_co_stride * output_c_offset)[:, None]
    )

    UNMASKED_INPUT: tl.constexpr = SKIP_SPATIAL_MASK and EVEN_M and EVEN_C
    UNMASKED_WEIGHT: tl.constexpr = (
        BLOCK_CI <= PACKED_CI_TILE and BLOCK_CO <= PACKED_CO_TILE
    )

    ci_local = tl.arange(0, BLOCK_CI)
    accum = tl.zeros((BLOCK_CO, BLOCK_NI_HO_WO), dtype=tl.float32)

    if SINGLE_CI:
        input_base_c = input_base_ptr + (input_c_stride * ci_local)[:, None]
        weight_base_c = weight_base_ptr + (weight_ci_stride * ci_local)[None, :]
        for hw in range(weight_height * weight_width):
            h = hw // weight_width
            w = hw % weight_width

            curr_weight_pointer = (
                weight_base_c + weight_height_stride * h + weight_width_stride * w
            )
            curr_input_pointer = (
                input_base_c
                + input_height_stride * h * dilation_height
                + input_width_stride * w * dilation_width
            )

            if UNMASKED_WEIGHT:
                weight_block = tl.load(curr_weight_pointer)
            else:
                weight_block = tl.load(
                    curr_weight_pointer,
                    mask=(output_c_offset < out_per_group_c)[:, None]
                    & (ci_local < weight_c)[None, :],
                    other=0.0,
                )

            if UNMASKED_INPUT:
                input_block = tl.load(curr_input_pointer)
            else:
                if SKIP_SPATIAL_MASK:
                    col_valid = row_in_range
                else:
                    ih = input_height_base + h * dilation_height
                    iw = input_width_base + w * dilation_width
                    col_valid = (
                        row_in_range
                        & (ih >= 0)
                        & (ih < input_height)
                        & (iw >= 0)
                        & (iw < input_width)
                    )
                if EVEN_C:
                    input_mask = tl.broadcast_to(
                        col_valid[None, :], (BLOCK_CI, BLOCK_NI_HO_WO)
                    )
                else:
                    input_mask = (ci_local < weight_c)[:, None] & col_valid[None, :]
                input_block = tl.load(curr_input_pointer, mask=input_mask, other=0.0)

            accum += tl.dot(weight_block, input_block, allow_tf32=False)
    else:
        BLOCK_CI_COUNT: tl.constexpr = (weight_c + BLOCK_CI - 1) // BLOCK_CI
        for hwc in range(weight_height * weight_width * BLOCK_CI_COUNT):
            c = (hwc % BLOCK_CI_COUNT) * BLOCK_CI
            hw = hwc // BLOCK_CI_COUNT
            h = hw // weight_width
            w = hw % weight_width

            input_c_offset = c + ci_local
            curr_weight_pointer = (
                weight_base_ptr
                + (weight_ci_stride * input_c_offset)[None, :]
                + weight_height_stride * h
                + weight_width_stride * w
            )
            curr_input_pointer = (
                input_base_ptr
                + (input_c_stride * input_c_offset)[:, None]
                + input_height_stride * h * dilation_height
                + input_width_stride * w * dilation_width
            )

            if UNMASKED_WEIGHT:
                weight_block = tl.load(curr_weight_pointer)
            else:
                weight_block = tl.load(
                    curr_weight_pointer,
                    mask=(output_c_offset < out_per_group_c)[:, None]
                    & (ci_local < weight_c - c)[None, :],
                    other=0.0,
                )

            if UNMASKED_INPUT:
                input_block = tl.load(curr_input_pointer)
            else:
                if SKIP_SPATIAL_MASK:
                    col_valid = row_in_range
                else:
                    ih = input_height_base + h * dilation_height
                    iw = input_width_base + w * dilation_width
                    col_valid = (
                        row_in_range
                        & (ih >= 0)
                        & (ih < input_height)
                        & (iw >= 0)
                        & (iw < input_width)
                    )
                if EVEN_C:
                    input_mask = tl.broadcast_to(
                        col_valid[None, :], (BLOCK_CI, BLOCK_NI_HO_WO)
                    )
                else:
                    input_mask = (ci_local < weight_c - c)[:, None] & col_valid[None, :]
                input_block = tl.load(curr_input_pointer, mask=input_mask, other=0.0)

            accum += tl.dot(weight_block, input_block, allow_tf32=False)

    if HAS_BIAS:
        bias_ptrs = bias_pointer + pid_group * out_per_group_c + output_c_offset
        if EVEN_CO:
            bias = tl.load(bias_ptrs).to(tl.float32)
        else:
            bias = tl.load(bias_ptrs, mask=output_c_offset < out_per_group_c).to(
                tl.float32
            )
        accum += bias[:, None]

    out_ptrs = (
        output_pointer
        + in_n_scalar * output_n_stride
        + (pid_group * out_per_group_c + output_c_offset)[:, None].to(tl.int64)
        * output_c_stride
        + ho_wo_offset[None, :]
    )
    if EVEN_M and EVEN_CO:
        tl.store(out_ptrs, accum)
    elif EVEN_CO:
        tl.store(
            out_ptrs,
            accum,
            mask=tl.broadcast_to(row_in_range[None, :], (BLOCK_CO, BLOCK_NI_HO_WO)),
        )
    elif EVEN_M:
        tl.store(
            out_ptrs,
            accum,
            mask=(output_c_offset < out_per_group_c)[:, None],
        )
    else:
        tl.store(
            out_ptrs,
            accum,
            mask=(output_c_offset < out_per_group_c)[:, None] & row_in_range[None, :],
        )


def _make_tle_sme_nhwc_kernel(tl_dtype, use_ieee_flag: bool):
    """Instantiate a dtype-specific TLE-SME NHWC conv2d kernel."""
    use_ieee = tl.constexpr(use_ieee_flag)

    @libentry()
    @triton.autotune(
        configs=_TLE_SME_CONFIGS,
        key=[
            "IN_N",
            "IN_C",
            "OUT_C",
            "OUT_H",
            "OUT_W",
            "KH",
            "KW",
            "S_H",
            "S_W",
            "D_H",
            "K_ROW_PAD",
            "CO_PAD",
            "MAX_BW",
            "DTYPE_BYTES",
            "USE_TCU_SMEM",
        ],
        prune_configs_by={"early_config_prune": _prune_tle_sme_configs},
    )
    @triton.jit
    def _conv2d_tle_sme_nhwc_kernel(
        input_ptr,
        weight_ptr,
        output_ptr,
        bias_ptr,
        in_n_stride,
        in_h_stride,
        stride_a,
        stride_bk,
        out_n_stride,
        out_c_stride,
        IN_N: tl.constexpr,
        IN_C: tl.constexpr,
        OUT_C: tl.constexpr,
        OUT_H: tl.constexpr,
        OUT_W: tl.constexpr,
        KH: tl.constexpr,
        KW: tl.constexpr,
        S_H: tl.constexpr,
        S_W: tl.constexpr,
        D_H: tl.constexpr,
        K_ROW_PAD: tl.constexpr,
        CO_PAD: tl.constexpr,
        MAX_BW: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        DTYPE_BYTES: tl.constexpr,
        DECLARE_STRIDE: tl.constexpr,
        USE_TCU_SMEM: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_CO: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Row-tiled K-merged NHWC conv2d using Iluvatar TLE-SME G2S.

        Computes ``scalar_base + row_offs[:, None] * stride + col_offs[None, :]``
        inside the reduction loop so
        Iluvatar's local-pointer async-store pass automatically recovers
        ``inputStride`` and lowers both ``A`` and ``B`` to hardware SME
        (``llvm.bi.sme.load.16x1b64``) even without ``tle.gpu.iluvatar.copy``.
        """
        pid_0 = tl.program_id(0)
        pid_1 = tl.program_id(1)

        num_pid_co: tl.constexpr = (OUT_C + BLOCK_CO - 1) // BLOCK_CO
        pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

        w_blocks: tl.constexpr = (OUT_W + BLOCK_W - 1) // BLOCK_W
        hw_blocks: tl.constexpr = OUT_H * w_blocks
        n_scalar = (pid_m // hw_blocks).to(tl.int64)
        rem = pid_m % hw_blocks
        ho_scalar = rem // w_blocks
        ow_base = (rem % w_blocks) * BLOCK_W

        offs_w = tl.arange(0, BLOCK_W)
        ow_offs = ow_base + offs_w
        offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
        offs_k = tl.arange(0, BLOCK_K)
        offs_co_local = tl.arange(0, BLOCK_CO)

        a_smem = tle.gpu.alloc(
            [BLOCK_W, BLOCK_K],
            dtype=tl_dtype,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=USE_TCU_SMEM,
        )
        b_smem = tle.gpu.alloc(
            [BLOCK_K, BLOCK_CO],
            dtype=tl_dtype,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=USE_TCU_SMEM,
        )
        a_smem_ptrs = tle.gpu.local_ptr(
            a_smem,
            (
                tl.broadcast_to(offs_w[:, None], (BLOCK_W, BLOCK_K)),
                tl.broadcast_to(offs_k[None, :], (BLOCK_W, BLOCK_K)),
            ),
        )
        b_smem_ptrs = tle.gpu.local_ptr(
            b_smem,
            (
                tl.broadcast_to(offs_k[:, None], (BLOCK_K, BLOCK_CO)),
                tl.broadcast_to(offs_co_local[None, :], (BLOCK_K, BLOCK_CO)),
            ),
        )

        # Keep base pointers scalar outside the loop so the inside-loop
        # addptr chain exposes `ow_offs[:, None] * stride_a` and `k_offs[:, None] * CO_PAD`.
        a_img_row_ptr = (
            input_ptr
            + n_scalar * in_n_stride
            + (ho_scalar * S_H).to(tl.int64) * in_h_stride
        )

        W_KH_STRIDE: tl.constexpr = K_ROW_PAD * CO_PAD
        accum = tl.zeros((BLOCK_W, BLOCK_CO), dtype=tl.float32)

        # Unroll KH outside a canonical `range(0, K_ROW_PAD, BLOCK_K)` loop
        # matching FlagTree test_tle_gemm.py verbatim (loop-invariant base ptrs
        # + runtime row strides `stride_a` and `stride_bk`).
        for kh_idx in tl.static_range(KH):
            a_kh_ptr = a_img_row_ptr + (kh_idx * D_H) * in_h_stride
            b_kh_ptr = weight_ptr + kh_idx * W_KH_STRIDE
            for k_start in range(0, K_ROW_PAD, BLOCK_K):
                k_offs = k_start + offs_k
                a_ptrs = a_kh_ptr + ow_offs[:, None] * stride_a + k_offs[None, :]
                b_ptrs = b_kh_ptr + k_offs[:, None] * stride_bk + offs_co[None, :]

                if DECLARE_STRIDE:
                    _tle_copy_mod.copy(
                        a_ptrs, a_smem, [BLOCK_W, BLOCK_K], stride=stride_a
                    )
                    _tle_copy_mod.copy(
                        b_ptrs, b_smem, [BLOCK_K, BLOCK_CO], stride=stride_bk
                    )
                else:
                    tle.gpu.copy(a_ptrs, a_smem, [BLOCK_W, BLOCK_K])
                    tle.gpu.copy(b_ptrs, b_smem, [BLOCK_K, BLOCK_CO])

                a_tile = tl.load(a_smem_ptrs)
                b_tile = tl.load(b_smem_ptrs)
                if use_ieee:
                    accum = tl.dot(a_tile, b_tile, accum, input_precision="ieee")
                else:
                    accum = tl.dot(a_tile, b_tile, accum, out_dtype=tl.float32)

        if HAS_BIAS:
            EVEN_CO: tl.constexpr = OUT_C % BLOCK_CO == 0
            bias_ptrs = bias_ptr + offs_co
            if EVEN_CO:
                bias = tl.load(bias_ptrs).to(tl.float32)
            else:
                bias = tl.load(bias_ptrs, mask=offs_co < OUT_C, other=0.0).to(
                    tl.float32
                )
            accum += bias[None, :]

        OUT_DTYPE = output_ptr.dtype.element_ty
        out_tile = tl.trans(accum.to(OUT_DTYPE))
        out_ptrs = (
            output_ptr
            + n_scalar * out_n_stride
            + offs_co[:, None].to(tl.int64) * out_c_stride
            + ho_scalar.to(tl.int64) * OUT_W
            + ow_offs[None, :]
        )
        EVEN_W: tl.constexpr = OUT_W % BLOCK_W == 0
        EVEN_CO_OUT: tl.constexpr = OUT_C % BLOCK_CO == 0
        if EVEN_W and EVEN_CO_OUT:
            tl.store(out_ptrs, out_tile)
        elif EVEN_CO_OUT:
            tl.store(
                out_ptrs,
                out_tile,
                mask=tl.broadcast_to((ow_offs < OUT_W)[None, :], (BLOCK_CO, BLOCK_W)),
            )
        elif EVEN_W:
            tl.store(out_ptrs, out_tile, mask=(offs_co < OUT_C)[:, None])
        else:
            tl.store(
                out_ptrs,
                out_tile,
                mask=(offs_co < OUT_C)[:, None] & (ow_offs < OUT_W)[None, :],
            )

    return _conv2d_tle_sme_nhwc_kernel


_TLE_SME_KERNELS = (
    {
        torch.float16: _make_tle_sme_nhwc_kernel(tl.float16, False),
        torch.bfloat16: _make_tle_sme_nhwc_kernel(tl.bfloat16, False),
        torch.float32: _make_tle_sme_nhwc_kernel(tl.float32, True),
    }
    if _HAS_TLE_SME
    else {}
)


@libentry()
@triton.autotune(
    configs=_DUAL_ROW_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "out_c",
        "out_height",
        "out_width",
        "pair_hw",
        "weight_height",
        "weight_width",
        "stride_width",
        "groups",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_dual_row_configs},
)
@triton.jit
def conv2d_forward_nhwc_dual_row_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    pair_hw: tl.constexpr,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    weight_group_stride,
    output_n_stride,
    output_c_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_width: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    PACKED_CI_TILE: tl.constexpr,
    PACKED_CO_TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """Dual output-row NHWC conv2d for stride_h == 2, dilation_h == 1, k_pad == 0.

    Pairs output rows (ho0 = 2*pair_h, ho1 = 2*pair_h + 1) across flattened
    (pair_h, ow) tiles. For 5x5 stride-2, rows r in {2, 3, 4} are shared across
    both accumulators -> 35 input loads instead of 50 (-30%).
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_group = tl.program_id(2)

    out_per_group_c: tl.constexpr = out_c // groups
    num_pid_co: tl.constexpr = (out_per_group_c + BLOCK_CO - 1) // BLOCK_CO

    pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

    blocks_per_img: tl.constexpr = (pair_hw + BLOCK_M - 1) // BLOCK_M
    in_n_scalar = (pid_m // blocks_per_img).to(tl.int64)
    m_offs = (pid_m % blocks_per_img) * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_h = m_offs // out_width
    ow = m_offs % out_width
    ho0 = 2 * pair_h
    ho1 = ho0 + 1

    co_offs = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    ci_local = tl.arange(0, BLOCK_CI)

    EVEN_M: tl.constexpr = pair_hw % BLOCK_M == 0
    EVEN_H: tl.constexpr = out_height % 2 == 0
    EVEN_C: tl.constexpr = weight_c % BLOCK_CI == 0
    EVEN_CO: tl.constexpr = out_per_group_c % BLOCK_CO == 0
    UNMASKED_WEIGHT: tl.constexpr = (
        BLOCK_CI <= PACKED_CI_TILE and BLOCK_CO <= PACKED_CO_TILE
    )

    row_in_range = m_offs < pair_hw
    if EVEN_H:
        ho1_in_range = row_in_range
    else:
        ho1_in_range = row_in_range & (ho1 < out_height)

    input_base_ptr = (
        input_pointer
        + in_n_scalar * input_n_stride
        + (pid_group * weight_c) * input_c_stride
        + ((2 * ho0) * input_height_stride + (ow * stride_width) * input_width_stride)[
            :, None
        ]
    )
    weight_base_ptr = (
        weight_pointer
        + (weight_n_stride * co_offs + weight_group_stride * pid_group)[None, :]
    )

    acc0 = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float32)

    for c in range(0, weight_c, BLOCK_CI):
        c_offs = c + ci_local
        in_c_base = input_base_ptr + (c_offs * input_c_stride)[None, :]
        w_c_base = weight_base_ptr + (c_offs * weight_c_stride)[:, None]
        w_mask = (ci_local < weight_c - c)[:, None] & (co_offs < out_per_group_c)[
            None, :
        ]

        for r in tl.static_range(weight_height + 2):
            in_r_base = in_c_base + r * input_height_stride
            if EVEN_H or r < weight_height:
                row_ok = row_in_range
            else:
                row_ok = ho1_in_range

            for kw_idx in tl.static_range(weight_width):
                in_ptr = in_r_base + kw_idx * dilation_width * input_width_stride
                if EVEN_M and EVEN_C and (EVEN_H or r < weight_height):
                    x = tl.load(in_ptr)
                elif EVEN_C:
                    x = tl.load(
                        in_ptr,
                        mask=tl.broadcast_to(row_ok[:, None], (BLOCK_M, BLOCK_CI)),
                        other=0.0,
                    )
                else:
                    x = tl.load(
                        in_ptr,
                        mask=row_ok[:, None] & (ci_local < weight_c - c)[None, :],
                        other=0.0,
                    )

                if r < weight_height:
                    w0_ptr = (
                        w_c_base
                        + r * weight_height_stride
                        + kw_idx * weight_width_stride
                    )
                    if UNMASKED_WEIGHT:
                        w0 = tl.load(w0_ptr)
                    else:
                        w0 = tl.load(w0_ptr, mask=w_mask, other=0.0)
                    acc0 = tl.dot(x, w0, acc=acc0, allow_tf32=False)

                if r >= 2:
                    w1_ptr = (
                        w_c_base
                        + (r - 2) * weight_height_stride
                        + kw_idx * weight_width_stride
                    )
                    if UNMASKED_WEIGHT:
                        w1 = tl.load(w1_ptr)
                    else:
                        w1 = tl.load(w1_ptr, mask=w_mask, other=0.0)
                    acc1 = tl.dot(x, w1, acc=acc1, allow_tf32=False)

    if HAS_BIAS:
        bias_ptrs = bias_pointer + pid_group * out_per_group_c + co_offs
        if EVEN_CO:
            bias = tl.load(bias_ptrs).to(tl.float32)
        else:
            bias = tl.load(bias_ptrs, mask=co_offs < out_per_group_c, other=0.0).to(
                tl.float32
            )
        acc0 += bias[None, :]
        acc1 += bias[None, :]

    OUT_DTYPE = output_pointer.dtype.element_ty
    out_c_base = (
        output_pointer
        + in_n_scalar * output_n_stride
        + (pid_group * out_per_group_c + co_offs)[:, None].to(tl.int64)
        * output_c_stride
    )

    out0 = tl.trans(acc0.to(OUT_DTYPE))
    out0_ptrs = out_c_base + (ho0 * out_width + ow)[None, :]
    if EVEN_M and EVEN_CO:
        tl.store(out0_ptrs, out0)
    elif EVEN_CO:
        tl.store(
            out0_ptrs,
            out0,
            mask=tl.broadcast_to(row_in_range[None, :], (BLOCK_CO, BLOCK_M)),
        )
    else:
        tl.store(
            out0_ptrs,
            out0,
            mask=(co_offs < out_per_group_c)[:, None] & row_in_range[None, :],
        )

    out1 = tl.trans(acc1.to(OUT_DTYPE))
    out1_ptrs = out_c_base + (ho1 * out_width + ow)[None, :]
    if EVEN_M and EVEN_H and EVEN_CO:
        tl.store(out1_ptrs, out1)
    elif EVEN_CO:
        tl.store(
            out1_ptrs,
            out1,
            mask=tl.broadcast_to(ho1_in_range[None, :], (BLOCK_CO, BLOCK_M)),
        )
    else:
        tl.store(
            out1_ptrs,
            out1,
            mask=(co_offs < out_per_group_c)[:, None] & ho1_in_range[None, :],
        )


@libentry()
@triton.autotune(
    configs=_DUAL_ROW_KMERGED_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "out_c",
        "out_height",
        "out_width",
        "pair_hw",
        "weight_height",
        "k_row",
        "stride_width",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_dual_row_kmerged_configs},
)
@triton.jit
def conv2d_forward_nhwc_dual_row_kmerged_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n: tl.constexpr,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    pair_hw: tl.constexpr,
    input_n_stride,
    input_h_stride,
    output_n_stride,
    output_c_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    k_row: tl.constexpr,
    k_row_pad: tl.constexpr,
    co_pad: tl.constexpr,
    co_tile: tl.constexpr,
    stride_width: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dual output-row (-30% input loads) + K-merged NHWC (BLOCK_K=64 cuts dots 40%)."""
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    num_pid_co: tl.constexpr = (out_c + BLOCK_CO - 1) // BLOCK_CO
    pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

    blocks_per_img: tl.constexpr = (pair_hw + BLOCK_M - 1) // BLOCK_M
    in_n_scalar = (pid_m // blocks_per_img).to(tl.int64)
    m_offs = (pid_m % blocks_per_img) * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_h = m_offs // out_width
    ow = m_offs % out_width
    ho0 = 2 * pair_h
    ho1 = ho0 + 1
    co_offs = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    k_local = tl.arange(0, BLOCK_K)

    EVEN_M: tl.constexpr = pair_hw % BLOCK_M == 0
    EVEN_H: tl.constexpr = out_height % 2 == 0
    EVEN_K: tl.constexpr = k_row % BLOCK_K == 0
    EVEN_CO: tl.constexpr = out_c % BLOCK_CO == 0
    UNMASKED_WEIGHT: tl.constexpr = BLOCK_K <= 64 and BLOCK_CO <= co_tile

    row_in_range = m_offs < pair_hw
    if EVEN_H:
        ho1_in_range = row_in_range
    else:
        ho1_in_range = row_in_range & (ho1 < out_height)

    in_base = (
        input_pointer
        + in_n_scalar * input_n_stride
        + ((2 * ho0) * input_h_stride + (ow * stride_width) * weight_c)[:, None]
    )
    w_kh_stride: tl.constexpr = k_row_pad * co_pad
    w_base = weight_pointer + co_offs[None, :]

    acc0 = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float32)

    for r in tl.static_range(weight_height + 2):
        in_r = in_base + r * input_h_stride
        if EVEN_H or r < weight_height:
            row_ok = row_in_range
        else:
            row_ok = ho1_in_range

        for k in range(0, k_row, BLOCK_K):
            k_offs = k + k_local
            in_ptr = in_r + k_offs[None, :]
            if EVEN_M and EVEN_K and (EVEN_H or r < weight_height):
                x = tl.load(in_ptr)
            elif EVEN_K:
                x = tl.load(
                    in_ptr,
                    mask=tl.broadcast_to(row_ok[:, None], (BLOCK_M, BLOCK_K)),
                    other=0.0,
                )
            else:
                x = tl.load(
                    in_ptr,
                    mask=row_ok[:, None] & (k_offs < k_row)[None, :],
                    other=0.0,
                )

            if r < weight_height:
                w0_ptr = w_base + r * w_kh_stride + (k_offs * co_pad)[:, None]
                if UNMASKED_WEIGHT:
                    w0 = tl.load(w0_ptr)
                else:
                    w0 = tl.load(
                        w0_ptr,
                        mask=(k_offs < k_row_pad)[:, None] & (co_offs < out_c)[None, :],
                        other=0.0,
                    )
                acc0 = tl.dot(x, w0, acc=acc0, allow_tf32=False)

            if r >= 2:
                w1_ptr = w_base + (r - 2) * w_kh_stride + (k_offs * co_pad)[:, None]
                if UNMASKED_WEIGHT:
                    w1 = tl.load(w1_ptr)
                else:
                    w1 = tl.load(
                        w1_ptr,
                        mask=(k_offs < k_row_pad)[:, None] & (co_offs < out_c)[None, :],
                        other=0.0,
                    )
                acc1 = tl.dot(x, w1, acc=acc1, allow_tf32=False)

    if HAS_BIAS:
        bias_ptrs = bias_pointer + co_offs
        if EVEN_CO:
            bias = tl.load(bias_ptrs).to(tl.float32)
        else:
            bias = tl.load(bias_ptrs, mask=co_offs < out_c, other=0.0).to(tl.float32)
        acc0 += bias[None, :]
        acc1 += bias[None, :]

    OUT_DTYPE = output_pointer.dtype.element_ty
    out_c_base = (
        output_pointer
        + in_n_scalar * output_n_stride
        + co_offs[:, None].to(tl.int64) * output_c_stride
    )

    out0 = tl.trans(acc0.to(OUT_DTYPE))
    out0_ptrs = out_c_base + (ho0 * out_width + ow)[None, :]
    if EVEN_M and EVEN_CO:
        tl.store(out0_ptrs, out0)
    elif EVEN_CO:
        tl.store(
            out0_ptrs,
            out0,
            mask=tl.broadcast_to(row_in_range[None, :], (BLOCK_CO, BLOCK_M)),
        )
    else:
        tl.store(
            out0_ptrs,
            out0,
            mask=(co_offs < out_c)[:, None] & row_in_range[None, :],
        )

    out1 = tl.trans(acc1.to(OUT_DTYPE))
    out1_ptrs = out_c_base + (ho1 * out_width + ow)[None, :]
    if EVEN_M and EVEN_H and EVEN_CO:
        tl.store(out1_ptrs, out1)
    elif EVEN_CO:
        tl.store(
            out1_ptrs,
            out1,
            mask=tl.broadcast_to(ho1_in_range[None, :], (BLOCK_CO, BLOCK_M)),
        )
    else:
        tl.store(
            out1_ptrs,
            out1,
            mask=(co_offs < out_c)[:, None] & ho1_in_range[None, :],
        )


@libentry()
@triton.autotune(
    configs=_KMERGED_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "out_c",
        "out_height",
        "out_width",
        "weight_height",
        "k_row",
        "stride_height",
        "stride_width",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_kmerged_configs},
)
@triton.jit
def conv2d_forward_nhwc_kmerged_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n: tl.constexpr,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    input_n_stride,
    input_h_stride,
    output_n_stride,
    output_c_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    k_row: tl.constexpr,
    k_row_pad: tl.constexpr,
    co_pad: tl.constexpr,
    co_tile: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    dilation_height: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pure-Triton flattened per-image K-merged NHWC conv2d (groups==1, dilation_w==1).

    Merges KW * IN_C into contiguous K = k_row without row-tail waste, without
    extra right-edge padding, and without 64B SME stride restrictions (supports
    FP16, BF16, and FP32 cleanly).
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    num_pid_co: tl.constexpr = (out_c + BLOCK_CO - 1) // BLOCK_CO
    pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

    out_hw: tl.constexpr = out_height * out_width
    blocks_per_img: tl.constexpr = (out_hw + BLOCK_M - 1) // BLOCK_M
    in_n_scalar = (pid_m // blocks_per_img).to(tl.int64)
    m_offs = (pid_m % blocks_per_img) * BLOCK_M + tl.arange(0, BLOCK_M)
    oh = m_offs // out_width
    ow = m_offs % out_width
    co_offs = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    k_local = tl.arange(0, BLOCK_K)

    EVEN_M: tl.constexpr = out_hw % BLOCK_M == 0
    EVEN_K: tl.constexpr = k_row % BLOCK_K == 0
    EVEN_CO: tl.constexpr = out_c % BLOCK_CO == 0
    UNMASKED_WEIGHT: tl.constexpr = BLOCK_K <= 64 and BLOCK_CO <= co_tile
    row_ok = m_offs < out_hw

    in_base = (
        input_pointer
        + in_n_scalar * input_n_stride
        + ((oh * stride_height) * input_h_stride + (ow * stride_width) * weight_c)[
            :, None
        ]
    )
    w_kh_stride: tl.constexpr = k_row_pad * co_pad
    w_base = weight_pointer + co_offs[None, :]

    accum = tl.zeros((BLOCK_M, BLOCK_CO), dtype=tl.float32)
    for kh in tl.static_range(weight_height):
        in_kh = in_base + (kh * dilation_height) * input_h_stride
        w_kh = w_base + kh * w_kh_stride
        for k in range(0, k_row, BLOCK_K):
            k_offs = k + k_local
            in_ptr = in_kh + k_offs[None, :]
            if EVEN_M and EVEN_K:
                x = tl.load(in_ptr)
            elif EVEN_K:
                x = tl.load(
                    in_ptr,
                    mask=tl.broadcast_to(row_ok[:, None], (BLOCK_M, BLOCK_K)),
                    other=0.0,
                )
            else:
                x = tl.load(
                    in_ptr,
                    mask=row_ok[:, None] & (k_offs < k_row)[None, :],
                    other=0.0,
                )

            w_ptr = w_kh + (k_offs * co_pad)[:, None]
            if UNMASKED_WEIGHT:
                w = tl.load(w_ptr)
            else:
                w = tl.load(
                    w_ptr,
                    mask=(k_offs < k_row_pad)[:, None] & (co_offs < out_c)[None, :],
                    other=0.0,
                )
            accum = tl.dot(x, w, acc=accum, allow_tf32=False)

    if HAS_BIAS:
        bias_ptrs = bias_pointer + co_offs
        if EVEN_CO:
            bias = tl.load(bias_ptrs).to(tl.float32)
        else:
            bias = tl.load(bias_ptrs, mask=co_offs < out_c, other=0.0).to(tl.float32)
        accum += bias[None, :]

    OUT_DTYPE = output_pointer.dtype.element_ty
    out_tile = tl.trans(accum.to(OUT_DTYPE))
    out_ptrs = (
        output_pointer
        + in_n_scalar * output_n_stride
        + co_offs[:, None].to(tl.int64) * output_c_stride
        + m_offs[None, :]
    )
    if EVEN_M and EVEN_CO:
        tl.store(out_ptrs, out_tile)
    elif EVEN_CO:
        tl.store(
            out_ptrs,
            out_tile,
            mask=tl.broadcast_to(row_ok[None, :], (BLOCK_CO, BLOCK_M)),
        )
    else:
        tl.store(
            out_ptrs,
            out_tile,
            mask=(co_offs < out_c)[:, None] & row_ok[None, :],
        )


@libentry()
@triton.autotune(
    configs=_FORWARD_CONFIGS,
    key=[
        "in_n",
        "weight_c",
        "input_height",
        "input_width",
        "out_c",
        "out_height",
        "out_width",
        "weight_height",
        "weight_width",
        "stride_height",
        "stride_width",
        "padding_height",
        "padding_width",
        "groups",
        "LAYOUT",
        "PER_IMAGE",
        "DTYPE_BYTES",
    ],
    prune_configs_by={"early_config_prune": _prune_forward_configs},
)
@triton.jit
def conv2d_forward_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n: tl.constexpr,
    input_height: tl.constexpr,
    input_width: tl.constexpr,
    out_c: tl.constexpr,
    out_height: tl.constexpr,
    out_width: tl.constexpr,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    weight_group_stride,
    output_n_stride,
    output_c_stride,
    output_height_stride,
    output_width_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    LAYOUT: tl.constexpr,
    PER_IMAGE: tl.constexpr,
    DTYPE_BYTES: tl.constexpr,
    PACKED_CI_TILE: tl.constexpr,
    PACKED_CO_TILE: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_group = tl.program_id(2)

    out_per_group_c: tl.constexpr = out_c // groups
    num_pid_co: tl.constexpr = (out_per_group_c + BLOCK_CO - 1) // BLOCK_CO

    # L2 swizzling across (M, CO) when multiple CO blocks exist.
    pid_m, pid_co = _swizzle_2d(pid_0, pid_1, num_pid_co)

    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    out_hw: tl.constexpr = out_height * out_width

    EVEN_C: tl.constexpr = weight_c % BLOCK_CI == 0
    EVEN_CO: tl.constexpr = out_per_group_c % BLOCK_CO == 0
    SKIP_SPATIAL_MASK: tl.constexpr = (
        LAYOUT != _JIT_LAYOUT_NCHW and padding_height == 0 and padding_width == 0
    )
    SINGLE_CI: tl.constexpr = weight_c <= BLOCK_CI

    if PER_IMAGE:
        blocks_per_img: tl.constexpr = (out_hw + BLOCK_NI_HO_WO - 1) // BLOCK_NI_HO_WO
        in_n_scalar = (pid_m // blocks_per_img).to(tl.int64)
        hw_blk = pid_m % blocks_per_img
        ho_wo_offset = hw_blk * BLOCK_NI_HO_WO + tl.arange(0, BLOCK_NI_HO_WO)
        EVEN_M: tl.constexpr = out_hw % BLOCK_NI_HO_WO == 0
        row_in_range = ho_wo_offset < out_hw

        # When BLOCK_NI_HO_WO divides out_width, ho is a CTA-uniform scalar
        # and wo is a pure arange -> zero vector div/mod.
        ROW_SINGLE: tl.constexpr = out_width % BLOCK_NI_HO_WO == 0
        if ROW_SINGLE:
            blocks_per_row: tl.constexpr = out_width // BLOCK_NI_HO_WO
            ho_scalar = hw_blk // blocks_per_row
            wo_base = (hw_blk % blocks_per_row) * BLOCK_NI_HO_WO
            input_height_base = stride_height * ho_scalar - padding_height
            input_width_base = (
                stride_width * (wo_base + tl.arange(0, BLOCK_NI_HO_WO)) - padding_width
            )
            input_base_ptr = (
                input_pointer
                + in_n_scalar * input_n_stride
                + (pid_group * weight_c) * input_c_stride
                + input_height_base * input_height_stride
                + (input_width_base * input_width_stride)[:, None]
            )
        else:
            output_height_point_value = ho_wo_offset // out_width
            output_width_point_value = ho_wo_offset % out_width
            input_height_base = (
                stride_height * output_height_point_value - padding_height
            )
            input_width_base = stride_width * output_width_point_value - padding_width
            input_base_ptr = (
                input_pointer
                + in_n_scalar * input_n_stride
                + (pid_group * weight_c) * input_c_stride
                + (
                    input_height_stride * input_height_base
                    + input_width_stride * input_width_base
                )[:, None]
            )
    else:
        ni_ho_wo_offset = pid_m * BLOCK_NI_HO_WO + tl.arange(0, BLOCK_NI_HO_WO)
        ni_ho_offset = ni_ho_wo_offset // out_width
        in_n_point_value = ni_ho_offset // out_height
        output_height_point_value = ni_ho_offset % out_height
        output_width_point_value = ni_ho_wo_offset % out_width
        total_rows: tl.constexpr = in_n * out_height * out_width
        EVEN_M: tl.constexpr = total_rows % BLOCK_NI_HO_WO == 0
        row_in_range = ni_ho_wo_offset < total_rows
        input_height_base = stride_height * output_height_point_value - padding_height
        input_width_base = stride_width * output_width_point_value - padding_width
        input_base_ptr = (
            input_pointer
            + (
                input_n_stride * in_n_point_value.to(tl.int64)
                + input_c_stride * pid_group * weight_c
                + input_height_stride * input_height_base
                + input_width_stride * input_width_base
            )[:, None]
        )

    weight_base_ptr = (
        weight_pointer
        + (weight_n_stride * output_c_offset + weight_group_stride * pid_group)[None, :]
    )

    UNMASKED_INPUT: tl.constexpr = SKIP_SPATIAL_MASK and EVEN_M and EVEN_C
    UNMASKED_WEIGHT: tl.constexpr = (
        LAYOUT != _JIT_LAYOUT_NCHW
        and BLOCK_CI <= PACKED_CI_TILE
        and BLOCK_CO <= PACKED_CO_TILE
    )

    ci_local = tl.arange(0, BLOCK_CI)
    accum = tl.zeros((BLOCK_NI_HO_WO, BLOCK_CO), dtype=tl.float32)

    if SINGLE_CI:
        input_base_c = input_base_ptr + (input_c_stride * ci_local)[None, :]
        weight_base_c = weight_base_ptr + (weight_c_stride * ci_local)[:, None]
        for hw in range(weight_height * weight_width):
            h = hw // weight_width
            w = hw % weight_width

            curr_input_pointer = (
                input_base_c
                + input_height_stride * h * dilation_height
                + input_width_stride * w * dilation_width
            )
            curr_weight_pointer = (
                weight_base_c + weight_height_stride * h + weight_width_stride * w
            )

            if UNMASKED_INPUT:
                input_block = tl.load(curr_input_pointer)
            else:
                if SKIP_SPATIAL_MASK:
                    row_valid = row_in_range
                else:
                    ih = input_height_base + h * dilation_height
                    iw = input_width_base + w * dilation_width
                    row_valid = (
                        row_in_range
                        & (ih >= 0)
                        & (ih < input_height)
                        & (iw >= 0)
                        & (iw < input_width)
                    )
                if EVEN_C:
                    input_mask = tl.broadcast_to(
                        row_valid[:, None], (BLOCK_NI_HO_WO, BLOCK_CI)
                    )
                else:
                    input_mask = row_valid[:, None] & (ci_local < weight_c)[None, :]
                input_block = tl.load(curr_input_pointer, mask=input_mask, other=0.0)

            if UNMASKED_WEIGHT:
                weight_block = tl.load(curr_weight_pointer)
            else:
                weight_block = tl.load(
                    curr_weight_pointer,
                    mask=(ci_local < weight_c)[:, None]
                    & (output_c_offset < out_per_group_c)[None, :],
                    other=0.0,
                )

            accum += tl.dot(input_block, weight_block, allow_tf32=False)
    else:
        BLOCK_CI_COUNT: tl.constexpr = (weight_c + BLOCK_CI - 1) // BLOCK_CI
        for hwc in range(weight_height * weight_width * BLOCK_CI_COUNT):
            c = (hwc % BLOCK_CI_COUNT) * BLOCK_CI
            hw = hwc // BLOCK_CI_COUNT
            h = hw // weight_width
            w = hw % weight_width

            input_c_offset = c + ci_local
            curr_input_pointer = (
                input_base_ptr
                + (input_c_stride * input_c_offset)[None, :]
                + input_height_stride * h * dilation_height
                + input_width_stride * w * dilation_width
            )
            curr_weight_pointer = (
                weight_base_ptr
                + (weight_c_stride * input_c_offset)[:, None]
                + weight_height_stride * h
                + weight_width_stride * w
            )

            if UNMASKED_INPUT:
                input_block = tl.load(curr_input_pointer)
            else:
                if SKIP_SPATIAL_MASK:
                    row_valid = row_in_range
                else:
                    ih = input_height_base + h * dilation_height
                    iw = input_width_base + w * dilation_width
                    row_valid = (
                        row_in_range
                        & (ih >= 0)
                        & (ih < input_height)
                        & (iw >= 0)
                        & (iw < input_width)
                    )
                if EVEN_C:
                    input_mask = tl.broadcast_to(
                        row_valid[:, None], (BLOCK_NI_HO_WO, BLOCK_CI)
                    )
                else:
                    input_mask = row_valid[:, None] & (ci_local < weight_c - c)[None, :]
                input_block = tl.load(curr_input_pointer, mask=input_mask, other=0.0)

            if UNMASKED_WEIGHT:
                weight_block = tl.load(curr_weight_pointer)
            else:
                weight_block = tl.load(
                    curr_weight_pointer,
                    mask=(ci_local < weight_c - c)[:, None]
                    & (output_c_offset < out_per_group_c)[None, :],
                    other=0.0,
                )

            accum += tl.dot(input_block, weight_block, allow_tf32=False)

    if HAS_BIAS:
        bias_ptrs = bias_pointer + pid_group * out_per_group_c + output_c_offset
        if EVEN_CO:
            bias = tl.load(bias_ptrs).to(tl.float32)
        else:
            bias = tl.load(bias_ptrs, mask=output_c_offset < out_per_group_c).to(
                tl.float32
            )
        accum += bias[None, :]

    OUT_DTYPE = output_pointer.dtype.element_ty
    if PER_IMAGE:
        # Coalesced unit-stride NCHW output store: [BLOCK_CO, BLOCK_NI_HO_WO].
        # Cast to OUT_DTYPE before tl.trans to halve epilogue SMEM.
        out_ptrs = (
            output_pointer
            + in_n_scalar * output_n_stride
            + (pid_group * out_per_group_c + output_c_offset)[:, None].to(tl.int64)
            * output_c_stride
            + ho_wo_offset[None, :]
        )
        out_tile = tl.trans(accum.to(OUT_DTYPE))
        if EVEN_M and EVEN_CO:
            tl.store(out_ptrs, out_tile)
        elif EVEN_CO:
            tl.store(
                out_ptrs,
                out_tile,
                mask=tl.broadcast_to(row_in_range[None, :], (BLOCK_CO, BLOCK_NI_HO_WO)),
            )
        elif EVEN_M:
            tl.store(
                out_ptrs,
                out_tile,
                mask=(output_c_offset < out_per_group_c)[:, None],
            )
        else:
            tl.store(
                out_ptrs,
                out_tile,
                mask=(output_c_offset < out_per_group_c)[:, None]
                & row_in_range[None, :],
            )
    else:
        ho_wo_flat = output_height_point_value * out_width + output_width_point_value
        out_ptrs = (
            output_pointer
            + (output_n_stride * in_n_point_value.to(tl.int64))[None, :]
            + (output_c_stride * (pid_group * out_per_group_c + output_c_offset))[
                :, None
            ]
            + ho_wo_flat[None, :]
        )
        out_tile = tl.trans(accum.to(OUT_DTYPE))
        if EVEN_M and EVEN_CO:
            tl.store(out_ptrs, out_tile)
        elif EVEN_CO:
            tl.store(
                out_ptrs,
                out_tile,
                mask=tl.broadcast_to(row_in_range[None, :], (BLOCK_CO, BLOCK_NI_HO_WO)),
            )
        else:
            tl.store(
                out_ptrs,
                out_tile,
                mask=(output_c_offset < out_per_group_c)[:, None]
                & row_in_range[None, :],
            )


# ---------------------------------------------------------------------------
# 6. Backward Weight Kernel
# ---------------------------------------------------------------------------


@libentry()
@triton.autotune(
    configs=_BWD_WEIGHT_CONFIGS,
    key=[
        "in_n",
        "input_height",
        "input_width",
        "weight_height",
        "weight_width",
        "input_c",
        "stride_height",
        "stride_width",
        "out_height",
        "out_width",
        "out_c",
        "padding_height",
        "padding_width",
    ],
)
@triton.jit
def conv2d_backward_kernel_weight(
    input_pointer,
    out_grad_pointer,
    weight_pointer,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    output_n_stride,
    output_c_stride,
    output_height_stride,
    output_width_stride,
    input_height,
    input_width,
    weight_height,
    weight_width,
    input_c,
    in_n,
    stride_height,
    stride_width,
    out_height,
    out_width,
    out_c,
    padding_height,
    padding_width,
    dilation_height,
    dilation_width,
    BLOCK_NO: tl.constexpr,
    BLOCK_CI_HK_WK: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_ci_hk_wk = tl.program_id(0)
    pid_groups = tl.program_id(1)
    pid_co = tl.program_id(2)

    ci_hk_wk_offset = pid_ci_hk_wk * BLOCK_CI_HK_WK + tl.arange(0, BLOCK_CI_HK_WK)
    ci_hk_offset = ci_hk_wk_offset // weight_width
    ci_point_value = ci_hk_offset // weight_height
    weight_height_point_value = ci_hk_offset % weight_height
    weight_width_point_value = ci_hk_wk_offset % weight_width

    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    out_grad_pointer += (output_c_offset * output_c_stride)[None, :] + (
        pid_groups[None] * output_c_stride * out_c
    )[:, None]

    weight_pointer += (
        pid_groups * weight_n_stride * out_c + output_c_offset * weight_n_stride
    )[None, :] + (
        ci_point_value * weight_c_stride
        + weight_height_point_value * weight_height_stride
        + weight_width_point_value * weight_width_stride
    )[
        :, None
    ]

    input_pointer += (ci_point_value * input_c_stride[None])[:, None] + (
        pid_groups[None] * input_c_stride * input_c
    )[None, :]

    accum = tl.zeros((BLOCK_CI_HK_WK, BLOCK_CO), dtype=tl.float32)
    for h in range(0, out_height):
        for w in range(0, out_width):
            for n in range(0, in_n, BLOCK_NO):
                output_n_offset = n + tl.arange(0, BLOCK_NO)
                curr_out_grad_pointer = (
                    out_grad_pointer
                    + (
                        output_n_offset * output_n_stride
                        + h * output_height_stride
                        + w * output_width_stride
                    )[:, None]
                )
                out_grad_mask = (output_n_offset < in_n)[:, None] & (
                    output_c_offset < out_c
                )[None, :]

                curr_out_grad = tl.load(curr_out_grad_pointer, mask=out_grad_mask)

                input_height_offset = (
                    weight_height_point_value * dilation_height
                    - padding_height
                    + stride_height * h
                )
                input_width_offset = (
                    weight_width_point_value * dilation_width
                    - padding_width
                    + stride_width * w
                )

                curr_input_pointer = (
                    input_pointer
                    + (input_n_stride * output_n_offset)[None, :]
                    + (input_height_stride * input_height_offset)[:, None]
                    + (input_width_stride * input_width_offset)[:, None]
                )
                input_mask = (
                    (output_n_offset < in_n)[None, :]
                    & (ci_point_value < input_c)[:, None]
                    & (0 <= input_height_offset)[:, None]
                    & (input_height_offset < input_height)[:, None]
                    & (0 <= input_width_offset)[:, None]
                    & (input_width_offset < input_width)[:, None]
                )

                curr_input = tl.load(curr_input_pointer, mask=input_mask)
                accum += tl.dot(curr_input, curr_out_grad, allow_tf32=False)

    weight_mask = (
        (ci_point_value < input_c)[:, None]
        & (output_c_offset < out_c)[None, :]
        & (weight_height_point_value < weight_height)[:, None]
        & (weight_width_point_value < weight_width)[:, None]
    )
    tl.store(weight_pointer, accum, weight_mask)


# ---------------------------------------------------------------------------
# 7. Forward Path Launchers
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _Conv2dSpec:
    in_n: int
    weight_c: int
    in_h: int
    in_w: int
    out_c: int
    out_per_group_c: int
    out_h: int
    out_w: int
    out_hw: int
    kh: int
    kw: int
    stride_h: int
    stride_w: int
    pad_h: int
    pad_w: int
    dil_h: int
    dil_w: int
    groups: int
    per_image: bool


def _launch_winograd1d_nchw(input, weight, bias, output, s: _Conv2dSpec):
    u_packed, _, _, ci_tile, co_tile = _pack_weight_winograd1d_h_cached(
        weight, s.groups
    )
    th_total = (s.out_h + 1) // 2
    grid = lambda META: (
        s.in_n * th_total * triton.cdiv(s.out_w, META["BLOCK_W"]),
        triton.cdiv(s.out_per_group_c, META["BLOCK_CO"]),
        s.groups,
    )
    with _disable_aabs():
        conv2d_winograd1d_h_nchw_kernel[grid](
            input,
            u_packed,
            output,
            bias,
            s.in_n,
            s.in_h,
            s.in_w,
            s.out_c,
            s.out_h,
            s.out_w,
            th_total,
            *input.stride(),
            u_packed.stride(0),
            u_packed.stride(1),
            u_packed.stride(2),
            u_packed.stride(3),
            output.stride(0),
            output.stride(1),
            s.weight_c,
            s.kw,
            s.pad_h,
            s.pad_w,
            groups=s.groups,
            HAS_BIAS=bias is not None,
            DTYPE_BYTES=input.element_size(),
            PACKED_CI_TILE=ci_tile,
            PACKED_CO_TILE=co_tile,
        )


def _launch_nchw_direct(input, weight, bias, output, s: _Conv2dSpec):
    packed, w_strides, w_group_stride, ci_tile, co_tile = _pack_weight_co_ci_cached(
        weight, s.groups
    )
    grid = lambda META: (
        s.in_n * triton.cdiv(s.out_hw, META["BLOCK_NI_HO_WO"]),
        triton.cdiv(s.out_per_group_c, META["BLOCK_CO"]),
        s.groups,
    )
    with _disable_aabs():
        conv2d_forward_nchw_direct_kernel[grid](
            input,
            packed,
            output,
            bias,
            s.in_n,
            s.in_h,
            s.in_w,
            s.out_c,
            s.out_h,
            s.out_w,
            *input.stride(),
            *w_strides,
            w_group_stride,
            output.stride(0),
            output.stride(1),
            s.weight_c,
            s.kh,
            s.kw,
            s.stride_h,
            s.stride_w,
            s.pad_h,
            s.pad_w,
            s.dil_h,
            s.dil_w,
            groups=s.groups,
            HAS_BIAS=bias is not None,
            PER_IMAGE=True,
            DTYPE_BYTES=input.element_size(),
            PACKED_CI_TILE=ci_tile,
            PACKED_CO_TILE=co_tile,
        )


def _try_launch_tle_sme(tle_mode, input, weight, bias, output, s: _Conv2dSpec) -> bool:
    """Attempt TLE-Struct SME G2S NHWC launch with zero-waste cached probe.

    Checks cached probe outcome BEFORE calling ``to_channels_last_padded`` so
    a failed probe never wastes GPU layout conversion work on fallback.
    Also tries ``USE_TCU_SMEM=True`` first, and falls back to ``USE_TCU_SMEM=False``
    if the installed FlagTree build rejects ``nv_mma_shared_layout=True``.
    """
    kernel = _TLE_SME_KERNELS.get(input.dtype)
    if kernel is None:
        return False

    k_row = s.kw * s.weight_c
    k_align = 32 if (k_row % 32 == 0 and k_row < 64) else 64
    k_row_pad = _round_up(k_row, k_align)
    co_align = max(32, 64 // weight.element_size())
    co_pad = _round_up(s.out_c, co_align)

    base_probe = (
        "sme",
        input.device,
        input.dtype,
        s.weight_c,
        s.out_c,
        s.out_w,
        k_row_pad,
        co_pad,
        bias is not None,
    )
    key_tcu = base_probe + (True,)
    key_std = base_probe + (False,)

    if key_tcu in _TLE_PROBES and _TLE_PROBES[key_tcu] is not None:
        if key_std in _TLE_PROBES and _TLE_PROBES[key_std] is not None:
            if tle_mode == "1":
                raise RuntimeError(
                    f"conv2d TLE (sme) failed: tcu={_TLE_PROBES[key_tcu]} | std={_TLE_PROBES[key_std]}"
                )
            return False

    packed, _, k_row_pad, co_pad = _pack_weight_tle_sme_cached(weight)
    max_bw = 128 if s.out_w >= 65 else (64 if s.out_w >= 33 else 32)
    padded_ow = _round_up(s.out_w, max_bw)
    min_pw = (padded_ow - 1) * s.stride_w + triton.cdiv(k_row_pad, s.weight_c)
    if min_pw % 2 != 0:
        min_pw += 1

    k_input = to_channels_last_padded(input, s.pad_h, s.pad_w, min_padded_w=min_pw)
    stride_a = s.stride_w * s.weight_c
    args = (
        k_input,
        packed,
        output,
        bias,
        k_input.stride(0),
        k_input.stride(2),
        stride_a,
        co_pad,
        output.stride(0),
        output.stride(1),
    )
    kw_base = dict(
        IN_N=s.in_n,
        IN_C=s.weight_c,
        OUT_C=s.out_c,
        OUT_H=s.out_h,
        OUT_W=s.out_w,
        KH=s.kh,
        KW=s.kw,
        S_H=s.stride_h,
        S_W=s.stride_w,
        D_H=s.dil_h,
        K_ROW_PAD=k_row_pad,
        CO_PAD=co_pad,
        MAX_BW=max_bw,
        HAS_BIAS=bias is not None,
        DTYPE_BYTES=input.element_size(),
        DECLARE_STRIDE=_HAS_TLE_ILUVATAR_COPY,
    )
    probe_grid = (
        s.in_n * s.out_h * triton.cdiv(s.out_w, 32),
        triton.cdiv(s.out_c, 32),
    )

    use_tcu_smem = None
    for candidate_tcu, pkey in ((True, key_tcu), (False, key_std)):
        probe_mode = "auto" if candidate_tcu else tle_mode
        if _can_use_tle_sme_cached(
            probe_mode,
            pkey,
            lambda _tcu=candidate_tcu: _probe_tle_kernel_quiet(
                kernel,
                probe_grid,
                args,
                dict(
                    kw_base,
                    USE_TCU_SMEM=_tcu,
                    BLOCK_W=32,
                    BLOCK_CO=32,
                    BLOCK_K=32,
                    num_warps=4,
                    num_stages=2,
                ),
            ),
        ):
            use_tcu_smem = candidate_tcu
            break

    if use_tcu_smem is None:
        return False

    grid = lambda META: (
        s.in_n * s.out_h * triton.cdiv(s.out_w, META["BLOCK_W"]),
        triton.cdiv(s.out_c, META["BLOCK_CO"]),
    )
    with _disable_aabs():
        kernel[grid](*args, **kw_base, USE_TCU_SMEM=use_tcu_smem)
    return True


def _launch_nhwc_dual_row(input, weight, bias, output, s: _Conv2dSpec):
    k_input = _prepare_nhwc_input(
        input, s.pad_h, s.pad_w, s.weight_c, strict_strides=False
    )
    packed, w_strides, co_group, ci_tile, co_tile = _pack_weight_cached(
        weight, s.groups
    )
    pair_hw = ((s.out_h + 1) // 2) * s.out_w
    grid = lambda META: (
        s.in_n * triton.cdiv(pair_hw, META["BLOCK_M"]),
        triton.cdiv(s.out_per_group_c, META["BLOCK_CO"]),
        s.groups,
    )
    with _disable_aabs():
        conv2d_forward_nhwc_dual_row_kernel[grid](
            k_input,
            packed,
            output,
            bias,
            s.in_n,
            k_input.shape[2],
            k_input.shape[3],
            s.out_c,
            s.out_h,
            s.out_w,
            pair_hw,
            *k_input.stride(),
            *w_strides,
            co_group,
            output.stride(0),
            output.stride(1),
            s.weight_c,
            s.kh,
            s.kw,
            s.stride_w,
            s.dil_w,
            groups=s.groups,
            HAS_BIAS=bias is not None,
            DTYPE_BYTES=input.element_size(),
            PACKED_CI_TILE=ci_tile,
            PACKED_CO_TILE=co_tile,
        )


def _launch_nhwc_dual_row_kmerged(input, weight, bias, output, s: _Conv2dSpec):
    k_input = _prepare_nhwc_input(
        input, s.pad_h, s.pad_w, s.weight_c, strict_strides=True
    )
    packed, k_row, k_row_pad, co_pad, co_tile = _pack_weight_kmerged_cached(weight)
    pair_hw = ((s.out_h + 1) // 2) * s.out_w
    grid = lambda META: (
        s.in_n * triton.cdiv(pair_hw, META["BLOCK_M"]),
        triton.cdiv(s.out_c, META["BLOCK_CO"]),
    )
    with _disable_aabs():
        conv2d_forward_nhwc_dual_row_kmerged_kernel[grid](
            k_input,
            packed,
            output,
            bias,
            s.in_n,
            s.out_c,
            s.out_h,
            s.out_w,
            pair_hw,
            k_input.stride(0),
            k_input.stride(2),
            output.stride(0),
            output.stride(1),
            s.weight_c,
            s.kh,
            k_row,
            k_row_pad,
            co_pad,
            co_tile,
            s.stride_w,
            HAS_BIAS=bias is not None,
            DTYPE_BYTES=input.element_size(),
        )


def _launch_nhwc_kmerged(input, weight, bias, output, s: _Conv2dSpec):
    k_input = _prepare_nhwc_input(
        input, s.pad_h, s.pad_w, s.weight_c, strict_strides=True
    )
    packed, k_row, k_row_pad, co_pad, co_tile = _pack_weight_kmerged_cached(weight)
    grid = lambda META: (
        s.in_n * triton.cdiv(s.out_hw, META["BLOCK_M"]),
        triton.cdiv(s.out_c, META["BLOCK_CO"]),
    )
    with _disable_aabs():
        conv2d_forward_nhwc_kmerged_kernel[grid](
            k_input,
            packed,
            output,
            bias,
            s.in_n,
            s.out_c,
            s.out_h,
            s.out_w,
            k_input.stride(0),
            k_input.stride(2),
            output.stride(0),
            output.stride(1),
            s.weight_c,
            s.kh,
            k_row,
            k_row_pad,
            co_pad,
            co_tile,
            s.stride_h,
            s.stride_w,
            s.dil_h,
            HAS_BIAS=bias is not None,
            DTYPE_BYTES=input.element_size(),
        )


def _launch_nhwc_general(input, weight, bias, output, s: _Conv2dSpec):
    k_input = input
    k_in_h, k_in_w = s.in_h, s.in_w
    k_pad_h, k_pad_w = s.pad_h, s.pad_w
    if _want_channels_last(input, s.kh, s.kw):
        k_input = _prepare_nhwc_input(
            input, s.pad_h, s.pad_w, s.weight_c, strict_strides=False
        )
        if s.pad_h or s.pad_w:
            k_in_h, k_in_w = k_input.shape[2], k_input.shape[3]
            k_pad_h = k_pad_w = 0

    packed, w_strides, co_group, ci_tile, co_tile = _pack_weight_cached(
        weight, s.groups
    )
    if s.per_image:
        grid = lambda META: (
            s.in_n * triton.cdiv(s.out_hw, META["BLOCK_NI_HO_WO"]),
            triton.cdiv(s.out_per_group_c, META["BLOCK_CO"]),
            s.groups,
        )
    else:
        grid = lambda META: (
            triton.cdiv(s.in_n * s.out_hw, META["BLOCK_NI_HO_WO"]),
            triton.cdiv(s.out_per_group_c, META["BLOCK_CO"]),
            s.groups,
        )
    with _disable_aabs():
        conv2d_forward_kernel[grid](
            k_input,
            packed,
            output,
            bias,
            s.in_n,
            k_in_h,
            k_in_w,
            s.out_c,
            s.out_h,
            s.out_w,
            *k_input.stride(),
            *w_strides,
            co_group,
            *output.stride(),
            s.weight_c,
            s.kh,
            s.kw,
            s.stride_h,
            s.stride_w,
            k_pad_h,
            k_pad_w,
            s.dil_h,
            s.dil_w,
            groups=s.groups,
            HAS_BIAS=bias is not None,
            LAYOUT=_LAYOUT_W,
            PER_IMAGE=s.per_image,
            DTYPE_BYTES=input.element_size(),
            PACKED_CI_TILE=ci_tile,
            PACKED_CO_TILE=co_tile,
        )


# ---------------------------------------------------------------------------
# 8. Autograd Function & Public Entry Point
# ---------------------------------------------------------------------------
class Conv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
        logger.debug("GEMS CONV2D")
        assert weight.ndim == 4, f"Weights must be 4D, received shape {weight.shape}"
        assert (
            bias is None or bias.ndim == 1
        ), f"Bias must be 1D, received shape {bias.shape}"
        assert (
            input.shape[1] == groups * weight.shape[1]
        ), f"Incompatible input ({input.shape}) and weights ({weight.shape}) shape with {groups} groups"
        assert (
            bias is None or weight.shape[0] == bias.shape[0]
        ), f"Incompatible weights ({weight.shape}) and bias ({bias.shape}) shape"

        sh, sw = stride if isinstance(stride, (list, tuple)) else (stride, stride)
        ph, pw = padding if isinstance(padding, (list, tuple)) else (padding, padding)
        dh, dw = (
            dilation if isinstance(dilation, (list, tuple)) else (dilation, dilation)
        )
        in_n, _, in_h, in_w = input.shape
        out_c, weight_c, kh, kw = weight.shape
        out_h = conv2d_output_size(in_h, kh, sh, ph, dh)
        out_w = conv2d_output_size(in_w, kw, sw, pw, dw)
        out_hw = out_h * out_w
        out_per_group_c = out_c // groups
        spec = _Conv2dSpec(
            in_n=in_n,
            weight_c=weight_c,
            in_h=in_h,
            in_w=in_w,
            out_c=out_c,
            out_per_group_c=out_per_group_c,
            out_h=out_h,
            out_w=out_w,
            out_hw=out_hw,
            kh=kh,
            kw=kw,
            stride_h=sh,
            stride_w=sw,
            pad_h=ph,
            pad_w=pw,
            dil_h=dh,
            dil_w=dw,
            groups=groups,
            per_image=out_hw >= 64,
        )
        output = torch.empty(
            (in_n, out_c, out_h, out_w), device=input.device, dtype=input.dtype
        )

        tle_mode = _get_tle_mode()
        is_float_low = input.dtype in (torch.float16, torch.bfloat16)
        is_supported_fp = is_float_low or input.dtype == torch.float32

        winograd1d_eligible = (
            is_supported_fp
            and input.stride(3) == 1
            and kh == 3
            and kw == 3
            and sh == 1
            and sw == 1
            and dh == 1
            and dw == 1
            and out_h >= 32
            and out_w >= 32
            and weight_c >= 16
            and out_per_group_c >= 16
            and in_n * out_hw >= 65536
        )
        nchw_direct_eligible = (
            is_supported_fp
            and input.stride(3) == 1
            and sw == 1
            and kh * kw <= 9
            and spec.per_image
            and in_n * out_hw >= 1024
        )
        dual_row_eligible = (
            is_float_low
            and sh == 2
            and dh == 1
            and kh >= 3
            and out_h >= 16
            and out_hw >= 1024
        )
        dual_row_kmerged_eligible = (
            input.dtype == torch.float32
            and groups == 1
            and sh == 2
            and dh == 1
            and dw == 1
            and kh >= 3
            and kw >= 3
            and kw * weight_c >= 32
            and out_h >= 16
            and out_hw >= 1024
        )
        kmerged_eligible = (
            is_supported_fp
            and groups == 1
            and dw == 1
            and kw >= 4
            and kw * weight_c >= 32
            and spec.per_image
            and out_hw <= 2048
            and (sw > 1 or input.dtype == torch.float32)
        )

        # Hardware SME (llvm.bi.sme.load.16x1b64) requires the row byte stride
        # (stride_width * weight_c * element_size) to be a multiple of 64 bytes.
        tle_sme_hw_ok = (
            _HAS_TLE_SME
            and groups == 1
            and dw == 1
            and input.dtype in _TLE_SME_KERNELS
            and out_w >= 24
            and kw * weight_c >= 32
            and out_c >= 16
            and (sw * weight_c * input.element_size()) % 64 == 0
        )
        if tle_mode == "auto":
            tle_sme_eligible = (
                tle_sme_hw_ok
                and input.dtype == torch.float32
                and sw == 1
                and kw >= 4
                and (kw * weight_c) % 64 == 0
                and out_w <= 64
            )
        else:
            tle_sme_eligible = tle_sme_hw_ok and tle_mode in ("sme", "sme_only", "1")

        launched = False
        sme_attempted = False
        if tle_mode == "sme_only" and tle_sme_eligible:
            sme_attempted = True
            launched = _try_launch_tle_sme(tle_mode, input, weight, bias, output, spec)

        if not launched and winograd1d_eligible:
            _launch_winograd1d_nchw(input, weight, bias, output, spec)
            launched = True
        elif not launched and nchw_direct_eligible:
            _launch_nchw_direct(input, weight, bias, output, spec)
            launched = True

        if not launched and not sme_attempted and tle_sme_eligible:
            launched = _try_launch_tle_sme(tle_mode, input, weight, bias, output, spec)

        if not launched and dual_row_eligible:
            _launch_nhwc_dual_row(input, weight, bias, output, spec)
            launched = True
        elif not launched and dual_row_kmerged_eligible:
            _launch_nhwc_dual_row_kmerged(input, weight, bias, output, spec)
            launched = True
        elif not launched and kmerged_eligible:
            _launch_nhwc_kmerged(input, weight, bias, output, spec)
            launched = True

        if not launched:
            _launch_nhwc_general(input, weight, bias, output, spec)

        ctx.save_for_backward(weight, input, bias)
        ctx.stride = (sh, sw)
        ctx.padding = (ph, pw)
        ctx.dilation = (dh, dw)
        ctx.weight_info = (out_per_group_c, weight_c, kh, kw)
        ctx.input_info = (in_n, in_h, in_w)
        ctx.out_info = (out_h, out_w)
        ctx.device = input.device
        ctx.groups = groups
        return output

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS CONV2D VJP")
        weight, input, bias = ctx.saved_tensors
        out_c, weight_c, weight_height, weight_width = ctx.weight_info
        in_n, input_height, input_width = ctx.input_info
        out_height, out_width = ctx.out_info

        device = ctx.device
        groups = ctx.groups

        stride_height, stride_width = ctx.stride
        dilation_height, dilation_width = ctx.dilation
        padding_height, padding_width = ctx.padding

        revert_padding_height = dilation_height * (weight_height - 1) - padding_height
        revert_padding_width = dilation_width * (weight_width - 1) - padding_width
        revert_weight = weight.clone()
        revert_weight = torch.flip(revert_weight, dims=[2, 3]).contiguous()

        if groups != 1:
            revert_weight = revert_weight.reshape(
                groups, out_c, weight_c, weight_height, weight_width
            )
            revert_weight = revert_weight.transpose(1, 2)
            revert_weight = revert_weight.reshape(
                groups * weight_c, out_c, weight_height, weight_width
            ).contiguous()
        else:
            revert_weight = revert_weight.transpose(0, 1).contiguous()

        new_out_height = out_grad.shape[2] + (stride_height - 1) * (
            out_grad.shape[2] - 1
        )
        new_out_width = out_grad.shape[3] + (stride_width - 1) * (out_grad.shape[3] - 1)

        if stride_height > 1 or stride_width > 1:
            new_out = torch.zeros(
                out_grad.shape[0],
                out_grad.shape[1],
                new_out_height,
                new_out_width,
                device=device,
                dtype=out_grad.dtype,
            )
            new_out[:, :, ::stride_height, ::stride_width] = out_grad
        else:
            new_out = out_grad

        input_back = torch.zeros(
            in_n,
            weight_c * groups,
            input_height,
            input_width,
            dtype=torch.float32,
            device=device,
        )

        grid = lambda META: (
            triton.cdiv(
                out_grad.shape[0] * input_height * input_width, META["BLOCK_NI_HO_WO"]
            ),
            triton.cdiv(int(weight_c), META["BLOCK_CO"]),
            groups,
        )

        _MIN_DOT_K = 16
        bwd_weight_c = out_c
        if bwd_weight_c < _MIN_DOT_K:
            pad_c = _MIN_DOT_K - bwd_weight_c
            revert_weight = gems_pad(revert_weight, (0, 0, 0, 0, 0, pad_c))
            if groups == 1:
                new_out = gems_pad(new_out, (0, 0, 0, 0, 0, pad_c))
            else:
                N_bwd, C_bwd, H_bwd, W_bwd = new_out.shape
                new_out = new_out.reshape(N_bwd, groups, out_c, H_bwd, W_bwd)
                new_out = gems_pad(new_out, (0, 0, 0, 0, 0, pad_c))
                new_out = new_out.reshape(N_bwd, groups * (out_c + pad_c), H_bwd, W_bwd)
            bwd_weight_c = bwd_weight_c + pad_c

        with _disable_aabs():
            conv2d_forward_kernel[grid](
                new_out,
                revert_weight,
                input_back,
                None,
                out_grad.shape[0],
                new_out_height,
                new_out_width,
                groups * weight_c,
                input_height,
                input_width,
                *new_out.stride(),
                *revert_weight.stride(),
                revert_weight.stride()[0] * weight_c,
                *input_back.stride(),
                bwd_weight_c,
                weight_height,
                weight_width,
                1,
                1,
                revert_padding_height,
                revert_padding_width,
                dilation_height,
                dilation_width,
                groups=groups,
                HAS_BIAS=False,
                LAYOUT=_LAYOUT_NCHW,
                PER_IMAGE=False,
                DTYPE_BYTES=new_out.element_size(),
                PACKED_CI_TILE=0,
                PACKED_CO_TILE=0,
            )

        weight_back = torch.zeros(
            out_c * groups,
            weight_c,
            weight_height,
            weight_width,
            dtype=weight.dtype,
            device=device,
        )

        grid_weight = lambda meta: (
            triton.cdiv(
                weight_c * weight_height * weight_width, meta["BLOCK_CI_HK_WK"]
            ),
            groups,
            triton.cdiv(out_c, meta["BLOCK_CO"]),
        )
        conv2d_backward_kernel_weight[grid_weight](
            input,
            out_grad,
            weight_back,
            *input.stride(),
            *weight.stride(),
            *out_grad.stride(),
            input_height,
            input_width,
            weight_height,
            weight_width,
            weight_c,
            in_n,
            stride_height,
            stride_width,
            out_height,
            out_width,
            out_c,
            padding_height,
            padding_width,
            dilation_height,
            dilation_width,
        )
        if bias is not None:
            bias_grad = out_grad.sum(dim=(0, 2, 3))
        else:
            bias_grad = None
        return (
            input_back.to(input.dtype),
            weight_back,
            bias_grad,
            None,
            None,
            None,
            None,
        )


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_ILUVATAR CONV2D")
    if isinstance(padding, str):
        if padding == "same":
            assert stride == 1, (
                "Doesn't support any stride values other than 1 "
                f"in padding = 'same' mode, received stride value {stride}"
            )
            ih = input.shape[-2]
            iw = input.shape[-1]
            kernel_size_h = weight.shape[-2]
            kernel_size_w = weight.shape[-1]
            padding_h = int(
                math.ceil(
                    (stride * (ih - 1) + 1 + dilation * (kernel_size_h - 1) - ih) / 2
                )
            )
            padding_w = int(
                math.ceil(
                    (stride * (iw - 1) + 1 + dilation * (kernel_size_w - 1) - iw) / 2
                )
            )
            oh = int(
                (ih + 2 * padding_h - dilation * (kernel_size_h - 1) - 1) / stride + 1
            )
            ow = int(
                (iw + 2 * padding_w - dilation * (kernel_size_w - 1) - 1) / stride + 1
            )
            padding = (padding_h, padding_w)
            return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)[
                ..., (oh - ih) :, (ow - iw) :
            ]
        elif padding == "valid":
            return Conv2d.apply(input, weight, bias, stride, 0, dilation, groups)
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only 'valid'/'same' are allowed."
            )
    else:
        return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)
