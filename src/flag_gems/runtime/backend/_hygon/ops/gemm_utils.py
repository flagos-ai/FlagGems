# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import cache
from inspect import Parameter
from math import inf

import torch
from triton.compiler.errors import CompilationError
from triton.runtime import errors

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.libentry import major_version, minor_version

logger = logging.getLogger(__name__)
# Leave room for a complete padded tile in signed i32 coordinate arithmetic.
I32_GEMM_COORD_LIMIT = 1 << 30
_CANDIDATE_FAILURES = (
    CompilationError,
    errors.OutOfResources,
) + tuple(
    getattr(errors, name)
    for name in ("BackendCompilerError", "HSACOError")
    if hasattr(errors, name)
)


_CURRENT_DEVICE = nullcontext()


def gemm_device_context(device):
    """LibEntry uses the current stream and device even for a tensor argument."""
    if device.index == torch_device_fn.current_device():
        return _CURRENT_DEVICE
    return torch_device_fn.device(device)


# LibEntry forwards the full JIT signature to compiled launchers on this ABI.
HAS_FULL_LAUNCH_ARGUMENTS = (3, 3) <= (major_version, minor_version) <= (3, 9)


def bind_gemm_launch(entry, kernel, grid, args, options, meta, dynamic_args):
    """Bind only scalars, leaving tensor addresses and stream selection dynamic."""
    constants = args[dynamic_args:]
    constants += tuple(
        options.get(param.name, meta.get(param.name, param.default))
        for param in entry.jit_function.params[len(args) :]
    )
    if any(value is Parameter.empty for value in constants):
        return None
    return kernel[(grid + (1, 1))[:3]], constants


def gemm_storage_is_wide(tensor):
    # Match FlagTree HCU's signed 32-bit byte-range specialization. Using
    # storage size also accounts for strided views and nonzero storage offsets.
    return tensor.untyped_storage().nbytes() >= 2**31


def gemm_has_wide_storage(*tensors):
    return any(map(gemm_storage_is_wide, tensors))


def gemm_tuning_key(tuner):
    return (
        tuner.config_table_name,
        tuner._flagtune_mode,
        tuple(tuner._benchmark_protocol),
    )


@dataclass(frozen=True)
class GemmChoice:
    index: int
    candidates: tuple = ()
    cacheable: bool = field(default=True, kw_only=True)


class GemmChoiceCache:
    """Bounded process-local winners for one GEMM family."""

    def __init__(self, maxsize=8192):
        self._choices = {}
        self._maxsize = maxsize
        # A LibTuner instance mutates launch arguments and hooks during tuning.
        # Serialize cold calls within each family. Warm hits never take the lock.
        self._lock = threading.RLock()

    def __len__(self):
        return len(self._choices)

    def get(self, key):
        return self._choices.get(key)

    def get_or_measure(self, key, measure, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            return None
        with self._lock:
            choice = self.get(key)
            if choice is None:
                choice = measure(*args, **kwargs)
                if choice is not None and choice.cacheable:
                    if len(self._choices) >= self._maxsize:
                        del self._choices[next(iter(self._choices))]
                    self._choices[key] = choice
            return choice

    def fallback(self, key, expected):
        with self._lock:
            if self.get(key) is expected:
                self._choices[key] = replace(expected, index=0)

    def launch_candidate(self, key, expected, call, *args, **kwargs):
        result, _ = try_gemm_candidate(call, *args, **kwargs)
        if result is GemmCandidateResult.UNAVAILABLE:
            self.fallback(key, expected)
        return result is GemmCandidateResult.SUCCESS

    def remember(self, key, choice):
        with self._lock:
            if len(self._choices) >= self._maxsize:
                del self._choices[next(iter(self._choices))]
            self._choices[key] = choice

    def clear(self):
        with self._lock:
            self._choices.clear()


def supports_hcu_features(features):
    """Check behavior contracts without depending on internal tuning flags."""
    try:
        from triton.backends.hcu.compiler import HIPBackend

        query = getattr(HIPBackend, "get_codegen_capabilities", None)
        return callable(query) and set(features).issubset(query())
    except (ImportError, AttributeError):
        return False


def supports_hcu_tle(*primitives):
    """Use the compiler's primitive declarations when it provides a whitelist."""
    try:
        from triton.experimental import tle
    except ImportError:
        return False
    is_supported = getattr(tle, "is_tle_supported", None)
    if callable(is_supported):
        return is_supported(primitives)
    legacy_is_supported = getattr(tle, "is_primitive_supported", None)
    if callable(legacy_is_supported):
        return all(legacy_is_supported("hcu", name) for name in primitives)
    # Compilers older than the whitelist gate use the frontend attributes.
    return True


def supports_hcu_options(options):
    try:
        from triton.backends.hcu.compiler import HIPOptions
    except ImportError:
        return False
    return all(name in HIPOptions.__dataclass_fields__ for name in options)


class GemmCandidateResult(Enum):
    SUCCESS = auto()
    UNAVAILABLE = auto()
    OUT_OF_MEMORY = auto()


def try_gemm_candidate(call, *args, **kwargs):
    """Classify candidate failures while propagating unexpected device errors."""
    try:
        return GemmCandidateResult.SUCCESS, call(*args, **kwargs)
    except torch.OutOfMemoryError as error:
        logger.debug("Hygon GEMM candidate ran out of memory: %s", error)
        return GemmCandidateResult.OUT_OF_MEMORY, None
    except _CANDIDATE_FAILURES as error:
        logger.debug("Hygon GEMM candidate unavailable: %s", error)
    except RuntimeError as error:
        if str(error) != "PassManager::run failed":
            raise
        logger.debug("Hygon GEMM candidate compilation failed: %s", error)
    return GemmCandidateResult.UNAVAILABLE, None


def gemm_replay_benchmarker(warmup_ms, measurement_ms, n_retries):
    from triton.flagtune.runtime.benchmark_protocol import resolve_benchmarker

    return resolve_benchmarker(
        "replay",
        warmup_ms=warmup_ms,
        measurement_ms=measurement_ms,
        n_retries=n_retries,
    ).benchmark


def benchmark_gemm_candidate(bench, call, *, optional):
    if optional:
        result, elapsed = try_gemm_candidate(bench, call, quantiles=(0.5,))
        return (
            float(elapsed) if result is GemmCandidateResult.SUCCESS else inf,
            result is not GemmCandidateResult.OUT_OF_MEMORY,
        )
    return float(bench(call, quantiles=(0.5,))), True


@cache
def _capture_entry(kernel):
    return libentry()(kernel)


def capture_gemm_fallback(entry, args, kwargs):
    """Capture a cold key using a fixed Default config outside the tune caches."""
    if not torch.cuda.is_current_stream_capturing():
        return None

    tuner = entry.fn
    named = dict(zip(tuner.arg_names, args))
    named.update(
        (key, value) for key, value in kwargs.items() if key in tuner.arg_names
    )
    if tuner._run_mode == "normal" and tuner.get_key(named) in tuner.cache:
        return None

    configs = [
        c for c in tuner._flagtune_default_configs if not c.kwargs.get("ASYNC_LOAD")
    ]
    if tuner.early_config_prune is not None:
        configs = tuner.early_config_prune(configs, named)
    # The Hygon GEMM Default fallbacks do not require a per-config pre-hook.
    config = configs[0]
    options = config.all_kwargs()
    kernel, meta = _capture_entry(entry.jit_function).run(*args, **kwargs, **options)
    return kernel, {**meta, **options}
