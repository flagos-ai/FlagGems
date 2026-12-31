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

from __future__ import annotations

import collections
import copy
import hashlib
import importlib
import inspect
import logging
import math
import os
import sys
import threading
import time
import weakref
from abc import abstractmethod
from collections import OrderedDict
from contextlib import contextmanager
from enum import Enum
from functools import cached_property, partial
from itertools import starmap
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    Union,
    overload,
)

import triton

try:
    # OutOfResources is a TritonError, NOT a RuntimeError, so it is not caught by
    # a bare `except RuntimeError` during config benchmarking. Catch it too so an
    # over-large config (e.g. one exceeding the LDS/shared-memory limit) is
    # pruned instead of crashing the whole tuning run.
    from triton.runtime.errors import OutOfResources as _TritonOutOfResources
except Exception:  # pragma: no cover - older/newer triton layouts
    _TritonOutOfResources = ()

try:
    # A backend compiler can reject a config for a reason that is neither
    # RuntimeError nor OutOfResources: FlagTree ascend raises
    # MLIRCompilationError (a bare TritonError) when a tile's fp32 accumulator
    # exceeds the AI-core UB, bishengir's "cc overflow". Such a config has to
    # be a non-candidate too, or the failure escapes tuning and aborts the
    # whole operator call.
    from triton.errors import TritonError as _TritonError
except Exception:  # pragma: no cover - older/newer triton layouts
    _TritonError = RuntimeError

try:
    import triton.flagtune  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "triton.flagtune":
        raise
    _HAS_FLAGTREE_FLAGTUNE = False
    from flag_gems.flagtune.offline.runtime.benchmark_protocol import (
        BenchmarkMode,
        BenchmarkProtocol,
        resolve_benchmarker,
    )
else:
    _HAS_FLAGTREE_FLAGTUNE = True
    from triton.flagtune.runtime.benchmark_protocol import (
        BenchmarkMode,
        BenchmarkProtocol,
        resolve_benchmarker,
    )

# FlagTree's auto-adjust-block-size knob exists only on Triton builds that
# carry it; stock Triton exposes triton.knobs but without this attribute.
try:
    _HAS_FLAGTREE_AABS = hasattr(triton.knobs.autotuning, "adjust_block_size")
except AttributeError:
    _HAS_FLAGTREE_AABS = False

from flag_gems import runtime
from flag_gems.flagtune.inference import cost_model
from flag_gems.runtime import device, torch_device_fn
from flag_gems.runtime.backend import _state
from flag_gems.utils.code_cache import config_cache_dir
from flag_gems.utils.models import PersistantModel, SQLPersistantModel

logger = logging.getLogger(__name__)

_PROCESS_INIT_LOCK = threading.Lock()
_ASCEND_FIRST_RUN_LOCK = threading.RLock()


def _reset_process_init_lock():
    global _PROCESS_INIT_LOCK, _ASCEND_FIRST_RUN_LOCK
    # The parent may have forked while a different thread owned this lock.
    _PROCESS_INIT_LOCK = threading.Lock()
    _ASCEND_FIRST_RUN_LOCK = threading.RLock()


def _new_entry_lock():
    # Ascend first-run compiler state is shared across entries in one process.
    if device.vendor_name == "ascend":
        return _ASCEND_FIRST_RUN_LOCK
    return threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_process_init_lock)


DEVICE_COUNT = runtime.device.device_count

version = triton.__version__.split(".")
major_version, minor_version = eval(version[0]), eval(version[1])


def _supports_flagtune_cost_model(tuner: Any) -> bool:
    """Return whether one tuner can use the installed FlagTree Cost Model."""
    return (
        _HAS_FLAGTREE_FLAGTUNE
        and getattr(tuner, "_flagtune_op_id", None) is not None
        and getattr(tuner, "_flagtune_variant", None) is not None
    )


class LibTunerRunMode(str, Enum):
    """Control one scoped :class:`LibTuner.run` config-selection pass."""

    NORMAL = "normal"
    FORCE_POLICY = "force_policy"
    EXHAUSTIVE_COLLECTION = "exhaustive_collection"


if major_version == 2:

    def all_kwargs(self):
        return {
            **self.kwargs,
            **{
                k: getattr(self, k)
                for k in (
                    "num_warps",
                    "num_ctas",
                    "num_stages",
                    "num_buffers_warp_spec",
                    "num_consumer_groups",
                    "reg_dec_producer",
                    "reg_inc_consumer",
                    "maxnreg",
                )
                if hasattr(self, k)
            },
        }

    setattr(triton.Config, "all_kwargs", all_kwargs)

FLAGGEMS_DB_URL = os.getenv("FLAGGEMS_DB_URL", None)
BENCHMARK_CACHE_SCHEMA_VERSION = 2
DEFAULT_BENCHMARK_WARMUP_MS = 25
DEFAULT_BENCHMARK_REP_MS = 100
DEFAULT_BENCHMARK_RETRIES = 10
DEFAULT_REPLAY_SCREEN_RETRIES = 3


def _infer_tensor_dtypes(values: Iterable[Any]) -> Tuple[Any, ...]:
    """Return dtypes of tensor kernel arguments in their argument order.

    Only actual ``torch.Tensor`` instances and Triton ``TensorDescriptor``
    instances backed by a tensor contribute a dtype.  This deliberately avoids
    treating an arbitrary object with a ``dtype`` attribute as a tensor.  TMA
    descriptors expose their dtype through ``descriptor.base.dtype``.  The
    result is shared by FlagTune identity, LibEntry dispatch keys, and
    LibTuner's persistent cache keys.
    """
    try:
        import torch
    except ImportError:
        return ()

    try:
        from triton.tools.tensor_descriptor import TensorDescriptor
    except ImportError:
        TensorDescriptor = ()

    dtypes = []
    for value in values:
        if isinstance(value, torch.Tensor):
            dtypes.append(value.dtype)
        elif isinstance(value, TensorDescriptor) and isinstance(
            value.base, torch.Tensor
        ):
            dtypes.append(value.base.dtype)
    return tuple(dtypes)


_TENSOR_DESCRIPTOR_TYPE = None  # None = unresolved; False = unavailable; else the class


def _descriptor_cache_key(arg):
    """Normalize descriptors for both positional and keyword dispatch keys.

    Per-call cost matters: this runs once per kernel argument per launch, and a
    function-local `import` here measured ~1.1 us per call on this machine
    (~95% of the whole helper, cascading to ~16 us/launch on small-shape ops).
    Resolve the descriptor type once instead; the common path is then a single
    isinstance check. Include the base dtype because Triton specializes on it.
    """
    global _TENSOR_DESCRIPTOR_TYPE
    descriptor_type = _TENSOR_DESCRIPTOR_TYPE
    if descriptor_type is None:
        try:
            from triton.tools.tensor_descriptor import TensorDescriptor
        except ImportError:
            descriptor_type = False
        else:
            descriptor_type = TensorDescriptor
        _TENSOR_DESCRIPTOR_TYPE = descriptor_type
    if descriptor_type is False or not isinstance(arg, descriptor_type):
        return arg
    return (
        "TensorDescriptor",
        arg.base.dtype,
        tuple(arg.shape),
        tuple(arg.strides),
        tuple(arg.block_shape),
        getattr(arg, "padding", None),
    )


_RELEASED_BENCHMARK_ARG = object()
_TORCH_TENSOR_TYPE: Any = None


def _torch_tensor_type():
    """Resolve ``torch.Tensor`` once; ``None`` until torch is imported."""
    global _TORCH_TENSOR_TYPE
    if _TORCH_TENSOR_TYPE is None:
        torch = sys.modules.get("torch")
        if torch is None:
            return None
        _TORCH_TENSOR_TYPE = torch.Tensor
    return _TORCH_TENSOR_TYPE


def _hold_benchmark_value(value: Any) -> Any:
    """Hold tensor kernel arguments weakly for a later ``benchmark_config`` call.

    ``LibTuner.run`` records its low-level arguments so that
    :meth:`LibTuner.benchmark_config` can reuse them. Storing tensors strongly
    keeps their storage alive for as long as the tuner lives. Operators that
    generate one tuner per input shape (the ``index`` linearized adjacent-index
    path) would then pin one complete input tensor for every shape ever seen,
    which accumulates until the device runs out of memory (issue #9315). Weak
    references keep the reuse contract while the caller still owns the tensors
    and release the storage as soon as the caller drops them.
    """
    tensor_type = _torch_tensor_type()
    if tensor_type is not None and isinstance(value, tensor_type):
        return weakref.ref(value)
    if isinstance(value, tuple):
        return tuple([_hold_benchmark_value(item) for item in value])
    if isinstance(value, list):
        return [_hold_benchmark_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _hold_benchmark_value(item) for key, item in value.items()}
    return value


def _revive_benchmark_value(value: Any, released: Any = None) -> Any:
    """Resolve weak tensor references captured by :meth:`LibTuner.run`.

    ``released`` is substituted for tensors the caller has already dropped so
    callers that only need metadata can tolerate them; validation paths pass a
    sentinel instead and reject the captured context.
    """
    if isinstance(value, weakref.ReferenceType):
        target = value()
        return released if target is None else target
    if isinstance(value, tuple):
        return tuple(_revive_benchmark_value(item, released) for item in value)
    if isinstance(value, list):
        return [_revive_benchmark_value(item, released) for item in value]
    if isinstance(value, dict):
        return {
            key: _revive_benchmark_value(item, released) for key, item in value.items()
        }
    return value


def revive_benchmark_arguments(value: Any) -> Any:
    """Resolve weak tensor references recorded by :meth:`LibTuner.run`.

    Offline FlagTune inspects the captured launch context after ``run``
    returns. Tensor entries that the caller already released resolve to
    ``None`` because they can no longer be inspected.
    """
    return _revive_benchmark_value(value)


def _contains_released_benchmark_value(value: Any) -> bool:
    """Report whether ``value`` contains a released tensor sentinel."""
    if value is _RELEASED_BENCHMARK_ARG:
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_released_benchmark_value(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_released_benchmark_value(item) for item in value.values())
    return False


class Cache(object):
    def __init__(
        self, table_name: str, model: PersistantModel, *args, **kwargs
    ) -> Cache:
        super().__init__(*args, **kwargs)
        self.table_name: Final[str] = table_name
        self.model: Final[PersistantModel] = model


class ConfigCache(Cache):
    """
    `ConfigCache` is used to store the relationship between keys and their known best configurations.
    """

    def __init__(
        self, table_name: str, model: PersistantModel, *args, **kwargs
    ) -> ConfigCache:
        super().__init__(table_name, model, *args, **kwargs)

    def __contains__(self, key: Tuple[Union[int, float, str], ...]) -> bool:
        return self.get(key) is not None

    def __getitem__(self, key: Tuple[Union[int, float, str], ...]) -> triton.Config:
        ret: Optional[triton.Config] = self.get(key)
        if ret is None:
            raise KeyError(f"Key {key} not found in ConfigCache.")
        return ret

    def __setitem__(
        self, key: Tuple[Union[int, float, str], ...], config: triton.Config
    ) -> None:
        self.set(key, config)

    def get(self, key: Tuple[Union[int, float, str], ...]) -> Optional[triton.Config]:
        return self.model.get_config(self.table_name, key)

    def set(
        self, key: Tuple[Union[int, float, str], ...], config: triton.Config
    ) -> None:
        return self.model.put_config(self.table_name, key, config)


class BenchmarkCache(Cache):
    def __init__(
        self,
        table_name: str,
        model: PersistantModel,
        key: Tuple[Union[int, float, str], ...],
        *args,
        **kwargs,
    ) -> BenchmarkCache:
        """
        `BenchmarkCache` is used to store the benchmark results for the pair of the specific key and configuration.
        """
        super().__init__(table_name, model, *args, **kwargs)
        self.key: Final[Tuple[Union[int, float, str], ...]] = key

    def __contains__(self, config: triton.Config) -> bool:
        return self.model.get_benchmark(self.key, config) is not None

    def __getitem__(self, config: triton.Config) -> Tuple[float]:
        ret: Optional[Tuple[float, float, float]] = self.get(config)
        if ret is None:
            raise KeyError(
                f"Config {config} not found in BenchmarkCache for key {self.key}."
            )
        return ret

    def __setitem__(self, config: triton.Config, benchmark: Tuple[float]) -> None:
        return self.set(config, benchmark)

    def get(self, config: triton.Config) -> Optional[Tuple[float, float, float]]:
        return self.model.get_benchmark(self.table_name, self.key, config)

    def set(self, config: triton.Config, benchmark: Tuple[float, float, float]) -> None:
        return self.model.put_benchmark(self.table_name, self.key, config, benchmark)


class LibCache(object):
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(LibCache, cls).__new__(cls)
        return cls._instance

    def __init__(self, db_url: Optional[str] = None):
        self.global_cache: Dict = {}
        self.volumn: Dict = {}
        vendor_name = _state.vendor_module.vendor_info.vendor_name
        if db_url is None:
            cache_file_name: str = (
                f"TunedConfig_{vendor_name}_triton_{major_version}_{minor_version}.db"
            )
            cache_path: Path = config_cache_dir() / cache_file_name
            self.db_url: str = f"sqlite:///{cache_path}"
        else:
            self.db_url: str = db_url
        self.config_cache_pool: Dict[str, ConfigCache] = {}
        self.benchmark_cache_pool: Dict[
            Tuple[str, Tuple[Union[int, float, str], ...]], BenchmarkCache
        ] = {}
        self.model: PersistantModel = SQLPersistantModel(self.db_url)

    @overload
    def __getitem__(self, key: str) -> ConfigCache: ...

    @overload
    def __getitem__(self, key: Tuple[Union[int, float, str]]) -> BenchmarkCache: ...

    def __getitem__(
        self, key: Union[str, Tuple[Union[int, float, str], ...]]
    ) -> Union[BenchmarkCache, ConfigCache]:
        if isinstance(key, str):
            return self.get_config(key)
        elif isinstance(key, tuple):
            return self.get_benchmark(*key)
        else:
            assert False, f"the type of key '{key.__class__.__name__}' is unacceptable"

    def get_benchmark(
        self, table: str, key: Tuple[Union[int, float, str], ...]
    ) -> BenchmarkCache:
        ret = self.benchmark_cache_pool.get((table, key))
        if ret is None:
            ret = BenchmarkCache(table, self.model, key)
            self.benchmark_cache_pool[(table, key)] = ret
        return ret

    def get_config(self, table: str) -> ConfigCache:
        ret = self.config_cache_pool.get(table)
        if ret is None:
            ret = ConfigCache(table, self.model)
            self.config_cache_pool[table] = ret
        return ret


libcache = LibCache(FLAGGEMS_DB_URL)


_MAX_LOWERED_CONFIGS = 256


def _config_with_stages(config, num_stages):
    """A shallow copy of ``config`` whose software pipeline has ``num_stages`` stages.

    Built by copy rather than by calling ``triton.Config`` again, since vendor
    Triton forks do not agree on its signature.  When a config mirrors the
    stage count into an explicit ``PIPE_STAGES`` constexpr (for ``tl.range``),
    update a copied kwargs dict to match.
    """
    lowered = copy.copy(config)
    lowered.num_stages = num_stages
    if (
        isinstance(getattr(config, "kwargs", None), dict)
        and "PIPE_STAGES" in config.kwargs
    ):
        lowered.kwargs = {**config.kwargs, "PIPE_STAGES": num_stages}
    return lowered


class LibTuner(triton.runtime.Autotuner):
    """`LibTuner` is the base class for `FlagGems` library autotuner.

    It could be extended in two ways, overriding the `policy` or `run` method in a subclass.
    For `policy` extension, `LibTuner` provides a decorator `register_policy` to register a policy function quickly.
    Please refer to the implementation of `default_policy` for an example.
    """

    # The dispatch table for `LibTuner` subclasses. It's shared across all instances.
    _dispatch_table: Dict[str, Type[LibTuner]] = {}
    _strategy_table: Dict[str, Callable[[Any], Any]] = {}

    def __init__(
        self,
        fn,
        arg_names,
        configs,
        key,
        reset_to_zero,
        restore_value,
        pre_hook=None,
        post_hook=None,
        prune_configs_by: Optional[Dict] = None,
        warmup=None,
        rep=None,
        use_cuda_graph=False,
        do_bench=None,
        strategy=None,
        flagtune_op_name=None,
        flagtune_expand_op_name=None,
        flagtune_op_id=None,
        flagtune_pre_hook=None,
        # Args from new FlagTune
        flagtune_variant=None,
        flagtune_yaml_path=None,
        flagtune_dtype_resolver=None,
        replay_refinement=None,
        replay_retries=DEFAULT_REPLAY_SCREEN_RETRIES,
        *,
        flagtune_share_ascend_model: bool = False,
    ):
        """Initialize library autotuning and optional FlagTune integration.

        The standard Triton arguments configure baseline tuning, caching, and
        benchmarking.  The FlagTune-specific arguments are:

        Args:
            flagtune_op_name: FlagGems legacy expanded-config enablement key.
                It never participates in FlagTree bundle identity. ``None``
                disables legacy config-space switching for this tuner.
            flagtune_expand_op_name: Optional FlagGems name used to load the
                legacy expanded config space.  It defaults to
                ``flagtune_op_name`` and is not a FlagTune variant name.
            flagtune_op_id: Globally namespaced FlagTree operator identity.
            flagtune_variant: Single-segment implementation/model variant.
            flagtune_yaml_path: Optional FlagGems expanded-config YAML path used
                by :meth:`apply_flagtune`; this is separate from the new
                operator-registration YAML.
            flagtune_pre_hook: Hook attached to fresh Triton configs produced by
                the proposer when they do not already provide one.
            flagtune_dtype_resolver: Optional trusted Python callable returning
                tensor dtypes in model identity order. YAML cannot set it.
            replay_refinement: Optional (warmup_ms, measurement_ms) for a
                second replay pass over close runtime candidates.
            replay_retries: Replay sample count in the screening pass.
            flagtune_share_ascend_model: Let the 910B4 tuner try a 910C model
                when its native model is unavailable. Defaults to false.

        Notes:
            ``USE_FLAGTUNE=0`` selects Default. ``USE_FLAGTUNE=1`` selects
            Expanded for unadapted operators and Cost Model for adapted ones.
            Adapted operators use Cost Model by default, while
            ``USE_FLAGTUNE_COST_MODEL=0`` explicitly selects Expanded.
            Official Triton has no Cost Model and treats model annotations as
            unadapted, preserving its Default/Expanded routes.
        """
        benchmark_retries = DEFAULT_BENCHMARK_RETRIES
        self._replay_screen = self._replay_final = None
        if replay_refinement is not None:
            if not use_cuda_graph or do_bench is not None:
                raise ValueError(
                    "replay refinement requires replay mode without a custom benchmarker"
                )
            final_warmup, final_rep = replay_refinement
            benchmark_retries = replay_retries
            self._replay_screen = resolve_benchmarker(
                BenchmarkMode.REPLAY,
                warmup_ms=warmup,
                measurement_ms=rep,
                n_retries=replay_retries,
            )
            self._replay_final = resolve_benchmarker(
                BenchmarkMode.REPLAY,
                warmup_ms=final_warmup,
                measurement_ms=final_rep,
                n_retries=DEFAULT_BENCHMARK_RETRIES,
            )
            do_bench = self._replay_screen.benchmark
        ascend_graph = False
        if do_bench is None and major_version >= 3 and minor_version >= 2:
            if use_cuda_graph:
                from triton.testing import do_bench_cudagraph

                ascend_graph = device.vendor_name == "ascend"

                def do_bench(kernel_call, quantiles):
                    if ascend_graph:
                        # TorchNPU provides the CUDA Graph API used by Triton.
                        importlib.import_module("torch_npu.contrib.transfer_to_npu")
                        torch_device_fn.current_stream().synchronize()
                    elif device.vendor_name == "mthreads":
                        next_power_of_2 = triton.next_power_of_2
                        try:
                            importlib.import_module("torchada")
                        finally:
                            triton.next_power_of_2 = next_power_of_2
                    return do_bench_cudagraph(
                        kernel_call,
                        rep=rep if rep is not None else 100,
                        quantiles=quantiles,
                    )

            elif warmup is not None or rep is not None:

                def do_bench(kernel_call, quantiles):
                    return triton.testing.do_bench(
                        kernel_call,
                        warmup=warmup if warmup is not None else 25,
                        rep=rep if rep is not None else 100,
                        quantiles=quantiles,
                    )

        # NOTE(zhengyang): See discussion in https://github.com/triton-lang/triton/pull/4496
        if major_version == 2 or (major_version == 3 and minor_version <= 1):
            if warmup is None:
                warmup = 25
            if rep is None:
                rep = 100
        if major_version == 2:
            super().__init__(
                fn,
                arg_names,
                configs,
                key,
                reset_to_zero,
                restore_value,
                prune_configs_by,
                warmup,
                rep,
            )
            self.base_fn = fn
            while not inspect.isfunction(self.base_fn):
                self.base_fn = self.base_fn.fn
        elif major_version == 3 and minor_version <= 1:
            super().__init__(
                fn,
                arg_names,
                configs,
                key,
                reset_to_zero,
                restore_value,
                pre_hook,
                post_hook,
                prune_configs_by,
                warmup,
                rep,
                use_cuda_graph,
            )
        else:
            # Triton 3.2+ removed warmup/rep/use_cuda_graph positional arguments.
            super().__init__(
                fn,
                arg_names,
                configs,
                key,
                reset_to_zero,
                restore_value,
                pre_hook=pre_hook,
                post_hook=post_hook,
                prune_configs_by=prune_configs_by,
                do_bench=do_bench,
            )
        if self._replay_screen is not None:
            self.benchmark_protocol = self._replay_screen.protocol
            self._benchmark_protocol = self.benchmark_protocol.cache_key()
        elif ascend_graph:
            self.benchmark_protocol = None
            self._benchmark_protocol = (
                "ascend_graph",
                -1,
                rep if rep is not None else 100,
            )
        elif do_bench is not None:
            self.benchmark_protocol = None
            self._benchmark_protocol = ("custom_do_bench", -1, -1)
        else:
            self.benchmark_protocol = None
            self._benchmark_protocol = (
                "triton_do_bench",
                warmup if warmup is not None else 25,
                rep if rep is not None else 100,
            )
        self._benchmark_retries = benchmark_retries
        self.__name__ = self.base_fn.__name__
        # A hard legality filter also applies to cached and single configs.
        self.strict_early_config_prune = (prune_configs_by or {}).get("strict", False)
        self.keys = key
        self.strategy: List[Callable[[Any], Any]] = self._normalize_strategy(strategy)
        self._flagtune_default_configs = self.configs
        self._flagtune_default_strategy = strategy
        self._flagtune_warned = False
        self._flagtune_op_name = flagtune_op_name
        self._flagtune_expand_op_name = flagtune_expand_op_name or flagtune_op_name
        if (flagtune_op_id is None) != (flagtune_variant is None):
            raise ValueError(
                "flagtune_op_id and flagtune_variant must be supplied together"
            )
        self._flagtune_op_id = flagtune_op_id
        self._flagtune_variant = flagtune_variant
        self._flagtune_mode = runtime.TuningMode.DEFAULT
        self._flagtune_yaml_path = flagtune_yaml_path
        self._flagtune_pre_hook = flagtune_pre_hook
        if flagtune_dtype_resolver is not None and not callable(
            flagtune_dtype_resolver
        ):
            raise TypeError("flagtune_dtype_resolver must be a trusted callable")
        self._flagtune_dtype_resolver = flagtune_dtype_resolver
        self._flagtune_share_ascend_model = flagtune_share_ascend_model
        self._run_mode = LibTunerRunMode.NORMAL
        # Stage counts lowered to fit a device, by (table, config_key). Bounded
        # in-process LRU: the persistent cache serves every device.
        self._lowered_configs = collections.OrderedDict()
        self.config_table_name: str = self._make_config_table_name()
        self.benchmark_table_name: str = (
            f"{self.__name__}_{self.cache_key}_benchmark_v"
            f"{BENCHMARK_CACHE_SCHEMA_VERSION}"
        )
        self.cache: ConfigCache = libcache[self.config_table_name]

    def _make_config_table_name(self) -> str:
        """Namespace best configs by selection mode and timing protocol."""
        base = f"{self.__name__}_{self.kernel_hash}"
        if (
            getattr(self, "_flagtune_op_id", None) is not None
            and getattr(self, "_flagtune_variant", None) is not None
        ):
            mode = getattr(self, "_flagtune_mode", runtime.TuningMode.DEFAULT)
            if mode is runtime.TuningMode.COST_MODEL and device.vendor_name == "ascend":
                # Legacy Ascend cache entries could come from a family-wide model.
                share = getattr(self, "_flagtune_share_ascend_model", False)
                base += "_ascend_shared_model" if share else "_ascend_native_model"
            base = f"{base}_flagtune_{runtime.TuningMode(mode).value}"
            if mode is runtime.TuningMode.COST_MODEL:
                intent = runtime.resolve_cost_model_intent(supports_cost_model=True)
                base = f"{base}_{intent.value}_fallback_v2"
        identity = tuple(self._benchmark_protocol)
        if LibTuner._uses_replay_refinement(self):
            identity += (
                "refine_top4_within_3pct_v1",
                *self._replay_final.protocol.cache_key(),
            )
        elif identity[0] == "triton_do_bench":
            return base
        protocol_hash = hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()[:12]
        return f"{base}_benchmark_{protocol_hash}"

    def _uses_replay_refinement(self):
        return (
            getattr(self, "_replay_screen", None) is not None
            and self.benchmark_protocol is self._replay_screen.protocol
        )

    def _refine_replay(self, best_config, timings, args, kwargs):
        best_ms = timings[best_config][0]
        if not math.isfinite(best_ms):
            return best_config
        finalists = sorted(
            (
                config
                for config, samples in timings.items()
                if samples[0] <= best_ms * 1.03
            ),
            key=timings.__getitem__,
        )[:4]
        if len(finalists) < 2:
            return best_config

        # Keep short measurements in BenchmarkCache for offline consumers.
        # Triton deduplicates identical launch metadata within a tuning pass.
        previous_benchmark = self.do_bench
        previous_metas = getattr(self, "seen_tuned_metas", None)
        try:
            self.do_bench = self._replay_final.benchmark
            if previous_metas is not None:
                self.seen_tuned_metas = {}
            results = {
                config: self._bench(*args, config=config, **kwargs)
                for config in finalists
            }
        finally:
            self.do_bench = previous_benchmark
            if previous_metas is not None:
                self.seen_tuned_metas = previous_metas
        winner = min(results, key=results.__getitem__)
        return winner if math.isfinite(results[winner][0]) else best_config

    def _normalize_strategy(self, strategy):
        if isinstance(strategy, str):
            strategy = LibTuner.get_strategy(strategy)
        if not isinstance(strategy, (list, tuple)):
            strategy = [strategy] * len(self.keys)
        assert len(strategy) == len(
            self.keys
        ), f"the length of strategy {len(strategy)} must match the length of keys {len(self.keys)}"
        return [LibTuner.get_strategy(s) if isinstance(s, str) else s for s in strategy]

    def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
        self.configs = configs
        self.strategy = self._normalize_strategy(strategy)
        if mode is not None:
            self._flagtune_mode = runtime.TuningMode(mode)
        self.__dict__.pop("configs_hash", None)
        self.__dict__.pop("kernel_hash", None)
        self.config_table_name = self._make_config_table_name()
        self.benchmark_table_name = (
            f"{self.__name__}_{self.cache_key}_benchmark_v"
            f"{BENCHMARK_CACHE_SCHEMA_VERSION}"
        )
        self.cache = libcache[self.config_table_name]

    def apply_flagtune(self, arguments=None):
        supports_cost_model = _supports_flagtune_cost_model(self)
        if self._flagtune_op_name is None and not supports_cost_model:
            return False

        op_name = (
            self._flagtune_op_name or self._flagtune_expand_op_name or self.__name__
        )
        intent = runtime.resolve_cost_model_intent(
            supports_cost_model=supports_cost_model
        )
        key = cost_model.failure_key(self, arguments or {})
        self._flagtune_failure_key = key
        auto_disabled = (
            intent is runtime.CostModelIntent.AUTO and cost_model.is_auto_disabled(*key)
        )
        # A changed effective mode invalidates this entry's compiled dispatch
        # caches. REQUIRED deliberately ignores the AUTO fuse.
        mode = runtime.resolve_tuning_mode(
            op_name,
            supports_cost_model=supports_cost_model and not auto_disabled,
        )
        fallback_mode = runtime.resolve_tuning_mode(op_name, supports_cost_model=False)
        selection_token = (mode, intent, fallback_mode)
        if selection_token == getattr(self, "_flagtune_selection_token", None):
            return False

        configs, strategy = self._flagtune_configs_for_mode(op_name, mode)
        self._set_configs_and_strategy(configs, strategy, mode=mode)
        self._flagtune_selection_token = selection_token
        return True

    def _flagtune_configs_for_mode(
        self, op_name: str, mode: runtime.TuningMode
    ) -> Tuple[List[triton.Config], Any]:
        """Return the config space this tuner uses under ``mode``.

        Args:
            op_name: Operator name used only in the unavailable-config warning.
            mode: Resolved tuning mode. Only ``EXPANDED`` reads the YAML space;
                every other mode keeps the tuner's declared default configs.

        Returns:
            ``(configs, strategy)`` ready for :meth:`_set_configs_and_strategy`.

        Notes:
            Cost Model uses the resolved Expanded space. Its YAML may opt in
            to including Default configs. Without a usable Expanded entry, the
            resolver falls back to the default configs and warns once per tuner.
        """
        if mode is not runtime.TuningMode.EXPANDED:
            return self._flagtune_default_configs, self._flagtune_default_strategy

        if self._flagtune_expand_op_name is None:
            expand_config = -1
            configs = []
        else:
            expand_config = runtime.get_expand_config(
                self._flagtune_expand_op_name,
                yaml_path=self._flagtune_yaml_path,
            )
            configs = runtime.ops_get_configs(
                self._flagtune_expand_op_name,
                yaml_path=self._flagtune_yaml_path,
                pre_hook=self._flagtune_pre_hook,
            )
        if expand_config == -1 or not configs:
            if not self._flagtune_warned:
                logger.warning(
                    "FlagTune expand config is unavailable for %s; using default configs.",
                    self._flagtune_expand_op_name or op_name,
                )
                self._flagtune_warned = True
            return self._flagtune_default_configs, self._flagtune_default_strategy

        return configs, expand_config["strategy"]

    @cached_property
    def cache_key(self) -> str:
        jit_fn = self.fn
        while not isinstance(jit_fn, triton.runtime.JITFunction):
            jit_fn = jit_fn.fn
        return jit_fn.cache_key

    @cached_property
    def kernel_hash(self) -> str:
        return hashlib.md5(
            f"{self.cache_key}{self.configs_hash}".encode("utf-8")
        ).hexdigest()[:32]

    @cached_property
    def configs_hash(self) -> str:
        return hashlib.md5(
            ",".join(map(lambda config: str(config), self.configs)).encode("utf-8")
        ).hexdigest()[:32]

    def get_key(self, args):
        """Return the strategy-normalized key used only by ConfigCache."""
        if self.strategy is None:
            key = tuple(args[k] for k in self.keys if k in args)
        else:
            key = tuple(
                starmap(
                    lambda idx0, idx1: self.strategy[idx0](args[idx1]),
                    enumerate(self.keys),
                )
            )
        key += tuple(str(dtype) for dtype in _infer_tensor_dtypes(args.values()))
        return key

    def get_benchmark_key(self, args):
        """Return an exact shape and measurement-protocol BenchmarkCache key.

        ConfigCache deliberately applies strategies such as ``align32`` so
        nearby shapes can share a known best config. BenchmarkCache stores
        training labels and must instead preserve every raw autotune key.
        Appending the active benchmark protocol prevents measurements collected
        with different warmup/repetition durations from sharing one row.
        """
        key = tuple(args[k] for k in self.keys if k in args)
        key += tuple(str(dtype) for dtype in _infer_tensor_dtypes(args.values()))
        return key + tuple(self._benchmark_protocol)

    @abstractmethod
    def policy(
        self,
        fn: Callable[[triton.Config], List[float]],
        configs: Iterator[triton.Config],
        args: Tuple[Any],
        kwargs: Dict[str, Any],
    ) -> Tuple[triton.Config, Dict[str, float]]:
        raise NotImplementedError(
            f"`policy` isn't implemented in {self.__class__.__name__}"
        )

    @classmethod
    def register(cls, name: str):
        """Register a subclass of `LibTuner` with a name.

        Args:
            name: The name of the subclass.
        Returns:
            A decorator that registers the subclass with the name.
        """

        def decorator(subclass):
            cls._dispatch_table[name] = subclass
            return subclass

        return decorator

    @classmethod
    def get(cls, name: str):
        return cls._dispatch_table[name]

    @classmethod
    def get_strategy(cls, name: str):
        return cls._strategy_table[name]

    @staticmethod
    def register_policy(
        name: str,
    ) -> Type[LibTuner]:
        """A decorator to register a policy for `LibTuner`.

        This decorator allows you to create a new `LibTuner` subclass without defining a new class explicitly.
        The new subclass will have the `policy` method set to the provided policy function and will be registered under
        the specified name in the `LibTuner` dispatch table.
        """

        def decorator(
            policy_impl: Callable[
                [
                    Callable[[triton.Config], List[float]],
                    Iterator[triton.Config],
                    Tuple[Any],
                    Dict[str, Any],
                ],
                Tuple[triton.Config, Dict[str, float]],
            ],
        ):
            @LibTuner.register(name)
            class AnonymousLibTunerImpl(LibTuner):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)

                def policy(
                    self,
                    fn: Callable[[triton.Config], List[float]],
                    configs: Iterator[triton.Config],
                    args: Tuple[Any],
                    kwargs: Dict[str, Any],
                ) -> Tuple[triton.Config, Dict[str, float]]:
                    return policy_impl(self, fn, configs, args, kwargs)

            return AnonymousLibTunerImpl

        return decorator

    @staticmethod
    def register_strategy(name: str):
        def decorator(
            strategy: Union[Callable[[Any], Any], List[Callable[[Any], Any]]],
        ):
            LibTuner._strategy_table[name] = strategy
            return strategy

        return decorator

    @staticmethod
    def should_tune(kernel) -> bool:
        """Decide whether a kernel with a fixed launch should use its tuner."""
        tuner = getattr(kernel, "fn", None)
        return isinstance(tuner, LibTuner) and (
            runtime.flagtune_enabled(tuner._flagtune_op_name)
            or runtime.resolve_cost_model_intent(
                supports_cost_model=_supports_flagtune_cost_model(tuner)
            )
            is not runtime.CostModelIntent.DISABLED
        )

    def requested_tuning_mode(self):
        """Resolve the requested mode before sizing workspace for a launch."""
        return runtime.resolve_tuning_mode(
            self._flagtune_op_name,
            supports_cost_model=_supports_flagtune_cost_model(self),
        )

    @contextmanager
    def use_run_mode(self, mode: Union[LibTunerRunMode, str]) -> Iterator[None]:
        """Apply an explicit config-selection mode to one scoped operator call.

        Args:
            mode: ``normal`` uses ConfigCache normally; ``force_policy`` skips
                ConfigCache while preserving the active policy; and
                ``exhaustive_collection`` skips ConfigCache and forces the
                exhaustive default policy while retaining BenchmarkCache.

        Yields:
            Control to exactly one or more calls made by the caller while the
            selected mode is active.

        Raises:
            ValueError: If ``mode`` is not a supported
                :class:`LibTunerRunMode`.

        Implementation:
            The previous instance-local mode is restored in ``finally``. This
            keeps offline benchmark behavior explicit and prevents process-wide
            environment state from leaking into normal runtime calls.
        """
        selected = LibTunerRunMode(mode)
        previous = getattr(self, "_run_mode", LibTunerRunMode.NORMAL)
        self._run_mode = selected
        try:
            yield
        finally:
            self._run_mode = previous

    @contextmanager
    def use_benchmark_protocol(
        self,
        benchmark_mode: Union[BenchmarkMode, str],
        warmup: int,
        rep: int,
        benchmark_retries: int = DEFAULT_BENCHMARK_RETRIES,
    ) -> Iterator[BenchmarkProtocol]:
        """Scope the exact Triton timing protocol encoded by BenchmarkCache.

        Args:
            benchmark_mode: Architecture-neutral ``event`` or ``replay`` mode.
            warmup: Non-negative Triton warmup duration in milliseconds.
            rep: Positive Triton measurement duration in milliseconds.
            benchmark_retries: Positive replay sample count sharing ``rep``.

        The previous protocol is restored on exit so offline Train/Pretune
        overrides cannot leak into normal runtime autotuning.
        """
        selected_mode = BenchmarkMode(benchmark_mode)
        resolved = resolve_benchmarker(
            selected_mode,
            warmup_ms=warmup,
            measurement_ms=rep,
            n_retries=benchmark_retries,
        )
        previous_protocol = self._benchmark_protocol
        previous_public_protocol = self.benchmark_protocol
        previous_do_bench = self.do_bench
        previous_retries = self._benchmark_retries
        previous_table_name = self.config_table_name
        previous_cache = self.cache
        self._benchmark_protocol = resolved.protocol.cache_key()
        self.benchmark_protocol = resolved.protocol
        self._benchmark_retries = benchmark_retries
        self.do_bench = resolved.benchmark
        self.config_table_name = self._make_config_table_name()
        self.cache = libcache[self.config_table_name]
        try:
            yield resolved.protocol
        finally:
            self._benchmark_protocol = previous_protocol
            self.benchmark_protocol = previous_public_protocol
            self._benchmark_retries = previous_retries
            self.do_bench = previous_do_bench
            self.config_table_name = previous_table_name
            self.cache = previous_cache

    def benchmark_config(
        self,
        config: triton.Config,
        *,
        warmup: int,
        rep: int,
        benchmark_mode: Optional[Union[BenchmarkMode, str]] = None,
        benchmark_retries: Optional[int] = None,
        quantiles: Tuple[float, ...] = (0.5, 0.2, 0.8),
        args: Optional[Tuple[Any, ...]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        """Freshly benchmark one fixed config through the LibTuner kernel path.

        Args:
            config: Exact Triton config to execute; no policy or cache lookup is
                performed.
            warmup: Triton benchmark warmup duration in milliseconds.
            rep: Triton benchmark measurement duration in milliseconds.
            benchmark_mode: Optional event/replay override.  Omission reuses
                this tuner's active requested mode.
            benchmark_retries: Optional replay sample count override.
            quantiles: Quantiles returned in caller-specified order.
            args: Optional low-level kernel arguments. When omitted, reuse the
                most recent arguments captured by :meth:`run`.
            meta: Optional low-level kernel keyword arguments. When omitted,
                reuse the most recent metadata captured by :meth:`run`.

        Returns:
            Fresh timing samples in milliseconds and in ``quantiles`` order.

        Raises:
            ValueError: If durations or quantiles are invalid.
            RuntimeError: If no prior kernel context is available and explicit
                ``args``/``meta`` were not provided, or when the captured
                context contains tensor arguments that the caller has already
                released.

        Implementation:
            The method temporarily installs an explicit Triton ``do_bench``
            configuration and delegates to Autotuner ``_bench``. It deliberately
            bypasses both ConfigCache and BenchmarkCache. Resetting
            ``seen_tuned_metas`` prevents AABS deduplication from returning an
            earlier sample instead of executing the requested fresh trial.

        Limitations:
            This measures fixed-config kernel device time. Public operator
            allocation, Python dispatch, and model/config selection are outside
            the timed region.
        """
        if warmup < 0:
            raise ValueError("warmup must be non-negative")
        if rep <= 0:
            raise ValueError("rep must be positive")
        if not quantiles or any(value < 0 or value > 1 for value in quantiles):
            raise ValueError("quantiles must contain values between 0 and 1")
        benchmark_quantiles = tuple(quantiles)
        # ``run`` holds tensors weakly (issue #9315); resolve them before
        # handing the context back to Triton's benchmark path.
        benchmark_args = _revive_benchmark_value(
            (
                tuple(args)
                if args is not None
                else getattr(self, "_last_benchmark_args", None)
            ),
            _RELEASED_BENCHMARK_ARG,
        )
        benchmark_meta = _revive_benchmark_value(
            (
                dict(meta)
                if meta is not None
                else getattr(self, "_last_benchmark_meta", None)
            ),
            _RELEASED_BENCHMARK_ARG,
        )
        if (
            benchmark_args is None
            or benchmark_meta is None
            or _contains_released_benchmark_value(benchmark_args)
            or _contains_released_benchmark_value(benchmark_meta)
        ):
            raise RuntimeError(
                "benchmark_config requires explicit args/meta or a prior "
                "LibTuner.run whose tensor arguments are still alive"
            )

        original_nargs = getattr(self, "nargs", None)
        current_protocol = self.benchmark_protocol
        selected_mode = (
            benchmark_mode
            if benchmark_mode is not None
            else (
                current_protocol.requested_mode
                if current_protocol is not None
                else BenchmarkMode.EVENT
            )
        )
        selected_retries = (
            benchmark_retries
            if benchmark_retries is not None
            else self._benchmark_retries
        )
        self.nargs = dict(zip(self.arg_names, benchmark_args))
        if hasattr(self, "seen_tuned_metas"):
            self.seen_tuned_metas = {}
        try:
            with self.use_benchmark_protocol(
                selected_mode,
                warmup,
                rep,
                selected_retries,
            ):
                protocol_benchmark = self.do_bench

                def benchmark_with_requested_quantiles(kernel_call, quantiles):
                    # Triton's _bench always requests its canonical
                    # (p50, p20, p80) order. This fixed-config API promises the
                    # caller's explicit order, so override only that argument
                    # while retaining the resolved event/replay implementation.
                    return protocol_benchmark(
                        kernel_call,
                        quantiles=benchmark_quantiles,
                    )

                self.do_bench = benchmark_with_requested_quantiles
                bench_ret = self._bench(
                    *benchmark_args,
                    config=config,
                    **benchmark_meta,
                )
                # Normalize scalar float to 3-element tuple for consistency
                if isinstance(bench_ret, (int, float)):
                    bench_ret = (bench_ret, bench_ret, bench_ret)
                return list(bench_ret)
        finally:
            self.nargs = original_nargs

    def prune_configs(self, kwargs):
        if not self.strict_early_config_prune:
            return super().prune_configs(kwargs)
        configs = self.early_config_prune(self.configs, self.nargs, **kwargs)
        if not configs:
            raise cost_model.NoLegalConfigError(self.__name__)
        return configs

    def run(self, *args, default_config=None, **kwargs):
        """Select and launch a config under the current scoped run mode.

        ``default_config`` supplies the exact config for this launch in Default mode.

        Normal execution queries and updates the persistent shape-to-best-config
        :class:`ConfigCache`. :meth:`use_run_mode` can instead force the active
        policy without touching ConfigCache, or force exhaustive default-policy
        collection while still reading and filling the per-config
        :class:`BenchmarkCache`.

        ``benchmark_success_count`` counts finite cache misses measured by this
        call. ``benchmark_cache_hit_count`` counts reused latency entries. Both
        counters reset for every invocation. BenchmarkCache v2 uses the exact
        raw autotune key plus tensor dtypes and the scoped warmup/repetition
        protocol; ConfigCache continues to use the strategy-normalized key.
        """
        try:
            return LibTuner._select_and_launch(
                self, *args, default_config=default_config, **kwargs
            )
        finally:
            self.nargs = None
            self._flagtune_retry_configs = None

    def _select_and_launch(self, *args, default_config=None, **kwargs):
        self.benchmark_success_count = 0
        self.benchmark_cache_hit_count = 0
        strict_prune = getattr(self, "strict_early_config_prune", False)
        # Bind this invocation before consulting its model's failure state.
        self.nargs = dict(zip(self.arg_names, args))
        retry_cost_model = False
        # Direct callers must reselect when switching model identities, and
        # revisit a failed identity before a best-config cache hit bypasses it.
        if _supports_flagtune_cost_model(self) and cost_model._COST_MODEL_DISABLED_OPS:
            arguments = {**self.nargs, **kwargs}
            key = cost_model.failure_key(self, arguments)
            failure = cost_model.auto_failure_state(*key)
            if key != getattr(self, "_flagtune_failure_key", None) or failure[0]:
                self.apply_flagtune(arguments)
            retry_cost_model = failure == (True, False) and (
                runtime.resolve_cost_model_intent(supports_cost_model=True)
                is runtime.CostModelIntent.AUTO
            )
        run_mode = LibTunerRunMode(getattr(self, "_run_mode", LibTunerRunMode.NORMAL))
        self._flagtune_fallback_cache = None
        self._flagtune_retry_configs = None
        bypass_config_cache = run_mode is not LibTunerRunMode.NORMAL or retry_cost_model
        exhaustive_collection = run_mode is LibTunerRunMode.EXHAUSTIVE_COLLECTION
        if hasattr(self, "seen_tuned_metas"):
            self.seen_tuned_metas = {}  # flagtree aabs: deduplicate tuned meta
        self._last_benchmark_args = _hold_benchmark_value(tuple(args))
        self._last_benchmark_meta = _hold_benchmark_value(dict(kwargs))
        used_cached_result = True
        config_key = None
        mode = getattr(self, "_flagtune_mode", runtime.TuningMode.DEFAULT)
        cost_model_mode = mode is runtime.TuningMode.COST_MODEL
        has_cached_config = False
        # In CM mode the policy first resolves the actual runtime domain. A
        # singleton Default list says nothing about Expanded's candidate count.
        if default_config is not None and mode is runtime.TuningMode.DEFAULT:
            config = default_config
        elif len(self.configs) > 1 or bypass_config_cache or cost_model_mode:
            all_args = {**self.nargs, **kwargs}
            _args = {k: v for k, v in all_args.items() if k in self.arg_names}
            config_key = self.get_key(_args)
            benchmark_key = self.get_benchmark_key(_args)
            has_cached_config = not bypass_config_cache and config_key in self.cache
            if has_cached_config:
                config = self.cache[config_key]
                if strict_prune:
                    has_cached_config = bool(
                        self.early_config_prune([config], self.nargs, **kwargs)
                    )
            if not has_cached_config:
                cache: BenchmarkCache = libcache[
                    self.benchmark_table_name, benchmark_key
                ]
                # prune configs
                used_cached_result = False
                pruned_configs = (
                    self.configs
                    if cost_model_mode and not exhaustive_collection
                    else self.prune_configs(kwargs)
                )
                bench_start = time.time()

                def bench(config: triton.Config) -> List[float]:
                    ret = cache.get(config)
                    if ret is None:
                        try:
                            ret = self._bench(*args, config=config, **kwargs)
                        except (
                            RuntimeError,
                            _TritonOutOfResources,
                            _TritonError,
                        ) as e:
                            if getattr(self, "_flagtune_strict_benchmark", False):
                                raise
                            # A config whose COMPILE raises is outside triton's
                            # autotuner catch list (OutOfResources /
                            # CompileTimeAssertionFailure / PTXASError) and would
                            # kill the whole process. Backend compilers do this
                            # with their own exception types — cambricon MLU
                            # AutoTileForTritonPass raises "PassManager::run
                            # failed" on a tensor.expand_shape it cannot tile,
                            # FlagTree ascend raises MLIRCompilationError on a
                            # tile that overflows the AI-core UB. Treat such a
                            # config as a non-candidate (inf) so tuning continues
                            # and a working config is selected.
                            print(f"[libentry] config {config} failed to compile: {e}")
                            ret = (float("inf"), float("inf"), float("inf"))
                        # Some Triton backends (e.g. tsingmicro with
                        # use_cuda_graph=True) return a scalar float from
                        # _bench instead of the standard (p50, p20, p80) tuple.
                        # Normalize to a 3-element tuple for compatibility with
                        # SQLPersistantModel.put_benchmark and other consumers.
                        if isinstance(ret, (int, float)):
                            ret = (ret, ret, ret)
                        if ret and all(math.isfinite(float(value)) for value in ret):
                            self.benchmark_success_count += 1
                        cache[config] = tuple(ret)
                    else:
                        self.benchmark_cache_hit_count += 1
                    return list(ret)

                if exhaustive_collection:
                    best_config, timings = LibTuner.get("default").policy(
                        self,
                        bench,
                        pruned_configs,
                        args,
                        kwargs,
                    )
                else:
                    policy_kwargs = kwargs
                    if default_config is not None and cost_model_mode:
                        policy_kwargs = {**kwargs, "default_config": default_config}
                    best_config, timings = self.policy(
                        bench,
                        pruned_configs,
                        args,
                        policy_kwargs,
                    )
                if not bypass_config_cache and LibTuner._uses_replay_refinement(self):
                    best_config = self._refine_replay(
                        best_config, timings, args, kwargs
                    )
                bench_end = time.time()
                self.bench_time = bench_end - bench_start
                config = best_config
                if not bypass_config_cache:
                    if self._flagtune_fallback_cache is None:
                        self.cache[config_key] = best_config
                        if not strict_prune:
                            config = self.cache[config_key]
                    else:
                        fallback_cache, fallback_key = self._flagtune_fallback_cache
                        fallback_cache[fallback_key] = best_config
                full_nargs = {
                    **self.nargs,
                    **kwargs,
                    **config.all_kwargs(),
                }
                self.pre_hook(full_nargs, reset_only=True)
                self.configs_timings = timings
            if config.pre_hook is None:
                cached_kwargs = config.all_kwargs()
                for original_config in self.configs:
                    if original_config.all_kwargs() == cached_kwargs:
                        # Use the original config which has the pre_hook
                        config = original_config
                        break
                else:
                    # Serialized configs omit Python hooks. A model or dynamic
                    # default may select a tile outside the declared defaults.
                    config.pre_hook = self._flagtune_pre_hook
        else:
            configs = self.prune_configs(kwargs) if strict_prune else self.configs
            config = configs[0]
        self.best_config = config
        if os.getenv("TRITON_PRINT_AUTOTUNING", None) == "1" and not used_cached_result:
            print(
                f"Triton autotuning for function {self.base_fn.__name__} finished after "
                f"{self.bench_time:.2f}s; config key: {config_key}, "
                f"benchmark key: {benchmark_key}, "
                f"best config selected: {self.best_config};"
            )
        full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
        if (
            hasattr(self, "shared_config_pre_hook")
            and self.shared_config_pre_hook is not None
        ):
            self.shared_config_pre_hook(full_nargs)
        elif config.pre_hook is not None:
            config.pre_hook(full_nargs)
        try:
            ret = self.fn.run(
                *args,
                **kwargs,
                **config.all_kwargs(),
            )
        except _TritonOutOfResources as exc:
            if config is default_config:
                raise

            # The selected config exceeds a hardware limit (e.g. LDS/shared
            # memory) on this device. Some selection paths (single-config, cost
            # model, cached result) never launch the kernel during tuning, so
            # the limit only surfaces here. Retry the remaining configs,
            # smallest first, and keep the first one that fits.
            def _cfg_size(c):
                blocks = 1
                for k, v in c.kwargs.items():
                    if isinstance(v, int) and "BLOCK" in k.upper():
                        blocks *= max(1, v)
                return (getattr(c, "num_stages", 1) or 1, blocks)

            # Cost Model and Legacy Fallback can select from a different
            # space than self.configs. A Cost Model cache hit skips policy,
            # so resolve its legal runtime candidates only when a retry needs them.
            candidate_configs = self._flagtune_retry_configs
            if candidate_configs is None:
                if cost_model_mode and has_cached_config:
                    op_name = (
                        self._flagtune_op_name
                        or self._flagtune_expand_op_name
                        or self.__name__
                    )
                    candidate_configs = cost_model.runtime_candidates(
                        self, op_name, kwargs
                    )
                elif strict_prune:
                    candidate_configs = self.prune_configs(kwargs)
                else:
                    candidate_configs = self.configs
                    if getattr(self, "early_config_prune", None) is not None:
                        try:
                            pruned = self.early_config_prune(
                                self.configs, self.nargs, **kwargs
                            )
                            if pruned:
                                candidate_configs = pruned
                        except Exception:
                            pass

            def _cfg_non_stage_key(c):
                return (
                    tuple(
                        sorted(
                            (k, v)
                            for k, v in c.all_kwargs().items()
                            if k not in ("num_stages", "PIPE_STAGES")
                        )
                    ),
                    getattr(c, "pre_hook", None),
                )

            def _launch(candidate):
                pre_hook = (
                    getattr(self, "shared_config_pre_hook", None) or candidate.pre_hook
                )
                if pre_hook is not None:
                    pre_hook({**self.nargs, **kwargs, **candidate.all_kwargs()})
                return self.fn.run(*args, **kwargs, **candidate.all_kwargs())

            def _keep(candidate):
                nonlocal config
                config = candidate
                self.best_config = candidate

            # A forced policy run (offline tuning) launches declared configs
            # only, so that what ran is one of the configs it measured.
            may_lower = run_mode is LibTunerRunMode.NORMAL
            lowered_cache = getattr(self, "_lowered_configs", None)
            lowered_key = None
            if may_lower and lowered_cache is not None:
                eff_key = config_key
                if eff_key is None and hasattr(self, "get_key"):
                    all_args = {**self.nargs, **kwargs}
                    _args = {k: v for k, v in all_args.items() if k in self.arg_names}
                    eff_key = self.get_key(_args)
                if eff_key is not None:
                    lowered_key = (getattr(self, "config_table_name", None), eff_key)
            # Each candidate on the way there costs a failed launch, so the
            # config that fit is tried first the next time this key fails on
            # its selected config.
            lowered = (
                lowered_cache.get(lowered_key)
                if lowered_key is not None and lowered_cache is not None
                else None
            )
            launched = False
            if lowered is not None:
                lowered_id = _cfg_non_stage_key(lowered)
                if any(_cfg_non_stage_key(c) == lowered_id for c in candidate_configs):
                    try:
                        ret = _launch(lowered)
                    except (_TritonOutOfResources, _TritonError):
                        pass
                    else:
                        if hasattr(lowered_cache, "move_to_end"):
                            lowered_cache.move_to_end(lowered_key)
                        _keep(lowered)
                        launched = True
            if not launched:
                failed_kwargs = config.all_kwargs()
                for alt in sorted(candidate_configs, key=_cfg_size):
                    if alt.all_kwargs() == failed_kwargs:
                        continue
                    try:
                        ret = _launch(alt)
                    except _TritonOutOfResources:
                        continue
                    _keep(alt)
                    launched = True
                    break
            if (
                not launched
                and may_lower
                and getattr(exc, "name", None) == "shared memory"
            ):
                # Nothing fits as declared (float64 mm on a GPU with 99 KiB of
                # shared memory per block). Each stage of the software pipeline
                # holds one more copy of the tiles its loop loads, and the
                # stage count does not change the result. Try lowering stages
                # starting from the smallest-product tile, and fall through to
                # remaining candidates if the smallest still exceeds shared
                # memory (e.g. a different BLOCK_K*(BLOCK_M+BLOCK_N) trade-off)
                # or fails to compile at fewer stages.
                tried_lowered = set()
                for base_cfg in sorted(
                    candidate_configs, key=lambda c: (_cfg_size(c)[1], _cfg_size(c)[0])
                ):
                    base_id = _cfg_non_stage_key(base_cfg)
                    for stages in range(_cfg_size(base_cfg)[0] - 1, 0, -1):
                        if (base_id, stages) in tried_lowered:
                            continue
                        tried_lowered.add((base_id, stages))
                        candidate = _config_with_stages(base_cfg, stages)
                        try:
                            ret = _launch(candidate)
                        # Fewer stages can also be a pipeline the kernel does not
                        # compile with, as for a kernel with a fixed stage count.
                        except (_TritonOutOfResources, _TritonError):
                            continue
                        _keep(candidate)
                        lowered = candidate
                        launched = True
                        break
                    if launched:
                        break
                if launched and lowered_key is not None and lowered_cache is not None:
                    lowered_cache[lowered_key] = lowered
                    if hasattr(lowered_cache, "move_to_end"):
                        lowered_cache.move_to_end(lowered_key)
                        while len(lowered_cache) > _MAX_LOWERED_CONFIGS:
                            lowered_cache.popitem(last=False)
            if not launched:
                if strict_prune:
                    raise cost_model.NoLegalConfigError(self.__name__)
                raise
        return ret


def _flagtune_legacy_fallback(
    self, bench_fn, args, kwargs, op_name, *, default_config=None
):
    """Run the existing Default/Expanded route without re-entering FlagTune."""
    self._flagtune_fallback_cache = None
    fallback_mode = runtime.resolve_tuning_mode(op_name, supports_cost_model=False)
    fallback_configs, strategy = self._flagtune_configs_for_mode(op_name, fallback_mode)
    previous = (self.configs, self.strategy, self._flagtune_mode)
    try:
        self._set_configs_and_strategy(fallback_configs, strategy, mode=fallback_mode)
        fixed_default = (
            default_config is not None and fallback_mode is runtime.TuningMode.DEFAULT
        )
        pruned = [default_config] if fixed_default else list(self.prune_configs(kwargs))
        if not pruned:
            raise RuntimeError(f"legacy fallback has no legal configs for {op_name}")
        self._flagtune_retry_configs = pruned
        run_mode = LibTunerRunMode(getattr(self, "_run_mode", LibTunerRunMode.NORMAL))
        if run_mode is LibTunerRunMode.NORMAL:
            arguments = {**(self.nargs or {}), **kwargs}
            key = self.get_key(
                {k: v for k, v in arguments.items() if k in self.arg_names}
            )
            self._flagtune_fallback_cache = (self.cache, key)
            if key in self.cache:
                cached = self.cache[key]
                # Restore the live Config's hook and do not resurrect a cached
                # candidate that the current shape's legality filter rejected.
                for candidate in pruned:
                    if candidate.all_kwargs() == cached.all_kwargs():
                        pruned = [candidate]
                        break
        if fixed_default:
            return default_config, {}
        return LibTuner.get("default").policy(self, bench_fn, pruned, args, kwargs)
    finally:
        configs, strategy, mode = previous
        self._set_configs_and_strategy(configs, strategy, mode=mode)


@LibTuner.register_policy("flagtune")
def flagtune_policy(
    self,
    bench_fn: Callable[[triton.Config], List[float]],
    configs: Iterator[triton.Config],
    args: Tuple[Any],
    kwargs: Dict[str, Any],
) -> Tuple[triton.Config, Dict[str, float]]:
    """Delegate Cost Model selection while keeping legacy tuner state local."""
    if "default_config" in kwargs:
        kwargs = kwargs.copy()
        legacy_fallback = partial(
            _flagtune_legacy_fallback, default_config=kwargs.pop("default_config")
        )
    else:
        legacy_fallback = _flagtune_legacy_fallback
    return cost_model.run_policy(
        self,
        bench_fn,
        configs,
        args,
        kwargs,
        supports_cost_model=_supports_flagtune_cost_model(self),
        infer_tensor_dtypes=_infer_tensor_dtypes,
        default_policy=LibTuner.get("default").policy,
        legacy_fallback=legacy_fallback,
    )


@LibTuner.register_strategy(None)
@LibTuner.register_strategy("default")
def default_strategy(key: Any) -> Any:
    return key


@LibTuner.register_strategy("log")
def log2_strategy(key: Union[int, float]) -> float:
    return 2 ** math.ceil(math.log2(key))


@LibTuner.register_strategy("align32")
def align32_strategy(key: Union[int, float]) -> int:
    if key == 0:
        return 0
    if key < 32:
        return 2 ** math.ceil(math.log2(key))
    return math.ceil(key / 32) * 32


@LibTuner.register_policy("default")
def default_policy(
    self,
    bench_fn: Callable[[triton.Config], List[float]],
    configs: Iterator[triton.Config],
    args: Tuple[Any],
    kwargs: Dict[str, Any],
) -> Tuple[triton.Config, Dict[str, float]]:
    """Default policy for offline autotuning.

    Args:
        bench_fn: The function to benchmark.
        configs: The collection of the configuration search space.
        args: Kernel launch arguments.
        kwargs: Kernel launch arguments.
    Returns:
        A tuple containing the best configuration and a dictionary of timings for each configuration.

    This is one way to implement a default policy for offline autotuning. It's equal to the following
    ```
    @LibTuner.register("default")
    class DefaultLibTunerImpl(LibTuner):
        def __init__(
            self,
            *args,
            **kwargs,
        ):
            super().__init__(
                *args,
                **kwargs,
            )

        @staticmethod
        def policy(
            bench_fn: Callable[[triton.Config], List[float]],
            configs: Iterator[triton.Config],
            args: Tuple[Any],
            kwargs: Dict[str, Any],
        ) -> Tuple[triton.Config, Dict[str, float]]:
            timings: Dict[triton.Config, int] = {
                config: bench_fn(config) for config in configs
            }
            best_config: triton.Config = min(timings, key=timings.get)
            return best_config, timings
    ```
    In this way policies could be extended by registering a definition function quickly,
    or by creating a new subclass of `LibTuner` and overriding the `policy` method to have
    more control over the autotuning process.
    """
    timings: Dict[triton.Config, float] = {
        config: bench_fn(config) for config in configs
    }
    best_config: triton.Config = min(timings, key=timings.get)
    if getattr(self, "strict_early_config_prune", False) and not math.isfinite(
        timings[best_config][0]
    ):
        raise cost_model.NoLegalConfigError(self.__name__)
    return best_config, timings


def libtuner(
    configs,
    key,
    prune_configs_by=None,
    reset_to_zero=None,
    restore_value=None,
    pre_hook=None,
    post_hook=None,
    warmup=25,
    rep=100,
    use_cuda_graph=False,
    do_bench=None,
    # Backward-compatible decorator aliases used by older kernel sources.
    benchmark_mode=None,
    benchmark_retries=None,
    strategy: Union[
        str, Callable[[Any], Any], List[Union[str, Callable[[Any], Any]]]
    ] = "default",
    policy: Union[str, Type[LibTuner]] = "default",
    flagtune_op_name=None,
    flagtune_expand_op_name=None,
    flagtune_op_id=None,
    flagtune_variant=None,
    flagtune_yaml_path=None,
    flagtune_pre_hook=None,
    flagtune_dtype_resolver=None,
    replay_refinement=None,
    disable_aabs=False,
    *,
    flagtune_share_ascend_model: bool = False,
):
    """Decorator for triton library autotuner.

    `strategy` is a function that takes a key and returns a value.
    It accepts a string, which is the name of a registered strategy, or a callable function.
    In this form it will be applied to each key in the `key` list.
    If it's a tuple or list, it should have the same length as `key`,
    and each element should be a string or a callable function that takes a key and returns a value.
    `policy` accepts a string, which is the name of a registered `LibTuner` subclass, or a `LibTuner` subclass itself.

    FlagTune Args:
        use_cuda_graph: Use CUDA Graph benchmarking for this ordinary tuner.
            The default is ``False`` and uses ``triton.testing.do_bench``.
        replay_refinement: Enable explicit replay budgets and remeasure close
            runtime candidates with the given ``(warmup_ms, measurement_ms)``.
            A scoped protocol override still measures in a single pass.
        disable_aabs: Keep the configured block sizes for this kernel when
            FlagTree's auto-adjust-block-size is active. AABS sizes a block
            from the extent of the ``tl.arange(0, BLOCK)`` that feeds it, so a
            small runtime dimension can shrink the block below a constraint the
            kernel relies on (an fp8 ``tl.dot`` needs K >= 32, for example).
        flagtune_op_name: FlagGems legacy runtime enablement key.
        flagtune_expand_op_name: Independent legacy expanded-config name; it
            defaults to ``flagtune_op_name``.
        flagtune_op_id: Globally namespaced FlagTree operator identity.
        flagtune_variant: Single-segment implementation/model variant.
        flagtune_yaml_path: FlagGems expanded-config YAML, not the operator
            registration config.
        flagtune_pre_hook: Hook copied to proposer-created Config objects.
        flagtune_dtype_resolver: Optional trusted code-side callable returning
            tensor dtypes in identity order.
        flagtune_share_ascend_model: Opt in to a 910C model fallback on 910B4
            for this tuner.

    Returns:
        A decorator that constructs the selected ``LibTuner`` policy class.

    Notes:
        The ``flagtune`` policy uses ``flagtune_op_id`` and ``flagtune_variant``
        for FlagTree model loading while ``flagtune_op_name`` retains legacy FlagGems
        enablement semantics. Missing metadata or integration failures fall
        back to the default policy.  Enabling FlagGems' legacy expanded search
        also intentionally routes through the default policy.
    """

    if isinstance(policy, str):
        policy = LibTuner.get(policy)
    if benchmark_mode is not None:
        if benchmark_mode not in ("event", "replay"):
            raise ValueError("benchmark_mode must be 'event' or 'replay'")
        use_cuda_graph = benchmark_mode == "replay"
    assert issubclass(
        policy, LibTuner
    ), f"the class of {policy.__name__} is {policy.__class__.__name__}, not a subclass of {LibTuner.__name__}"

    def decorator(fn):
        """Construct the selected policy class around a Triton JIT kernel."""
        replay_options = {}
        if replay_refinement is not None:
            replay_options = {
                "replay_refinement": replay_refinement,
                "replay_retries": (
                    DEFAULT_REPLAY_SCREEN_RETRIES
                    if benchmark_retries is None
                    else benchmark_retries
                ),
            }
        model_sharing = (
            {"flagtune_share_ascend_model": True} if flagtune_share_ascend_model else {}
        )
        tuner = policy(
            fn,
            fn.arg_names,
            configs,
            key,
            reset_to_zero,
            restore_value,
            pre_hook=pre_hook,
            post_hook=post_hook,
            prune_configs_by=prune_configs_by,
            warmup=warmup,
            rep=rep,
            use_cuda_graph=use_cuda_graph,
            do_bench=do_bench,
            strategy=strategy,
            flagtune_op_name=flagtune_op_name,
            flagtune_expand_op_name=flagtune_expand_op_name,
            flagtune_yaml_path=flagtune_yaml_path,
            flagtune_pre_hook=flagtune_pre_hook,
            # Args from new FlagTune
            flagtune_op_id=flagtune_op_id,
            flagtune_variant=flagtune_variant,
            flagtune_dtype_resolver=flagtune_dtype_resolver,
            **replay_options,
            **model_sharing,
        )
        tuner.disable_aabs = disable_aabs
        return tuner

    return decorator


class LibEntry(triton.KernelInterface):
    def __init__(
        self,
        fn,
        cache_miss_fallback=None,
        *,
        cache_binding=False,
    ):
        self.fn = fn
        self._cache_miss_fallback = cache_miss_fallback
        self.arg_names = fn.arg_names
        self.divisibility = 16
        self.kernel_cache = tuple(dict() for _ in range(DEVICE_COUNT))
        self._has_flagtune_tuner = self._contains_flagtune_tuner(fn)
        self._flagtune_state = None
        self._flagtune_tuners = self._cost_model_tuners(fn)
        self._cpu_cache = dict()

        while not isinstance(fn, triton.runtime.JITFunction):
            fn = fn.fn
        self.jit_function: triton.runtime.JITFunction = fn
        self.specialize_indices = [
            p.num
            for p in self.jit_function.params
            if not p.is_constexpr and not p.do_not_specialize
        ]
        self.do_not_specialize_indices = [
            p.num
            for p in self.jit_function.params
            if not p.is_constexpr and p.do_not_specialize
        ]
        # Kernel caches are process-local; no OS semaphore is needed here.
        self.lock = _new_entry_lock()
        self._lock_pid = os.getpid()
        self.signature = fn.signature
        self._tensor_spec_fn = self._resolve_tensor_spec_fn()
        self._kernel_params = frozenset(p.name for p in self.jit_function.params)
        # The cached binder follows the Triton 3.3-3.9 launch argument convention.
        self._cache_binding = cache_binding and (
            (3, 3) <= (major_version, minor_version) <= (3, 9)
        )
        if self._cache_binding:
            self._init_cached_binding()

    @staticmethod
    def _resolve_tensor_spec_fn():
        # On backends whose pointer specialization depends on tensor size (AMD
        # and hygon mark tensors <2GB so their pointers use 32-bit buffer-op
        # addressing), that specialization must be part of the kernel cache key.
        # Otherwise a kernel compiled for a <2GB tensor is wrongly reused for a
        # >2GB tensor and its 32-bit offset overflows.
        vendor = device.vendor_name
        backend = None
        try:
            if vendor == "amd":
                from triton.backends.amd.compiler import HIPBackend as backend
            elif vendor == "hygon" and hasattr(triton.backends, "hcu"):
                from triton.backends.hcu.compiler import HIPBackend as backend
        except ImportError:
            backend = None
        if backend is None:
            return None
        fn = getattr(backend, "get_tensor_specialization", None)
        return fn if callable(fn) else None

    @staticmethod
    def _contains_flagtune_tuner(fn):
        while not isinstance(fn, triton.runtime.JITFunction):
            if getattr(fn, "apply_flagtune", None) is not None and (
                getattr(fn, "_flagtune_op_name", None) is not None
                or (
                    getattr(fn, "_flagtune_op_id", None) is not None
                    and getattr(fn, "_flagtune_variant", None) is not None
                )
            ):
                return True
            fn = getattr(fn, "fn", None)
            if fn is None:
                break
        return False

    @staticmethod
    def _cost_model_tuners(fn):
        """Collect tuners whose model identity depends on launch arguments."""
        tuners = []
        while not isinstance(fn, triton.runtime.JITFunction):
            if _supports_flagtune_cost_model(fn):
                tuners.append(fn)
            fn = getattr(fn, "fn", None)
            if fn is None:
                break
        return tuple(tuners)

    def _apply_flagtune(self, device=None, args=(), kwargs=None):
        from flag_gems.runtime.flagtune import _flagtune_state_key

        if device is None:
            device = torch_device_fn.current_device()
        arguments = None

        def failure_states():
            nonlocal arguments
            if not cost_model._COST_MODEL_DISABLED_OPS or not self._flagtune_tuners:
                return ()
            arguments = {
                **dict(zip(getattr(self, "arg_names", ()), args)),
                **(kwargs or {}),
            }
            states = []
            for tuner in self._flagtune_tuners:
                key = cost_model.failure_key(tuner, arguments)
                failure = cost_model.auto_failure_state(*key)
                if failure[0]:
                    states.append((key, failure))
            return tuple(states)

        state = (
            device,
            _flagtune_state_key(),
            failure_states(),
        )
        if state == self._flagtune_state:
            return
        with self.lock:
            # Recheck after waiting for another thread's initialization. Commit
            # the state only after success, so failed validation is retried.
            state = (
                device,
                _flagtune_state_key(),
                failure_states(),
            )
            if state == self._flagtune_state:
                return
            if arguments is None:
                arguments = {
                    **dict(zip(getattr(self, "arg_names", ()), args)),
                    **(kwargs or {}),
                }
            # A cooldown may expire before any launch selected fallback mode.
            # Even if the effective mode is still CM, its cached fallback
            # kernel must not prevent the policy from retrying the model.
            changed = (
                self._flagtune_state is not None and state[2] != self._flagtune_state[2]
            )
            fn = self.fn
            while not isinstance(fn, triton.runtime.JITFunction):
                apply_flagtune = getattr(fn, "apply_flagtune", None)
                if apply_flagtune is not None:
                    changed = (
                        apply_flagtune(arguments)
                        if _supports_flagtune_cost_model(fn)
                        else apply_flagtune()
                    ) or changed
                fn = getattr(fn, "fn", None)
                if fn is None:
                    break
            if changed:
                for cache in self.kernel_cache:
                    cache.clear()
                self._cpu_cache.clear()
                plans = getattr(self, "_launch_plans", None)
                if plans is not None:
                    plans.clear()
            self._flagtune_state = state

    def key(self, spec_args, dns_args, const_args):
        def spec_arg(arg):
            arg_type = type(arg)
            if arg_type is int or arg_type is float or arg_type is bool:
                return (arg_type, arg)
            descriptor_key = _descriptor_cache_key(arg)
            if descriptor_key is not arg:
                return (type(descriptor_key), descriptor_key)
            if isinstance(arg, (tuple, list)):
                return (type(arg), tuple(spec_arg(value) for value in arg))
            if hasattr(arg, "data_ptr"):
                base = (arg.dtype, arg.data_ptr() % self.divisibility == 0)
                if self._tensor_spec_fn is not None:
                    return base + (self._tensor_spec_fn(arg),)
                return base
            return (type(arg), arg)

        def dns_arg(arg):
            if isinstance(arg, triton.language.constexpr):
                return (type(arg), type(arg.value), arg.value)
            arg_type = type(arg)
            if arg_type is not int:
                # Plain scalar inputs cannot be containers, descriptors or
                # tensor wrappers. Keep subclass handling on the generic path.
                if arg_type is bool:
                    return "u1"
                if arg_type is float:
                    return arg_type
                descriptor_key = _descriptor_cache_key(arg)
                if descriptor_key is not arg:
                    return type(descriptor_key)
                if isinstance(arg, (tuple, list)):
                    # Index metadata can share a structure and use different scalar ABIs.
                    return (arg_type, tuple(dns_arg(value) for value in arg))
                if hasattr(arg, "data_ptr"):
                    return arg.dtype
                if isinstance(arg, bool):
                    return "u1"
                if not isinstance(arg, int):
                    return arg_type
            if -(2**31) <= arg and arg <= 2**31 - 1:
                return "i32"
            if 2**63 <= arg and arg <= 2**64 - 1:
                return "u64"
            return "i64"

        spec_key = [spec_arg(arg) for arg in spec_args]
        dns_key = [dns_arg(arg) for arg in dns_args]
        # const args passed by position
        const_key = [_descriptor_cache_key(arg) for arg in const_args]
        return tuple(spec_key + dns_key + const_key)

    def _launch_options_key(self, kwargs):
        """Key the launch keywords that are compile options.

        A hit below returns the cached kernel without reaching `JITFunction`,
        whose own cache keys on these options. Leaving them out of the entry key
        hands a launch asking for one `num_stages` a kernel built with another.
        Results stay correct, but the requested option silently stops applying.

        Anything that is not a kernel parameter is an option. `grid` and
        `warmup` steer the launch rather than the build, as in `JITFunction.run`.
        Values are keyed by `repr`, the way `JITFunction` stringifies its
        options, which also keeps list-valued options hashable.
        """
        kernel_params = self._kernel_params
        options = [
            (name, repr(value))
            for name, value in kwargs.items()
            if name not in kernel_params and name != "grid" and name != "warmup"
        ]
        options.sort()
        return tuple(options)

    def _first_run(self, *args, **kwargs):
        try:
            return self._first_run_once(*args, **kwargs)
        except _TritonOutOfResources:
            # A fixed-config kernel has no tuner to fall back on when it exceeds
            # shared memory (e.g. RDNA's 64KB LDS). num_stages only sets the
            # software-pipelining depth, not the result, so retry shallower.
            if not isinstance(self.fn, triton.runtime.JITFunction):
                raise
            stages = kwargs.get("num_stages") or 2
            for s in range(stages - 1, 0, -1):
                try:
                    return self._first_run_once(*args, **{**kwargs, "num_stages": s})
                except _TritonOutOfResources:
                    continue
            raise

    def _first_run_once(self, *args, **kwargs):
        """Run the tuner once for a fresh entry key, with AABS disabled when
        the caller passes constexpr values as keyword arguments, or when the
        kernel opted out with ``libtuner(disable_aabs=True)``.

        FlagTree's AABS (auto-adjust-block-size) treats ``tl.arange(0, X)``
        constexprs as tunable block sizes and writes them back into
        ``config.kwargs`` during benchmarking. When the caller also supplies
        the same constexpr as a launch kwarg, the tuner's relaunch
        (``fn.run(*args, **kwargs, **config.all_kwargs())``) binds that name
        twice and raises TypeError. The caller's values are the intended
        sizes, so AABS has nothing to adjust here — suspend it for the
        benchmark and restore it afterwards.
        """
        if not _HAS_FLAGTREE_AABS:
            return self.fn.run(*args, **kwargs)
        knobs_obj = triton.knobs.autotuning
        if not getattr(self.fn, "disable_aabs", False) and not any(
            p.is_constexpr and p.name in kwargs for p in self.jit_function.params
        ):
            return self.fn.run(*args, **kwargs)
        previous = knobs_obj.adjust_block_size
        try:
            knobs_obj.adjust_block_size = False
            return self.fn.run(*args, **kwargs)
        finally:
            knobs_obj.adjust_block_size = previous

    def _ensure_process_lock(self):
        """Reset inherited state; forked children do not reuse warm entry caches."""
        pid = os.getpid()
        if self._lock_pid == pid:
            return
        with _PROCESS_INIT_LOCK:
            if self._lock_pid == pid:
                return
            # A fork can inherit a lock held by a vanished parent thread.
            # Publish the new PID only after one thread resets all local state.
            self.lock = _new_entry_lock()
            for cache in self.kernel_cache:
                cache.clear()
            self._cpu_cache.clear()
            plans = getattr(self, "_launch_plans", None)
            if plans is not None:
                plans.clear()
            self._flagtune_state = None
            self._lock_pid = pid

    def run(self, *args, **kwargs):
        self._ensure_process_lock()
        if self._cache_binding:
            cached = self._run_cached(args, kwargs)
            if cached is not None:
                return cached
        grid = kwargs["grid"]
        device = torch_device_fn.current_device()
        if self._has_flagtune_tuner:
            self._apply_flagtune(device, args, kwargs)

        # collect all the arguments
        spec_args = []  # specialize arguments
        dns_args = []  # do not specialize arguments
        const_args = []  # constexpr arguments
        k_args = OrderedDict()
        param_names = list(self.signature.parameters.keys())
        for i, arg in enumerate(args):
            if i in self.specialize_indices:
                k_args[param_names[i]] = arg
                spec_args.append(arg)
            elif i in self.do_not_specialize_indices:
                k_args[param_names[i]] = arg
                dns_args.append(arg)
            else:
                if (3, 3) <= (major_version, minor_version) <= (3, 9):
                    k_args[param_names[i]] = arg
                const_args.append(arg)
        for p in self.jit_function.params[len(args) :]:
            if p.name in kwargs:
                val = kwargs[p.name]
            elif p.default is inspect._empty:
                continue
            else:
                val = p.default

            if p.is_constexpr:
                const_args.append(val)
                if (3, 3) <= (major_version, minor_version) <= (3, 9):
                    k_args[p.name] = val
            elif p.do_not_specialize:
                dns_args.append(val)
                k_args[p.name] = val
            else:
                spec_args.append(val)
                k_args[p.name] = val

        if self._has_flagtune_tuner:
            flagtune_dtypes = _infer_tensor_dtypes(k_args.values())
            const_args.append(
                ("flagtune_dtypes",) + tuple(str(value) for value in flagtune_dtypes)
            )

        # The options are appended here, not inside `key`, which callers may
        # use to rebuild the option-free part of an entry key.
        entry_key = self.key(
            spec_args, dns_args, const_args
        ) + self._launch_options_key(kwargs)
        # CPU has one device per process and `current_device()` returns the
        # string "cpu" (can't index into the int-keyed `kernel_cache` tuple).
        # This branch is CPU-generic — any future x86 / RISC-V CPU backend
        # reuses the same path; no ARM-specific assumption here.
        if device == "cpu":
            cache = self._cpu_cache
        else:
            cache = self.kernel_cache[device]
        while entry_key not in cache:
            # NOTE: we serialize the first run of a jit function regardless of which device to run on
            # because Triton runtime is currently not threadsafe.
            with self.lock:
                if entry_key in cache:
                    break
                if self._cache_miss_fallback is not None:
                    result = self._cache_miss_fallback(self, args, kwargs)
                    if result is not None:
                        return result
                kernel = self._first_run(*args, **kwargs)
                fn = self.fn
                # collect constexpr arguments for grid computation
                constexprs = {}
                tune_constexprs = {}
                heur_constexprs = {}
                launch_pre_hooks = []
                while not isinstance(fn, triton.runtime.JITFunction):
                    if isinstance(fn, triton.runtime.Autotuner):
                        config = fn.best_config
                        constexprs["num_warps"] = config.num_warps
                        constexprs["num_stages"] = config.num_stages
                        constexprs["num_ctas"] = config.num_ctas
                        constexprs = {**constexprs, **config.kwargs}
                        tune_constexprs = {**tune_constexprs, **config.kwargs}
                        if config.pre_hook is not None:
                            launch_pre_hooks.append(
                                (config.pre_hook, config.all_kwargs())
                            )
                    elif isinstance(fn, triton.runtime.Heuristics):
                        for v, heur in fn.values.items():
                            heur_constexprs[v] = heur(
                                {
                                    **dict(zip(fn.arg_names, args)),
                                    **kwargs,
                                    **constexprs,
                                }
                            )
                            constexprs[v] = heur_constexprs[v]
                    else:
                        raise RuntimeError("Invalid Runtime Function")
                    fn = fn.fn
                for p in self.jit_function.params:
                    if (
                        p.is_constexpr
                        and p.name not in constexprs
                        and (p.default is not inspect._empty)
                    ):
                        constexprs[p.name] = p.default
                cache[entry_key] = (
                    kernel,
                    constexprs,
                    tune_constexprs,
                    heur_constexprs,
                    tuple(launch_pre_hooks),
                )
            return kernel, constexprs

        (
            kernel,
            constexprs,
            tune_constexprs,
            heur_constexprs,
            launch_pre_hooks,
        ) = cache[entry_key]

        if callable(grid):
            # collect all arguments to the grid fn，ie:
            # 1. args,
            # 2. kwargs,
            # 3. all all other captured arguments in CompiledKernel from Autotunner & Heuristics
            # when kwargs & captured args conflict, captured args have higher priority
            meta = {**dict(zip(self.arg_names, args)), **kwargs, **constexprs}
            grid = grid(meta)
        grid = grid + (1, 1)

        if launch_pre_hooks:
            hook_nargs = {**dict(zip(self.arg_names, args)), **kwargs}
            for pre_hook, hook_kwargs in launch_pre_hooks:
                pre_hook({**hook_nargs, **hook_kwargs})

        if (3, 3) <= (major_version, minor_version) <= (3, 9):
            all_args = []
            missing_keys = []
            for key in list(self.signature.parameters.keys()):
                if key in k_args:
                    all_args.append(k_args[key])
                elif key in tune_constexprs:
                    all_args.append(tune_constexprs[key])
                elif key in heur_constexprs:
                    all_args.append(heur_constexprs[key])
                elif key in constexprs:
                    all_args.append(constexprs[key])
                else:
                    missing_keys.append(key)
                if len(missing_keys):
                    raise RuntimeError(
                        f"[libentry]: probably a bug, the following kernel params where not captured: {missing_keys}"
                    )
            kernel[grid[0:3]](*all_args)
        else:
            kernel[grid[0:3]](*k_args.values())
        return kernel, constexprs

    def _init_cached_binding(self):
        import torch

        self._launch_plans = {}
        self._binding_tensor_type = torch.Tensor
        self._binding_scalar_types = (int, bool, float, str, type(None))
        self._binding_param_names = tuple(p.name for p in self.jit_function.params)
        self._binding_param_kinds = tuple(
            0 if p.is_constexpr else 2 if p.do_not_specialize else 1
            for p in self.jit_function.params
        )
        self._binding_param_defaults = tuple(
            p.default for p in self.jit_function.params
        )
        self._binding_dtype_names = {}

    def _run_cached(self, args, kwargs):
        """Bind ordinary tensor/scalar launches without rebuilding OrderedDicts.

        Cold entries and descriptors still use the complete generic path. The
        key preserves tensor alignment, scalar specialization, integer widths,
        defaults and FlagTune dtype identity. Plans store constants only; each
        launch supplies its current tensors and unspecialized scalar values.
        """
        count = len(args)
        if count > len(self._binding_param_names):
            return None
        keys = ([], [], [])
        dtype_names = []
        for kind, value in zip(self._binding_param_kinds, args):
            if not (
                isinstance(value, self._binding_tensor_type)
                or type(value) in self._binding_scalar_types
            ):
                return None
            if kind == 0 and isinstance(value, self._binding_tensor_type):
                return None
            keys[kind].append(value)
            if self._has_flagtune_tuner and isinstance(
                value, self._binding_tensor_type
            ):
                dtype = value.dtype
                name = self._binding_dtype_names.get(dtype)
                if name is None:
                    name = self._binding_dtype_names[dtype] = str(dtype)
                dtype_names.append(name)
        for name, kind, default in zip(
            self._binding_param_names[count:],
            self._binding_param_kinds[count:],
            self._binding_param_defaults[count:],
        ):
            value = kwargs.get(name, default)
            if value is inspect._empty:
                continue
            if not (
                isinstance(value, self._binding_tensor_type)
                or type(value) in self._binding_scalar_types
            ):
                return None
            if kind == 0 and isinstance(value, self._binding_tensor_type):
                return None
            keys[kind].append(value)
            if self._has_flagtune_tuner and isinstance(
                value, self._binding_tensor_type
            ):
                dtype = value.dtype
                name = self._binding_dtype_names.get(dtype)
                if name is None:
                    name = self._binding_dtype_names[dtype] = str(dtype)
                dtype_names.append(name)
        if self._has_flagtune_tuner:
            keys[0].append(("flagtune_dtypes",) + tuple(dtype_names))
        # Generic order is specialized, unspecialized, then constexpr values,
        # followed by the compile options exactly as the generic path keys them.
        entry_key = self.key(keys[1], keys[2], keys[0]) + self._launch_options_key(
            kwargs
        )
        device_index = torch_device_fn.current_device()
        if self._has_flagtune_tuner:
            self._apply_flagtune(device_index, args, kwargs)
        cache = (
            self._cpu_cache
            if device_index == "cpu"
            else self.kernel_cache[device_index]
        )
        entry = cache.get(entry_key)
        if entry is None:
            return None
        kernel, constexprs, tune_constexprs, heur_constexprs, hooks = entry
        plan_key = (device_index, entry_key, count)
        saved = self._launch_plans.get(plan_key)
        if saved is None or saved[0] is not entry:
            defaults = []
            for name, default in zip(
                self._binding_param_names[count:], self._binding_param_defaults[count:]
            ):
                if default is inspect._empty:
                    if name in tune_constexprs:
                        default = tune_constexprs[name]
                    elif name in heur_constexprs:
                        default = heur_constexprs[name]
                    else:
                        default = constexprs.get(name, inspect._empty)
                defaults.append((name, default))
            saved = (entry, tuple(defaults))
            self._launch_plans[plan_key] = saved
        all_args = list(args)
        for name, default in saved[1]:
            value = kwargs.get(name, default)
            if value is inspect._empty:
                return None
            all_args.append(value)
        grid = kwargs["grid"]
        if callable(grid):
            grid = grid({**dict(zip(self.arg_names, args)), **kwargs, **constexprs})
        grid = grid + (1, 1)
        if hooks:
            hook_nargs = {**dict(zip(self.arg_names, args)), **kwargs}
            for pre_hook, hook_kwargs in hooks:
                pre_hook({**hook_nargs, **hook_kwargs})
        kernel[grid[:3]](*all_args)
        return kernel, constexprs


def find_flagtune_benchmark_target(
    public_operator: Callable[..., Any], op_id: str, variant: str
) -> Tuple["LibEntry", LibTuner]:
    """Resolve one benchmarkable LibTuner from public operator metadata.

    Args:
        public_operator: Callable exported from the trusted ``flag_gems`` public
            namespace. Its defining backend module is the only module inspected.
        op_id: Exact globally namespaced operator identity expected on the tuner.
        variant: Exact implementation/model variant expected on the tuner.

    Returns:
        The unique outer :class:`LibEntry` and nested :class:`LibTuner` pair.

    Raises:
        RuntimeError: If no target or multiple distinct tuners match. This makes
            stale YAML/kernel bindings fail before any benchmark state changes.

    Notes:
        YAML never supplies a module or attribute path. The module comes from a
        public callable already selected by FlagGems runtime dispatch.
    """
    module = importlib.import_module(public_operator.__module__)
    candidates: Dict[int, Tuple[LibEntry, LibTuner]] = {}
    for outer in vars(module).values():
        if not isinstance(outer, LibEntry):
            continue
        current = outer.fn
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if (
                isinstance(current, LibTuner)
                and current._flagtune_op_id == op_id
                and current._flagtune_variant == variant
            ):
                candidates[id(current)] = (outer, current)
            current = getattr(current, "fn", None)
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected one LibTuner for op_id={op_id!r}, "
            f"variant={variant!r}; found {len(candidates)}"
        )
    return next(iter(candidates.values()))


def clear_libentry_dispatch_cache(entry: "LibEntry") -> None:
    """Clear one LibEntry's device and CPU dispatch caches before benchmarking.

    Args:
        entry: Trusted :class:`LibEntry` returned by
            :func:`find_flagtune_benchmark_target`.

    Returns:
        ``None``.  GPU kernel-cache mappings and the CPU dispatch mapping are
        mutated in place.

    Usage:
        The generic FlagTune worker calls this before each shape so the public
        operator re-enters dispatch and invokes the currently configured tuner
        instead of returning a wrapper cached by an earlier shape.

    Notes:
        This helper does not clear compiled Triton binaries, LibTuner's SQLite
        config/benchmark caches, or global FlagTune proposer pools.  It is meant
        only for controlled offline benchmarking, not concurrent production
        dispatch.
    """
    for cache in entry.kernel_cache:
        cache.clear()
    entry._cpu_cache.clear()
    plans = getattr(entry, "_launch_plans", None)
    if plans is not None:
        plans.clear()


def libentry(*, cache_binding=False, cache_miss_fallback=None):
    """Decorate a kernel, optionally caching warm-launch argument binding.

    Disabled by default. Cold launches and unsupported arguments use the
    ordinary LibEntry path. A miss callback may handle a launch without
    populating the cache.
    """

    def decorator(fn):
        return LibEntry(
            fn, cache_miss_fallback=cache_miss_fallback, cache_binding=cache_binding
        )

    return decorator
