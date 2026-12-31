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

import gc
import importlib
import importlib.util
import inspect
import multiprocessing
import os
import signal
import sqlite3
import sys
import threading
import time
import weakref
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
from triton import language as tl

import flag_gems
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.code_cache import config_cache_dir
from flag_gems.utils.libentry import (
    LibTuner,
    LibTunerRunMode,
    libcache,
    major_version,
    minor_version,
)

libentry_mod = importlib.import_module("flag_gems.utils.libentry")


cost_model_mod = importlib.import_module("flag_gems.flagtune.inference.cost_model")
flagtune_runtime_mod = importlib.import_module("flag_gems.runtime.flagtune")
_REAL_ENSURE_PROPOSER = cost_model_mod.ensure_proposer
HAS_FLAGTREE_FLAGTUNE = importlib.util.find_spec("triton.flagtune") is not None
requires_flagtree_flagtune = pytest.mark.skipif(
    not HAS_FLAGTREE_FLAGTUNE,
    reason="test requires the optional FlagTree FlagTune package",
)


@pytest.fixture(autouse=True)
def isolate_cost_model_state(monkeypatch):
    """Mode resolution must not probe; each test owns independent fuse state."""
    # Each test owns independent AUTO cooldown state.
    monkeypatch.setattr(cost_model_mod, "_COST_MODEL_DISABLED_OPS", set())
    monkeypatch.setattr(cost_model_mod, "_COST_MODEL_RETRY_AFTER", {})
    monkeypatch.setattr(cost_model_mod, "_COST_MODEL_IDENTITIES", {})
    monkeypatch.setattr(cost_model_mod, "_FLAGTUNE_AVAILABILITY", None)

    def unexpected_probe(*args, **kwargs):
        raise AssertionError("mode resolution must not probe a model package")

    monkeypatch.setattr(
        cost_model_mod,
        "ensure_proposer",
        unexpected_probe,
    )


def test_entry_explicit_constexpr_value_is_in_do_not_specialize_key():
    # Triton still specializes explicit constexpr objects on a parameter with
    # do_not_specialize. Different values must not hit LibEntry's old binary.
    entry = SimpleNamespace(divisibility=16)

    def key(value):
        return libentry_mod.LibEntry.key(entry, [], [value], [])

    assert key(tl.constexpr(16)) != key(tl.constexpr(32))
    assert key(tl.constexpr(32)) == key(tl.constexpr(32))
    assert key(tl.constexpr(True)) != key(tl.constexpr(1))
    assert key(16) == key(32)
    assert key(tl.constexpr(16)) != key(16)


def test_entry_explicit_constexpr_dispatch_separates_constants(monkeypatch):
    @triton.jit(do_not_specialize=["scale"])
    def kernel(output, scale):
        pass

    entry = libentry_mod.LibEntry(kernel)
    monkeypatch.setattr(libentry_mod.torch_device_fn, "current_device", lambda: "cpu")
    compiled = []

    class Compiled:
        def __getitem__(self, grid):
            return lambda *args: None

    def compile_kernel(*args, **kwargs):
        result = Compiled()
        compiled.append(result)
        return result

    monkeypatch.setattr(kernel, "run", compile_kernel)
    first, _ = entry.run(7, tl.constexpr(16), grid=(1,))
    second, _ = entry.run(7, tl.constexpr(32), grid=(1,))
    again, _ = entry.run(7, tl.constexpr(16), grid=(1,))
    assert first is again and first is not second
    assert len(compiled) == len(entry._cpu_cache) == 2


def test_libentry_uses_process_local_lock():
    if flag_gems.vendor_name == "ascend":
        assert softmax_kernel_inner.lock is libentry_mod._ASCEND_FIRST_RUN_LOCK
    else:
        assert type(softmax_kernel_inner.lock) is type(threading.Lock())


def test_libentry_replaces_inherited_lock(monkeypatch):
    monkeypatch.setattr(libentry_mod, "_new_entry_lock", threading.Lock)
    entry = libentry()(softmax_kernel_inner.jit_function)
    inherited_lock = entry.lock
    inherited_lock.acquire()
    entry._lock_pid = -1
    entry._cpu_cache["old-process"] = object()
    entry._ensure_process_lock()
    assert entry.lock is not inherited_lock
    assert entry.lock.acquire(blocking=False)
    entry.lock.release()
    inherited_lock.release()
    assert not entry._cpu_cache


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
@pytest.mark.parametrize("vendor", ["nvidia", "ascend"])
def test_libentry_fork_child_first_calls_share_one_lock(monkeypatch, vendor):
    monkeypatch.setattr(libentry_mod.device, "vendor_name", vendor)
    # Exercise the real run/initialization path without touching a device runtime.
    entry = object.__new__(libentry_mod.LibEntry)
    entry.lock = libentry_mod._new_entry_lock()
    entry._lock_pid = os.getpid()
    entry._cache_binding = True
    entry._flagtune_state = object()
    clears = []

    class CountingCache(dict):
        def clear(self):
            clears.append(id(self))
            # Let the other first caller reach the initialization guard.
            time.sleep(0.01)
            super().clear()

    entry.kernel_cache = (CountingCache(old=1),)
    entry._cpu_cache = CountingCache(old=1)
    entry._launch_plans = CountingCache(old=1)
    entry._run_cached = lambda args, kwargs: id(entry.lock)
    inherited_lock = entry.lock
    inherited_lock.acquire()
    ctx = multiprocessing.get_context("fork")
    receiver, sender = ctx.Pipe(duplex=False)

    def child():
        barrier = threading.Barrier(2)
        results = []

        def first_call():
            barrier.wait(timeout=5)
            results.append(entry.run(grid=(1,)))

        workers = [threading.Thread(target=first_call) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=5)
        sender.send(
            (
                results,
                clears,
                entry.lock is not inherited_lock
                and (
                    vendor != "ascend"
                    or entry.lock is libentry_mod._ASCEND_FIRST_RUN_LOCK
                ),
                entry._lock_pid == os.getpid(),
                entry._flagtune_state is None,
                all(
                    not cache
                    for cache in (
                        *entry.kernel_cache,
                        entry._cpu_cache,
                        entry._launch_plans,
                    )
                ),
            )
        )
        sender.close()

    process = ctx.Process(target=child)
    try:
        # The child must also replace an inherited initialization gate.
        with libentry_mod._PROCESS_INIT_LOCK:
            process.start()
        sender.close()
        assert receiver.poll(15), "child initialization did not complete"
        results, clears, fresh_lock, fresh_pid, reset_tune, empty_caches = (
            receiver.recv()
        )
        process.join(timeout=5)
        assert process.exitcode == 0
        assert len(results) == 2 and results[0] == results[1]
        assert len(clears) == 3 and len(set(clears)) == 3
        assert fresh_lock and fresh_pid and reset_tune and empty_caches
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        receiver.close()
        sender.close()
        inherited_lock.release()


# not_raises is copied from https://gist.github.com/oisinmulvihill/45c14271fad7794a4a52516ecb784e69
@contextmanager
def not_raises(ExpectedException):
    try:
        yield

    except ExpectedException as error:
        raise AssertionError(f"Raised exception {error} when it should not!")

    except Exception as error:
        raise AssertionError(f"An unexpected exception {error} raised.")


def test_flagtune_environment_controls_operator_selection(monkeypatch):
    """Apply global and per-operator selection using each operator's capability."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setenv("FLAGTUNE_INCLUDE", "")
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE", "0")

    assert flagtune_runtime_mod.flagtune_enabled("mm") is False

    monkeypatch.setenv("USE_FLAGTUNE", "1")

    assert flagtune_runtime_mod.flagtune_enabled("mm") is True

    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    flagtune_runtime_mod.flagtune(include=["mm"])
    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=False)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )
    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.COST_MODEL
    )

    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")
    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )


@pytest.mark.parametrize(
    ("supports_cost_model", "use_flagtune", "use_cost_model", "expected"),
    [
        (False, None, None, "default"),
        (False, None, "0", "default"),
        (False, None, "1", "default"),
        (False, "0", None, "default"),
        (False, "0", "0", "default"),
        (False, "0", "1", "default"),
        (False, "1", None, "expanded"),
        (False, "1", "0", "expanded"),
        (False, "1", "1", "expanded"),
        (True, None, None, "cost_model"),
        (True, None, "0", "expanded"),
        (True, None, "1", "cost_model"),
        (True, "0", None, "default"),
        (True, "0", "0", "default"),
        (True, "0", "1", "default"),
        (True, "1", None, "cost_model"),
        (True, "1", "0", "expanded"),
        (True, "1", "1", "cost_model"),
    ],
)
def test_tuning_mode_environment_matrix(
    monkeypatch,
    supports_cost_model,
    use_flagtune,
    use_cost_model,
    expected,
):
    """Cover every switch combination for adapted and unadapted operators."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    if use_cost_model is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", use_cost_model)

    mode = flagtune_runtime_mod.resolve_tuning_mode(
        "mm", supports_cost_model=supports_cost_model
    )

    assert mode.value == expected


@pytest.mark.parametrize(
    ("use_flagtune", "use_cost_model", "expected"),
    [
        (None, None, "cost_model"),
        (None, "0", "expanded"),
        (None, "1", "cost_model"),
        ("0", None, "default"),
        ("0", "0", "default"),
        ("0", "1", "default"),
        ("1", None, "cost_model"),
        ("1", "0", "expanded"),
        ("1", "1", "cost_model"),
    ],
)
def test_tuning_mode_defers_missing_package_handling_to_policy(
    monkeypatch,
    use_flagtune,
    use_cost_model,
    expected,
):
    """Model availability must not override intent during mode selection."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    if use_cost_model is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", use_cost_model)

    mode = flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)

    assert mode.value == expected


@pytest.mark.parametrize("source", ["api", "env"])
@pytest.mark.parametrize(
    ("include", "selected"),
    [
        ("router_gemm", {"router_gemm"}),
        ("mv", {"mv", "mv_row", "mv_column", "mv_reduce"}),
        ("mv_column", {"mv_column"}),
    ],
)
def test_flagtune_public_operator_selection(monkeypatch, source, include, selected):
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    if source == "api":
        monkeypatch.setenv("FLAGTUNE_INCLUDE", "")
        flag_gems.flagtune(include=[include])
        assert os.environ["FLAGTUNE_INCLUDE"] == include
    else:
        monkeypatch.setenv("FLAGTUNE_INCLUDE", include)

    # Check the unadapted path as well: this selects the reduce kernel's space
    # and the fallback space when an adapted kernel cannot use its model.
    names = ("router_gemm", "mv", "mv_row", "mv_column", "mv_reduce", "mm")
    assert {
        name for name in names if flagtune_runtime_mod.flagtune_enabled(name)
    } == selected


def test_flagtune_registered_include_group(monkeypatch):
    settings = flagtune_runtime_mod
    monkeypatch.setattr(settings, "_flagtune_op_registry", {})
    monkeypatch.setattr(settings, "_registry_revision", 0)
    monkeypatch.setattr(settings, "_include_ops", None)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.setenv("FLAGTUNE_INCLUDE", "")

    settings.register_flagtune_op("projection")
    settings.register_flagtune_op("projection_bias")
    flag_gems.flagtune(include=["projection"])
    settings.register_flagtune_op("reduce_partials", include_group="projection")
    assert settings.flagtune_enabled("reduce_partials")
    assert not settings.flagtune_enabled("projection_bias")

    flag_gems.flagtune(include=["reduce_partials"])
    assert settings.flagtune_enabled("reduce_partials")
    assert not settings.flagtune_enabled("projection")
    with pytest.raises(ValueError, match="Unknown FlagTune include group"):
        settings.register_flagtune_op("other", include_group="typo")


def test_legacy_fallback_honors_operator_include(monkeypatch):
    """Select Expanded for an explicitly included op after Cost Model fallback."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setenv("FLAGTUNE_INCLUDE", "mm")

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=False)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )


@pytest.mark.parametrize("use_flagtune", [None, "1"])
def test_expanded_request_does_not_probe_platform_package(monkeypatch, use_flagtune):
    """An explicit Expanded route must not require model discovery."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Expanded mode must not resolve a model package")

    monkeypatch.setattr(
        cost_model_mod,
        "ensure_proposer",
        fail_if_called,
    )

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.EXPANDED
    )


def test_adapted_operator_rejects_invalid_cost_model_setting(monkeypatch):
    """Invalid user intent is rejected before any availability check."""
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "true")

    with pytest.raises(ValueError, match="USE_FLAGTUNE_COST_MODEL"):
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)


def test_disabled_flagtune_does_not_probe_platform_package(monkeypatch):
    """Keep explicit Default mode free of device, model, and network access."""
    monkeypatch.setenv("USE_FLAGTUNE", "0")
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("disabled FlagTune must not resolve a model package")

    monkeypatch.setattr(
        cost_model_mod,
        "ensure_proposer",
        fail_if_called,
    )

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.DEFAULT
    )


def test_adapted_tuning_mode_prefers_cost_model_when_both_enabled(monkeypatch):
    """Treat both enabled switches as an explicit Cost Model request."""
    monkeypatch.setenv("USE_FLAGTUNE", "1")
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")

    assert (
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)
        is flagtune_runtime_mod.TuningMode.COST_MODEL
    )


@pytest.mark.parametrize("name", ["USE_FLAGTUNE", "USE_FLAGTUNE_COST_MODEL"])
def test_tuning_mode_rejects_non_binary_environment_values(monkeypatch, name):
    """Fail fast instead of silently treating malformed switches as disabled."""
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setenv(name, "true")

    with pytest.raises(ValueError, match=f"{name} must be 0 or 1"):
        flagtune_runtime_mod.resolve_tuning_mode("mm", supports_cost_model=True)


def test_adapted_libtuner_switches_default_expanded_and_cost_model(monkeypatch):
    """Apply all three paths through the same environment-mode resolver."""
    default_configs = [object()]
    expanded_configs = [object(), object()]

    class FakeTuner:
        __name__ = "mm"
        _flagtune_op_name = "mm"
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_yaml_path = None
        _flagtune_pre_hook = None
        _flagtune_default_configs = default_configs
        _flagtune_default_strategy = "default_strategy"
        _flagtune_mode = flagtune_runtime_mod.TuningMode.DEFAULT
        _flagtune_warned = False
        _flagtune_configs_for_mode = LibTuner._flagtune_configs_for_mode

        def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
            self.configs = configs
            self.strategy = strategy
            self._flagtune_mode = flagtune_runtime_mod.TuningMode(mode)

    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *_args, **_kwargs: {"strategy": "expanded_strategy"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime,
        "ops_get_configs",
        lambda *_args, **_kwargs: expanded_configs,
    )
    tuner = FakeTuner()

    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs

    monkeypatch.setenv("USE_FLAGTUNE", "1")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs

    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.EXPANDED
    assert tuner.configs is expanded_configs

    monkeypatch.setenv("USE_FLAGTUNE", "0")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.DEFAULT
    assert tuner.configs is default_configs


def test_libtuner_apply_defers_model_availability_to_policy(monkeypatch):
    """Applying the mode only installs configs; the policy handles missing models."""
    default_configs = [object()]
    expanded_configs = [object(), object()]

    class FakeTuner:
        __name__ = "mm"
        _flagtune_op_name = "mm"
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_yaml_path = None
        _flagtune_pre_hook = None
        _flagtune_default_configs = default_configs
        _flagtune_default_strategy = "default_strategy"
        _flagtune_mode = flagtune_runtime_mod.TuningMode.COST_MODEL
        _flagtune_warned = False
        _flagtune_configs_for_mode = LibTuner._flagtune_configs_for_mode

        def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
            self.configs = configs
            self.strategy = strategy
            self._flagtune_mode = flagtune_runtime_mod.TuningMode(mode)

    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *_args, **_kwargs: {"strategy": "expanded_strategy"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime,
        "ops_get_configs",
        lambda *_args, **_kwargs: expanded_configs,
    )
    tuner = FakeTuner()

    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs

    monkeypatch.setenv("USE_FLAGTUNE", "1")
    assert LibTuner.apply_flagtune(tuner) is True
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL
    assert tuner.configs is default_configs


@pytest.mark.parametrize(
    ("use_flagtune", "use_cost_model", "expected_mode", "use_expanded_configs"),
    [
        (None, None, "default", False),
        (None, "0", "default", False),
        (None, "1", "default", False),
        ("0", "0", "default", False),
        ("1", None, "expanded", True),
        ("1", "0", "expanded", True),
        ("1", "1", "expanded", True),
    ],
)
def test_official_triton_libtuner_uses_unadapted_routes(
    monkeypatch,
    use_flagtune,
    use_cost_model,
    expected_mode,
    use_expanded_configs,
):
    """Ignore Cost Model annotations when the FlagTree runtime is unavailable."""
    default_configs = [object()]
    expanded_configs = [object(), object()]

    class FakeTuner:
        __name__ = "mm"
        _flagtune_op_name = "mm"
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_yaml_path = None
        _flagtune_pre_hook = None
        _flagtune_default_configs = default_configs
        _flagtune_default_strategy = "default_strategy"
        _flagtune_mode = flagtune_runtime_mod.TuningMode.DEFAULT
        _flagtune_warned = False
        configs = default_configs
        _flagtune_configs_for_mode = LibTuner._flagtune_configs_for_mode

        def _set_configs_and_strategy(self, configs, strategy, *, mode=None):
            self.configs = configs
            self.strategy = strategy
            self._flagtune_mode = flagtune_runtime_mod.TuningMode(mode)

    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)
    if use_cost_model is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", use_cost_model)
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *_args, **_kwargs: {"strategy": "expanded_strategy"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime,
        "ops_get_configs",
        lambda *_args, **_kwargs: expanded_configs,
    )
    tuner = FakeTuner()

    changed = LibTuner.apply_flagtune(tuner)

    # The first call initializes the selection token even in Default mode.
    assert changed is True
    assert tuner._flagtune_mode.value == expected_mode
    expected_configs = expanded_configs if use_expanded_configs else default_configs
    assert tuner.configs is expected_configs
    assert tuner.strategy == (
        "expanded_strategy" if use_expanded_configs else "default_strategy"
    )
    assert LibTuner.apply_flagtune(tuner) is False


def softmax_inner_decorator_cascade(x, dim, dtype=None):
    assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
    dim = dim % x.ndim
    M = 1
    N = x.shape[dim]
    for i in range(dim):
        M *= x.shape[i]  # pre_dim
    inp = x.contiguous()
    if dtype is None:
        dtype = x.dtype

    out = torch.empty_like(inp, dtype=dtype)

    with torch_device_fn.device(out.device):
        grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
        softmax_kernel_inner[grid](
            out,
            inp,
            M,
            N,
            DUMMY=60,
        )
    return out


def softmax_inner_pass_kernel_arg_via_kw(x, dim, dtype=None):
    assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
    dim = dim % x.ndim
    M = 1
    N = x.shape[dim]
    for i in range(dim):
        M *= x.shape[i]  # pre_dim
    inp = x.contiguous()
    if dtype is None:
        dtype = x.dtype
    out = torch.empty_like(inp, dtype=dtype)

    grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
    softmax_kernel_inner[grid](
        out,
        inp,
        M,
        N=N,
        DUMMY=60,
    )
    return out


def softmax_inner_kernel_arg_apply_default(x, dim, dtype=None):
    assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
    dim = dim % x.ndim
    M = 1
    N = x.shape[dim]
    for i in range(dim):
        M *= x.shape[i]  # pre_dim
    inp = x.contiguous()
    if dtype is None:
        dtype = x.dtype
    out = torch.empty_like(inp, dtype=dtype)

    grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
    softmax_kernel_inner[grid](
        out,
        inp,
        M,
        N,
    )
    return out


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"TILE_N": 32}),
        triton.Config({"TILE_N": 64}),
        triton.Config({"TILE_N": 128}),
        triton.Config({"TILE_N": 256}),
        triton.Config({"TILE_N": 512}),
        triton.Config({"TILE_N": 1024}),
    ],
    key=["N"],
)
@triton.heuristics(
    values={
        "TILE_M": lambda args: 1024 // args["TILE_N"],
        "ONE_TILE_PER_CTA": lambda args: args["TILE_N"] >= args["N"],
    },
)
@triton.jit
def softmax_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
    DUMMY=42,
):
    _ = DUMMY
    pid_m = tl.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offset = m_offsets[:, None] * N + n_offsets
        input_ptrs = input_ptr + offset
        mask = (m_offsets[:, None] < M) & (n_offsets < N)
        inp = tl.load(input_ptrs, mask=mask, other=-float("inf"))
        m = tl.max(inp, 1)
        e = tl.exp(inp - m[:, None])
        z = tl.sum(e, 1)
        out = e / z[:, None]
        output_ptrs = output_ptr + offset
        tl.store(output_ptrs, out, mask=mask)
    else:
        m = tl.full([TILE_M], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_M], value=0.0, dtype=tl.float32)

        n_offsets = tl.arange(0, TILE_N)
        offset = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            input_ptrs = input_ptr + offset
            inp = tl.load(input_ptrs, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m, tl.max(inp, 1))
            alpha = m - m_new
            z = z * tl.exp(alpha) + tl.sum(tl.exp(inp - m_new[:, None]), axis=1)
            m = m_new
            n_offsets += TILE_N
            offset += TILE_N

        n_offsets = tl.arange(0, TILE_N)
        offset = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            input_ptrs = input_ptr + offset
            inp = tl.load(input_ptrs, mask=mask, other=-float("inf"))
            o = tl.exp(inp - m[:, None]) / z[:, None]
            output_ptrs = output_ptr + offset
            tl.store(output_ptrs, o, mask=mask)
            n_offsets += TILE_N
            offset += TILE_N


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_decorator_cascade():
    # to test inner decorator can use arguments supplied by outer decorator
    # and grid function can use arguments supplied by all the decorator
    x = torch.randn((128, 128, 128), device=flag_gems.device)
    with not_raises(KeyError):
        _ = softmax_inner_decorator_cascade(x, dim=2)


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_pass_kernel_arg_via_kw():
    x = torch.randn((128, 128, 128), device=flag_gems.device)
    with not_raises(KeyError):
        _ = softmax_inner_pass_kernel_arg_via_kw(x, dim=2)


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_kernel_arg_apply_default():
    x = torch.randn((128, 128, 128), device=flag_gems.device)
    with not_raises(KeyError):
        _ = softmax_inner_kernel_arg_apply_default(x, dim=2)


class TaskThread(threading.Thread):
    def __init__(self, func, args):
        threading.Thread.__init__(self)
        self.func = func
        self.args = args

    def run(self):
        return self.func(*self.args)


def run_two_threads():
    devices = [0, 0]
    fs = []

    def task_fn(dev):
        x = torch.randn((128, 128, 128), device=dev)
        return softmax_inner_decorator_cascade(x, 1)

    for dev in devices:
        work = TaskThread(task_fn, (dev,))
        work.start()
        fs.append(work)

    for i in range(len(fs)):
        fs[i].join()


@pytest.mark.skipif(flag_gems.vendor_name == "kunlunxin", reason="Issue #2825")
def test_threadsafety():
    for i in range(100):
        with not_raises(Exception):
            run_two_threads()


DESCRIPTOR_KEY = ("TensorDescriptor", torch.float16, (2, 3), (3, 1), (1, 3), "zero")


class ResolvedDescriptor:
    """Stands in for the descriptor class resolved from the active Triton."""

    __hash__ = None
    shape = (2, 3)
    strides = (3, 1)
    block_shape = (1, 3)
    padding = "zero"

    def __init__(self, dtype=torch.float16):
        self.base = SimpleNamespace(dtype=dtype)


@pytest.fixture
def descriptor_module(monkeypatch):
    module = SimpleNamespace(TensorDescriptor=ResolvedDescriptor)
    monkeypatch.setitem(sys.modules, "triton.tools.tensor_descriptor", module)
    monkeypatch.setattr(libentry_mod, "_TENSOR_DESCRIPTOR_TYPE", None)
    return module


def test_descriptor_cache_key_uses_resolved_type(descriptor_module):
    """Resolved Triton descriptor types use the structural cache key."""

    class TensorDescriptor:
        shape = (9,)

    resolved = ResolvedDescriptor()
    same_name = TensorDescriptor()

    assert libentry_mod._descriptor_cache_key(resolved) == DESCRIPTOR_KEY
    assert libentry_mod._descriptor_cache_key(same_name) is same_name


def test_descriptor_cache_key_without_descriptor_module(monkeypatch):
    monkeypatch.setattr(libentry_mod, "_TENSOR_DESCRIPTOR_TYPE", None)
    monkeypatch.setitem(sys.modules, "triton.tools.tensor_descriptor", None)
    monkeypatch.setattr(libentry_mod, "_TENSOR_DESCRIPTOR_TYPE", None)
    value = object()
    assert libentry_mod._descriptor_cache_key(value) is value


@pytest.mark.parametrize("has_error_class", [False, True])
def test_model_bundle_missing_error_supports_older_flagtree(
    monkeypatch, has_error_class
):
    class MissingBundleError(Exception):
        pass

    loader = SimpleNamespace()
    if has_error_class:
        loader.ModelBundleMissingError = MissingBundleError
    monkeypatch.setitem(sys.modules, "triton.flagtune.runtime.model_loader", loader)
    expected = (
        MissingBundleError
        if has_error_class
        else cost_model_mod.NoModelBundleMissingError
    )
    assert cost_model_mod.model_bundle_missing_error() is expected


def test_libentry_key_without_vendor_hook(monkeypatch):
    """Tensor-like arguments key on dtype and pointer alignment."""
    monkeypatch.setattr(libentry_mod, "device", SimpleNamespace(vendor_name="nvidia"))
    entry = SimpleNamespace(
        divisibility=16, _tensor_spec_fn=libentry_mod.LibEntry._resolve_tensor_spec_fn()
    )

    aligned = SimpleNamespace(dtype="f32", data_ptr=lambda: 32)
    misaligned = SimpleNamespace(dtype="f32", data_ptr=lambda: 33)

    assert libentry_mod.LibEntry.key(entry, (aligned, misaligned, 7), (), ()) == (
        ("f32", True),
        ("f32", False),
        (int, 7),
    )


@pytest.mark.parametrize("backend_state", ["missing", "no_hook", "with_hook"])
def test_libentry_key_with_hygon_backend(monkeypatch, backend_state):
    """Resolve optional Hygon tensor specialization when creating the entry."""
    backend = SimpleNamespace()
    if backend_state == "with_hook":
        backend.get_tensor_specialization = lambda arg: "hcu"
    monkeypatch.setattr(libentry_mod, "device", SimpleNamespace(vendor_name="hygon"))
    monkeypatch.setattr(triton.backends, "hcu", SimpleNamespace(), raising=False)
    monkeypatch.setitem(
        sys.modules,
        "triton.backends.hcu.compiler",
        None if backend_state == "missing" else SimpleNamespace(HIPBackend=backend),
    )
    entry = SimpleNamespace(
        divisibility=16, _tensor_spec_fn=libentry_mod.LibEntry._resolve_tensor_spec_fn()
    )
    tensor = SimpleNamespace(dtype="f32", data_ptr=lambda: 32)
    tensor_key = ("f32", True, "hcu") if backend_state == "with_hook" else ("f32", True)

    assert libentry_mod.LibEntry.key(entry, (tensor, 7), (), ()) == (
        tensor_key,
        (int, 7),
    )


def test_libentry_key_normalizes_descriptor_arguments(descriptor_module):
    """Normalize descriptors before composing the public LibEntry key."""
    descriptor = ResolvedDescriptor()
    entry = SimpleNamespace(divisibility=16)

    key = libentry_mod.LibEntry.key(
        entry,
        (descriptor,),
        (descriptor, 7),
        (descriptor,),
    )
    assert key == ((tuple, DESCRIPTOR_KEY), tuple, "i32", DESCRIPTOR_KEY)
    hash(key)


@pytest.mark.parametrize("keyword_first", [False, True])
@pytest.mark.parametrize("cache_binding", [False, True])
@pytest.mark.parametrize("has_flagtune_tuner", [False, True])
def test_libentry_run_normalizes_keyword_descriptors(
    monkeypatch, descriptor_module, keyword_first, cache_binding, has_flagtune_tuner
):
    """Both calling styles share a cache key and pass real descriptors on launch."""

    @triton.jit
    def kernel(a_desc):
        pass

    entry = libentry_mod.LibEntry(kernel, cache_binding=cache_binding)
    entry._has_flagtune_tuner = has_flagtune_tuner
    monkeypatch.setattr(entry, "_apply_flagtune", lambda device=None, *args: None)
    monkeypatch.setattr(libentry_mod.torch_device_fn, "current_device", lambda: "cpu")
    launches = []
    compiled_calls = []

    class FakeCompiledKernel:
        def __getitem__(self, grid):
            return lambda *args: launches.append((grid, args))

    compiled = FakeCompiledKernel()

    def fake_run(*args, **kwargs):
        compiled_calls.append((args, kwargs))
        return compiled

    monkeypatch.setattr(kernel, "run", fake_run)
    descriptor = ResolvedDescriptor()
    descriptor.base = torch.empty(1, dtype=torch.bfloat16, device="cpu")
    for keyword in (keyword_first, not keyword_first):
        if keyword:
            entry.run(a_desc=descriptor, grid=(1,))
        else:
            entry.run(descriptor, grid=(1,))
    assert len(compiled_calls) == 1
    assert launches == [((1, 1, 1), (descriptor,))]
    assert len(entry._cpu_cache) == 1
    if has_flagtune_tuner:
        assert next(iter(entry._cpu_cache))[-1] == (
            "flagtune_dtypes",
            "torch.bfloat16",
        )

    # Equal descriptor layouts with different input dtypes must not reuse the
    # compiled kernel, including when the descriptor is passed by keyword.
    descriptor_fp16 = ResolvedDescriptor()
    descriptor_fp16.base = torch.empty(1, dtype=torch.float16, device="cpu")
    entry.run(a_desc=descriptor_fp16, grid=(1,))
    assert len(compiled_calls) == 2
    assert len(entry._cpu_cache) == 2


def test_libentry_key_orders_specialization_then_dns_then_constexpr():
    """Pin the specialization, non-specialization and constexpr key order."""
    entry = SimpleNamespace(divisibility=16)

    assert libentry_mod.LibEntry.key(entry, ("a",), (7,), ("const", 3)) == (
        (str, "a"),
        "i32",
        "const",
        3,
    )


def test_libentry_key_buckets_integers_by_triton_width():
    """Reproduce Triton's integer bucketing for do-not-specialize arguments."""
    entry = SimpleNamespace(divisibility=16)
    tensor = SimpleNamespace(dtype="f16", data_ptr=lambda: 0)
    assert libentry_mod.LibEntry.key(
        entry, (), (0, 2**31 - 1, 2**31, 2**63, tensor, "text"), ()
    ) == (
        "i32",
        "i32",
        "i64",
        "u64",
        "f16",
        str,
    )


def test_libentry_launch_options_key_selects_compile_options():
    """Only non-parameter keywords are keyed, independent of their order."""
    entry = SimpleNamespace(_kernel_params=frozenset({"x", "BLOCK"}))
    launch = dict(grid=(4,), warmup=False, BLOCK=64, num_warps=4, num_stages=2)

    key = libentry_mod.LibEntry._launch_options_key(entry, launch)

    assert key == (("num_stages", "2"), ("num_warps", "4"))
    assert key == libentry_mod.LibEntry._launch_options_key(
        entry, dict(reversed(launch.items()))
    )
    assert libentry_mod.LibEntry._launch_options_key(entry, {"grid": (4,)}) == ()
    hash(libentry_mod.LibEntry._launch_options_key(entry, {"cluster_dims": [1, 1, 1]}))


@pytest.mark.parametrize("cache_binding", [False, True])
def test_libentry_run_separates_compile_options(monkeypatch, cache_binding):
    """A launch must run a kernel compiled with the options it asked for."""

    @triton.jit
    def kernel(n, BLOCK: tl.constexpr):
        pass

    entry = libentry_mod.LibEntry(kernel, cache_binding=cache_binding)
    monkeypatch.setattr(libentry_mod.torch_device_fn, "current_device", lambda: "cpu")
    compiled_with = []
    launched_with = []

    class FakeCompiledKernel:
        def __init__(self, num_stages):
            self.num_stages = num_stages

        def __getitem__(self, grid):
            return lambda *args: launched_with.append(self.num_stages)

    def fake_compile(*args, **kwargs):
        compiled_with.append(kwargs.get("num_stages"))
        return FakeCompiledKernel(kwargs.get("num_stages"))

    monkeypatch.setattr(kernel, "run", fake_compile)
    cached_launches = []
    run_cached = entry._run_cached

    def spy_run_cached(args, kwargs):
        result = run_cached(args, kwargs)
        cached_launches.append(result is not None)
        return result

    monkeypatch.setattr(entry, "_run_cached", spy_run_cached)
    for num_stages in (2, 5, 2, 5):
        entry.run(8, BLOCK=64, grid=(1,), num_stages=num_stages)

    # The first launch of each option compiles through `kernel.run`; the repeats
    # must hit the entry built with the same option, on either binding path.
    assert compiled_with == [2, 5]
    assert launched_with == [2, 5]
    assert len(entry._cpu_cache) == 2
    # The cached binder keys entries exactly as the generic path stores them, or
    # it would miss every launch that carries an option and never engage. Whether
    # it engages is `entry._cache_binding`, not the `cache_binding` that was
    # asked for: the binder only exists on the Triton versions whose launch
    # convention it follows, and `_run_cached` is never called on the others.
    expected = [False, False, True, True] if entry._cache_binding else []
    assert cached_launches == expected


def test_hash_generation():
    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
            triton.Config({"TILE_N": 128}),
            triton.Config({"TILE_N": 256}),
            triton.Config({"TILE_N": 512}),
            triton.Config({"TILE_N": 1024}),
        ],
        key=["x"],
    )
    @triton.jit
    def kernel_a(x, y):
        return x + y + 1

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
            triton.Config({"TILE_N": 128}),
            triton.Config({"TILE_N": 256}),
            triton.Config({"TILE_N": 512}),
            triton.Config({"TILE_N": 1024}),
        ],
        key=["x"],
    )
    @triton.jit
    def kernel_b(x, y):
        return x + y

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
            triton.Config({"TILE_N": 128}),
            triton.Config({"TILE_N": 256}),
            triton.Config({"TILE_N": 512}),
            triton.Config({"TILE_N": 1024}),
        ],
        key=["x"],
    )
    @triton.jit
    def kernel_a_copy(x, y):
        return x + y + 1

    assert kernel_a.kernel_hash != kernel_a_copy.kernel_hash
    assert kernel_a.kernel_hash != kernel_b.kernel_hash


def test_hash_changes_when_dependency_modified():
    @triton.jit
    def sub_func(x, y):
        return x + y

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
        ],
        key=["x"],
    )
    @triton.jit
    def main_kernel(x, y):
        return sub_func(x, y) * 2

    original_hash = main_kernel.kernel_hash

    @triton.jit
    def sub_func(x, y):  # noqa:F811
        return x + y + 1

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
        ],
        key=["x"],
    )
    @triton.jit
    def main_kernel(x, y):
        return sub_func(x, y) * 2

    modified_hash = main_kernel.kernel_hash

    assert original_hash != modified_hash, (
        f"Expected different hashes when sub-function changes, "
        f"but got same hash: {original_hash}"
    )
    original_hash = modified_hash

    @triton.jit
    def sub_func(x, y, z=0):  # noqa:F811
        return x + y + z

    @libtuner(
        configs=[
            triton.Config({"TILE_N": 32}),
            triton.Config({"TILE_N": 64}),
        ],
        key=["x"],
    )
    @triton.jit
    def main_kernel(x, y):
        return sub_func(x, y) * 2

    modified_hash = main_kernel.kernel_hash
    assert original_hash != modified_hash, (
        f"Expected different hashes when sub-function changes, "
        f"but got same hash: {original_hash}"
    )


def test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled(monkeypatch):
    """Use exhaustive legacy tuning when expanded FlagTune is enabled."""
    configs = [
        triton.Config({"BLOCK": 4}),
        triton.Config({"BLOCK": 2}),
    ]
    called = False

    class FakeTuner:
        """Expose only the routing metadata required by the FlagTune policy."""

        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_name = "mm"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_pre_hook = None

    def fail_if_called(_op_id, _variant):
        """Record and reject any unexpected model-backed proposer lookup."""
        nonlocal called
        called = True
        raise AssertionError("FlagTree proposer should not be used")

    monkeypatch.setenv("USE_FLAGTUNE", "1")
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")
    monkeypatch.setattr(cost_model_mod, "ensure_proposer", fail_if_called)

    best_config, timings = LibTuner.get("flagtune").policy(
        FakeTuner(),
        lambda cfg: [cfg.kwargs["BLOCK"]],
        configs,
        (),
        {},
    )

    assert best_config.kwargs["BLOCK"] == 2
    assert len(timings) == 2
    assert called is False


def test_official_triton_treats_model_annotation_as_unadapted(monkeypatch):
    """Keep default tuning usable when official Triton has no Cost Model."""

    class FakeTuner:
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_name = "mm"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"

    observed = {}

    def resolve_mode(op_name, *, supports_cost_model):
        observed.update(
            op_name=op_name,
            supports_cost_model=supports_cost_model,
        )
        return flagtune_runtime_mod.TuningMode.DEFAULT

    def fail_if_called():
        raise AssertionError("official Triton must not load Cost Model modules")

    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", False)
    monkeypatch.setattr(libentry_mod.runtime, "resolve_tuning_mode", resolve_mode)
    monkeypatch.setattr(cost_model_mod, "available", fail_if_called)

    best_config, timings = LibTuner.get("flagtune").policy(
        FakeTuner(),
        lambda cfg: [cfg.kwargs["BLOCK"]],
        [triton.Config({"BLOCK": 8})],
        (),
        {},
    )

    assert observed == {"op_name": "mm", "supports_cost_model": False}
    assert best_config.kwargs["BLOCK"] == 8
    assert list(timings.values()) == [[8]]


@requires_flagtree_flagtune
def test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator(monkeypatch):
    """Use the model-backed proposer by default for an adapted operator."""
    calls = {"normalize": 0, "convert": 0}

    class FakeVariantInfo:
        """Convert one synthetic feature/config schema for proposer testing."""

        param_names = ["BLOCK"]
        param_space = SimpleNamespace(validate=lambda config: True)

        @staticmethod
        def normalize_inputs(_nargs):
            """Return the stable shape consumed by the fake proposer."""
            calls["normalize"] += 1
            return {"M": 16, "N": 16, "K": 16}

        @staticmethod
        def to_config(config_dict):
            """Convert a proposed dictionary into a Triton Config."""
            calls["convert"] += 1
            return triton.Config({"BLOCK": int(config_dict["BLOCK"])})

    class FakeTuner:
        """Provide routing metadata and normalized arguments to the policy."""

        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_op_name = "mm"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"
        _flagtune_pre_hook = None
        _flagtune_dtype_resolver = staticmethod(
            lambda _arguments: (
                "bfloat16",
                "bfloat16",
                "bfloat16",
            )
        )
        arg_names = ["M", "N", "K"]
        nargs = {"M": 16, "N": 16, "K": 16}

        @staticmethod
        def _flagtune_configs_for_mode(op_name, mode):
            assert mode is flagtune_runtime_mod.TuningMode.EXPANDED
            return [triton.Config({"BLOCK": 8}), triton.Config({"BLOCK": 1})], "default"

    proposer_called = False

    def fake_proposer(_bench, _shape, _initial, _meta):
        """Record invocation and return one lower-latency synthetic config."""
        nonlocal proposer_called
        FakeVariantInfo.normalize_inputs(_shape)
        proposer_called = True
        return [{"BLOCK": 1}]

    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(cost_model_mod, "available", lambda: (True, None))
    observed_identity = {}

    def fake_ensure(identity):
        observed_identity["value"] = identity
        return fake_proposer, FakeVariantInfo()

    monkeypatch.setattr(cost_model_mod, "ensure_proposer", fake_ensure)
    # This policy unit test must not depend on the runner's backend support.
    identity_mod = importlib.import_module("triton.flagtune.contract.identity")
    monkeypatch.setattr(
        identity_mod, "discover_gpu_metadata", lambda: {"platform_key": "nvidia-h20"}
    )

    best_config, timings = LibTuner.get("flagtune").policy(
        FakeTuner(),
        lambda cfg: [cfg.kwargs["BLOCK"]],
        [triton.Config({"BLOCK": 8}), triton.Config({"BLOCK": 1})],
        (),
        {},
    )

    assert proposer_called is True
    assert observed_identity["value"].platform_key == "nvidia-h20"
    assert best_config.kwargs["BLOCK"] == 1
    assert list(timings.values()) == [1.0]
    assert calls == {"normalize": 1, "convert": 1}


@pytest.mark.parametrize(
    "failure_stage, message",
    [
        ("identity", "identity contract failed"),
        ("init", "package contract failed"),
        ("inputs", "input contract failed"),
        ("proposer", "proposer contract failed"),
        ("benchmark", "candidate benchmark failed"),
    ],
)
@requires_flagtree_flagtune
def test_enabled_flagtree_policy_propagates_contract_failures(
    monkeypatch, failure_stage, message
):
    """REQUIRED propagates failures instead of taking the AUTO fallback."""

    class FakeVariantInfo:
        param_names = ["BLOCK"]
        param_space = SimpleNamespace(validate=lambda config: True)

        @staticmethod
        def normalize_inputs(_nargs):
            if failure_stage == "inputs":
                raise RuntimeError(message)
            return {"M": 16}

        @staticmethod
        def to_config(config_dict):
            return triton.Config({"BLOCK": int(config_dict["BLOCK"])})

    class FakeTuner:
        _flagtune_op_name = None
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "gemv"
        _flagtune_pre_hook = None
        arg_names = ["M"]
        nargs = {"M": 16}

        @staticmethod
        def _flagtune_configs_for_mode(op_name, mode):
            assert mode is flagtune_runtime_mod.TuningMode.EXPANDED
            return [triton.Config({"BLOCK": 8}), triton.Config({"BLOCK": 1})], "default"

        @staticmethod
        def _flagtune_dtype_resolver(_arguments):
            if failure_stage == "identity":
                raise RuntimeError(message)
            return ("bfloat16", "bfloat16", "bfloat16")

    def proposer(_bench, _shape, _initial, _meta):
        FakeVariantInfo.normalize_inputs(_shape)
        if failure_stage == "proposer":
            raise RuntimeError(message)
        return [{"BLOCK": 1}]

    def ensure(_identity):
        if failure_stage == "init":
            raise RuntimeError(message)
        return proposer, FakeVariantInfo()

    def bench(config):
        if failure_stage == "benchmark" and config.kwargs["BLOCK"] == 1:
            raise RuntimeError(message)
        return [float(config.kwargs["BLOCK"])]

    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(cost_model_mod, "available", lambda: (True, None))
    monkeypatch.setattr(cost_model_mod, "ensure_proposer", ensure)
    monkeypatch.setattr(
        "triton.flagtune.contract.identity.discover_gpu_metadata",
        lambda: {"platform_key": "nvidia-h20"},
    )

    with pytest.raises(RuntimeError, match=message):
        LibTuner.get("flagtune").policy(
            FakeTuner(),
            bench,
            [triton.Config({"BLOCK": 8}), triton.Config({"BLOCK": 1})],
            (),
            {},
        )


@requires_flagtree_flagtune
@pytest.mark.parametrize("phase", ["preload", "postload"])
@pytest.mark.parametrize("setting", [None, "1", " 1 "])
def test_cost_model_failures_fuse_only_auto(monkeypatch, capsys, phase, setting):
    FlagTuneError = pytest.importorskip(
        "triton.flagtune.runtime.errors",
        reason="AUTO fuse tests require FlagTree's unified runtime errors",
    ).FlagTuneError

    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    if setting is None:
        monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", setting)
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    tuner = SimpleNamespace(
        _flagtune_op_name="mm",
        _flagtune_op_id="flaggems/mm",
        _flagtune_variant="general_tma",
        nargs={},
        arg_names=[],
    )
    calls = {"load": 0, "run": 0, "fallback": 0}
    candidates = [triton.Config({"BLOCK": 1}), triton.Config({"BLOCK": 2})]
    monkeypatch.setattr(cost_model_mod, "runtime_candidates", lambda *a: candidates)

    def load(*args):
        calls["load"] += 1
        if phase == "preload":
            raise FileNotFoundError("missing package")
        return object()

    def run(*args):
        calls["run"] += 1
        raise ValueError("invalid candidate")

    def fallback(*args):
        calls["fallback"] += 1
        return candidates[0], {}

    monkeypatch.setattr(cost_model_mod, "load_model", load)
    monkeypatch.setattr(cost_model_mod, "run_proposer", run)
    monkeypatch.setattr(libentry_mod, "_flagtune_legacy_fallback", fallback)
    policy = LibTuner.get("flagtune").policy
    if setting is not None:
        with pytest.raises(FlagTuneError) as error:
            policy(tuner, None, candidates, (), {})
        assert isinstance(error.value.__cause__, (FileNotFoundError, ValueError))
        assert not cost_model_mod._COST_MODEL_DISABLED_OPS
        assert calls["fallback"] == 0
        output = capsys.readouterr().err
        assert "REQUIRED Cost Model failed" in output
        assert f"phase={phase}" in output
    else:
        policy(tuner, None, candidates, (), {})
        policy(tuner, None, candidates, (), {})
        assert calls["load"] == 1
        assert calls["fallback"] == 2
        output = capsys.readouterr().err
        assert output.count("AUTO fallback") == 1
        assert f"phase={phase}" in output
        assert "caused_by=" in output

        # Repairing the source does not retry until the cooldown expires.
        def repaired_load(*args):
            calls["load"] += 1
            return object()

        monkeypatch.setattr(cost_model_mod, "load_model", repaired_load)
        monkeypatch.setattr(
            cost_model_mod, "run_proposer", lambda *a: (candidates[0], {})
        )
        policy(tuner, None, candidates, (), {})
        assert calls["load"] == 1
        assert calls["fallback"] == 3
        assert cost_model_mod._COST_MODEL_DISABLED_OPS == {
            cost_model_mod.failure_key(tuner, tuner.nargs)
        }
    assert not getattr(tuner, "_flagtune_strict_benchmark", False)


@requires_flagtree_flagtune
@pytest.mark.parametrize(
    "failure_name",
    ["ModelSourceError", "ModelUnavailableError", "ModelValidationError"],
)
def test_auto_source_failure_warns_once_retries_and_recovers(
    monkeypatch, caplog, failure_name
):
    errors = pytest.importorskip("triton.flagtune.runtime.errors")
    failure = getattr(errors, failure_name)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    now, attempts = [0.0], []
    monkeypatch.setattr(cost_model_mod.time, "monotonic", lambda: now[0])
    candidates = [triton.Config({"BLOCK": 1}), triton.Config({"BLOCK": 2})]
    tuner = SimpleNamespace(
        _flagtune_op_name="mm",
        _flagtune_op_id="flaggems/mm",
        _flagtune_variant="general_tma",
        nargs={},
        arg_names=[],
    )
    repaired = [False]

    def load(*args):
        attempts.append(1)
        if not repaired[0]:
            raise failure(
                "manifest 404 at https://user:password@example.invalid/file?token=secret"
            )
        return object()

    monkeypatch.setattr(cost_model_mod, "runtime_candidates", lambda *a: candidates)
    monkeypatch.setattr(cost_model_mod, "load_model", load)
    monkeypatch.setattr(cost_model_mod, "run_proposer", lambda *a: (candidates[1], {}))
    monkeypatch.setattr(
        libentry_mod, "_flagtune_legacy_fallback", lambda *a: (candidates[0], {})
    )
    policy = LibTuner.get("flagtune").policy
    for _ in range(3):
        assert policy(tuner, None, candidates, (), {})[0] is candidates[0]
    assert len(attempts) == 1
    assert cost_model_mod.is_auto_disabled(
        *cost_model_mod.failure_key(tuner, tuner.nargs)
    )
    warnings = [
        record
        for record in caplog.records
        if "FlagTune model unavailable" in record.message
    ]
    assert len(warnings) == 1
    assert "using default tuning" in warnings[0].message
    assert (
        "password" not in warnings[0].message
        and "token=secret" not in warnings[0].message
    )

    # Explicit REQUIRED mode must report the original error during AUTO cooldown.
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")
    with pytest.raises(failure, match="manifest 404"):
        policy(tuner, None, candidates, (), {})
    assert len(attempts) == 2
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL")

    now[0] = cost_model_mod._AUTO_RETRY_SECONDS
    assert policy(tuner, None, candidates, (), {})[0] is candidates[0]
    assert len(attempts) == 3
    assert (
        len([r for r in caplog.records if "FlagTune model unavailable" in r.message])
        == 1
    )
    repaired[0] = True
    now[0] += cost_model_mod._AUTO_RETRY_SECONDS
    assert policy(tuner, None, candidates, (), {})[0] is candidates[1]
    assert len(attempts) == 4
    assert not cost_model_mod.auto_failure_state(
        *cost_model_mod.failure_key(tuner, tuner.nargs)
    )[0]


@pytest.mark.parametrize("expanded", [False, True])
def test_operator_fuse_invalidates_existing_dispatch_caches(monkeypatch, expanded):
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    if expanded:
        monkeypatch.setenv("USE_FLAGTUNE", "1")
    modes = flagtune_runtime_mod.TuningMode

    class FakeTuner:
        _flagtune_expand_op_name = "mm_general_tma"
        _flagtune_mode = modes.DEFAULT
        fn = None
        apply_flagtune = LibTuner.apply_flagtune

        def __init__(self, op_id, variant):
            self._flagtune_op_id = op_id
            self._flagtune_op_name = op_id.rsplit("/", 1)[-1]
            self._flagtune_variant = variant

        def _flagtune_configs_for_mode(self, op_name, mode):
            return [mode], "default"

        def _set_configs_and_strategy(self, configs, strategy, *, mode):
            self.configs, self.strategy, self._flagtune_mode = configs, strategy, mode

    def entry(op_id, variant):
        current = FakeTuner(op_id, variant)
        current.apply_flagtune()
        return SimpleNamespace(
            fn=current,
            lock=threading.Lock(),
            _flagtune_state=None,
            _flagtune_tuners=(current,),
            kernel_cache=({"device0": object()}, {"device1": object()}),
            _cpu_cache={"old": object()},
        )

    mm_entries = [entry("flaggems/mm", v) for v in ("general_tma", "gemv")]
    mul_entry = entry("flaggems/mul", "scalar")
    cost_model_mod._COST_MODEL_DISABLED_OPS.update(
        {cost_model_mod.failure_key(current.fn, {}) for current in mm_entries}
    )
    for current in mm_entries:
        libentry_mod.LibEntry._apply_flagtune(current)
        assert current.fn._flagtune_mode is (
            modes.EXPANDED if expanded else modes.DEFAULT
        )
        assert all(not cache for cache in current.kernel_cache)
        assert not current._cpu_cache
    libentry_mod.LibEntry._apply_flagtune(mul_entry)
    assert mul_entry.fn._flagtune_mode is modes.COST_MODEL
    assert all(mul_entry.kernel_cache)

    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")
    for current in mm_entries:
        libentry_mod.LibEntry._apply_flagtune(current)
        assert current.fn._flagtune_mode is modes.COST_MODEL


@requires_flagtree_flagtune
def test_cost_model_singleton_does_not_load_or_swallow_legacy_failure(monkeypatch):
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    candidates = [triton.Config({"BLOCK": 1})]
    tuner = SimpleNamespace(
        _flagtune_op_name="mm",
        _flagtune_op_id="flaggems/mm",
        _flagtune_variant="gemv",
        nargs={},
        arg_names=[],
    )
    monkeypatch.setattr(cost_model_mod, "runtime_candidates", lambda *a: candidates)

    def unexpected_load(*args):
        raise AssertionError("singleton must not load a model")

    def failed_bench(*args):
        raise ValueError("legacy benchmark error")

    monkeypatch.setattr(cost_model_mod, "load_model", unexpected_load)
    with pytest.raises(ValueError, match="legacy benchmark error"):
        LibTuner.get("flagtune").policy(tuner, failed_bench, candidates, (), {})
    assert not cost_model_mod._COST_MODEL_DISABLED_OPS


@pytest.mark.parametrize("benchmark_fails", [False, True])
def test_legacy_fallback_prunes_and_restores_tuner_state(monkeypatch, benchmark_fails):
    monkeypatch.setenv("USE_FLAGTUNE", "1")
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    original = [triton.Config({"BLOCK": 8})]
    hook = lambda args: None
    legal = triton.Config({"BLOCK": 2}, pre_hook=hook)
    rejected = triton.Config({"BLOCK": 16})
    legacy_cache = {("expanded", 32): rejected}
    original_cache = {}
    modes = flagtune_runtime_mod.TuningMode

    class FakeTuner:
        configs = original
        strategy = "default"
        _flagtune_mode = modes.COST_MODEL
        _run_mode = LibTunerRunMode.NORMAL
        cache = original_cache
        arg_names = ["M"]
        nargs = {"M": 32}

        def _flagtune_configs_for_mode(self, op_name, mode):
            assert mode is modes.EXPANDED
            return [legal, rejected], "expanded"

        def _set_configs_and_strategy(self, configs, strategy, *, mode):
            self.configs, self.strategy, self._flagtune_mode = configs, strategy, mode
            self.cache = legacy_cache if mode is modes.EXPANDED else original_cache

        def prune_configs(self, kwargs):
            assert self.configs == [legal, rejected]
            return [legal]

        def get_key(self, arguments):
            return self.strategy, arguments["M"]

    tuner = FakeTuner()
    seen = []

    def bench(config):
        seen.append(config)
        assert config.pre_hook is hook
        if benchmark_fails:
            raise ValueError("legacy failure")
        return [1.0]

    if benchmark_fails:
        with pytest.raises(ValueError, match="legacy failure"):
            libentry_mod._flagtune_legacy_fallback(tuner, bench, (), {}, "mm")
    else:
        best, _ = libentry_mod._flagtune_legacy_fallback(tuner, bench, (), {}, "mm")
        assert best is legal
    assert seen == [legal]
    assert tuner.configs is original
    assert tuner.cache is original_cache
    assert tuner.strategy == "default"
    assert tuner._flagtune_mode is modes.COST_MODEL
    assert tuner._flagtune_fallback_cache == (legacy_cache, ("expanded", 32))


@requires_flagtree_flagtune
def test_flagtree_proposer_cache_tracks_resolved_model_version(monkeypatch):
    """Refresh local proposer/variant pairs when the shared manager resolves a new version."""
    from triton.flagtune.runtime import proposer as proposer_mod

    class Identity:
        platform_key = "nvidia-h20"
        op_id = "flaggems/mm"
        variant = "general_tma"
        dtype_key = "bf16-bf16-bf16"

    identity = Identity()
    variants = [object(), object()]
    loaded = iter(
        (
            SimpleNamespace(model_version="1.0.0", variant=variants[0]),
            SimpleNamespace(model_version="1.1.0", variant=variants[1]),
        )
    )
    calls = []

    def fake_load(op_id, variant, **kwargs):
        calls.append(("load", op_id, variant, kwargs))
        return next(loaded)

    def fake_make(op_id, variant, **kwargs):
        calls.append(("make", op_id, variant, kwargs))
        return object()

    monkeypatch.setattr(cost_model_mod, "_FLAGTUNE_PROPOSER_POOL", {})
    monkeypatch.setattr(cost_model_mod, "_FLAGTUNE_VARIANT_INFO_POOL", {})
    monkeypatch.setattr(cost_model_mod, "ensure_proposer", _REAL_ENSURE_PROPOSER)
    monkeypatch.setattr(proposer_mod, "load_model_bundle", fake_load)
    monkeypatch.setattr(proposer_mod, "make_config_proposer", fake_make)

    first = cost_model_mod.ensure_proposer(identity)
    second = cost_model_mod.ensure_proposer(identity)

    assert first[0] is not second[0]
    assert first[1] is variants[0]
    assert second[1] is variants[1]
    assert [call[0] for call in calls] == ["load", "make", "load", "make"]
    assert all(
        call[3]
        == {
            "platform_key": "nvidia-h20",
            "dtype_key": "bf16-bf16-bf16",
        }
        for call in calls
    )


def test_flagtree_policy_is_bypassed_when_cost_model_is_disabled(monkeypatch):
    """Avoid loading pair models when the Cost Model switch selects Expanded."""
    called = False

    class FakeTuner:
        _flagtune_op_name = "mm"
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"

    def fail_if_called(_op_id, _variant):
        nonlocal called
        called = True
        raise AssertionError("disabled FlagTree proposer should not be loaded")

    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "0")
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(cost_model_mod, "available", lambda: (True, None))
    monkeypatch.setattr(cost_model_mod, "ensure_proposer", fail_if_called)

    best_config, timings = LibTuner.get("flagtune").policy(
        FakeTuner(),
        lambda cfg: [cfg.kwargs["BLOCK"]],
        [triton.Config({"BLOCK": 8})],
        (),
        {},
    )

    assert best_config.kwargs["BLOCK"] == 8
    assert list(timings.values()) == [[8]]
    assert called is False


@pytest.mark.parametrize("mode", ["cached", "retry", "empty"])
def test_strict_prune_rejects_illegal_launches(monkeypatch, mode):
    illegal = triton.Config({"BLOCK": 32})
    legal = triton.Config({"BLOCK": 16})
    retry = triton.Config({"BLOCK": 8})
    configs = [illegal] if mode == "empty" else [illegal, legal, retry]

    def early_prune(configs, named_args, **kwargs):
        return [cfg for cfg in configs if cfg.kwargs["BLOCK"] <= named_args["M"]]

    @libtuner(
        configs,
        key=["M"],
        prune_configs_by={"early_config_prune": early_prune, "strict": True},
    )
    @triton.jit
    def kernel(M, BLOCK: tl.constexpr):
        pass

    key = kernel.get_key({"M": 16})
    kernel.cache = {key: legal if mode == "retry" else illegal}
    monkeypatch.setattr(
        libentry_mod,
        "libcache",
        {(kernel.benchmark_table_name, kernel.get_benchmark_key({"M": 16})): {}},
    )

    def measure(*args, config, **kwargs):
        assert config is not illegal
        return [float(-config.kwargs["BLOCK"])] * 3

    launches = []

    def launch(*args, **kwargs):
        block = kwargs["BLOCK"]
        launches.append(block)
        if mode == "retry" and block == 16:
            raise libentry_mod._TritonOutOfResources(2, 1, "test resource")
        return block

    monkeypatch.setattr(kernel, "_bench", measure)
    monkeypatch.setattr(kernel.fn, "run", launch)
    if mode == "empty":
        with pytest.raises(cost_model_mod.NoLegalConfigError):
            kernel.run(16)
        assert launches == []
    elif mode == "cached":
        assert kernel.run(16) == 16
        assert launches == [16]
    else:
        assert kernel.run(16) == 8
        assert launches == [16, 8]
    assert kernel.nargs is None


class BackendCompilerError(libentry_mod._TritonError):
    """A backend compiler's own failure type, outside RuntimeError.

    FlagTree ascend raises MLIRCompilationError this way for bishengir's
    "cc overflow", after auto-multi-buffer and code motion have both been
    retried off.
    """


requires_triton_error = pytest.mark.skipif(
    libentry_mod._TritonError is RuntimeError,
    reason="this Triton layout exposes no triton.errors.TritonError",
)


@requires_triton_error
def test_bench_treats_backend_compile_error_as_non_candidate(monkeypatch):
    """A config the backend compiler rejects must not abort tuning.

    Issue #11814: addmm's 256x256x256 candidate overflows the 910C AI-core UB
    on a column-major weight, and the resulting TritonError escaped `bench()`,
    killing vLLM's whole engine during warmup.
    """
    rejected = triton.Config({"BLOCK": 32})
    legal = triton.Config({"BLOCK": 16})
    kernel = _single_run_tuner(monkeypatch, [rejected, legal])
    launches = []

    def measure(*args, config, **kwargs):
        if config.kwargs == rejected.kwargs:
            raise BackendCompilerError("cc overflow, requires 2097152 bits")
        return [float(config.kwargs["BLOCK"])] * 3

    def launch(*args, **kwargs):
        launches.append(kwargs["BLOCK"])
        return kwargs["BLOCK"]

    monkeypatch.setattr(kernel, "_bench", measure)
    monkeypatch.setattr(kernel.fn, "run", launch)

    assert kernel.run(16) == 16
    assert launches == [16]
    assert kernel.nargs is None


def _shared_memory_tuner(
    monkeypatch,
    limit,
    resource="shared memory",
    configs=None,
    returns=True,
    broken_stages=(),
):
    """A tuner whose launches need BLOCK * (num_stages - 1) units of a resource.

    The device has ``limit`` units, as a GPU with a small shared memory per
    block has for a float64 matmul (issue #10653). A launch with a stage count
    in ``broken_stages`` fails to compile instead.
    """
    if configs is None:
        configs = [
            triton.Config({"BLOCK": 64}, num_stages=4),
            triton.Config({"BLOCK": 16}, num_stages=5),
        ]
    kernel = _single_run_tuner(monkeypatch, configs)
    launches = []

    def measure(*args, config, **kwargs):
        return [float(-config.kwargs["BLOCK"])] * 3

    def launch(M, **kwargs):
        need = kwargs["BLOCK"] * (kwargs["num_stages"] - 1)
        launches.append((kwargs["BLOCK"], kwargs["num_stages"]))
        if need > limit:
            raise libentry_mod._TritonOutOfResources(need, limit, resource)
        if kwargs["num_stages"] in broken_stages:
            raise libentry_mod._TritonError("the kernel does not compile this way")
        return kwargs["BLOCK"] if returns else None

    monkeypatch.setattr(kernel, "_bench", measure)
    monkeypatch.setattr(kernel.fn, "run", launch)
    return kernel, launches


def test_retries_with_fewer_stages_when_no_config_fits_shared_memory(monkeypatch):
    """Every declared config fails; the small tile fits from four stages down."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=60)
    assert kernel.run(8) == 16
    assert launches == [(64, 4), (16, 5), (16, 4)]
    assert kernel.best_config.kwargs["BLOCK"] == 16
    assert kernel.best_config.num_stages == 4
    assert kernel.nargs is None

    # The next call tries the config that launched right after the selected
    # one fails, instead of every candidate again.
    assert kernel.run(8) == 16
    assert launches[3:] == [(64, 4), (16, 4)]


@pytest.mark.parametrize(
    "limit, expected",
    [
        (64, [(64, 4), (16, 5)]),
        (60, [(64, 4), (16, 5), (16, 4)]),
    ],
)
def test_retried_launches_keep_a_kernel_without_return_value(
    monkeypatch, limit, expected
):
    """A kernel that only stores returns None, which is not a failed launch."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=limit, returns=False)
    assert kernel.run(8) is None
    assert launches == expected
    assert kernel.nargs is None


def test_lowered_config_is_not_reused_when_its_tile_stopped_being_a_candidate(
    monkeypatch,
):
    """Strict pruning can drop the tile of a remembered config for a shape."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=60)
    assert kernel.run(8) == 16
    kernel._set_configs_and_strategy(
        [
            triton.Config({"BLOCK": 64}, num_stages=4),
            triton.Config({"BLOCK": 32}, num_stages=3),
        ],
        kernel.strategy,
    )

    assert kernel.run(8) == 32
    assert launches[3:] == [(64, 4), (32, 3), (32, 2)]


def test_a_single_config_is_retried_with_fewer_stages(monkeypatch):
    kernel, launches = _shared_memory_tuner(
        monkeypatch, limit=0, configs=[triton.Config({"BLOCK": 64}, num_stages=4)]
    )
    assert kernel.run(8) == 64
    assert launches == [(64, 4), (64, 3), (64, 2), (64, 1)]
    assert kernel.best_config.num_stages == 1
    # The next call reuses the remembered lowered stage count immediately.
    assert kernel.run(8) == 64
    assert launches[4:] == [(64, 4), (64, 1)]


def test_stages_go_down_one_at_a_time(monkeypatch):
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=0)
    assert kernel.run(8) == 16
    assert launches == [
        (64, 4),
        (16, 5),
        (16, 4),
        (16, 3),
        (16, 2),
        (16, 1),
    ]


def test_shared_memory_retry_still_raises_when_no_stage_count_fits(monkeypatch):
    """Every candidate's lowered stages are exhausted before the error stands."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=-1)
    with pytest.raises(libentry_mod._TritonOutOfResources):
        kernel.run(8)
    assert launches == [
        (64, 4),
        (16, 5),
        (16, 4),
        (16, 3),
        (16, 2),
        (16, 1),
        (64, 3),
        (64, 2),
        (64, 1),
    ]
    assert kernel.nargs is None


def test_stages_are_not_lowered_for_another_resource(monkeypatch):
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=0, resource="registers")
    with pytest.raises(libentry_mod._TritonOutOfResources):
        kernel.run(8)
    assert launches == [(64, 4), (16, 5)]


def test_a_lowered_stage_count_the_kernel_does_not_compile_with_is_skipped(
    monkeypatch,
):
    """A kernel can need a fixed number of stages, as a Hopper TLE pipeline does."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=60, broken_stages={4, 3})
    assert kernel.run(8) == 16
    assert launches == [(64, 4), (16, 5), (16, 4), (16, 3), (16, 2)]
    assert kernel.best_config.num_stages == 2


def test_a_remembered_config_that_stops_launching_does_not_stop_the_retry(
    monkeypatch,
):
    """The config remembered from an earlier call is tried first, not only."""
    broken = set()
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=60, broken_stages=broken)
    assert kernel.run(8) == 16
    assert launches == [(64, 4), (16, 5), (16, 4)]

    broken.add(4)
    assert kernel.run(8) == 16
    assert launches[3:] == [(64, 4), (16, 4), (16, 5), (16, 4), (16, 3)]
    assert kernel.best_config.num_stages == 3


def test_the_shared_memory_error_stands_when_no_lowered_stage_count_compiles(
    monkeypatch,
):
    kernel, launches = _shared_memory_tuner(
        monkeypatch, limit=60, broken_stages={1, 2, 3, 4}
    )
    with pytest.raises(libentry_mod._TritonOutOfResources):
        kernel.run(8)
    assert launches == [
        (64, 4),
        (16, 5),
        (16, 4),
        (16, 3),
        (16, 2),
        (16, 1),
        (64, 3),
        (64, 2),
        (64, 1),
    ]
    assert kernel.nargs is None


def test_lowered_retry_falls_through_to_other_candidates_when_smallest_product_fails(
    monkeypatch,
):
    """A larger BLOCK_M*BLOCK_N*BLOCK_K can still use less SMEM via BLOCK_K*(BLOCK_M+BLOCK_N)."""
    configs = [
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 128}, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=2),
    ]
    kernel = _single_run_tuner(monkeypatch, configs)
    launches = []

    def measure(*args, config, **kwargs):
        return [float(-config.kwargs["BLOCK_K"])] * 3

    def launch(M, **kwargs):
        smem = (
            kwargs["BLOCK_K"]
            * (kwargs["BLOCK_M"] + kwargs["BLOCK_N"])
            * kwargs["num_stages"]
        )
        launches.append((kwargs["BLOCK_M"], kwargs["BLOCK_K"], kwargs["num_stages"]))
        if smem > 7000:
            raise libentry_mod._TritonOutOfResources(smem, 7000, "shared memory")
        return (kwargs["BLOCK_M"], kwargs["BLOCK_K"], kwargs["num_stages"])

    monkeypatch.setattr(kernel, "_bench", measure)
    monkeypatch.setattr(kernel.fn, "run", launch)
    assert kernel.run(8) == (64, 32, 1)
    assert launches == [(32, 128, 2), (64, 32, 2), (32, 128, 1), (64, 32, 1)]


def test_lowered_config_checks_non_stage_launch_metadata(monkeypatch):
    """A remembered lowered config is not reused when launch metadata changed in the candidate space."""
    kernel, launches = _shared_memory_tuner(
        monkeypatch,
        limit=60,
        configs=[
            triton.Config({"BLOCK": 64}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK": 16}, num_stages=5, num_warps=4),
        ],
    )
    assert kernel.run(8) == 16
    assert kernel.best_config.num_warps == 4
    assert kernel.best_config.num_stages == 4
    assert len(kernel._lowered_configs) == 1

    # Swap active candidates in-place without clearing _lowered_configs: same
    # tile kwargs, different num_warps. The stale cached entry must be rejected.
    kernel.configs = [
        triton.Config({"BLOCK": 64}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK": 16}, num_stages=5, num_warps=8),
    ]
    assert kernel.run(8) == 16
    assert kernel.best_config.num_warps == 8
    assert kernel.best_config.num_stages == 4


def test_lowered_config_syncs_explicit_pipe_stages(monkeypatch):
    """Lowering num_stages also lowers an explicit PIPE_STAGES kwargs entry."""
    configs = [
        triton.Config({"BLOCK": 16, "PIPE_STAGES": 5}, num_stages=5),
    ]
    kernel = _single_run_tuner(monkeypatch, configs)
    seen = []

    def launch(M, **kwargs):
        seen.append((kwargs["num_stages"], kwargs["PIPE_STAGES"]))
        if kwargs["PIPE_STAGES"] > 3:
            raise libentry_mod._TritonOutOfResources(5, 3, "shared memory")
        return kwargs["PIPE_STAGES"]

    monkeypatch.setattr(kernel.fn, "run", launch)
    assert kernel.run(8) == 3
    assert seen == [(5, 5), (4, 4), (3, 3)]
    assert configs[0].kwargs["PIPE_STAGES"] == 5


def test_lowered_config_cache_survives_temporary_config_switch_and_is_bounded(
    monkeypatch,
):
    """Temporary config-space swaps keep other tables' entries, and the LRU stays bounded."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=60)
    assert kernel.run(8) == 16
    saved_configs = kernel.configs
    # Simulate a temporary fallback table switch and return.
    kernel._set_configs_and_strategy(
        [triton.Config({"BLOCK": 32}, num_stages=3)],
        kernel.strategy,
        mode=flagtune_runtime_mod.TuningMode.EXPANDED,
    )
    kernel._set_configs_and_strategy(
        saved_configs,
        kernel.strategy,
        mode=flagtune_runtime_mod.TuningMode.DEFAULT,
    )
    assert kernel.run(8) == 16
    assert launches[3:] == [(64, 4), (16, 4)]

    monkeypatch.setattr(libentry_mod, "_MAX_LOWERED_CONFIGS", 2)
    for size in (8, 16, 32):
        assert kernel.run(size) == 16
    assert len(kernel._lowered_configs) <= 2


def test_a_forced_policy_run_launches_declared_configs_only(monkeypatch):
    """Offline tuning records the configs it measured, so a forced run keeps to them."""
    kernel, launches = _shared_memory_tuner(monkeypatch, limit=60)
    assert kernel.run(8) == 16
    with libentry_mod.LibTuner.use_run_mode(
        kernel, libentry_mod.LibTunerRunMode.FORCE_POLICY
    ):
        with pytest.raises(libentry_mod._TritonOutOfResources):
            kernel.run(8)
    assert launches == [(64, 4), (16, 5), (16, 4), (64, 4), (16, 5)]


def test_bench_still_raises_backend_compile_error_when_strict(monkeypatch):
    """Strict benchmarking reports the compile failure instead of hiding it.

    The cost model turns strictness on while it measures, so a compile error
    must stay visible there rather than silently collapse to inf.
    """
    rejected = triton.Config({"BLOCK": 32})
    legal = triton.Config({"BLOCK": 16})
    kernel = _single_run_tuner(monkeypatch, [rejected, legal])
    kernel._flagtune_strict_benchmark = True

    def measure(*args, config, **kwargs):
        raise BackendCompilerError("cc overflow, requires 2097152 bits")

    monkeypatch.setattr(kernel, "_bench", measure)

    with pytest.raises(BackendCompilerError, match="cc overflow"):
        kernel.run(16)


def _single_run_tuner(monkeypatch, configs):
    """A libtuner whose caches are in-memory so one run exercises bench()."""

    # The tuner binds its ConfigCache at construction time, so swap the module
    # cache first: a kernel defined earlier in the session with the same source
    # and configs would otherwise hand this tuner a warm best-config entry and
    # skip bench() altogether.
    monkeypatch.setattr(libentry_mod, "libcache", defaultdict(dict))

    @libtuner(configs, key=["M"])
    @triton.jit
    def kernel(M, BLOCK: tl.constexpr):
        pass

    return kernel


@pytest.fixture
def strict_cost_model_tuner(monkeypatch):
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)
    monkeypatch.delenv("FLAGTUNE_INCLUDE", raising=False)
    monkeypatch.setattr(flagtune_runtime_mod, "_include_ops", None)
    monkeypatch.setattr(libentry_mod, "_HAS_FLAGTREE_FLAGTUNE", True)
    monkeypatch.setattr(libentry_mod, "libcache", defaultdict(dict))
    expanded = [triton.Config({"BLOCK": block}) for block in (16, 32, 64)]
    monkeypatch.setattr(
        libentry_mod.runtime,
        "get_expand_config",
        lambda *args, **kwargs: {"strategy": "default"},
    )
    monkeypatch.setattr(
        libentry_mod.runtime, "ops_get_configs", lambda *args, **kwargs: expanded
    )

    def early_prune(configs, named_args, **kwargs):
        return [cfg for cfg in configs if cfg.kwargs["BLOCK"] <= named_args["M"]]

    @libtuner(
        [triton.Config({"BLOCK": block}) for block in (4, 8)],
        key=["M"],
        policy="flagtune",
        flagtune_op_name="mm",
        flagtune_op_id="flaggems/mm",
        flagtune_variant="strict_prune_test",
        prune_configs_by={"early_config_prune": early_prune, "strict": True},
    )
    @triton.jit
    def kernel(M, BLOCK: tl.constexpr):
        pass

    calls = SimpleNamespace(loads=0, proposals=[], benchmarks=[], launches=[])

    def measure(m, *, config, **kwargs):
        block = config.kwargs["BLOCK"]
        assert block <= m
        calls.benchmarks.append(block)
        return [float(100 - block)] * 3

    def launch(m, **kwargs):
        block = kwargs["BLOCK"]
        calls.launches.append(block)
        return block

    def propose(_bench, _arguments, candidates, _metadata):
        calls.proposals.append([cfg["BLOCK"] for cfg in candidates])
        # Model shortlist excludes the smaller, still legal retry candidate.
        return [candidates[-1]]

    def load(*args):
        calls.loads += 1
        identity = SimpleNamespace(
            artifact_key="test-identity",
            op_id="flaggems/mm",
            variant="strict_prune_test",
            platform_key="test-platform",
            dtype_key="test-dtype",
        )
        variant = SimpleNamespace(
            param_names=("BLOCK",),
            param_space=SimpleNamespace(validate=lambda cfg: True),
            to_config=lambda cfg: triton.Config({"BLOCK": cfg["BLOCK"]}),
        )
        return identity, propose, variant

    monkeypatch.setattr(kernel, "_bench", measure)
    monkeypatch.setattr(kernel.fn, "run", launch)
    monkeypatch.setattr(cost_model_mod, "load_model", load)
    return kernel, calls


@pytest.mark.parametrize("required", [False, True], ids=["auto", "required"])
@pytest.mark.parametrize("m", [8, 16, 32], ids=["empty", "single", "multiple"])
def test_strict_prune_cost_model_policy(
    monkeypatch, strict_cost_model_tuner, required, m
):
    tuner, calls = strict_cost_model_tuner
    if required:
        monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")
    tuner.apply_flagtune({"M": m})
    assert tuner._flagtune_mode is flagtune_runtime_mod.TuningMode.COST_MODEL

    if m == 8:
        with pytest.raises(cost_model_mod.NoLegalConfigError):
            tuner.run(m)
        assert calls.benchmarks == calls.launches == []
    else:
        assert tuner.run(m) == m
        assert calls.benchmarks == calls.launches == [m]
    assert calls.loads == (1 if m == 32 else 0)
    assert calls.proposals == ([[16, 32]] if m == 32 else [])
    assert not cost_model_mod._COST_MODEL_DISABLED_OPS
    assert not cost_model_mod._COST_MODEL_RETRY_AFTER
    assert tuner.nargs is tuner._flagtune_retry_configs is None


@pytest.mark.parametrize("strict", [False, True], ids=["ordinary", "strict"])
@pytest.mark.parametrize("cached", [False, True], ids=["fresh", "cached"])
def test_cost_model_retries_pruned_expanded_space(
    monkeypatch, strict_cost_model_tuner, cached, strict
):
    tuner, calls = strict_cost_model_tuner
    tuner.strict_early_config_prune = strict
    tuner.apply_flagtune({"M": 32})
    if cached:
        tuner.cache[tuner.get_key({"M": 32})] = triton.Config({"BLOCK": 32})
    launch = tuner.fn.run

    def fail_largest(m, **kwargs):
        block = launch(m, **kwargs)
        if block == 32:
            raise libentry_mod._TritonOutOfResources(2, 1, "test resource")
        return block

    monkeypatch.setattr(tuner.fn, "run", fail_largest)
    assert tuner.run(32) == 16
    assert calls.launches == [32, 16]
    assert calls.loads == (0 if cached else 1)
    assert calls.proposals == ([] if cached else [[16, 32]])
    assert tuner.best_config.kwargs["BLOCK"] == 16
    assert tuner.nargs is tuner._flagtune_retry_configs is None


@pytest.mark.parametrize("expanded", [False, True], ids=["default", "expanded"])
def test_strict_prune_auto_missing_model_retries_legacy_space(
    monkeypatch, strict_cost_model_tuner, expanded
):
    error = pytest.importorskip("triton.flagtune.runtime.errors").ModelUnavailableError
    tuner, calls = strict_cost_model_tuner
    mode = flagtune_runtime_mod.TuningMode
    legacy_mode = mode.EXPANDED if expanded else mode.DEFAULT
    winner, retry = (32, 16) if expanded else (8, 4)
    if expanded:
        monkeypatch.setenv("FLAGTUNE_INCLUDE", "mm")

    # Legacy selection can reuse a single cached winner while retrying the
    # other legal candidates from the same legacy space.
    configs, strategy = tuner._flagtune_configs_for_mode("mm", legacy_mode)
    tuner._set_configs_and_strategy(configs, strategy, mode=legacy_mode)
    legacy_cache = tuner.cache
    key = tuner.get_key({"M": 32})
    legacy_cache[key] = triton.Config({"BLOCK": winner})
    tuner.apply_flagtune({"M": 32})
    launch = tuner.fn.run

    def missing_model(*args):
        calls.loads += 1
        raise error("missing model artifact")

    def fail_winner(m, **kwargs):
        block = launch(m, **kwargs)
        if block == winner:
            raise libentry_mod._TritonOutOfResources(2, 1, "test resource")
        return block

    monkeypatch.setattr(cost_model_mod, "load_model", missing_model)
    monkeypatch.setattr(tuner.fn, "run", fail_winner)
    assert tuner.run(32) == retry
    assert calls.loads == 1
    assert calls.proposals == []
    assert calls.benchmarks == [winner]
    assert calls.launches == [winner, retry]
    assert cost_model_mod._COST_MODEL_DISABLED_OPS
    assert tuner._flagtune_mode is mode.COST_MODEL
    assert tuner.cache == {}
    assert tuner.nargs is tuner._flagtune_retry_configs is None


def test_benchmark_success_count_tracks_finite_uncached_benchmarks(monkeypatch):
    """Separate fresh finite measurements, latency hits, and best-cache hits.

    The fake tuner exercises all explicit LibTuner run modes without compiling
    a GPU kernel. It also verifies that both cache-isolated modes never read or
    write the shape-to-best-config cache.
    """
    configs = [
        triton.Config({"BLOCK": 8}),
        triton.Config({"BLOCK": 16}),
        triton.Config({"BLOCK": 32}),
    ]

    class FakeConfigCache:
        """Track best-config values and every cache protocol operation."""

        def __init__(self):
            """Initialize empty values and zero access counters."""
            self.values = {}
            self.contains_count = 0
            self.getitem_count = 0
            self.setitem_count = 0

        def reset_access_counts(self):
            """Reset protocol counters without changing stored best configs."""
            self.contains_count = 0
            self.getitem_count = 0
            self.setitem_count = 0

        def __contains__(self, key):
            """Record and perform a best-config membership query."""
            self.contains_count += 1
            return key in self.values

        def __getitem__(self, key):
            """Record and return one stored best config."""
            self.getitem_count += 1
            return self.values[key]

        def __setitem__(self, key, value):
            """Record and persist one best config in memory."""
            self.setitem_count += 1
            self.values[key] = value

    class FakeBenchmarkCache:
        """Store per-config latency tuples for one synthetic shape."""

        def __init__(self):
            """Initialize an empty config-to-latency mapping."""
            self.values = {}

        def get(self, config):
            """Return a cached latency tuple when present."""
            return self.values.get(config)

        def __setitem__(self, config, value):
            """Persist a newly measured latency tuple."""
            self.values[config] = value

    benchmark_cache = FakeBenchmarkCache()

    class FakeLibCache:
        """Expose the single BenchmarkCache expected by the fake tuner."""

        def __getitem__(self, key):
            """Validate the benchmark table/key pair and return its cache."""
            assert key == (
                "fake_benchmark",
                (32, "triton_do_bench", 5, 20),
            )
            return benchmark_cache

    class FakeFn:
        """Capture the final config chosen for the synthetic kernel launch."""

        @staticmethod
        def run(*args, **kwargs):
            """Return launch arguments instead of executing a GPU kernel."""
            return args, kwargs

    class FakeTuner:
        """Implement the minimal protocol consumed by ``LibTuner.run``."""

        arg_names = ["M"]
        benchmark_table_name = "fake_benchmark"
        fn = FakeFn()

        @staticmethod
        def get_key(_args):
            """Return one stable synthetic shape key."""
            return (32,)

        @staticmethod
        def get_benchmark_key(args):
            """Return the exact shape plus benchmark protocol identity."""
            return (args["M"], "triton_do_bench", 5, 20)

        def prune_configs(self, _kwargs):
            """Yield every active config without pruning."""
            return iter(self.configs)

        def policy(self, bench, candidates, _args, _kwargs):
            """Track normal-policy calls, benchmark candidates, and minimize p50."""
            self.policy_call_count = getattr(self, "policy_call_count", 0) + 1
            timings = {config: bench(config)[1] for config in candidates}
            return min(timings, key=timings.get), timings

        def _bench(self, *args, config, **kwargs):
            """Return finite samples except for the largest synthetic block."""
            block = float(config.kwargs["BLOCK"])
            if block == 32:
                return [float("inf")] * 3
            return [block - 1.0, block, block + 1.0]

        @staticmethod
        def pre_hook(_kwargs, reset_only=False):
            """Accept LibTuner's reset hook without external side effects."""
            return None

    monkeypatch.delenv("TRITON_PRINT_AUTOTUNING", raising=False)
    monkeypatch.setattr(libentry_mod, "libcache", FakeLibCache())
    tuner = FakeTuner()
    tuner.configs = configs
    config_cache = FakeConfigCache()
    tuner.cache = config_cache

    LibTuner.run(tuner, 32)
    assert tuner.benchmark_success_count == 2
    assert tuner.benchmark_cache_hit_count == 0
    assert tuner.policy_call_count == 1

    # Force best-config selection to run again while keeping per-config timings.
    tuner.cache.values.clear()
    LibTuner.run(tuner, 32)
    assert tuner.benchmark_success_count == 0
    assert tuner.benchmark_cache_hit_count == 3
    assert tuner.policy_call_count == 2

    # A best-config cache hit must also reset the count from the previous run.
    tuner.benchmark_success_count = 99
    tuner.benchmark_cache_hit_count = 99
    LibTuner.run(tuner, 32)
    assert tuner.benchmark_success_count == 0
    assert tuner.benchmark_cache_hit_count == 0

    # Single-config kernels bypass autotuning and therefore benchmark no configs.
    tuner.configs = [configs[0]]
    tuner.benchmark_success_count = 99
    tuner.benchmark_cache_hit_count = 99
    LibTuner.run(tuner, 32)
    assert tuner.benchmark_success_count == 0
    assert tuner.benchmark_cache_hit_count == 0

    # Exhaustive collection bypasses a populated best-config cache, reuses one
    # latency, and measures only the two missing configs (one finite, one inf).
    tuner.configs = configs
    config_cache.values = {(32,): configs[1]}
    config_cache.reset_access_counts()
    benchmark_cache.values = {configs[0]: (7.0, 8.0, 9.0)}
    with LibTuner.use_run_mode(tuner, LibTunerRunMode.EXHAUSTIVE_COLLECTION):
        LibTuner.run(tuner, 32)
    assert tuner.benchmark_success_count == 1
    assert tuner.benchmark_cache_hit_count == 1
    assert len(tuner.configs_timings) == 3
    assert tuner.best_config is configs[0]
    assert config_cache.values == {(32,): configs[1]}
    assert tuner.policy_call_count == 2
    assert (
        config_cache.contains_count,
        config_cache.getitem_count,
        config_cache.setitem_count,
    ) == (0, 0, 0)

    # Force-policy mode also bypasses ConfigCache, but preserves the tuner's
    # learned/custom policy instead of forcing the exhaustive default policy.
    config_cache.reset_access_counts()
    policy_calls = tuner.policy_call_count
    with LibTuner.use_run_mode(tuner, LibTunerRunMode.FORCE_POLICY):
        LibTuner.run(tuner, 32)
        assert tuner.policy_call_count == policy_calls + 1
        assert tuner.benchmark_success_count == 0
        assert tuner.benchmark_cache_hit_count == 3
        assert len(tuner.configs_timings) == 3
        assert (
            config_cache.contains_count,
            config_cache.getitem_count,
            config_cache.setitem_count,
        ) == (0, 0, 0)

        # The next cache-isolated pass reconstructs timings entirely from
        # latency entries and still never touches the best-config cache.
        config_cache.reset_access_counts()
        LibTuner.run(tuner, 32)
        assert tuner.benchmark_success_count == 0
        assert tuner.benchmark_cache_hit_count == 3
        assert len(tuner.configs_timings) == 3
        assert (
            config_cache.contains_count,
            config_cache.getitem_count,
            config_cache.setitem_count,
        ) == (0, 0, 0)

        tuner.configs = [configs[0]]
        LibTuner.run(tuner, 32)
        assert tuner.benchmark_success_count == 0
        assert tuner.benchmark_cache_hit_count == 1
        assert len(tuner.configs_timings) == 1

    assert tuner._last_benchmark_args == (32,)
    assert tuner._last_benchmark_meta == {}
    assert tuner._run_mode is LibTunerRunMode.NORMAL

    # Cost Model mode enters policy even with one declared config: the actual
    # runtime candidate space is resolved by policy and may contain more configs.
    # This fake policy reuses the existing latency without a fresh benchmark.
    tuner.configs = [configs[0]]
    tuner._flagtune_mode = flagtune_runtime_mod.TuningMode.COST_MODEL
    config_cache.values.clear()
    policy_calls = tuner.policy_call_count
    LibTuner.run(tuner, 32)
    assert tuner.policy_call_count == policy_calls + 1
    assert tuner.best_config is configs[0]
    assert tuner.benchmark_success_count == 0
    assert tuner.benchmark_cache_hit_count == 1


def test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol(monkeypatch):
    """Keep ConfigCache bucketing while separating exact benchmark labels."""

    class FakeTuner:
        """Provide the key/protocol state consumed by LibTuner helpers."""

        keys = ["M"]
        strategy = [libentry_mod.align32_strategy]
        _benchmark_protocol = ("triton_do_bench", 5, 20)
        benchmark_protocol = None
        _benchmark_retries = 10
        do_bench = staticmethod(lambda _call, _quantiles: None)
        config_table_name = "fake_config"
        cache = object()

        @staticmethod
        def _make_config_table_name():
            return "fake_scoped_config"

    tuner = FakeTuner()
    scoped_protocol = libentry_mod.BenchmarkProtocol(
        requested_mode=libentry_mod.BenchmarkMode.REPLAY,
        resolved_mode=libentry_mod.BenchmarkMode.REPLAY,
        implementation="fake_replay_v1",
        cache_policy="warm_l2",
        warmup_ms=25,
        measurement_ms=100,
        n_retries=10,
        per_replay_ms=10.0,
    )
    monkeypatch.setattr(
        libentry_mod,
        "resolve_benchmarker",
        lambda *args, **kwargs: SimpleNamespace(
            protocol=scoped_protocol,
            benchmark=lambda _call, _quantiles: None,
        ),
    )

    class FakeScopedLibCache:
        def __getitem__(self, _key):
            return object()

    monkeypatch.setattr(libentry_mod, "libcache", FakeScopedLibCache())
    assert LibTuner.get_key(tuner, {"M": 33}) == (64,)
    assert LibTuner.get_key(tuner, {"M": 63}) == (64,)
    assert LibTuner.get_benchmark_key(tuner, {"M": 33}) == (
        33,
        "triton_do_bench",
        5,
        20,
    )
    assert LibTuner.get_benchmark_key(tuner, {"M": 63}) == (
        63,
        "triton_do_bench",
        5,
        20,
    )

    with LibTuner.use_benchmark_protocol(tuner, "replay", 25, 100, 10):
        assert LibTuner.get_benchmark_key(tuner, {"M": 33}) == (
            33,
            "fake_replay_v1",
            25,
            100,
            10,
            10.0,
        )
    assert tuner._benchmark_protocol == ("triton_do_bench", 5, 20)
    assert tuner.benchmark_protocol is None
    assert tuner._benchmark_retries == 10
    assert tuner.config_table_name == "fake_config"


def test_ordinary_libtuner_keeps_legacy_benchmark_arguments():
    """Benchmark protocol arguments are Cost Model-only, not tuner arguments."""
    parameters = inspect.signature(LibTuner.__init__).parameters
    assert parameters["use_cuda_graph"].default is False
    assert "benchmark_mode" not in parameters
    assert "benchmark_retries" not in parameters


def test_cost_model_protocol_stays_explicit():
    """Cost Model can still select protocol timing through its scoped API."""
    assert (
        "benchmark_mode"
        in inspect.signature(LibTuner.use_benchmark_protocol).parameters
    )
    assert (
        "benchmark_retries"
        in inspect.signature(LibTuner.use_benchmark_protocol).parameters
    )


def test_replay_refinement_remeasures_close_configs_without_reusing_screen():
    screen = object()
    long_replay = object()
    tuner = SimpleNamespace(
        do_bench=screen,
        _replay_final=SimpleNamespace(benchmark=long_replay),
        seen_tuned_metas={"screened": (1.0, 1.0, 1.0)},
    )
    screened_metas = tuner.seen_tuned_metas
    timings = {
        "first": (1.0, 1.0, 1.0),
        "close": (1.02, 1.02, 1.02),
        "slow": (1.04, 1.04, 1.04),
    }
    calls = []

    def bench(*args, config, **kwargs):
        assert tuner.do_bench is long_replay
        assert "screened" not in tuner.seen_tuned_metas
        calls.append(config)
        latency = 1.1 if config == "first" else 1.0
        return (latency, latency, latency)

    tuner._bench = bench
    assert LibTuner._refine_replay(tuner, "first", timings, (), {}) == "close"
    assert calls == ["first", "close"]
    assert tuner.do_bench is screen
    assert tuner.seen_tuned_metas is screened_metas
    assert timings["close"] == (1.02, 1.02, 1.02)


def test_replay_fallback_reuses_event_config_cache_namespace(monkeypatch):
    """Use the historical event cache when replay resolution falls back to event."""

    event_protocol = libentry_mod.BenchmarkProtocol(
        requested_mode=libentry_mod.BenchmarkMode.REPLAY,
        resolved_mode=libentry_mod.BenchmarkMode.EVENT,
        implementation="triton_do_bench",
        cache_policy="cold_l2",
        warmup_ms=25,
        measurement_ms=100,
        n_retries=1,
        per_replay_ms=None,
        fallback_reason="fake backend has no replay benchmarker",
    )
    monkeypatch.setattr(
        libentry_mod,
        "resolve_benchmarker",
        lambda *args, **kwargs: SimpleNamespace(
            protocol=event_protocol, benchmark=lambda _call, _quantiles: None
        ),
    )

    class FakeCache:
        def __getitem__(self, _key):
            return object()

    class FakeTuner:
        kernel_hash = "kernel"
        _benchmark_protocol = ("triton_do_bench", 25, 100)
        benchmark_protocol = None
        _benchmark_retries = 10
        do_bench = staticmethod(lambda _call, _quantiles: None)
        config_table_name = "mm_kernel"
        cache = object()
        _make_config_table_name = LibTuner._make_config_table_name

    monkeypatch.setattr(libentry_mod, "libcache", FakeCache())
    tuner = FakeTuner()
    tuner.__name__ = "mm"
    with LibTuner.use_benchmark_protocol(tuner, "replay", 25, 100, 10) as protocol:
        assert protocol is event_protocol
        assert tuner.config_table_name == "mm_kernel"
        assert tuner.benchmark_protocol is event_protocol
    assert tuner.config_table_name == "mm_kernel"
    assert tuner.benchmark_protocol is None


def test_config_cache_namespace_separates_replay_protocols():
    """Preserve the legacy event table while isolating replay timing choices."""

    class FakeTuner:
        pass

    tuner = FakeTuner()
    tuner.__name__ = "mm"
    tuner.kernel_hash = "kernel"
    tuner._benchmark_protocol = ("triton_do_bench", 25, 100)
    assert LibTuner._make_config_table_name(tuner) == "mm_kernel"

    tuner._benchmark_protocol = (
        "triton_cuda_graph_replay_v1",
        25,
        100,
        10,
        10.0,
    )
    replay_ten = LibTuner._make_config_table_name(tuner)
    tuner._benchmark_protocol = (
        "triton_cuda_graph_replay_v1",
        25,
        100,
        5,
        20.0,
    )
    replay_five = LibTuner._make_config_table_name(tuner)

    assert replay_ten.startswith("mm_kernel_benchmark_")
    assert replay_five.startswith("mm_kernel_benchmark_")
    assert replay_ten != replay_five


def test_adapted_config_cache_namespace_separates_tuning_modes(monkeypatch):
    """Separate modes, AUTO/REQUIRED intent, and legacy Cost Model cache rows."""
    monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    monkeypatch.delenv("USE_FLAGTUNE_COST_MODEL", raising=False)

    class FakeTuner:
        __name__ = "mm"
        kernel_hash = "kernel"
        _benchmark_protocol = ("triton_do_bench", 25, 100)
        _flagtune_op_id = "flaggems/mm"
        _flagtune_variant = "general_tma"

    tuner = FakeTuner()
    names = {}
    for mode in flagtune_runtime_mod.TuningMode:
        tuner._flagtune_mode = mode
        names[mode] = LibTuner._make_config_table_name(tuner)

    assert len(set(names.values())) == 3
    assert names[flagtune_runtime_mod.TuningMode.DEFAULT].endswith("_flagtune_default")
    assert names[flagtune_runtime_mod.TuningMode.EXPANDED].endswith(
        "_flagtune_expanded"
    )
    assert names[flagtune_runtime_mod.TuningMode.COST_MODEL].endswith(
        "_flagtune_cost_model_auto_fallback_v2"
    )
    tuner._flagtune_mode = flagtune_runtime_mod.TuningMode.COST_MODEL
    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")
    required_name = LibTuner._make_config_table_name(tuner)
    assert required_name.endswith("_flagtune_cost_model_required_fallback_v2")
    assert required_name not in names.values()
    assert "mm_kernel_flagtune_cost_model" not in (*names.values(), required_name)


@pytest.mark.parametrize(
    ("benchmark_result", "expected_result"),
    [
        ([1.0, 0.8, 1.2], [1.0, 0.8, 1.2]),
        (1.0, [1.0, 1.0, 1.0]),
        (1, [1, 1, 1]),
    ],
)
def test_benchmark_config_reuses_kernel_context_and_bypasses_caches(
    monkeypatch, benchmark_result, expected_result
):
    """Benchmark one fixed config with explicit durations and no policy/cache call."""
    config = triton.Config({"BLOCK": 16})
    observed = {}

    protocol = libentry_mod.BenchmarkProtocol(
        requested_mode=libentry_mod.BenchmarkMode.EVENT,
        resolved_mode=libentry_mod.BenchmarkMode.EVENT,
        implementation="triton_do_bench",
        cache_policy="cold_l2",
        warmup_ms=200,
        measurement_ms=500,
        n_retries=1,
        per_replay_ms=None,
    )

    def fake_resolve(mode, *, warmup_ms, measurement_ms, n_retries):
        observed["mode"] = str(mode)
        observed["warmup"] = warmup_ms
        observed["rep"] = measurement_ms
        observed["retries"] = n_retries

        def benchmark(kernel_call, quantiles):
            observed["quantiles"] = quantiles
            observed["launch"] = kernel_call()
            return benchmark_result

        return SimpleNamespace(protocol=protocol, benchmark=benchmark)

    monkeypatch.setattr(libentry_mod, "resolve_benchmarker", fake_resolve)

    class FakeScopedLibCache:
        def __getitem__(self, _key):
            return object()

    monkeypatch.setattr(libentry_mod, "libcache", FakeScopedLibCache())

    class FakeTuner:
        """Provide the retained context and _bench protocol used by the API."""

        _last_benchmark_args = ("descriptor",)
        _last_benchmark_meta = {"M": 32}
        arg_names = ["descriptor_arg"]
        nargs = None
        seen_tuned_metas = {"stale": [9.0, 9.0, 9.0]}
        benchmark_protocol = protocol
        _benchmark_protocol = protocol.cache_key()
        _benchmark_retries = 10
        config_table_name = "fake_config"
        cache = object()
        use_benchmark_protocol = LibTuner.use_benchmark_protocol

        @staticmethod
        def _make_config_table_name():
            return "fake_scoped_config"

        def __init__(self):
            """Install a sentinel benchmarker that must be restored."""
            self.do_bench = lambda _call, _quantiles: [99.0, 99.0, 99.0]
            self.original_do_bench = self.do_bench

        def _bench(self, *args, config, **meta):
            """Assert context/reset behavior, then use the installed benchmarker."""
            observed["args"] = args
            observed["config"] = config
            observed["meta"] = meta
            observed["nargs"] = dict(self.nargs)
            observed["seen_tuned_metas"] = dict(self.seen_tuned_metas)
            return self.do_bench(
                lambda: "kernel-launched",
                quantiles=(0.5, 0.2, 0.8),
            )

    tuner = FakeTuner()
    result = LibTuner.benchmark_config(
        tuner,
        config,
        warmup=200,
        rep=500,
        benchmark_mode="event",
        quantiles=(0.2, 0.5, 0.8),
    )

    assert result == expected_result
    assert observed == {
        "args": ("descriptor",),
        "config": config,
        "meta": {"M": 32},
        "nargs": {"descriptor_arg": "descriptor"},
        "seen_tuned_metas": {},
        "mode": "BenchmarkMode.EVENT",
        "warmup": 200,
        "rep": 500,
        "retries": 10,
        "quantiles": (0.2, 0.5, 0.8),
        "launch": "kernel-launched",
    }
    assert tuner.do_bench is tuner.original_do_bench
    assert tuner.nargs is None


def test_run_holds_tensor_arguments_weakly():
    """A per-shape tuner must not pin the caller's input storage (issue #9315)."""
    config = triton.Config({"BLOCK": 16})

    class FakeFn:
        @staticmethod
        def run(*args, **kwargs):
            return None

    class FakeTuner:
        arg_names = ["x", "M"]
        configs = [config]
        fn = FakeFn()
        best_config = None

    tuner = FakeTuner()
    tensor = torch.zeros(64)
    LibTuner.run(tuner, tensor, 64)

    assert isinstance(tuner._last_benchmark_args[0], weakref.ReferenceType)
    assert (
        libentry_mod.revive_benchmark_arguments(tuner._last_benchmark_args)[0] is tensor
    )
    del tensor
    gc.collect()
    assert (
        libentry_mod.revive_benchmark_arguments(tuner._last_benchmark_args)[0] is None
    )


def test_benchmark_config_rejects_released_tensor_context():
    """Do not silently benchmark a context whose tensors were already freed."""
    config = triton.Config({"BLOCK": 16})

    class FakeTuner:
        arg_names = ["x"]
        _last_benchmark_meta = {}
        _benchmark_retries = 10
        benchmark_protocol = None
        seen_tuned_metas = {}
        nargs = None

    tuner = FakeTuner()
    tensor = torch.zeros(8)
    tuner._last_benchmark_args = libentry_mod._hold_benchmark_value((tensor,))
    del tensor
    gc.collect()

    with pytest.raises(RuntimeError, match="still alive"):
        LibTuner.benchmark_config(tuner, config, warmup=5, rep=10)


@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia" or not HAS_FLAGTREE_FLAGTUNE,
    reason="The config requires NVIDIA Hopper kernels and the optional FlagTree FlagTune package.",
)
def test_hopper_mm_config_compiles_without_runtime_registration():
    """Compile all training variants and verify canonical kernel pair bindings."""
    mm_ops = importlib.import_module("flag_gems.runtime.backend._nvidia.hopper.ops.mm")
    from triton.flagtune.contract.operator_schema import VariantInfo

    from flag_gems.flagtune.offline.contracts import operator as operator_config_mod
    from flag_gems.flagtune.offline.train.config_space import (
        runtime_configs_for_variant,
    )

    if not {"stage", "dtype_roles", "route_binding"}.issubset(
        getattr(VariantInfo, "__dataclass_fields__", {})
    ):
        pytest.skip("MM contract requires stage-aware FlagTree")
    spec = operator_config_mod.load_operator_benchmark_spec(
        os.path.join(
            os.path.dirname(operator_config_mod.__file__),
            "configs",
            "mm_hopper_flagtune_configs.yaml",
        )
    )
    operator = spec.operator_info
    expected = {
        "general_tma": ({"M": 4096, "N": 4096, "K": 4096}, 3360, 54),
        "gemv": ({"M": 1024, "N": 1, "K": 4096}, 224, 46),
        "splitk_two_step": ({"M": 1024, "N": 1024, "K": 4096}, 48, 52),
        "splitk": ({"M": 1024, "N": 1024, "K": 4096}, 576, 53),
        "tma_transposed_direct": (
            {"M": 64, "N": 128, "K": 1536},
            384,
            47,
        ),
    }
    public_variants = {
        name
        for name, info in operator.variants.items()
        if getattr(info, "stage", "public") != "partial"
    }
    assert public_variants == set(expected)
    assert "splitk_two_step_partial" in operator.variants
    assert operator.get_variant("splitk_two_step_partial").stage == "partial"
    assert spec.dispatch_order == (
        "gemv",
        "splitk_two_step",
        "splitk",
        "general_tma",
        "tma_transposed_direct",
    )
    assert spec.shape.identity == ("B", "M", "N", "K", "B_layout")

    for name, (shape, config_count, feature_count) in expected.items():
        variant = operator.get_variant(name)
        assert variant.matches(shape)
        assert runtime_configs_for_variant(operator.op_id, name, platform="nvidia")
        assert len(variant.feature_names) == feature_count

    assert operator.op_id == "flaggems/mm"
    public_operator = operator_config_mod.resolve_public_operator(
        flag_gems, operator.op_id
    )
    bound_kernel_names = {
        "general_tma": "mm_kernel_general_host_tma",
        "gemv": "gemv_kernel",
        "splitk_two_step_partial": "_mm_kernel_splitk",
        "splitk": "_mm_kernel_splitk",
        "tma_transposed_direct": "mm_kernel_tma_transposed_direct",
    }
    for variant_name, expected_kernel_name in bound_kernel_names.items():
        _, resolved_tuner = libentry_mod.find_flagtune_benchmark_target(
            public_operator, operator.op_id, variant_name
        )
        assert resolved_tuner.fn.__name__ == expected_kernel_name
    assert (
        mm_ops.mm_kernel_general_host_tma.fn._flagtune_op_id,
        mm_ops.mm_kernel_general_host_tma.fn._flagtune_variant,
    ) == ("flaggems/mm", "general_tma")
    assert (
        mm_ops.gemv_kernel.fn._flagtune_op_id,
        mm_ops.gemv_kernel.fn._flagtune_variant,
    ) == ("flaggems/mm", "gemv")
    assert (
        mm_ops.mm_kernel_splitk.fn._flagtune_op_id,
        mm_ops.mm_kernel_splitk.fn._flagtune_variant,
    ) == ("flaggems/mm", "splitk")
    assert mm_ops.mm_kernel_splitk.fn._flagtune_expand_op_name == "mm_splitk"
    assert (
        mm_ops.mm_kernel_splitk_partials.fn._flagtune_op_id,
        mm_ops.mm_kernel_splitk_partials.fn._flagtune_variant,
    ) == ("flaggems/mm", "splitk_two_step_partial")
    assert (
        mm_ops.mm_kernel_tma_transposed_direct_tuned.fn._flagtune_op_id,
        mm_ops.mm_kernel_tma_transposed_direct_tuned.fn._flagtune_variant,
    ) == ("flaggems/mm", "tma_transposed_direct")

    from flag_gems import runtime

    runtime_configs = runtime.ops_get_configs(
        "mm_tma_transposed_direct",
        yaml_path=mm_ops.EXPAND_CONFIG_FILENAME,
        pre_hook=None,
    )
    assert len(runtime_configs) == 55

    two_step_configs = runtime_configs_for_variant(
        operator.op_id, "splitk_two_step", platform="nvidia"
    )
    small_n_configs = mm_ops._prune_mm_splitk_two_step_configs(
        two_step_configs,
        {"N": 32},
    )
    large_n_configs = mm_ops._prune_mm_splitk_two_step_configs(
        two_step_configs,
        {"N": 64},
    )
    assert len(small_n_configs) == 24
    assert {config.kwargs["BLOCK_N"] for config in small_n_configs} == {16, 32}
    assert len(large_n_configs) == 24
    assert {config.kwargs["BLOCK_N"] for config in large_n_configs} == {64, 128}


@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia" or not HAS_FLAGTREE_FLAGTUNE,
    reason="The Cost Model binding requires NVIDIA and the optional FlagTree package.",
)
def test_mul_config_compiles_and_binds_runtime_kernels():
    """Bind data-driven mul variants to the scalar and 2D broadcast tuners."""
    from flag_gems.flagtune.offline.contracts import operator as operator_config_mod

    spec = operator_config_mod.load_operator_benchmark_spec(
        os.path.join(
            os.path.dirname(operator_config_mod.__file__),
            "configs",
            "mul_flagtune_configs.yaml",
        )
    )
    operator = spec.operator_info
    expected = {
        "broadcast_2d": ({"n_elements": 4096, "n_cols": 2048}, 280, 16),
        "scalar": ({"n_elements": 18}, 280, 9),
    }
    assert set(operator.variants) == set(expected)

    public_operator = operator_config_mod.resolve_public_operator(
        flag_gems, operator.op_id
    )
    expected_kernels = {
        "broadcast_2d": "mul_broadcast_2d_kernel",
        "scalar": "mul_scalar_kernel",
    }
    for variant_name, (shape, config_count, feature_count) in expected.items():
        variant = operator.get_variant(variant_name)
        assert variant.matches(shape)
        assert sum(1 for _ in variant.iter_configs()) == config_count
        assert len(variant.feature_names) == feature_count
        _, tuner = libentry_mod.find_flagtune_benchmark_target(
            public_operator, operator.op_id, variant_name
        )
        # Traverse the decorator chain (.fn) until we reach a named callable;
        # @triton.heuristics wraps the JITFunction and has no __name__ itself.
        kernel = tuner.fn
        while hasattr(kernel, "fn") and not hasattr(kernel, "__name__"):
            kernel = kernel.fn
        assert kernel.__name__ == expected_kernels[variant_name]


@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="Issue #2826: Cannot re-initialize MUSA in forked subprocess",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "metax",
    reason="Issue #2827: It's not stable in full test though it's passed by single test",
)
def test_libcache_vllm_signal_scenario():
    cache_ready = multiprocessing.Event()

    def child_process():
        cache = libcache["test_vllm_operator"]
        cache[(128, 256, "torch.float32")] = triton.Config(
            {"TILE_SIZE": 64}, num_warps=4
        )
        cache[(256, 512, "torch.float32")] = triton.Config(
            {"TILE_SIZE": 128}, num_warps=8
        )
        cache_ready.set()
        while True:
            time.sleep(0.1)

    assert libcache.db_url.startswith("sqlite:///")
    cache_path = Path(libcache.db_url.removeprefix("sqlite:///"))
    # Start child process
    process = multiprocessing.Process(target=child_process)
    process.start()
    try:
        assert cache_ready.wait(timeout=10), (
            "child process did not persist LibCache entries before timeout: "
            f"exitcode={process.exitcode}"
        )
        os.kill(process.pid, signal.SIGINT)
        process.join(timeout=5)

        cache_saved = False
        if cache_path.exists():
            cache = libcache["test_vllm_operator"]
            if (128, 256, "torch.float32") in cache and (
                256,
                512,
                "torch.float32",
            ) in cache:
                cache_saved = True

        if flag_gems.vendor_name != "cambricon":
            # TODO: (cambricon) Sqlite DO NOT approve that data can be written into
            # db file correctly, expecially in multiprocessing circumstances.
            assert (
                cache_saved
            ), f"Test documented current behavior: cache_saved={cache_saved}"
    finally:
        if process.is_alive():
            os.kill(process.pid, signal.SIGKILL)
            process.join()


@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads"
    or True,  # TODO: skip currently due to libcache table rename
    reason="Issue #2826: Cannot re-initialize MUSA in forked subprocess",
)
def test_libcache_concurrent_write_on_signal():
    """
    Tests that LibCache can handle concurrent writes from multiple processes
    when they are all terminated by a signal. This simulates a scenario where
    multiple vLLM workers are terminated at once.
    """
    NUM_PROCESSES = 10
    TABLE_NAME = "test_concurrent_signal_operator"

    def child_process_main(process_id):
        cache = libcache[TABLE_NAME]
        cache[(f"key_from_proc_{process_id}",)] = triton.Config(
            {}, num_warps=process_id + 1
        )
        while True:
            time.sleep(0.1)

    cache_file_name = (
        f"TunedConfig_{torch.cuda.get_device_name().replace(' ', '_')}_triton_{major_version}_{minor_version}.db"
        if device.vendor_name == "nvidia"
        else f"TunedConfig_{device.vendor_name}_triton_{major_version}_{minor_version}.db"
    )
    cache_path = config_cache_dir() / cache_file_name
    if cache_path.exists():
        try:
            with sqlite3.connect(cache_path, timeout=10.0) as conn:
                conn.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
        except sqlite3.Error:
            pass

    ctx = multiprocessing.get_context("fork")
    processes = [
        ctx.Process(target=child_process_main, args=(i,)) for i in range(NUM_PROCESSES)
    ]
    for p in processes:
        p.start()

    try:
        time.sleep(2)
        for p in processes:
            os.kill(p.pid, signal.SIGTERM)

        for p in processes:
            p.join(timeout=10)

        total_entries = 0
        if cache_path.exists():
            with sqlite3.connect(cache_path) as conn:
                try:
                    cursor = conn.cursor()
                    cursor.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
                    total_entries = cursor.fetchone()[0]
                except sqlite3.OperationalError:
                    pass  # Table might not exist if saving failed

        assert total_entries == NUM_PROCESSES, (
            f"Expected {NUM_PROCESSES} entries from concurrent processes, "
            f"but found {total_entries}."
        )

    finally:
        for p in processes:
            if p.is_alive():
                p.kill()
        if cache_path.exists():
            try:
                cache_path.unlink()
            except sqlite3.Error:
                pass


@pytest.mark.parametrize("phase", ["launch", "pre_hook", "policy"])
def test_tuner_releases_input_after_failure(monkeypatch, phase):
    """Failed compile/tuning/launch calls cannot retain caller-owned storage."""

    def fail(*args, **kwargs):
        raise RuntimeError("injected tuner failure")

    config = triton.Config(
        {"BLOCK": 16}, pre_hook=fail if phase == "pre_hook" else None
    )

    class FakeFn:
        @staticmethod
        def run(*args, **kwargs):
            return fail()

    class FakeTuner:
        arg_names = ["x"]
        configs = [config]
        fn = FakeFn()
        best_config = None

    if phase == "policy":
        monkeypatch.setattr(
            libentry_mod, "_supports_flagtune_cost_model", lambda _: True
        )
        monkeypatch.setattr(cost_model_mod, "_COST_MODEL_DISABLED_OPS", {"failure"})
        monkeypatch.setattr(cost_model_mod, "failure_key", fail)
    tuner = FakeTuner()
    tensor = torch.ones(16)
    reference = weakref.ref(tensor)
    with pytest.raises(RuntimeError, match="injected tuner failure"):
        LibTuner.run(tuner, tensor)
    assert tuner.nargs is None
    del tensor
    gc.collect()
    assert reference() is None
