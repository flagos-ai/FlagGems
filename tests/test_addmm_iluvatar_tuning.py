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

import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


class _MemoryBenchmarkCache:
    """Fresh per-config timings, with the same tiny interface LibTuner uses."""

    def __init__(self):
        self.data = {}

    def get(self, config):
        return self.data.get(config)

    def __setitem__(self, config, timings):
        self.data[config] = tuple(timings)


class _IsolatedLibCache:
    """Serve only an empty BenchmarkCache for this invocation."""

    def __init__(self, fallback):
        self._fallback = fallback
        self._tables = {}

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._fallback[key]
        return self._tables.setdefault(key, _MemoryBenchmarkCache())


def _tile(config):
    return tuple(config.kwargs[name] for name in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))


def _addmm_kernel_used_by_dispatch():
    """Return the exact LibEntry object that flag_gems.addmm calls.

    The vendor loader imports the backend as top-level ``_iluvatar.ops``.
    Importing ``flag_gems.runtime.backend._iluvatar.ops.addmm`` creates a
    different module/tuner object, so changing that object has no effect.
    """
    fn = flag_gems.addmm
    seen = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        kernel = getattr(fn, "__globals__", {}).get("addmm_kernel")
        if kernel is not None:
            return kernel
        fn = getattr(fn, "__wrapped__", None)
    module = importlib.import_module(flag_gems.addmm.__module__)
    kernel = getattr(module, "addmm_kernel", None)
    assert kernel is not None, "cannot locate the dispatched addmm_kernel"
    return kernel


@pytest.mark.addmm
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar addmm autotune shortlist regression",
)
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("M,N,K", [(96, 4096, 4096)])
def test_addmm_iluvatar_tuning_shape(M, N, K, dtype):
    entry_mod = importlib.import_module("flag_gems.utils.libentry")
    kernel = _addmm_kernel_used_by_dispatch()
    tuner = kernel.fn
    assert isinstance(tuner, entry_mod.LibTuner)
    assert tuner.configs_top_k == 64
    print(
        "addmm_module:",
        flag_gems.addmm.__module__,
        "kernel_id:",
        id(kernel),
        "tuner_id:",
        id(tuner),
    )

    original_libcache = entry_mod.libcache
    original_select = entry_mod.LibTuner._select_and_launch
    events = []
    missing = object()

    def recording_select(self, *args, **kwargs):
        """Intercept whichever LibTuner instance dispatch actually uses."""
        original_cache = self.cache
        original_policy = self.__dict__.get("policy", missing)
        original_bound_policy = self.policy
        captured = {}

        def recording_policy(bench_fn, configs, args, kwargs):
            configs_list = list(configs)
            best_config, timings = original_bound_policy(
                bench_fn, configs_list, args, kwargs
            )
            captured["candidates"] = configs_list
            captured["timings"] = timings
            captured["best"] = best_config
            return best_config, timings

        # A fresh dict makes the normal path see a ConfigCache miss. The class
        # method wrapper is needed because the first call can use a different
        # tuner instance from the one resolved before the call.
        self.cache = {}
        self.policy = recording_policy
        try:
            result = original_select(self, *args, **kwargs)
            events.append(
                {
                    "self": self,
                    "captured": captured,
                    "best": getattr(self, "best_config", None),
                    "hits": getattr(self, "benchmark_cache_hit_count", -1),
                    "success": getattr(self, "benchmark_success_count", 0),
                }
            )
            return result
        finally:
            self.cache = original_cache
            if original_policy is missing:
                self.__dict__.pop("policy", None)
            else:
                self.__dict__["policy"] = original_policy

    entry_mod.libcache = _IsolatedLibCache(original_libcache)
    entry_mod.LibTuner._select_and_launch = recording_select

    try:
        # Drop the in-process dispatch entries so the next call reaches the
        # tuner. This includes every device slot, not just the current device.
        entry_mod.clear_libentry_dispatch_cache(kernel)

        mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
        bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

        ref_out = torch.addmm(
            utils.to_reference(bias, True),
            utils.to_reference(mat1, True),
            utils.to_reference(mat2, True),
        )
        res_out = flag_gems.addmm(bias, mat1, mat2)
    finally:
        entry_mod.LibTuner._select_and_launch = original_select
        entry_mod.libcache = original_libcache

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)

    assert events, "autotuning was bypassed completely"
    event = events[-1]
    captured = event["captured"]
    timings = captured.get("timings")
    best = captured.get("best")
    assert timings, "autotuning was bypassed by a dispatch cache hit"
    assert best in timings
    assert event["hits"] == 0
    assert event["success"] > 0
    assert len(timings) > 15, "the wider shortlist was not exercised"
    assert best is min(timings, key=timings.get)

    claimed_target_candidates = [
        config for config in timings if _tile(config) == (128, 128, 128)
    ]
    assert claimed_target_candidates, (
        "128x128x128 is absent from the tuned shortlist"
    )
    print(
        "tuned_tuner_id:",
        id(event["self"]),
        "shortlist_size:",
        len(timings),
        "selected:",
        best.kwargs,
        "selected_num_warps:",
        best.num_warps,
        "selected_num_stages:",
        best.num_stages,
        "128x128x128_candidates:",
        len(claimed_target_candidates),
    )
    # The controlled BI-V150 run selects 128x128x64 for M=96, N=K=4096:
    # top_k=15 selects 64x256x64, while top_k=64 selects this faster tile.
    # The originally claimed 128x128x128 is timed but is not the winner.
    # Keep an explicit expected winner so a silent change in shortlist
    # behavior is caught.
    assert _tile(best) == (128, 128, 64), (
        "unexpected top_k=64 winner; update the performance evidence and "
        "PR description before changing this assertion"
    )
