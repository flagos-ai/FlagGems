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
import os
import time

import pytest
import torch

import flag_gems


class _MemoryBenchmarkCache:
    def __init__(self):
        self.data = {}

    def get(self, config):
        return self.data.get(config)

    def __setitem__(self, config, timings):
        self.data[config] = tuple(timings)


class _IsolatedLibCache:
    def __init__(self, fallback):
        self._fallback = fallback
        self._tables = {}

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._fallback[key]
        return self._tables.setdefault(key, _MemoryBenchmarkCache())


def _bench(fn, warmup=10, repeat=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat


def _addmm_kernel_used_by_dispatch():
    """Return the exact LibEntry object that flag_gems.addmm calls.

    The vendor loader imports the backend as top-level ``_iluvatar.ops``.
    Importing ``flag_gems.runtime.backend._iluvatar.ops.addmm`` creates a
    different module/tuner object, so setting top_k there changes nothing.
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
    reason="Iluvatar addmm autotune shortlist benchmark",
)
@pytest.mark.parametrize("M", [64, 96, 112, 128])
def test_addmm_iluvatar_tuning_benchmark(M):
    entry_mod = importlib.import_module("flag_gems.utils.libentry")
    kernel = _addmm_kernel_used_by_dispatch()

    top_k = int(os.environ.get("FLAGGEMS_TOPK", "64"))
    assert top_k in (15, 64), "FLAGGEMS_TOPK must be 15 or 64"
    tuner = kernel.fn
    assert isinstance(tuner, entry_mod.LibTuner)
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
        original_top_k = self.configs_top_k
        original_policy = self.__dict__.get("policy", missing)
        original_bound_policy = self.policy
        captured = {}

        def recording_policy(bench_fn, configs, args, kwargs):
            configs_list = list(configs)
            policy_start = time.perf_counter()
            best_config, timings = original_bound_policy(
                bench_fn, configs_list, args, kwargs
            )
            captured["tune_ms"] = (time.perf_counter() - policy_start) * 1000.0
            captured["candidates"] = configs_list
            captured["timings"] = timings
            captured["best"] = best_config
            return best_config, timings

        # Make the normal path see fresh ConfigCache and BenchmarkCache state.
        # This wrapper is on the class because the first call can materialize a
        # different tuner instance from the one resolved before the call.
        self.cache = {}
        self.configs_top_k = top_k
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
            self.configs_top_k = original_top_k
            if original_policy is missing:
                self.__dict__.pop("policy", None)
            else:
                self.__dict__["policy"] = original_policy

    entry_mod.libcache = _IsolatedLibCache(original_libcache)
    entry_mod.LibTuner._select_and_launch = recording_select
    N = K = 4096
    dtype = torch.float16
    torch.manual_seed(0)

    try:
        # Both the dispatch cache and the persistent ConfigCache must be out of
        # the way; otherwise top_k=64 can reuse the top_k=15 winner.
        entry_mod.clear_libentry_dispatch_cache(kernel)

        mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
        bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

        t0 = time.perf_counter()
        out = flag_gems.addmm(bias, mat1, mat2)
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - t0) * 1000.0

        assert events, "autotuning was bypassed completely"
        event = events[-1]
        captured = event["captured"]
        timings = captured.get("timings")
        best = captured.get("best")
        assert timings, "autotuning was bypassed by a dispatch cache hit"
        tune_ms = captured["tune_ms"]

        # dispatch cache now contains only the selected kernel
        steady_ms = _bench(lambda: flag_gems.addmm(bias, mat1, mat2))
    finally:
        entry_mod.LibTuner._select_and_launch = original_select
        entry_mod.libcache = original_libcache

    ref = torch.addmm(bias, mat1, mat2)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    assert best in timings
    assert best is min(timings, key=timings.get)
    assert event["hits"] == 0
    assert event["success"] > 0
    if top_k == 64:
        assert len(timings) > 15, "top_k=64 did not widen the shortlist"

    tile = tuple(best.kwargs[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
    target = [
        config
        for config in timings
        if tuple(
            config.kwargs[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")
        )
        == (128, 128, 128)
    ]
    print(
        f"addmm M={M} N={N} K={K} dtype={dtype} top_k={top_k} "
        f"shortlist={len(timings)} success={event['success']} "
        f"steady={steady_ms:.4f}ms cold={cold_ms:.4f}ms tune={tune_ms:.4f}ms "
        f"tile={tile} warps={best.num_warps} stages={best.num_stages} "
        f"target_in_shortlist={len(target)} tuned_tuner_id={id(event['self'])}"
    )
