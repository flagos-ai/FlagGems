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
import time

import pytest
import torch

import flag_gems


class _EmptyConfigCache:
    """Minimal ConfigCache stand-in: always miss, never write."""

    def __contains__(self, key):
        return False

    def get(self, key):
        return None

    def set(self, key, config):
        pass

    def __getitem__(self, key):
        raise KeyError

    def __setitem__(self, key, config):
        pass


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


@pytest.mark.addmm
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar addmm autotune shortlist benchmark",
)
@pytest.mark.parametrize("M", [64, 96, 112, 128])
def test_addmm_iluvatar_tuning_benchmark(M):
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm_kernel

    entry_mod = importlib.import_module("flag_gems.utils.libentry")
    N = K = 4096
    dtype = torch.float16
    torch.manual_seed(0)

    device = flag_gems.runtime.torch_device_fn.current_device()
    orig_select = entry_mod.LibTuner._select_and_launch
    orig_cache_binding = getattr(addmm_kernel, "_cache_binding", False)
    results = {}

    try:
        for top_k in (15, 64):
            recorded = {}

            def wrapped(self, *args, _recorded=recorded, _orig=orig_select, **kwargs):
                res = _orig(self, *args, **kwargs)
                best = getattr(self, "best_config", None)
                if best is not None:
                    _recorded["best"] = best
                return res

            entry_mod.LibTuner._select_and_launch = wrapped

            tuner = addmm_kernel.fn
            tuner.cache = _EmptyConfigCache()
            tuner.cache_results = False
            if hasattr(tuner, "configs_top_k"):
                tuner.configs_top_k = top_k
            addmm_kernel._cache_binding = False
            for c in addmm_kernel.kernel_cache:
                c.clear()
            if hasattr(addmm_kernel, "_launch_plans"):
                addmm_kernel._launch_plans.clear()
            addmm_kernel._cpu_cache.clear()

            mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
            mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
            bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

            t0 = time.perf_counter()
            out = flag_gems.addmm(bias, mat1, mat2)
            torch.cuda.synchronize()
            cold_ms = (time.perf_counter() - t0) * 1000.0

            ref = torch.addmm(bias, mat1, mat2)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

            steady_ms = _bench(lambda: flag_gems.addmm(bias, mat1, mat2))
            best = recorded.get("best")
            cfg = best.kwargs if best is not None else None
            results[top_k] = (steady_ms, cold_ms, cfg)
    finally:
        entry_mod.LibTuner._select_and_launch = orig_select
        addmm_kernel._cache_binding = orig_cache_binding

    for top_k, (steady_ms, cold_ms, cfg) in results.items():
        print(
            f"addmm M={M} N={N} K={K} dtype={dtype} top_k={top_k} "
            f"steady={steady_ms:.4f}ms cold={cold_ms:.4f}ms cfg={cfg}"
        )
