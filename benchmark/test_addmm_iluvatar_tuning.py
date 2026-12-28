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

import os
import tempfile
import time

import pytest
import torch

import flag_gems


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

    tuner = addmm_kernel.fn
    N = K = 4096
    dtype = torch.float16
    torch.manual_seed(0)

    results = {}
    for top_k in (15, 64):
        # isolate tuning cache for each setting
        tuner.cache_results = False
        if hasattr(tuner, "cache"):
            tuner.cache.clear()
        if hasattr(tuner, "configs_top_k"):
            tuner.configs_top_k = top_k

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        old_db = os.environ.get("FLAGGEMS_DB_URL")
        os.environ["FLAGGEMS_DB_URL"] = f"sqlite:///{db_path}"

        try:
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
            best = tuner.best_config
            results[top_k] = (steady_ms, cold_ms, best.kwargs if best else None)
        finally:
            if old_db is None:
                os.environ.pop("FLAGGEMS_DB_URL", None)
            else:
                os.environ["FLAGGEMS_DB_URL"] = old_db
            try:
                os.remove(db_path)
            except OSError:
                pass

    for top_k, (steady_ms, cold_ms, cfg) in results.items():
        print(
            f"addmm M={M} N={N} K={K} dtype={dtype} top_k={top_k} "
            f"steady={steady_ms:.4f}ms cold={cold_ms:.4f}ms cfg={cfg}"
        )
