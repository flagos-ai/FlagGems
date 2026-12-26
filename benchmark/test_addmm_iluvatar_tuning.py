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
def test_addmm_iluvatar_tuning_benchmark():
    torch.manual_seed(0)
    M, N, K = 96, 4096, 4096
    dtype = torch.float16
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

    ref = torch.addmm(bias, mat1, mat2)
    out = flag_gems.addmm(bias, mat1, mat2)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    torch_ms = _bench(lambda: torch.addmm(bias, mat1, mat2))
    gems_ms = _bench(lambda: flag_gems.addmm(bias, mat1, mat2))
    print(
        f"addmm M={M} N={N} K={K} dtype={dtype} "
        f"gems={gems_ms:.4f}ms torch={torch_ms:.4f}ms "
        f"torch/gems={torch_ms / gems_ms:.4f}"
    )
