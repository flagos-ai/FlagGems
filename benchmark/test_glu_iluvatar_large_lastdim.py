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
import torch.nn.functional as F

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


@pytest.mark.glu
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar GLU large last-dimension benchmark",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_glu_iluvatar_large_lastdim_benchmark(dtype):
    torch.manual_seed(0)
    shape = (1024, 131072)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref = F.glu(inp, dim=-1)
    out = flag_gems.glu(inp, dim=-1)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    torch_ms = _bench(lambda: F.glu(inp, dim=-1))
    gems_ms = _bench(lambda: flag_gems.glu(inp, dim=-1))
    print(
        f"glu shape={shape} dtype={dtype} "
        f"gems={gems_ms:.4f}ms torch={torch_ms:.4f}ms "
        f"torch/gems={torch_ms / gems_ms:.4f}"
    )
