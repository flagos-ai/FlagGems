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


def _require_gpu_memory_gib(min_gib: float) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < int(min_gib * (1024**3)):
        pytest.skip(f"Requires at least {min_gib:.1f} GiB free GPU memory")


@pytest.mark.nll_loss
def test_nll_loss_int64_index_overflow():
    _require_gpu_memory_gib(10.0)
    C = 130064
    N = 16600  # N * C = 2,159,062,400 > 2**31 - 1
    with flag_gems.use_gems():
        x = torch.zeros((N, C), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        target = torch.zeros((N,), device="cuda", dtype=torch.long)
        target[-1] = C - 1
        with torch.no_grad():
            x[-1, -1] = -3.5

        out = F.nll_loss(x, target, reduction="none")
        torch.cuda.synchronize()
        assert out[-1].item() == 3.5

        loss = F.nll_loss(x, target, reduction="sum")
        loss.backward()
        torch.cuda.synchronize()
        assert x.grad[-1, -1].item() == -1.0
    del x, target, out, loss
    torch.cuda.empty_cache()


@pytest.mark.mean
def test_mean_dim0_int64_index_overflow():
    _require_gpu_memory_gib(6.0)
    rows = 2048
    cols = (2**31 // rows) + 1024  # rows * cols > 2**31 - 1
    with flag_gems.use_gems():
        x = torch.zeros((rows, cols), device="cuda", dtype=torch.bfloat16)
        x[-1, -1] = float(rows)
        out = x.mean(dim=0)
        torch.cuda.synchronize()
        assert abs(out[-1].item() - 1.0) < 1e-2
    del x, out
    torch.cuda.empty_cache()


@pytest.mark.mul
def test_mul_scalar_int64_index_overflow():
    _require_gpu_memory_gib(6.0)
    numel = 2**31 + 4096
    with flag_gems.use_gems():
        x = torch.ones((numel,), device="cuda", dtype=torch.int8)
        y = x * 2
        torch.cuda.synchronize()
        assert y[-1].item() == 2
    del x, y
    torch.cuda.empty_cache()


@pytest.mark.huber_loss
def test_huber_loss_int64_index_overflow():
    _require_gpu_memory_gib(10.0)
    numel = 2**31 + 4096
    with flag_gems.use_gems():
        x = torch.zeros((numel,), device="cuda", dtype=torch.bfloat16)
        y = torch.zeros((numel,), device="cuda", dtype=torch.bfloat16)
        x[-1] = 2.0
        out = F.huber_loss(x, y, reduction="sum")
        torch.cuda.synchronize()
        assert abs(out.item() - 1.5) < 1e-2
    del x, y, out
    torch.cuda.empty_cache()


def test_fused_gated_activations_int64_index_overflow():
    _require_gpu_memory_gib(8.0)
    rows = (2**31 // 4096) + 16
    hidden = 4096
    x = torch.ones((rows, hidden), device="cuda", dtype=torch.bfloat16)
    for fn in (
        flag_gems.fused.swiglu,
        flag_gems.fused.geglu,
        flag_gems.fused.reglu,
    ):
        out = fn(x)
        torch.cuda.synchronize()
        assert out[-1, -1].item() > 0
        del out
        torch.cuda.empty_cache()
    del x
    torch.cuda.empty_cache()
