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

from importlib import import_module

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.kthvalue
@pytest.mark.parametrize("n", [65536, 65537, 131073])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transpose", [False, True])
def test_long_kthvalue(n, dtype, transpose):
    vendor = flag_gems.vendor_name
    sm90 = vendor == "nvidia" and torch.cuda.get_device_capability() == (9, 0)
    mp31 = vendor == "mthreads" and torch.musa.get_device_capability() == (3, 1)
    if not (sm90 or mp31):
        pytest.skip("The long-row radix kernel requires SM90 or MP31")
    generator = torch.Generator().manual_seed(234)
    data = torch.randint(-7, 8, (2, n), generator=generator).to(dtype)
    data[:, ::19] = float("nan")
    data[:, 1::19] = -0.0
    data[:, 2::19] = float("-inf")
    data[:, 3::19] = float("inf")
    inp = data.to(flag_gems.device)
    dim = 0 if transpose else 1
    if transpose:
        inp = inp.T
        data = data.T
    sorted_values = data.sort(dim=dim).values
    for k in (1, 9, n // 2, n - 9, n):
        values, indices = flag_gems.kthvalue(inp, k, dim=dim, keepdim=True)
        indices = indices.cpu()
        assert indices.dtype == torch.int64
        assert torch.all((indices >= 0) & (indices < n))
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        gathered_bits = data.view(bits).gather(dim, indices)
        utils.gems_assert_equal(gathered_bits, values.view(bits).cpu())
        utils.gems_assert_equal(
            values.cpu().squeeze(dim),
            sorted_values.select(dim, k - 1),
            equal_nan=True,
        )


@pytest.mark.kthvalue
def test_long_kthvalue_architecture_fallback(monkeypatch):
    vendor = flag_gems.vendor_name
    if vendor not in {"nvidia", "mthreads"}:
        pytest.skip("Architecture guard is specific to NVIDIA and MThreads")
    backend = import_module(f"flag_gems.runtime.backend._{vendor}.ops.kthvalue")
    guard = "_is_sm90" if vendor == "nvidia" else "_is_mp31"
    monkeypatch.setattr(backend, guard, lambda device: False)

    def unexpected_radix(*args, **kwargs):
        pytest.fail("radix kthvalue launched for an unsupported architecture")

    monkeypatch.setattr(backend, "radix_kthvalue", unexpected_radix)
    row = torch.arange(65535, -1, -1, dtype=torch.float32).unsqueeze(0)
    values, indices = backend.kthvalue(row.to(flag_gems.device), 9)
    utils.gems_assert_equal(values.cpu(), torch.tensor([8.0]))
    utils.gems_assert_equal(indices.cpu(), torch.tensor([65527]))


@pytest.mark.kthvalue
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transpose", [False, True])
def test_generic_kthvalue_value_matches_index_bits(dtype, transpose):
    from flag_gems.ops.kthvalue import kthvalue

    data = torch.arange(1, 1025, dtype=torch.float32).repeat(2, 1)
    data[:, :2] = torch.tensor([-0.0, +0.0])
    inp = data.to(flag_gems.device, dtype=dtype)
    dim = 0 if transpose else 1
    if transpose:
        inp = inp.T
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for k in (1, 2):
        for keepdim in (False, True):
            values, indices = kthvalue(inp, k, dim=dim, keepdim=keepdim)
            assert values.device == indices.device == inp.device
            utils.gems_assert_equal(
                values, torch.zeros(values.shape, dtype=dtype, device="cpu")
            )
            cpu_indices = indices.cpu()
            gathered = (
                inp.cpu()
                .view(bits)
                .gather(dim, cpu_indices if keepdim else cpu_indices.unsqueeze(dim))
            )
            expected = gathered if keepdim else gathered.squeeze(dim)
            utils.gems_assert_equal(values.view(bits), expected)


@pytest.mark.kthvalue
def test_generic_kthvalue_long_row_signed_zero_witness():
    from flag_gems.ops.kthvalue import kthvalue

    n = 65536
    generator = torch.Generator().manual_seed(234)
    data = torch.randint(-7, 8, (2, n), generator=generator).to(torch.float16)
    data[:, ::19] = float("nan")
    data[:, 1::19] = -0.0
    data[:, 2::19] = float("-inf")
    data[:, 3::19] = float("inf")
    values, indices = kthvalue(data.to(flag_gems.device), n // 2, keepdim=True)
    assert bool(((indices >= 0) & (indices < n)).all())
    utils.gems_assert_equal(values.cpu(), torch.zeros((2, 1), dtype=data.dtype))
    utils.gems_assert_equal(
        values.view(torch.int16).cpu(), data.view(torch.int16).gather(1, indices.cpu())
    )
