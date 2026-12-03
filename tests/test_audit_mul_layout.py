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

import pytest
import torch

import flag_gems


@pytest.mark.mul
def test_mul_noncontiguous_scalar_allocates_one_output():
    module = importlib.import_module("flag_gems.ops.mul")
    source = torch.arange(35, dtype=torch.float32).reshape(5, 7).t()
    x = source.to(flag_gems.device)
    calls = []

    def allocate(a, b, out=None):
        calls.append((a.shape, b.shape))
        return module._real_output(a, b, out=out)

    actual = module.mul_broadcast_func(x, 2.0, real_output=allocate)
    assert len(calls) == 1
    torch.testing.assert_close(actual.cpu(), source * 2)


@pytest.mark.mul
def test_mul_runtime_layouts_and_strided_output():
    module = importlib.import_module("flag_gems.ops.mul")
    for n in range(17, 49):
        ref = torch.arange(n * 12, dtype=torch.float32).reshape(n, 3, 4)
        x = ref.to(flag_gems.device).permute(1, 0, 2)
        b = torch.ones((3, 1, 4), device=x.device) * 3
        backing = torch.full((3, n, 8), -777.0, device=x.device)
        out = backing[..., ::2]
        actual = module.mul_broadcast_func(x, b, out=out)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), ref.permute(1, 0, 2) * 3)
        torch.testing.assert_close(
            backing[..., 1::2].cpu(), torch.full((3, n, 4), -777.0)
        )


@pytest.mark.mul
@pytest.mark.skipif(
    os.getenv("FLAGGEMS_AUDIT_LARGE_MEMORY") != "1",
    reason="requires an explicitly provisioned >2 GiB device allocation",
)
def test_mul_small_numel_wide_storage_span():
    # Three elements can overflow a signed int32 element address.
    x = torch.empty_strided(
        (3, 1), (2**30, 1), dtype=torch.uint8, device=flag_gems.device
    )
    x[0, 0], x[1, 0], x[2, 0] = 3, 5, 7
    y = torch.full((3, 1), 2, dtype=x.dtype, device=x.device)
    actual = flag_gems.mul(x, y)
    torch.testing.assert_close(
        actual.cpu(), torch.tensor([[6], [10], [14]], dtype=x.dtype)
    )


@pytest.mark.mul
@pytest.mark.parametrize("shape", [(3, 34), (3, 5, 34)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float32, torch.complex64])
def test_mul_inplace_strided_broadcast_once(shape, dtype):
    base = (torch.arange(torch.Size(shape).numel()).reshape(shape) % 17 - 8).to(dtype)
    source = base.to(flag_gems.device)
    destination = source[..., ::2]
    weights = torch.full((1,) * (len(shape) - 1) + (17,), 2, dtype=dtype)
    weights_on_device = weights.to(flag_gems.device)
    cpu = base.clone()
    cpu[..., ::2].mul_(weights)
    with flag_gems.use_gems(include=["mul_"]):
        result = torch.ops.aten.mul_.Tensor(destination, weights_on_device)
    assert result.data_ptr() == destination.data_ptr()
    torch.testing.assert_close(source.cpu(), cpu, atol=0, rtol=0)


@pytest.mark.mul
@pytest.mark.skipif(
    os.getenv("FLAGGEMS_AUDIT_LARGE_MEMORY") != "1",
    reason="requires an explicitly provisioned >2 GiB device allocation",
)
def test_mul_wide_nd_stride_after_narrow_layout():
    shape = (2, 3, 4)
    weights = torch.full((1, 3, 1), 2, dtype=torch.uint8, device=flag_gems.device)
    expected = torch.empty(shape, dtype=torch.uint8)
    expected[0].fill_(6)
    expected[1].fill_(14)

    with flag_gems.use_gems(include=["mul"]):
        for stride in (16, 2**31 + 1):
            x = torch.empty_strided(
                shape, (stride, 4, 1), dtype=torch.uint8, device=flag_gems.device
            )
            x[0].fill_(3)
            x[1].fill_(7)
            actual = torch.ops.aten.mul.Tensor(x, weights)
            torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
