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

_TARGET_CAPABILITY = {"nvidia": (9, 0), "mthreads": (3, 1)}
_device_api = flag_gems.runtime.torch_device_fn
pytestmark = [
    pytest.mark.sort_stable,
    pytest.mark.skipif(
        flag_gems.vendor_name not in _TARGET_CAPABILITY
        or not _device_api.is_available()
        or _device_api.get_device_capability()
        != _TARGET_CAPABILITY[flag_gems.vendor_name],
        reason="requires an SM90 or MP31 device",
    ),
]


@pytest.mark.parametrize(
    "rows,width",
    [
        (4, 2),
        (4, 511),
        (4, 512),
        (4, 513),
        (65, 2049),
        (8, 4096),
        (8, 65537),
        (32, 32769),
    ],
)
@pytest.mark.parametrize("descending", [False, True])
def test_bf16_stable_rows(rows, width, descending):
    gen = torch.Generator().manual_seed(15)
    host = torch.randint(-3, 4, (rows, width), generator=gen).bfloat16()
    bits = host.view(torch.int16)
    bits[:, 0::11] = 32705
    bits[:, 1::11] = -63
    bits[:, 2::11] = -32768
    bits[:, 3::11] = 0
    host[:, 4::11] = torch.inf
    host[:, 5::11] = -torch.inf
    ref = torch.sort(host, dim=-1, stable=True, descending=descending)
    values, indices = flag_gems.sort_stable(
        host.to(flag_gems.device).T, dim=0, stable=True, descending=descending
    )
    assert torch.equal(indices.T.cpu(), ref.indices)
    assert torch.equal(values.T.cpu().view(torch.int16), ref.values.view(torch.int16))


@pytest.mark.parametrize("width", [511, 513])
def test_torch_sort_stable_dispatches_bf16_rows(width):
    # The two widths exercise both row kernels through the same ATen overload.
    host = (torch.arange(4 * width).reshape(4, width) % 23).to(torch.bfloat16)
    reference = torch.sort(host, dim=-1, stable=True, descending=True)
    device_input = host.to(flag_gems.device).T

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["sort_stable"])
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as trace:
            values, indices = torch.sort(
                device_input, dim=0, stable=True, descending=True
            )
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert any(
        event.key == "flag_gems_tle::stable_rows" for event in trace.key_averages()
    )
    assert torch.equal(indices.T.cpu(), reference.indices)
    assert torch.equal(
        values.T.cpu().view(torch.int16), reference.values.view(torch.int16)
    )
