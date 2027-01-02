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

import pytest
import torch
import triton

import flag_gems


@pytest.mark.copy_
def test_hopper_plane_copy(caplog):
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.major != 9
        or props.multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    from flag_gems.runtime.backend._nvidia.hopper.ops.copy_ import try_plane_copy_ as fn

    d = flag_gems.device
    plane = torch.randn(1, 1, 1025, 1024, device=d, dtype=torch.float32)
    plane[0, 0, 0, :4] = plane.new_tensor([0.0, -0.0, float("nan"), float("inf")])
    src = plane.expand(1, 8, -1, -1)
    expected = src.cpu().bool()
    dst = torch.empty_like(src, dtype=torch.bool)
    assert fn(torch.empty_like(dst), src) is not None
    version = dst._version
    assert flag_gems.copy_(dst, src) is dst
    assert dst._version == version + 1
    assert torch.equal(dst.cpu(), expected)
    other = torch.empty_like(dst)
    before = other._version
    caplog.clear()
    with caplog.at_level("DEBUG"):
        assert other.copy_(src) is other
    if os.getenv("FLAGGEMS_REPRO_MODE") == "flag_gems_dispatch":
        assert "GEMS_NVIDIA_HOPPER COPY_" in caplog.messages
    assert other._version == before + 1
    assert torch.equal(other.cpu(), expected)
    assert fn(dst[:, :, :, :-1], src[:, :, :, :-1]) is None
    raw = torch.empty(dst.numel(), device=d, dtype=torch.uint8)
    alias = (
        raw[: 1025 * 1024 * 4].view(torch.float32).view(1, 1, 1025, 1024).expand_as(src)
    )
    assert fn(raw.view(torch.bool).view_as(dst), alias) is None
    if triton.__version__ == "3.6.0":
        src = torch.randn((1, 1, 2049, 2049), device=d).expand(1, 10, -1, -1)
        dst = torch.empty(src.shape, device=d, dtype=torch.bool)
        ver = dst._version
        assert flag_gems.copy_(dst, src) is dst and dst._version == ver + 1
        assert torch.equal(dst.cpu(), src.cpu().bool())
        assert fn(dst[:, :9], src[:, :9]) is None
