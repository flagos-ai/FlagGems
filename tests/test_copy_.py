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


def _hopper_plane_copy_inputs(d):
    def rnd(*shape):
        return torch.randn(shape, device=d, dtype=torch.float32)

    a = rnd(1, 1, 1025, 1024)
    a[0, 0, 0, :4] = torch.tensor([0.0, -0.0, float("nan"), float("inf")], device=d)
    return (
        torch.empty(1, 8, 1025, 1024, dtype=torch.bool, device=d),
        a.expand(1, 8, -1, -1),
    )


@pytest.mark.copy_
def test_hopper_plane_copy(caplog):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_properties(0).major != 9
        or torch.cuda.get_device_properties(0).multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    from flag_gems.runtime.backend._nvidia.hopper.ops.copy_ import try_plane_copy_ as fn

    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        d = flag_gems.device
        args = _hopper_plane_copy_inputs(d)
        dst, src = args
        version = dst._version
        assert flag_gems.copy_(dst, src) is dst
        assert dst._version == version + 1
        assert torch.equal(dst.cpu(), src.cpu().bool())
        other = torch.empty_like(dst)
        before = other._version
        caplog.clear()
        with caplog.at_level("DEBUG"):
            assert other.copy_(src) is other
        if os.getenv("FLAGGEMS_REPRO_MODE") == "flag_gems_dispatch":
            assert "GEMS_NVIDIA_HOPPER COPY_" in caplog.messages
        assert other._version == before + 1
        assert torch.equal(other.cpu(), src.cpu().bool())
        assert torch.equal(dst.cpu(), src.cpu().bool())
        assert fn(dst[:, :, :, :-1], src[:, :, :, :-1]) is None
        raw = torch.empty(dst.numel(), device=d, dtype=torch.uint8)
        alias = (
            raw[: 1025 * 1024 * 4]
            .view(torch.float32)
            .view(1, 1, 1025, 1024)
            .expand_as(src)
        )
        assert fn(raw.view(torch.bool).view_as(dst), alias) is None
        if triton.__version__ == "3.6.0":
            src = torch.randn((1, 1, 2049, 2049), device=d).expand(1, 10, -1, -1)
            dst = torch.empty(src.shape, device=d, dtype=torch.bool)
            ver = dst._version
            assert flag_gems.copy_(dst, src) is dst and dst._version == ver + 1
            assert torch.equal(dst.cpu(), src.cpu().bool())
            assert fn(dst[:, :9], src[:, :9]) is None
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
