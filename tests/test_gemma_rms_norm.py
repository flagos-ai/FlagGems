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

from . import accuracy_utils as utils


def _reference(x, weight, eps=1e-5):
    z = x.cpu().double()
    rrms = torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
    return (z * rrms * (1.0 + weight.cpu().double())).to(x.dtype)


@pytest.mark.gemma_rms_norm
def test_gemma_rms_norm_large_fp32():
    torch.manual_seed(0)
    x = torch.randn(32, 256, device=flag_gems.device, dtype=torch.float32) * 1e20
    weight = torch.zeros(256, device=flag_gems.device, dtype=torch.float32)
    ref = _reference(x, weight)
    res = flag_gems.gemma_rms_norm(x, weight)
    utils.gems_assert_close(res, ref, torch.float32)


@pytest.mark.gemma_rms_norm
def test_gemma_rms_norm_fp32():
    torch.manual_seed(0)
    x = torch.randn(32, 256, device=flag_gems.device, dtype=torch.float32)
    weight = torch.randn(256, device=flag_gems.device, dtype=torch.float32)
    ref = _reference(x, weight)
    res = flag_gems.gemma_rms_norm(x, weight)
    utils.gems_assert_close(res, ref, torch.float32)
