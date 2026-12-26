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

from flag_gems.ops.gemma_rms_norm import gemma_rms_norm_kernel

from . import accuracy_utils as utils


def _launch(x, weight, eps=1e-5):
    m, n = x.shape
    y = torch.empty_like(x)
    inv_rms = torch.empty(m, device=x.device, dtype=torch.float32)
    gemma_rms_norm_kernel[(m,)](
        y,
        inv_rms,
        x,
        weight,
        x.stride(0),
        x.stride(1),
        x.stride(0),
        x.stride(1),
        n,
        eps,
        BLOCK_SIZE=n,
    )
    return y, inv_rms


def _reference(x, weight, eps=1e-5):
    z = x.double()
    rrms = torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
    return (z * rrms * (1.0 + weight.double())).to(x.dtype), rrms.squeeze(-1).float()


@pytest.mark.gemma_rms_norm
def test_gemma_rms_norm_large_fp32():
    torch.manual_seed(0)
    x = torch.randn(32, 256, device="cuda", dtype=torch.float32) * 1e20
    weight = torch.zeros(256, device="cuda", dtype=torch.float32)
    y, inv_rms = _launch(x, weight)
    ref, ref_inv = _reference(x, weight)
    utils.gems_assert_close(y, ref, torch.float32)
    utils.gems_assert_close(inv_rms, ref_inv, torch.float32)


@pytest.mark.gemma_rms_norm
def test_gemma_rms_norm_fp32():
    torch.manual_seed(0)
    x = torch.randn(32, 256, device="cuda", dtype=torch.float32)
    weight = torch.randn(256, device="cuda", dtype=torch.float32)
    y, inv_rms = _launch(x, weight)
    ref, ref_inv = _reference(x, weight)
    utils.gems_assert_close(y, ref, torch.float32)
    utils.gems_assert_close(inv_rms, ref_inv, torch.float32)
