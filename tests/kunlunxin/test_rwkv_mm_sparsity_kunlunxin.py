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
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin RWKV reduction"
)


@pytest.mark.rwkv_mm_sparsity
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("n, width", [(16384, 4096), (257, 513)])
def test_rwkv_mm_sparsity_relu(n, width, dtype):
    # Exercise ordinary ReLU inputs without imposing a 90% sparsity threshold.
    k = torch.randn(n, dtype=dtype, device=flag_gems.device).relu()
    v = torch.randn((n, width), dtype=dtype, device=flag_gems.device)
    actual = flag_gems.rwkv_mm_sparsity(k, v)
    # XPU matmul exhibits the same FP32 bias as the original dot kernel.
    ref_k = utils.to_reference(k).cpu().double()
    ref_v = utils.to_reference(v).cpu().double()
    utils.gems_assert_close(actual, ref_k @ ref_v, dtype)
