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

from . import base, consts


@pytest.mark.special_airy_ai
def test_special_airy_ai():
    bench = base.UnaryPointwiseBenchmark(
        op_name="special_airy_ai",
        torch_op=torch.special.airy_ai,
        # torch.special.airy_ai only supports float32 on CUDA
        dtypes=[torch.float32],
    )
    bench.run()


@pytest.mark.special_airy_ai_out
def test_special_airy_ai_out():
    bench = base.UnaryPointwiseOutBenchmark(
        op_name="special_airy_ai_out",
        torch_op=torch.special.airy_ai,
        # torch.special.airy_ai only supports float32 on CUDA
        dtypes=[torch.float32],
    )
    bench.run()


@pytest.mark.special_airy_ai_backward
def test_special_airy_ai_backward():
    bench = base.UnaryPointwiseBenchmark(
        op_name="special_airy_ai_backward",
        torch_op=torch.special.airy_ai,
        gems_op=flag_gems.special_airy_ai,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
