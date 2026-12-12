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


@pytest.mark.argmax
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_argmax():
    bench = base.UnaryReductionBenchmark(
        op_name="argmax", torch_op=torch.argmax, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


class WideLastDimArgmaxBenchmark(base.UnaryReductionBenchmark):
    def get_input_iter(self, cur_dtype):
        for rows in (1, 4, 16, 32):
            for width in (128000, 131072, 151936, 262144):
                yield torch.randn(
                    (rows, width), dtype=cur_dtype, device=self.device
                ), -1


@pytest.mark.argmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 wide argmax backend",
)
def test_argmax_wide_last_dim():
    WideLastDimArgmaxBenchmark(
        op_name="argmax",
        torch_op=torch.argmax,
        dtypes=[torch.float16, torch.bfloat16, torch.float32],
    ).run()
