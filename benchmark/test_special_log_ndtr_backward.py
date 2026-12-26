# Copyright 2026, The FlagOS Contributors.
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

from . import base


class SpecialLogNdtrBackwardBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            x = torch.empty(shape, device=flag_gems.device, dtype=dtype)
            yield (x.uniform_(-6.0, 6.0),)


@pytest.mark.special_log_ndtr_backward
@pytest.mark.skipif(
    not getattr(flag_gems.special_log_ndtr, "attaches_autograd", False),
    reason="The benchmark in #12933 measures the generic backward, unavailable with this override",
)
def test_special_log_ndtr_backward():
    bench = SpecialLogNdtrBackwardBenchmark(
        op_name="special_log_ndtr_backward",
        torch_op=torch.special.log_ndtr,
        gems_op=flag_gems.special_log_ndtr,
        # The generic log_ndtr forward supports only FP32.
        dtypes=[torch.float32],
        is_backward=True,
    )
    bench.run()
