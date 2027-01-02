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

from . import base, consts, utils


def _aminmax_out_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    min_out = torch.empty((), dtype=dtype, device=device)
    max_out = torch.empty((), dtype=dtype, device=device)
    yield inp, {"min": min_out, "max": max_out}
    if len(shape) > 1:
        min_dim = torch.empty(shape[:-1], dtype=dtype, device=device)
        max_dim = torch.empty(shape[:-1], dtype=dtype, device=device)
        yield inp, {"dim": -1, "min": min_dim, "max": max_dim}


class AminmaxOutBenchmark(base.UnaryReductionBenchmark):
    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            yield from _aminmax_out_input_fn(shape, cur_dtype, self.device)


@pytest.mark.aminmax_out
def test_aminmax_out():
    bench = AminmaxOutBenchmark(
        op_name="aminmax_out",
        torch_op=torch.ops.aten.aminmax.out,
        dtypes=consts.FLOAT_DTYPES,
        gems_op=flag_gems.aminmax_out,
    )
    bench.run()
