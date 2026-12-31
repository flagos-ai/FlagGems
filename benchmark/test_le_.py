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

from . import base, consts, utils


def _input_fn_scalar(shape, cur_dtype, device):
    inp = utils.generate_tensor_input(shape, cur_dtype, device)
    yield inp, 0


class LeScalarInplaceBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return super().set_more_shapes() + [
            (256, 256),
            (1024, 1024),
            (1000003,),
        ]


@pytest.mark.le_
def test_le_():
    bench = base.BinaryPointwiseBenchmark(
        op_name="le_",
        torch_op=lambda a, b: torch.ops.aten.le_.Tensor(a, b),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()


@pytest.mark.le_scalar_
def test_le_scalar_():
    bench = LeScalarInplaceBenchmark(
        op_name="le_scalar_",
        input_fn=_input_fn_scalar,
        torch_op=lambda a, b: torch.ops.aten.le_.Scalar(a, b),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()
