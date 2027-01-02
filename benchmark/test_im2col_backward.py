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

from . import base, consts
from .test_im2col import Im2colBenchmark


class Im2colBackwardBenchmark(Im2colBenchmark):
    def __init__(self, op_name, torch_op, dtypes):
        base.Benchmark.__init__(
            self,
            op_name=op_name,
            torch_op=torch_op,
            dtypes=dtypes,
            is_backward=True,
        )


@pytest.mark.im2col_backward
def test_im2col_backward():
    bench = Im2colBackwardBenchmark(
        op_name="im2col",
        torch_op=torch.ops.aten.im2col,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
