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
from .slow_conv_backward import make_gems_callback, make_input_fn, native_callback

CASES = [
    ((1, 2, 5, 5, 5), (2, 3, 3, 3, 3), (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1)),
    ((1, 2, 5, 5, 5), (2, 3, 3, 3, 3), (3, 3, 3), (2, 2, 2), (1, 1, 1), (1, 1, 1)),
]


class SlowConvTranspose3DBackwardBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = CASES
        self.shape_desc = "input_shape, weight_shape, kernel, stride, padding, dilation"

    def _measure_input(self, input, case_id=None, dtype=None):
        if flag_gems.vendor_name == "enflame":
            base.Config.skip_native = True
            base.Config.native_baseline_skip_reason = (
                "enflame topsaten has no transposed conv backward kernel "
                "(TOPSATEN_STATUS_NOT_SUPPORT); the native autograd baseline "
                "aborts (SIGABRT) and cannot be timed"
            )
        return super()._measure_input(input, case_id=case_id, dtype=dtype)


@pytest.mark.slow_conv_transpose3d_backward
def test_slow_conv_transpose3d_backward():
    bench = SlowConvTranspose3DBackwardBenchmark(
        op_name="slow_conv_transpose3d_backward",
        input_fn=make_input_fn(torch.ops.aten.slow_conv_transpose3d, CASES),
        torch_op=native_callback,
        gems_op=make_gems_callback(flag_gems.slow_conv_transpose3d_backward),
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
