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

from . import base
from .test_div_mode import _div_mode_dtypes, _div_mode_input_fn_factory


@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
@pytest.mark.parametrize(
    "inplace",
    [
        pytest.param(False, marks=pytest.mark.div_tensor_mode),
        pytest.param(True, marks=pytest.mark.div_tensor_mode_),
    ],
)
def test_div_tensor_mode(rounding_mode, inplace):
    input_fn = _div_mode_input_fn_factory(rounding_mode)
    op = flag_gems.div_tensor_mode_ if inplace else flag_gems.div_tensor_mode
    base.GenericBenchmark(
        op_name=op.__name__,
        input_fn=input_fn,
        torch_op=(torch.ops.aten.div_ if inplace else torch.ops.aten.div).Tensor_mode,
        gems_op=op,
        dtypes=_div_mode_dtypes(rounding_mode),
        is_inplace=inplace,
    ).run()
