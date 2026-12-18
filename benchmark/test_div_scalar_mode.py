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


def _div_scalar_mode_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    scalar = -2.5 if dtype in consts.FLOAT_DTYPES else -3
    yield inp, scalar


def _div_mode_dtypes(rounding_mode):
    return [torch.float32] if rounding_mode == "trunc" else consts.FLOAT_DTYPES


@pytest.mark.div_scalar_mode
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
def test_div_scalar_mode(rounding_mode):
    bench = base.GenericBenchmark(
        op_name="div_scalar_mode",
        input_fn=_div_scalar_mode_input_fn,
        torch_op=lambda a, b: torch.div(a, b, rounding_mode=rounding_mode),
        dtypes=_div_mode_dtypes(rounding_mode),
        gems_op=flag_gems.div_scalar_mode,
    )
    bench.run()


@pytest.mark.div_scalar_mode_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("rounding_mode", [None, "trunc", "floor"])
def test_div_scalar_mode_inplace(rounding_mode):
    bench = base.GenericBenchmark(
        op_name="div_scalar_mode_",
        input_fn=_div_scalar_mode_input_fn,
        torch_op=lambda a, b: a.div_(b, rounding_mode=rounding_mode),
        dtypes=_div_mode_dtypes(rounding_mode),
        is_inplace=True,
        gems_op=flag_gems.div_scalar_mode_,
    )
    bench.run()
