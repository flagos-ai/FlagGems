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

_GENERIC_RECIPROCAL = pytest.mark.skipif(
    flag_gems.vendor_name in ("cambricon", "enflame", "kunlunxin", "tsingmicro"),
    reason=(
        "these backends register a reciprocal that takes real values only; the "
        "native reciprocal of a complex tensor was not tried on Enflame either "
        "(aten::neg of a complex tensor aborts the process there, "
        "tests/test_detach_copy.py)"
    ),
)
_COMPLEX_SUPPORTED = pytest.mark.skipif(
    not flag_gems.runtime.device.support_complex,
    reason="Complex tensors are not supported on this backend",
)


@pytest.mark.reciprocal
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_reciprocal():
    bench = base.UnaryPointwiseBenchmark(
        op_name="reciprocal", torch_op=torch.reciprocal, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


@_GENERIC_RECIPROCAL
@_COMPLEX_SUPPORTED
@pytest.mark.reciprocal
def test_reciprocal_complex():
    bench = base.UnaryPointwiseBenchmark(
        op_name="reciprocal_complex",
        torch_op=torch.reciprocal,
        dtypes=consts.COMPLEX_DTYPES,
    )
    bench.run()


@pytest.mark.reciprocal_backward
def test_reciprocal_backward():
    bench = base.UnaryPointwiseBenchmark(
        op_name="reciprocal_backward",
        torch_op=torch.reciprocal,
        gems_op=flag_gems.reciprocal,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()


class ReciprocalComplexBackwardBenchmark(base.UnaryPointwiseBenchmark):
    def unpack_to_args_kwargs(self, input_tuple):
        # The base class marks floating point inputs only: a complex one needs it too.
        args, kwargs = super().unpack_to_args_kwargs(input_tuple)
        for arg in args:
            if torch.is_tensor(arg) and arg.is_complex():
                arg.requires_grad_(True)
        return args, kwargs


@_GENERIC_RECIPROCAL
@_COMPLEX_SUPPORTED
@pytest.mark.reciprocal_backward
def test_reciprocal_complex_backward():
    bench = ReciprocalComplexBackwardBenchmark(
        op_name="reciprocal_complex_backward",
        torch_op=torch.reciprocal,
        gems_op=flag_gems.reciprocal,
        dtypes=consts.COMPLEX_DTYPES,
        is_backward=True,
    )
    bench.run()


@pytest.mark.reciprocal_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_reciprocal_inplace():
    bench = base.UnaryPointwiseBenchmark(
        op_name="reciprocal_",
        torch_op=torch.reciprocal_,
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()
