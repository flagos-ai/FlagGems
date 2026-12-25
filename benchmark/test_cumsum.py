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


def bench_dtypes():
    """Dtypes exercised by the cumsum benchmark.

    The native baseline leg calls ``torch.cumsum`` on the device. On the enflame
    backend that aten call asserts at op_aten_cumsum.cc:144 for int16 (the
    output dtype must match the input dtype) and aborts the process, which would
    take down the whole benchmark run, so int16 is excluded on enflame only.
    """
    dtypes = consts.FLOAT_DTYPES + consts.INT_DTYPES
    if flag_gems.vendor_name == "enflame":
        dtypes = [dtype for dtype in dtypes if dtype != torch.int16]
    return dtypes


def input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    yield inp, 1


def cumsum_out_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    out = torch.empty_like(inp)
    yield inp, -1, {"out": out}


@pytest.mark.cumsum
def test_cumsum():
    bench = base.GenericBenchmark2DOnly(
        input_fn=input_fn,
        op_name="cumsum",
        torch_op=torch.cumsum,
        dtypes=bench_dtypes(),
    )

    bench.run()


@pytest.mark.cumsum_out
def test_cumsum_out():
    bench = base.GenericBenchmark2DOnly(
        input_fn=cumsum_out_input_fn,
        op_name="cumsum_out",
        torch_op=torch.cumsum,
        dtypes=consts.FLOAT_DTYPES,
    )

    bench.run()
