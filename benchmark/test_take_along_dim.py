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


def _take_along_dim_input_fn(shape, cur_dtype, device):
    inp = utils.generate_tensor_input(shape, cur_dtype, device)
    dim = inp.ndim - 1
    index = torch.randint(0, inp.shape[dim], inp.shape, device=device)
    yield inp, index, dim


def _take_along_dim_out_input_fn(shape, cur_dtype, device):
    inp = utils.generate_tensor_input(shape, cur_dtype, device)
    dim = inp.ndim - 1
    index = torch.randint(0, inp.shape[dim], inp.shape, device=device)
    out = torch.empty(index.shape, dtype=cur_dtype, device=device)
    yield inp, index, dim, {"out": out}


@pytest.mark.take_along_dim
def test_take_along_dim():
    bench = base.GenericBenchmark(
        op_name="take_along_dim",
        input_fn=_take_along_dim_input_fn,
        torch_op=torch.take_along_dim,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.take_along_dim_out
def test_take_along_dim_out():
    bench = base.GenericBenchmark(
        op_name="take_along_dim_out",
        input_fn=_take_along_dim_out_input_fn,
        torch_op=torch.take_along_dim,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


def take_backward_input_fn(shape, dtype, device):
    inp = torch.randn(shape, dtype=dtype, device=device)
    idx = torch.randint(0, shape[-1] if len(shape) else 1, shape, device=device)
    yield inp, idx


@pytest.mark.take_backward
def test_take_backward():
    bench = base.GenericBenchmark(
        input_fn=take_backward_input_fn,
        op_name="take_backward",
        torch_op=torch.take,
        gems_op=flag_gems.take,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
