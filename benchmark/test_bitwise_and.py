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


@pytest.mark.bitwise_and
@pytest.mark.bitwise_and_tensor
def test_bitwise_and():
    bench = base.BinaryPointwiseBenchmark(
        op_name="bitwise_and_tensor",
        torch_op=torch.bitwise_and,
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
    )
    bench.run()


@pytest.mark.bitwise_and_
@pytest.mark.bitwise_and_tensor_
def test_bitwise_and_inplace():
    bench = base.BinaryPointwiseBenchmark(
        op_name="bitwise_and_tensor_",
        torch_op=lambda a, b: a.bitwise_and_(b),
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
        is_inplace=True,
    )
    bench.run()


def _scalar_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    yield inp, 0x3F


@pytest.mark.bitwise_and
@pytest.mark.bitwise_and_scalar
def test_bitwise_and_scalar():
    bench = base.GenericBenchmark(
        input_fn=_scalar_input_fn,
        op_name="bitwise_and_scalar",
        torch_op=torch.bitwise_and,
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
    )
    bench.run()


def bitwise_and_scalar_input_fn(shape, cur_dtype, device):
    inp1 = base.generate_tensor_input(shape, cur_dtype, device)
    if cur_dtype == torch.bool:
        inp2 = True
    else:
        inp2 = 0x00FF
    yield inp1, inp2


def _inplace_scalar_case_fn(shape, cur_dtype):
    scalar = True if cur_dtype == torch.bool else 0x00FF
    yield base.BenchmarkCasePlan(
        shape={"input": list(shape)},
        params={"scalar": scalar},
        builder_args=(shape,),
    )


def _build_inplace_scalar_inputs(plan, cur_dtype, device):
    return next(bitwise_and_scalar_input_fn(plan.builder_args[0], cur_dtype, device))


@pytest.mark.bitwise_and_
@pytest.mark.bitwise_and_scalar_
def test_bitwise_and_scalar_():
    bench = base.GenericBenchmark(
        op_name="bitwise_and_scalar_",
        torch_op=lambda a, b: a.bitwise_and_(b),
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
        case_fn=_inplace_scalar_case_fn,
        build_inputs_fn=_build_inplace_scalar_inputs,
        is_inplace=True,
    )
    bench.run()


def scalar_tensor_input_fn(shape, cur_dtype, device):
    scalar = 0x96 if cur_dtype != torch.bool else True
    inp = base.generate_tensor_input(shape, cur_dtype, device)
    yield scalar, inp


def _substituted_bitwise_and_scalar_tensor(scalar, tensor):
    """Native baseline for vendors without a ``Scalar_Tensor`` kernel.

    kunlunxin XPU (torch_xmlir) does not implement
    ``aten::bitwise_and.Scalar_Tensor`` (scalar first): it raises
    ``Check options.device().type() == XPUDeviceType failed, left operand=cpu``,
    so the native side of this benchmark would have no device kernel at all.
    ``aten::bitwise_and.Tensor_Scalar`` (scalar last) is implemented and
    launches a device kernel computing the same values, because bitwise *and*
    is commutative; time that instead.
    """
    return torch.bitwise_and(tensor, scalar)


@pytest.mark.bitwise_and
@pytest.mark.bitwise_and_scalar_tensor
def test_bitwise_and_scalar_tensor():
    if flag_gems.vendor_name == "kunlunxin":
        torch_op = _substituted_bitwise_and_scalar_tensor
    else:
        torch_op = torch.bitwise_and
    bench = base.GenericBenchmark(
        op_name="bitwise_and_scalar_tensor",
        torch_op=torch_op,
        input_fn=scalar_tensor_input_fn,
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
    )
    if flag_gems.vendor_name == "kunlunxin":
        # Without this the candidate would be the substituted baseline itself
        # (there is no native op to dispatch to inside ``use_gems``).
        bench.set_gems(flag_gems.bitwise_and_scalar_tensor)
    bench.run()


@pytest.mark.and_tensor
def test_and_tensor():
    bench = base.BinaryPointwiseBenchmark(
        op_name="and_tensor",
        torch_op=torch.bitwise_and,
        gems_op=flag_gems.and_tensor,
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
    )
    bench.run()


def _and_scalar_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    scalar = True if dtype == torch.bool else 0x00FF
    yield inp, scalar


@pytest.mark.and_scalar
def test_and_scalar():
    bench = base.GenericBenchmark(
        input_fn=_and_scalar_input_fn,
        op_name="and_scalar",
        torch_op=torch.bitwise_and,
        gems_op=flag_gems.and_scalar,
        dtypes=consts.INT_DTYPES + consts.BOOL_DTYPES,
    )
    bench.run()
