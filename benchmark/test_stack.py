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

import math
from typing import Generator

import pytest
import torch

import flag_gems

from . import base, consts, utils


class StackBenchmark(base.Benchmark):
    # stack creates 3 inputs + 1 output (4x one input's memory). Cap to avoid OOM.
    MAX_ELEMENTS = 2**29

    def __init__(self, *args, input_fn, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_fn = input_fn

    def init_user_config(self):
        super().init_user_config()
        self.shapes = [s for s in self.shapes if math.prod(s) <= self.MAX_ELEMENTS]

    def get_input_iter(self, dtype) -> Generator:
        for shape in self.shapes:
            yield from self.input_fn(shape, dtype, self.device)

    def set_more_shapes(self):
        more_shapes_2d = [(1024, 2**i) for i in range(1, 11, 4)]
        more_shapes_3d = [(64, 64, 2**i) for i in range(0, 8, 4)]
        return more_shapes_2d + more_shapes_3d


def _input_fn(shape, dtype, device):
    inp1 = utils.generate_tensor_input(shape, dtype, device)
    inp2 = utils.generate_tensor_input(shape, dtype, device)
    inp3 = utils.generate_tensor_input(shape, dtype, device)
    yield [inp1, inp2, inp3], {"dim": 0},

    if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
        yield [inp1, inp2, inp3], {"dim": -1},


@pytest.mark.stack
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_stack():
    bench = StackBenchmark(
        op_name="stack",
        input_fn=_input_fn,
        torch_op=torch.stack,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


class PrivateStackBenchmark(StackBenchmark):
    def get_case_iter(self, cur_dtype):
        dims = (
            (0, -1)
            if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            else (0,)
        )
        ordinal = 0
        for shape in self.shapes:
            for dim in dims:
                yield self._case_from_plan(
                    cur_dtype,
                    ordinal,
                    base.BenchmarkCasePlan(
                        shape={"inputs": [shape, shape, shape]},
                        params={"dim": dim},
                        builder_args=(shape, dim),
                    ),
                )
                ordinal += 1

    def build_inputs(self, case):
        shape, dim = case.builder_args[0].builder_args
        for inputs in self.input_fn(shape, case.dtype, self.device):
            if inputs[1]["dim"] == dim:
                return inputs
        raise RuntimeError("Private stack case has no matching original input recipe")


@pytest.mark.underscore_stack
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test__stack():
    bench = PrivateStackBenchmark(
        op_name="_stack",
        input_fn=_input_fn,
        torch_op=torch._stack,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


def stack_backward_input_fn(shape, dtype, device):
    # unpack_to_args_kwargs() only toggles requires_grad on top-level tensor
    # arguments; tensors nested inside the list stay leaf-less, leaving the
    # autograd.grad() timing below with an empty inputs list. Yield the three
    # tensors as flat positional args with requires_grad set here; the ops
    # below reassemble them.
    yield (
        torch.randn(shape, dtype=dtype, device=device).requires_grad_(),
        torch.randn(shape, dtype=dtype, device=device).requires_grad_(),
        torch.randn(shape, dtype=dtype, device=device).requires_grad_(),
        0,
    )


@pytest.mark.stack_backward
def test_stack_backward():
    bench = base.GenericBenchmark(
        input_fn=stack_backward_input_fn,
        op_name="stack_backward",
        torch_op=lambda t1, t2, t3, dim: torch.stack((t1, t2, t3), dim),
        gems_op=lambda t1, t2, t3, dim: flag_gems.stack((t1, t2, t3), dim),
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    # stack backward returns a select() view into grad_output on both the
    # ATen and FlagGems paths: the profiled autograd.grad() call launches no
    # device kernel, so --kernel-check has nothing to observe.
    bench.kernel_check_exempt = True
    bench.run()


class MetaXTransposedStackBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "count, rows, columns"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 1500, 1280),
            (2, 1500, 1280),
            (4, 1500, 1280),
            (2, 1280, 1500),
            (5, 513, 769),
        ]

    def get_input_iter(self, dtype):
        for count, rows, cols in self.shapes:
            matrices = [
                torch.randn(cols, rows, device=self.device, dtype=dtype).t()
                for _ in range(count)
            ]
            yield matrices, 0

    def record_shapes(self, matrices, dim):
        return len(matrices), *matrices[0].shape


@pytest.mark.stack
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX transposed stack")
def test_metax_transposed_stack():
    MetaXTransposedStackBenchmark(
        op_name="stack",
        torch_op=torch.stack,
        gems_op=flag_gems.stack,
        dtypes=[torch.float16],
    ).run()
