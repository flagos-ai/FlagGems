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

import pytest
import torch
import triton

import flag_gems

from . import base, consts

MUL_SHAPES = [
    ((64, 64), (64, 64)),
    ((2048, 2048), (2048, 2048)),
    ((4096, 4096), (4096, 4096)),
    ((64, 512, 512), (64, 512, 512)),
    ((1024, 1024, 1024), (1024, 1024, 1024)),
    ((128, 1), (128, 2048)),
    ((8192, 1), (1, 18)),
    ((18,), ()),
    ((512, 2048), ()),
]


class MulBenchmark(base.BinaryPointwiseBenchmark):
    DEFAULT_SHAPE_DESC = "shape"

    def set_shapes(self, shape_file_path=None):
        self.shapes = MUL_SHAPES

    def get_input_iter(self, dtype):
        for index, (lhs_shape, rhs_shape) in enumerate(self.shapes):
            lhs = base.generate_tensor_input(lhs_shape, dtype, self.device)
            rhs = (
                base.generate_tensor_input(rhs_shape, dtype, self.device)
                if rhs_shape
                else 0.5
            )
            yield lhs, rhs
            if index == 0:
                # A single shared-output case covers the common fallback kernel.
                rhs = torch.ones_like(lhs)
                yield lhs, rhs, {"out": lhs}

    def get_tflops(self, op, *args, **kwargs):
        rhs_shape = args[1].shape if isinstance(args[1], torch.Tensor) else ()
        return math.prod(torch.broadcast_shapes(args[0].shape, rhs_shape))


# TODO(0x45f): Fix OOM when dtypes includes COMPLEX_DTYPES is included (Issue #2693).
@pytest.mark.mul
def test_mul():
    bench = MulBenchmark(
        op_name="mul",
        torch_op=torch.mul,
        dtypes=consts.FLOAT_DTYPES,
        # dtypes=attrs.FLOAT_DTYPES + attrs.COMPLEX_DTYPES,
    )
    bench.set_gems(flag_gems.mul)
    bench.run()


@pytest.mark.mul_
def test_mul_inplace():
    bench = base.BinaryPointwiseBenchmark(
        op_name="mul_",
        torch_op=lambda a, b: a.mul_(b),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()


@pytest.mark.mul_backward
@pytest.mark.skipif(
    (flag_gems.vendor_name != "nvidia" or flag_gems.device != "cuda")
    and flag_gems.vendor_name != "enflame",
    reason="mul_backward is an NVIDIA general-operator implementation",
)
def test_mul_backward():
    bench = base.BinaryPointwiseBenchmark(
        op_name="mul_backward",
        torch_op=torch.mul,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.set_gems(flag_gems.mul)
    bench.run()


@pytest.mark.mul
@pytest.mark.parametrize("training", [False, True])
def test_hopper_head_mul(training):
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.major != 9
        or props.multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    if training and triton.__version__ != "3.6.0":
        pytest.skip("training specialization requires Triton 3.6")

    class HeadMul(base.Benchmark):
        def get_input_iter(self, dtype):
            def rnd(*shape):
                return torch.randn(*shape, device=self.device, dtype=dtype)

            if training:
                yield rnd(14336, 16, 64).requires_grad_(), rnd(
                    14336, 1, 64
                ).requires_grad_()
            else:
                yield rnd(2049, 8, 128), rnd(2049, 1, 128)
                if triton.__version__ == "3.6.0":
                    yield rnd(16, 14336, 64).transpose(0, 1), rnd(14336, 1, 64)

    if training:
        grad = torch.randn(14336, 16, 64, device=flag_gems.device)

    def step(fn):
        if not training:
            return fn

        def run(a, b):
            with torch.enable_grad():
                return torch.autograd.grad(fn(a, b), (a, b), grad)

        return run

    HeadMul(
        op_name="mul",
        torch_op=step(torch.mul),
        gems_op=step(flag_gems.mul),
        dtypes=[torch.float32],
    ).run()


class MulOutCastBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1024,), (65536,), (1048576,)]


def _mul_cast_inputs(shape, dtype, device):
    left = base.generate_tensor_input(shape, dtype, device)
    right = base.generate_tensor_input(shape, dtype, device)
    output = torch.empty(shape, dtype=torch.float32, device=device)
    yield left, right, {"out": output}


@pytest.mark.mul
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend out dtype cast")
def test_mul_out_cast():
    bench = MulOutCastBenchmark(
        op_name="mul",
        input_fn=_mul_cast_inputs,
        torch_op=torch.mul,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(flag_gems.mul)
    bench.run()
