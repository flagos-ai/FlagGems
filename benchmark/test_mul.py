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


def _hopper_head_mul_inputs(d):
    def rnd(*shape):
        return torch.randn(shape, device=d, dtype=torch.float32)

    return (rnd(2049, 8, 128), rnd(2049, 1, 128))


@pytest.mark.mul
def test_hopper_head_mul():
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_properties(0).major != 9
        or torch.cuda.get_device_properties(0).multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    from flag_gems.runtime.backend._nvidia.hopper.ops.mul import try_head_mul as fn

    from .base import Benchmark

    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        d = flag_gems.device
        args = _hopper_head_mul_inputs(d)

        if fn(*args) is None:
            pytest.skip("unsupported specialization")

        class Target(Benchmark):
            def get_input_iter(self, dtype):
                yield args
                if triton.__version__ == "3.6.0":
                    x = torch.randn((16, 14336, 64), device=d, dtype=dtype).transpose(
                        0, 1
                    )
                    w = torch.randn((14336, 1, 64), device=d, dtype=dtype)
                    yield x, w

        bench = Target(
            op_name="mul", torch_op=torch.mul, dtypes=[torch.float32], is_inplace=False
        )
        bench.set_gems(flag_gems.mul)
        bench.run()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


@pytest.mark.mul
def test_train_heads():
    from .base import Benchmark

    if (
        flag_gems.vendor_name != "nvidia"
        or triton.__version__ != "3.6.0"
        or torch.cuda.get_device_properties(0).multi_processor_count != 132
    ):
        pytest.skip("H100 3.6 only")
    device = flag_gems.device

    def rnd(*shape):
        return torch.randn(shape, device=device, requires_grad=True)

    x, w = rnd(14336, 16, 64), rnd(14336, 1, 64)
    g = torch.randn_like(x)

    def step(fn):
        def run(a, b):
            with torch.enable_grad():
                return torch.autograd.grad(fn(a, b), (a, b), g)

        return run

    class Train(Benchmark):
        def get_input_iter(self, dtype):
            yield x, w

    bench = Train(
        op_name="mul",
        torch_op=step(torch.mul),
        dtypes=[torch.float32],
        is_inplace=False,
    )
    bench.set_gems(step(flag_gems.mul))
    bench.run()
