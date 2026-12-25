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

import flag_gems

from . import base, consts

# Shapes cover small to large NCHW combinations typical for unpooling benchmarks
MAX_UNPOOL2D_SHAPES = [
    (1, 1, 8, 8),
    (1, 1, 16, 16),
    (2, 3, 16, 16),
    (4, 8, 32, 32),
    (1, 16, 32, 32),
]


class MaxUnpool2dBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = MAX_UNPOOL2D_SHAPES

    def set_more_shapes(self):
        return None

    def set_dtypes(self, user_desired_dtypes):
        if user_desired_dtypes:
            selected = [d for d in self.dtypes if d in user_desired_dtypes]
            if not selected:
                pytest.skip("dtype not selected")
            return super().set_dtypes(selected)
        return super().set_dtypes(user_desired_dtypes)

    def _kernel_check_subject(self):
        if base.Config.skip_native:
            return self.gems_op, "candidate"
        return super()._kernel_check_subject()

    def record_shapes(self, *args, **kwargs):
        detail = super().record_shapes(*args, **kwargs)
        # optest keys max_unpool2d by the pre-pool / output NCHW shape.
        if not self.is_backward and base.Config.base_data and len(args) == 3:
            pooled, _, output_size = args
            key = str(
                [pooled.shape[0], pooled.shape[1], output_size[0], output_size[1]]
            )
            if key in base.Config.base_data.get(self.op_name, {}).get("shapes", {}):
                return {"baseline_key": key, "detail": detail}
        return detail

    @staticmethod
    def _profile_invokes_kernel(fn):
        if flag_gems.vendor_name != "ascend":
            return base.Benchmark._profile_invokes_kernel(fn)
        ms = base.triton.backends.ascend.testing.do_bench_npu(fn, warmup=1, active=2)
        return math.isfinite(ms) and ms > 0

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            n, c, h, w = shape
            pool = torch.nn.MaxPool2d(2, stride=2, return_indices=True)
            if flag_gems.vendor_name == "ascend":
                # Ascend native MaxPool2dWithIndices emits packed int8 indices
                # rather than canonical flat spatial indices; build canonical
                # (pooled, indices) on CPU matching tests/test_max_unpool2d.py.
                x_cpu = torch.randn(shape, dtype=torch.float32)
                pooled_cpu, indices_cpu = pool(x_cpu)
                pooled = pooled_cpu.to(dtype=cur_dtype, device=self.device).contiguous()
                indices = indices_cpu.to(
                    dtype=torch.int64, device=self.device
                ).contiguous()
            else:
                x = torch.randn(shape, dtype=cur_dtype, device=self.device)
                pooled, indices = pool(x.contiguous())
                indices = indices.to(torch.int64)
            output_size = [h, w]
            yield pooled, indices, output_size

    def get_tflops(self, op, *args, **kwargs):
        pooled, indices, output_size = args
        return pooled.numel()


def _dtype_groups():
    if (
        flag_gems.vendor_name == "ascend"
        and torch.npu.get_device_name().startswith("Ascend910B")
        and torch.bfloat16 in consts.FLOAT_DTYPES
    ):
        return [
            [d for d in consts.FLOAT_DTYPES if d != torch.bfloat16],
            pytest.param(
                [torch.bfloat16],
                id="bf16",
                marks=pytest.mark.skip_native(
                    vendors=["ascend"],
                    reason="910B aclnnMaxUnpool2d rejects BF16 input (161002)",
                ),
            ),
        ]
    return [consts.FLOAT_DTYPES]


@pytest.mark.max_unpool2d
@pytest.mark.parametrize("dtypes", _dtype_groups())
def test_max_unpool2d(dtypes):
    def torch_max_unpool2d(pooled, indices, output_size):
        return torch.ops.aten.max_unpool2d(pooled, indices, output_size)

    bench = MaxUnpool2dBenchmark(
        op_name="max_unpool2d",
        torch_op=torch_max_unpool2d,
        dtypes=dtypes,
    )
    bench.set_gems(flag_gems.max_unpool2d)
    bench.run()


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("dtypes", _dtype_groups())
def test_max_unpool2d_backward(dtypes):
    """Time the autograd backward of max_unpool2d (``MaxUnpool2dFunction``).

    ``is_backward`` makes the harness build the graph once and time
    ``torch.autograd.grad`` against one fixed ``grad_output``; the same core
    shapes/dtypes as the forward baseline are used, so the reported latency is
    the gather kernel for the pooled-input gradient.
    """

    def torch_max_unpool2d(pooled, indices, output_size):
        return torch.ops.aten.max_unpool2d(pooled, indices, output_size)

    bench = MaxUnpool2dBenchmark(
        op_name="max_unpool2d",
        torch_op=torch_max_unpool2d,
        dtypes=dtypes,
        is_backward=True,
    )
    bench.set_gems(flag_gems.max_unpool2d)
    bench.run()
