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


def _input_fn(shape, cur_dtype, device):
    inp = base.generate_tensor_input(shape, cur_dtype, device)
    boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0], device=device, dtype=cur_dtype)
    yield inp, boundaries


class AscendBucketizeBenchmark(base.GenericBenchmark):
    def set_dtypes(self, user_desired_dtypes):
        # Each pytest parameter owns a separate native-baseline policy.
        if user_desired_dtypes:
            selected = [d for d in self.dtypes if d in user_desired_dtypes]
            if not selected:
                pytest.skip("dtype not selected")
            return super().set_dtypes(selected)
        return super().set_dtypes(user_desired_dtypes)

    def _kernel_check_subject(self):
        if base.Config.skip_native:
            return flag_gems.bucketize, "candidate"
        return super()._kernel_check_subject()

    @staticmethod
    def _profile_invokes_kernel(fn):
        # torch.profiler does not expose the NPU kernel events on this stack.
        # The Ascend benchmark timer collects device events via MSPTI or
        # torch_npu.profiler. Missing records can yield zero or infinity.
        ms = base.triton.backends.ascend.testing.do_bench_npu(fn, warmup=1, active=2)
        return math.isfinite(ms) and ms > 0


def _dtype_groups():
    if flag_gems.vendor_name == "mthreads":
        return [[torch.float32]]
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
                    reason="910B aclnnSearchSorted rejects BF16 boundaries (161002)",
                ),
            ),
        ]
    return [consts.FLOAT_DTYPES]


@pytest.mark.bucketize
@pytest.mark.parametrize("dtypes", _dtype_groups())
def test_bucketize_perf(dtypes):
    benchmark = (
        AscendBucketizeBenchmark
        if flag_gems.vendor_name == "ascend"
        else base.GenericBenchmark
    )
    bench = benchmark(
        op_name="bucketize",
        input_fn=_input_fn,
        torch_op=torch.bucketize,
        dtypes=dtypes,
    )
    bench.run()
