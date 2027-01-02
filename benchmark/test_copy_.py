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
import triton

import flag_gems

from . import base


@pytest.mark.copy_
def test_hopper_plane_copy():
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.major != 9
        or props.multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")

    class PlaneCopy(base.Benchmark):
        def get_input_iter(self, dtype):
            shapes = [(8, 1025, 1024)]
            if triton.__version__ == "3.6.0":
                shapes.append((10, 2049, 2049))
            for heads, h, w in shapes:
                plane = torch.randn(1, 1, h, w, device=self.device, dtype=dtype)
                plane[0, 0, 0, :4] = plane.new_tensor(
                    [0.0, -0.0, float("nan"), float("inf")]
                )
                src = plane.expand(1, heads, h, w)
                yield torch.empty_like(src, dtype=torch.bool), src

    PlaneCopy(
        op_name="copy_",
        torch_op=torch.Tensor.copy_,
        gems_op=flag_gems.copy_,
        dtypes=[torch.float32],
        is_inplace=True,
    ).run()
