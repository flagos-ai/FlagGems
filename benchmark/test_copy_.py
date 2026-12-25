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


def _hopper_plane_copy_inputs(d):
    def rnd(*shape):
        return torch.randn(shape, device=d, dtype=torch.float32)

    a = rnd(1, 1, 1025, 1024)
    a[0, 0, 0, :4] = torch.tensor([0.0, -0.0, float("nan"), float("inf")], device=d)
    return (
        torch.empty(1, 8, 1025, 1024, dtype=torch.bool, device=d),
        a.expand(1, 8, -1, -1),
    )


@pytest.mark.copy_
def test_hopper_plane_copy():
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_properties(0).major != 9
        or torch.cuda.get_device_properties(0).multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    from flag_gems.runtime.backend._nvidia.hopper.ops.copy_ import try_plane_copy_ as fn

    from .base import Benchmark

    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        d = flag_gems.device
        args = _hopper_plane_copy_inputs(d)

        if fn(*args) is None:
            pytest.skip("unsupported specialization")

        class Target(Benchmark):
            def get_input_iter(self, dtype):
                yield args
                if triton.__version__ == "3.6.0":
                    src = torch.randn((1, 1, 2049, 2049), device=d).expand(
                        1, 10, -1, -1
                    )
                    dst = torch.empty(src.shape, device=d, dtype=torch.bool)
                    yield dst, src

        bench = Target(
            op_name="copy_",
            torch_op=torch.Tensor.copy_,
            dtypes=[torch.float32],
            is_inplace=True,
        )
        bench.set_gems(flag_gems.copy_)
        bench.run()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
