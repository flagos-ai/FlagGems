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

if flag_gems.vendor_name == "enflame":
    # torch_gcu loads triton_kernel_gcu (device aten::softplus_backward) lazily on torch.ops.TRITON_GCU access
    import triton_kernel_gcu  # noqa: F401

from . import base, consts


@pytest.mark.softplus
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_softplus():
    bench = base.UnaryPointwiseBenchmark(
        op_name="softplus",
        torch_op=torch.nn.functional.softplus,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.softplus_backward
def test_softplus_backward():
    bench = base.UnaryPointwiseBenchmark(
        op_name="softplus_backward",
        torch_op=torch.nn.functional.softplus,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
