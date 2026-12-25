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

from . import base, consts


@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for aten::log_normal_ (CPU kernel "
        "only); its fallback is ~1500x slower than the kernel (9.97 s vs 6.5 ms for "
        "2**28 fp32 elements), so the 1024**3 core shapes cannot finish inside the "
        "benchmark timeout"
    ),
)
@pytest.mark.log_normal_
def test_log_normal_():
    bench = base.GenericBenchmark(
        op_name="log_normal_",
        torch_op=torch.Tensor.log_normal_,
        input_fn=base.unary_input_fn,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
