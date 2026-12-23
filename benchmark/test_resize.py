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


@pytest.mark.resize
def test_resize():
    bench = base.UnaryPointwiseBenchmark(
        op_name="resize",
        torch_op=lambda x: torch.ops.aten.resize(x, [x.numel()]),
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.resize_
def test_resize_():
    bench = base.UnaryPointwiseBenchmark(
        op_name="resize_",
        torch_op=lambda x: torch.ops.aten.resize_(x, [x.numel()]),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    # Flattening in place preserves storage and only updates tensor metadata.
    # Unlike resize, neither implementation launches a device kernel here.
    bench.kernel_check_exempt = True
    bench.run()
