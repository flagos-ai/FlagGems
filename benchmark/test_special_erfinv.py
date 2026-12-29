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

from . import base, consts


@pytest.mark.special_erfinv
def test_special_erfinv():
    bench = base.UnaryPointwiseBenchmark(
        op_name="special_erfinv",
        torch_op=torch.ops.aten.special_erfinv,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.special_erfinv_out
def test_special_erfinv_out():
    bench = base.UnaryPointwiseOutBenchmark(
        op_name="special_erfinv_out",
        torch_op=torch.ops.aten.special_erfinv,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


# GCU registers the in-place operator while the community case set has no entry
# for it, so the case exists only on the enflame backend. Other vendors keep
# exactly the two cases above and never collect a special_erfinv_ marker.
if flag_gems.vendor_name == "enflame":

    @pytest.mark.special_erfinv_
    def test_special_erfinv_():
        # This build exposes no in-place ``aten::special_erfinv_`` op, so the
        # baseline leg uses ``Tensor.erfinv_``, which has the same real-dtype
        # semantics (mirrors ``benchmark/test_erfinv_.py``).
        bench = base.UnaryPointwiseBenchmark(
            op_name="special_erfinv_",
            torch_op=lambda a: a.erfinv_(),
            dtypes=consts.FLOAT_DTYPES,
            is_inplace=True,
        )
        bench.run()
