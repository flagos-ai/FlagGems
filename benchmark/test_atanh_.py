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

import flag_gems

from . import base, consts


class AtanhInplaceBenchmark(base.UnaryPointwiseBenchmark):
    def set_more_shapes(self):
        # Include partial tiles in both single-wave and streaming workloads.
        return super().set_more_shapes() + [(257, 197), (1301, 641)]


@pytest.mark.atanh_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_atanh_():
    bench = AtanhInplaceBenchmark(
        op_name="atanh_",
        torch_op=lambda a: a.atanh_(),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()
