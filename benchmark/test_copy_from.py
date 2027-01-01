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

"""Benchmark for ``aten::_copy_from`` against the native device kernel."""

from typing import Generator

import pytest
import torch

import flag_gems

from . import base, consts, utils


def _has_native_copy_from() -> bool:
    try:
        kernel = torch.library.get_kernel(
            torch.ops.aten._copy_from.default,
            flag_gems.runtime.device.dispatch_key,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return kernel is not None


class CopyFromBenchmark(base.Benchmark):
    def get_input_iter(self, dtype) -> Generator:
        for shape in self.shapes:
            src = utils.generate_tensor_input(shape, dtype, self.device)
            dst = utils.generate_tensor_input(shape, dtype, self.device)
            yield src, dst


@pytest.mark.copy_from
@pytest.mark.skipif(
    not _has_native_copy_from(),
    reason="native aten::_copy_from is unavailable on this device",
)
def test_copy_from():
    bench = CopyFromBenchmark(
        op_name="copy_from",
        torch_op=torch.ops.aten._copy_from.default,
        dtypes=consts.FLOAT_DTYPES + consts.INT_DTYPES,
        is_inplace=True,
    )
    bench.run()
