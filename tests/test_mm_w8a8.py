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

from . import test_mm_w8a8_fp8 as fp8

pytestmark = pytest.mark.skipif(
    not fp8.mthreads_w8a8_fp8_available(), reason="MThreads FP8 backend"
)


@pytest.mark.mm_w8a8
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("column_major", [True, False])
@pytest.mark.parametrize("rowwise", [False, True])
def test_mm_w8a8_mthreads_long_k_tail(dtype, column_major, rowwise):
    # Mask both output dimensions and leave a single element in the last K tile.
    # Reuse the FP32 and strided BF16 output checks with their original tolerances.
    fp8.test_mm_w8a8_fp8_mthreads_prequantized(
        7, 33, 8193, dtype, column_major, rowwise
    )


@pytest.mark.mm_w8a8
@pytest.mark.parametrize("rowwise", [False, True], ids=["tensorwise", "rowwise"])
def test_mm_w8a8_mthreads_long_k_fp32(rowwise):
    # A row-major RHS takes the non-descriptor split-K path on S5000.
    fp8.test_mm_w8a8_fp8_mthreads_prequantized(
        256, 256, 32768, torch.float8_e4m3fn, column_major=False, rowwise=rowwise
    )
