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

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

pytestmark = [
    pytest.mark.vander,
    pytest.mark.skipif(
        not IS_KUNLUNXIN,
        reason="kunlunxin flat-1D vander kernels must compute flat offsets in int64",
    ),
]


def _assert_close(res, ref, dtype):
    if IS_KUNLUNXIN:
        res, ref = res.cpu(), ref.cpu()
    utils.gems_assert_close(res, ref, dtype)


@pytest.mark.parametrize("increasing", [False, True])
def test_vander_large_flat_offset(increasing):
    # M * N > 2**31 elements: row 32768 starts at flat offset 2**31, which
    # wraps negative if pid * BLOCK is evaluated in int32 before the mask and
    # row calculation. fp16 keeps the output buffer at 4.3 GiB, so compare the
    # rows around the 2**31 boundary against torch.vander instead of
    # materializing the full reference. A stride-2 input also exercises the
    # non-contiguous x_stride load path.
    M, N = 32769, 65536
    base = torch.randn(2 * M, dtype=torch.float16, device=flag_gems.device)
    res_inp = base[::2]

    res_out = flag_gems.vander(res_inp, N=N, increasing=increasing)
    rows = [0, 4097, 32767, 32768]
    res_rows = res_out[rows].cpu()
    del res_out

    ref_out = torch.vander(res_inp.cpu()[rows], N=N, increasing=increasing)
    _assert_close(res_rows, ref_out, torch.float16)
