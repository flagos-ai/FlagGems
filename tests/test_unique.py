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

import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

random.seed(time.time() // 100)

device = flag_gems.device


@pytest.mark.unique
@pytest.mark.unique2
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
@pytest.mark.parametrize("sorted", [True])
@pytest.mark.parametrize("return_inverse", [True, False])
@pytest.mark.parametrize("return_counts", [False, True])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_unique2(shape, dtype, sorted, return_inverse, return_counts):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    if dtype in utils.FLOAT_DTYPES:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    elif flag_gems.vendor_name == "enflame":
        # GCU300 only implements int32 <-> int64 casts; build the integer input
        # on CPU and move it over instead of casting int64 on the device.
        inp = torch.randint(-10, 10, shape).to(dtype).to(flag_gems.device)
    else:
        inp = torch.randint(-10, 10, shape, device=flag_gems.device).to(dtype)

    # Native torch.unique on GCU300 rejects int16 inputs; compare against
    # the CPU reference for that backend.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name == "enflame"
        else utils.to_reference(inp, False)
    )

    if return_counts:
        if return_inverse:
            res_out, res_unique_order, res_counts = flag_gems._unique2(
                inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )
            ref_out, ref_unique_order, ref_counts = torch.unique(
                ref_inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )

            assert res_out.numel() == ref_out.numel()

            utils.gems_assert_equal(res_unique_order, ref_unique_order)
        else:
            res_out, _, res_counts = flag_gems._unique2(
                inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )
            ref_out, ref_counts = torch.unique(
                ref_inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )

            assert res_out.numel() == ref_out.numel()

        utils.gems_assert_equal(res_counts, ref_counts)
    else:
        if return_inverse:
            res_out, res_unique_order, _ = flag_gems._unique2(
                inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )
            ref_out, ref_unique_order = torch.unique(
                ref_inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )

            assert res_out.numel() == ref_out.numel()

            utils.gems_assert_equal(res_unique_order, ref_unique_order)
        else:
            res_out, _, _ = flag_gems._unique2(
                inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )
            ref_out = torch.unique(
                ref_inp,
                sorted=sorted,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )
            assert res_out.numel() == ref_out.numel()

    utils.gems_assert_equal(res_out, ref_out)
