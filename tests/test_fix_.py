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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10
    ref_inp = utils.to_reference(inp, True)

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    # In-place: result and the mutated input must match the reference.
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_fix__byte(shape, dtype):
    # ATen fix_ accepts integer dtypes and leaves them unchanged.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    if flag_gems.vendor_name == "ascend":
        ref_inp = ref_inp.cpu()

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_out)
