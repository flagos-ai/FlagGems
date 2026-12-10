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


@pytest.mark.divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_divide(shape, dtype, caplog, request):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.ops.aten.divide.Tensor(ref_inp1, ref_inp2)
    original = [
        (x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr())
        for x in (inp1, inp2)
    ]
    saved = [x.clone() for x in (inp1, inp2)]
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.divide)):
        res_out = flag_gems.divide(inp1, inp2)

    registry = getattr(request.config, "_override_registry", None)
    if registry is None or registry.get_override("divide") is None:
        assert f"{utils.gems_log_prefix(flag_gems.divide)} DIVIDE" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)

    for value, snapshot, metadata in zip((inp1, inp2), saved, original):
        assert (
            value.device,
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.data_ptr(),
        ) == metadata
        utils.gems_assert_equal(
            value.detach().cpu().reshape(-1).view(torch.uint8),
            snapshot.detach().cpu().reshape(-1).view(torch.uint8),
        )


@pytest.mark.divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_divide_low_precision(shape, dtype):
    # Native divide promotes int8/uint8 operands to float32; fp8 division is
    # not implemented natively on CUDA ("div_true_cuda"), so the reference
    # runs through float32 there.
    if flag_gems.vendor_name == "enflame" and dtype in utils.FP8_DTYPES:
        pytest.skip(
            "enflame GCU cannot prepare float8 inputs: aten::eq/aten::where "
            "abort at input prep; fp8 divide kernel also fails to link "
            "(tops_floordivf_v1_fp8)"
        )
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            inp1 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.where(inp2 == 0, 1, inp2)
        ref_inp1 = utils.to_reference(inp1, False)
        ref_inp2 = utils.to_reference(inp2, False)

        ref_out = torch.ops.aten.divide.Tensor(ref_inp1, ref_inp2)
        res_out = flag_gems.divide(inp1, inp2)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
    else:
        inp1 = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-4, 4)
            .to(dtype)
        )
        inp2 = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-4, 4)
            .to(dtype)
        )
        inp2 = torch.where(inp2 == 0, 1, inp2)

        ref_out = torch.div(
            utils.to_reference(inp1.float()), utils.to_reference(inp2.float())
        )
        res_out = flag_gems.divide(inp1, inp2)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
