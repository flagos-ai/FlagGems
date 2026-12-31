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
from . import conftest as cfg

if cfg.QUICK_MODE:
    ASINH_VARIOUS_SIZES = [(1, 1), (64, 64)]
else:
    ASINH_VARIOUS_SIZES = [
        (1, 1),
        (8, 8),
        (64, 64),
        (256, 256),
        (1024, 1024),
        (4096, 4096),
    ]


def _asinh_reference_input(inp, upcast=False):
    # Sunrise's native PyTorch has no aten::asinh.out on ptpu.
    if flag_gems.vendor_name == "sunrise":
        inp = inp.cpu()
    return utils.to_reference(inp, upcast)


@pytest.mark.asinh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_asinh(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _asinh_reference_input(inp, upcast=True)
    ref_out = torch.asinh(ref_inp)
    res_out = flag_gems.asinh(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.asinh
@pytest.mark.parametrize("shape", ASINH_VARIOUS_SIZES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_asinh_various_sizes(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _asinh_reference_input(inp, upcast=True)
    ref_out = torch.asinh(ref_inp)
    res_out = flag_gems.asinh(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.asinh
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_asinh_edge_cases(dtype):
    vals = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        10.0,
        -10.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    inp = torch.tensor(vals, dtype=dtype, device=flag_gems.device)
    ref_inp = _asinh_reference_input(inp, upcast=True)
    ref_out = torch.asinh(ref_inp)
    res_out = flag_gems.asinh(inp)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.asinh
def test_asinh_empty_tensor():
    inp = torch.empty(0, dtype=torch.float32, device=flag_gems.device)
    ref_inp = _asinh_reference_input(inp)
    ref_out = torch.asinh(ref_inp)
    res_out = flag_gems.asinh(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.asinh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_asinh_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _asinh_reference_input(inp, upcast=True)
    ref_out = torch.empty_like(ref_inp)
    torch.asinh(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.asinh_out(inp, out=res_out)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.asinh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_asinh_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _asinh_reference_input(inp.clone())

    ref_out = ref_inp.asinh_()
    ptr = inp.data_ptr()
    res_out = flag_gems.asinh_(inp)

    assert res_out is inp
    assert inp.data_ptr() == ptr
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.asinh_
@pytest.mark.parametrize("transposed", [False, True], ids=["empty", "empty-transposed"])
def test_asinh__empty_tensor(transposed):
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip("is_set_to is not supported now for empty tensors on this backend")
    shape = (2, 0) if transposed else (0,)
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    if transposed:
        # Empty transposes still have a distinct layout to preserve.
        inp = inp.transpose(0, 1)
    original = inp.detach()
    ref_out = torch.empty(inp.shape, dtype=inp.dtype, device="cpu").asinh_()

    res_out = flag_gems.asinh_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out is inp
    assert res_out.is_set_to(original)


@pytest.mark.asinh
def test_asinh_default_and_inplace_registration(monkeypatch):
    monkeypatch.setattr(flag_gems, "current_work_registrar", None)
    with torch.library._scoped_library("aten", "IMPL") as lib:
        flag_gems.only_enable(lib=lib, include=["asinh", "asinh_"])
        assert {"asinh", "asinh_"}.issubset(flag_gems.all_registered_keys())
