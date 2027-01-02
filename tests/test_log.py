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

# Vendor backends can override ``log`` with their own forward-only kernel, so
# the generic promotion fix for #12947 (and its dispatch log) does not run
# there.  These regressions target the generic implementation only; vendor
# overrides are tracked separately.
_GENERIC_LOG = flag_gems.log.__module__ == "flag_gems.ops.log"
_generic_only = pytest.mark.skipif(
    not _GENERIC_LOG,
    reason="covers the generic log promotion; vendor log overrides are out of scope for #12947",
)

INT_BOOL_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
]
_SIGNED_INT_VALUES = [0, 1, 2, 4, 10, -1, -8]
INT_BOOL_VALUES = {
    torch.int8: _SIGNED_INT_VALUES,
    torch.uint8: [0, 1, 2, 4, 10, 128, 255],
    torch.int16: _SIGNED_INT_VALUES,
    torch.int32: _SIGNED_INT_VALUES,
    torch.int64: _SIGNED_INT_VALUES,
    torch.bool: [False, True, False, True],
}


def _require_supported_int64(dtype):
    if dtype == torch.int64 and not utils.int64_is_supported:
        pytest.skip("int64 is not supported on this backend")


@pytest.mark.log
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.log(ref_inp)
    res_out = flag_gems.log(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.log
@_generic_only
@pytest.mark.parametrize("dtype", INT_BOOL_DTYPES)
def test_log_int_bool_promotes_to_float32(dtype, caplog):
    """Integer and bool inputs must match ATen's INT_TO_FLOAT promotion."""
    _require_supported_int64(dtype)
    inp = torch.tensor(INT_BOOL_VALUES[dtype], dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.log(ref_inp)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.log)):
        res_out = flag_gems.log(inp)

    assert f"{utils.gems_log_prefix(flag_gems.log)} LOG" in caplog.text
    assert ref_out.dtype == torch.float32
    assert res_out.dtype == torch.float32
    assert res_out.shape == ref_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)
    zero_mask = ~inp if dtype == torch.bool else inp == 0
    assert torch.isneginf(res_out[zero_mask]).all()
    if dtype not in (torch.uint8, torch.bool):
        assert torch.isnan(res_out[inp < 0]).all()


@pytest.mark.log
@_generic_only
@pytest.mark.parametrize("dtype", INT_BOOL_DTYPES)
def test_log_int_bool_0d_promotes_to_float32(dtype, caplog):
    _require_supported_int64(dtype)
    if dtype == torch.bool:
        values = [False, True]
    elif dtype == torch.uint8:
        values = [0, 4]
    else:
        values = [0, 4, -4]

    for value in values:
        inp = torch.tensor(value, dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp)
        ref_out = torch.log(ref_inp)

        caplog.clear()
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.log)):
            res_out = flag_gems.log(inp)

        assert f"{utils.gems_log_prefix(flag_gems.log)} LOG" in caplog.text
        assert ref_out.dtype == torch.float32
        assert ref_out.shape == ()
        assert res_out.dtype == torch.float32
        assert res_out.shape == ref_out.shape
        utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.log
@_generic_only
@pytest.mark.parametrize("shape", [(0,), (4, 0), (2, 0, 3)])
@pytest.mark.parametrize("dtype", INT_BOOL_DTYPES)
def test_log_int_bool_empty_promotes_to_float32(shape, dtype, caplog):
    _require_supported_int64(dtype)
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.log(ref_inp)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.log)):
        res_out = flag_gems.log(inp)

    assert f"{utils.gems_log_prefix(flag_gems.log)} LOG" in caplog.text
    assert ref_out.dtype == torch.float32
    assert res_out.dtype == torch.float32
    assert res_out.shape == ref_out.shape == shape
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.log
@_generic_only
@pytest.mark.parametrize("layout", ["transpose", "step_slice"])
@pytest.mark.parametrize("dtype", INT_BOOL_DTYPES)
def test_log_int_bool_noncontiguous_promotes_to_float32(dtype, layout, caplog):
    _require_supported_int64(dtype)
    raw = torch.arange(64 * 32, dtype=torch.int64).reshape(64, 32)
    if dtype == torch.bool:
        raw = raw % 3 == 0
    elif dtype == torch.uint8:
        raw = raw % 256
    else:
        raw = raw % 17 - 8
    base = raw.to(dtype=dtype, device=flag_gems.device)
    inp = base.transpose(0, 1) if layout == "transpose" else base[::2]
    assert not inp.is_contiguous()

    ref_inp = utils.to_reference(inp)
    ref_out = torch.log(ref_inp)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.log)):
        res_out = flag_gems.log(inp)

    assert f"{utils.gems_log_prefix(flag_gems.log)} LOG" in caplog.text
    assert ref_out.dtype == torch.float32
    assert res_out.dtype == torch.float32
    assert res_out.shape == ref_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)
