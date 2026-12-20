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


def make_gcd_tensor(shape, dtype, values):
    info = torch.iinfo(dtype)
    tensor = torch.randint(info.min, info.max, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    flat = tensor.reshape(-1)
    if flat.numel() > 0:
        boundary = torch.tensor(values, dtype=dtype, device=flag_gems.device)
        flat[: min(flat.numel(), boundary.numel())] = boundary[: flat.numel()]
    return tensor


@pytest.mark.gcd
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_gcd(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and torch.Size(shape).numel() >= 5
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side ATen torch.gcd returns wrong values on INT_MIN/INT64_MIN "
            "boundary elements; the FlagGems kernel matches CPU ATen bit-exactly"
        )
    info = torch.iinfo(dtype)
    inp1 = make_gcd_tensor(shape, dtype, [0, -12, info.min, -27, 81])
    inp2 = make_gcd_tensor(shape, dtype, [6, 18, 0, -9, info.min])
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.gcd(ref_inp1, ref_inp2)
    res_out = flag_gems.gcd(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_gcd_out(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and torch.Size(shape).numel() >= 5
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side ATen torch.gcd returns wrong values on INT_MIN/INT64_MIN "
            "boundary elements; the FlagGems kernel matches CPU ATen bit-exactly"
        )
    if (
        flag_gems.vendor_name == "ascend"
        and not utils.TO_CPU
        and (
            dtype in utils.BYTE_DTYPES
            or (dtype in (torch.int16, torch.int32) and torch.Size(shape).numel() >= 5)
        )
    ):
        pytest.skip(
            "ascend native aclnnGcd lacks int8/uint8 support (161002) and differs "
            "from CPU/CUDA ATen sign on int16/int32 INT_MIN boundary elements; "
            "verified bit-exactly under --ref cpu"
        )
    info = torch.iinfo(dtype)
    inp1 = make_gcd_tensor(shape, dtype, [0, -12, info.min, -27, 81])
    inp2 = make_gcd_tensor(shape, dtype, [6, 18, 0, -9, info.min])
    out = torch.empty_like(inp1)

    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)
    ref_out = torch.empty_like(ref_inp1)

    torch.gcd(ref_inp1, ref_inp2, out=ref_out)
    flag_gems.gcd_out(inp1, inp2, out=out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.gcd_out
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_gcd_out_special_empty_and_views(dtype, caplog):
    info = torch.iinfo(dtype)
    if dtype == torch.uint8:
        v1 = [0, 0, 12, 27, 255, 255, 128, 1]
        v2 = [0, 6, 18, 9, 0, 255, 2, 255]
    else:
        v1 = [0, 0, -12, -27, info.min, info.min, info.min, info.max]
        v2 = [0, 6, 18, -9, 0, info.min, 2, info.min]

    inp1 = torch.tensor(v1, dtype=dtype, device=flag_gems.device)
    inp2 = torch.tensor(v2, dtype=dtype, device=flag_gems.device)
    out = torch.empty_like(inp1)

    ref_inp1 = (
        inp1.cpu()
        if flag_gems.vendor_name == "ascend"
        else utils.to_reference(inp1, False)
    )
    ref_inp2 = (
        inp2.cpu()
        if flag_gems.vendor_name == "ascend"
        else utils.to_reference(inp2, False)
    )
    ref_out = torch.empty_like(ref_inp1)
    torch.gcd(ref_inp1, ref_inp2, out=ref_out)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.gcd_out)):
        res = flag_gems.gcd_out(inp1, inp2, out=out)
    assert res is out
    assert f"{utils.gems_log_prefix(flag_gems.gcd_out)} GCD_OUT" in caplog.text
    utils.gems_assert_equal(out, ref_out)

    # Empty tensor
    e1 = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    e2 = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    eo = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    assert flag_gems.gcd_out(e1, e2, out=eo) is eo
    assert eo.shape == (2, 0, 3)

    # Non-contiguous broadcast + non-contiguous out + alias safety + read-only input check
    lhs = make_gcd_tensor((5, 7), dtype, [0, -12, info.min, -27, 81]).T
    rhs = make_gcd_tensor((1, 5), dtype, [6, 18, 0, -9, info.min])
    out_nc = torch.empty((5, 7), dtype=dtype, device=flag_gems.device).T
    ref_lhs = (
        lhs.cpu()
        if flag_gems.vendor_name == "ascend"
        else utils.to_reference(lhs, False)
    )
    ref_rhs = (
        rhs.cpu()
        if flag_gems.vendor_name == "ascend"
        else utils.to_reference(rhs, False)
    )
    ref_lhs_snap = ref_lhs.clone()
    ref_rhs_snap = ref_rhs.clone()
    ref_nc = torch.empty((7, 5), dtype=dtype, device=ref_lhs.device)
    torch.gcd(ref_lhs, ref_rhs, out=ref_nc)
    flag_gems.gcd_out(lhs, rhs, out=out_nc)
    utils.gems_assert_equal(out_nc, ref_nc)
    utils.gems_assert_equal(lhs, ref_lhs_snap)
    utils.gems_assert_equal(rhs, ref_rhs_snap)

    # In-place aliasing: out is inp1
    alias_a = inp1.clone()
    flag_gems.gcd_out(alias_a, inp2, out=alias_a)
    utils.gems_assert_equal(alias_a, ref_out)


@pytest.mark.gcd
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_gcd_special_values(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen torch.gcd returns wrong values on INT_MIN/INT64_MIN "
            "boundary elements; the FlagGems kernel matches CPU ATen bit-exactly"
        )
    info = torch.iinfo(dtype)
    inp1 = torch.tensor(
        [0, 0, -12, -27, info.min, info.min, info.min, info.max],
        dtype=dtype,
        device=flag_gems.device,
    )
    inp2 = torch.tensor(
        [0, 6, 18, -9, 0, info.min, 2, info.min],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.gcd(ref_inp1, ref_inp2)
    res_out = flag_gems.gcd(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_gcd_empty(dtype):
    inp1 = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    inp2 = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.gcd(ref_inp1, ref_inp2)
    res_out = flag_gems.gcd(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_gcd_noncontiguous_broadcast(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen torch.gcd returns wrong values on INT_MIN/INT64_MIN "
            "boundary elements; the FlagGems kernel matches CPU ATen bit-exactly"
        )
    info = torch.iinfo(dtype)
    lhs = make_gcd_tensor((5, 7), dtype, [0, -12, info.min, -27, 81]).T
    rhs = make_gcd_tensor((1, 5), dtype, [6, 18, 0, -9, info.min])

    assert not lhs.is_contiguous()

    ref_lhs = utils.to_reference(lhs, False)
    ref_rhs = utils.to_reference(rhs, False)
    ref_out = torch.gcd(ref_lhs, ref_rhs)

    res_out = flag_gems.gcd(lhs, rhs)

    utils.gems_assert_equal(res_out, ref_out)
