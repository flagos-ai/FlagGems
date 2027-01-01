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

# kthvalue tests
KTHVALUE_K_VALUES = [1, 2, 4]


def _unique_along_dim(shape, dim, dtype, device):
    # Distinct values along the reduction dim so kthvalue has no ties. With ties,
    # GPU and CPU pick different (equally valid) indices, so an exact index
    # comparison against the CPU reference spuriously fails even though the op is
    # correct. Mirrors test_topk, which permutes unique values for the same
    # reason. argsort of noise yields a per-slice permutation of 0..dim_size-1,
    # exactly representable in float32 for the dim sizes used here.
    noise = torch.randn(shape, device=device)
    return noise.argsort(dim=dim).to(dtype)


def _error_reference(inp):
    # CANN reports invalid k as an aclnnKthvalue error, not ATen's diagnostic.
    # Only the exception oracle runs on CPU; FlagGems still sees the device input.
    return inp.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(inp)


@pytest.mark.kthvalue
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("k", KTHVALUE_K_VALUES)
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("keepdim", [True, False])
# kthvalue implementation relies on topk gemm path which requires float32 precision
@pytest.mark.parametrize("dtype", [torch.float32])
def test_kthvalue(shape, k, dim, keepdim, dtype):
    """Test kthvalue accuracy with float32"""
    inp = _unique_along_dim(shape, dim, dtype, flag_gems.device)

    dim_size = shape[dim]
    if k < 1 or k > dim_size:
        ref_inp = _error_reference(inp)
        with pytest.raises(RuntimeError, match="selected number k out of range"):
            torch.kthvalue(ref_inp, k, dim=dim, keepdim=keepdim)
        with pytest.raises(RuntimeError, match="selected number k out of range"):
            flag_gems.kthvalue(inp, k, dim=dim, keepdim=keepdim)
        return

    ref_inp = utils.to_reference(inp)
    ref_values, ref_indices = torch.kthvalue(ref_inp, k, dim=dim, keepdim=keepdim)
    res_values, res_indices = flag_gems.kthvalue(inp, k, dim=dim, keepdim=keepdim)

    utils.gems_assert_close(res_values, ref_values, dtype)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU: device aten torch.kthvalue emits corrupted int64 indices "
            "(values verified against the device reference; gems indices are correct "
            "under --ref cpu)"
        )
    utils.gems_assert_equal(res_indices, ref_indices)


@pytest.mark.kthvalue
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("k", [1, 2])
# kthvalue implementation relies on topk gemm path which requires float32 precision
@pytest.mark.parametrize("dtype", [torch.float32])
def test_kthvalue_default_dim(shape, k, dtype):
    """Test kthvalue with default dim (last dimension)"""
    inp = _unique_along_dim(shape, -1, dtype, flag_gems.device)

    dim_size = shape[-1]
    if k < 1 or k > dim_size:
        ref_inp = _error_reference(inp)
        with pytest.raises(RuntimeError, match="selected number k out of range"):
            torch.kthvalue(ref_inp, k)
        with pytest.raises(RuntimeError, match="selected number k out of range"):
            flag_gems.kthvalue(inp, k)
        return

    ref_inp = utils.to_reference(inp)
    ref_values, ref_indices = torch.kthvalue(ref_inp, k)
    res_values, res_indices = flag_gems.kthvalue(inp, k)

    utils.gems_assert_close(res_values, ref_values, dtype)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU: device aten torch.kthvalue emits corrupted int64 indices "
            "(values verified against the device reference; gems indices are correct "
            "under --ref cpu)"
        )
    utils.gems_assert_equal(res_indices, ref_indices)


@pytest.mark.kthvalue
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((3, 5), 2),
        ((3, 5), -3),
        ((4,), 1),
    ],
)
def test_kthvalue_invalid_dim(shape, dim):
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_inp = _error_reference(inp)

    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.kthvalue(ref_inp, 1, dim=dim)
    with pytest.raises(IndexError, match="Dimension out of range"):
        flag_gems.kthvalue(inp, 1, dim=dim)


@pytest.mark.kthvalue
@pytest.mark.parametrize("rows, k", [(65536, 2), (65537, 1)])
def test_kthvalue_large_row_count(rows, k):
    # More rows than Ascend's coreDim limit, with alternating indices and
    # distinct values so a dropped or repeated tail is observable.
    inp = torch.arange(3 * rows, dtype=torch.float32).reshape(3, rows)
    inp[0, 1::2] += 3 * rows
    expected, expected_idx = torch.kthvalue(inp, k, dim=0)
    values, indices = flag_gems.kthvalue(inp.to(flag_gems.device), k, dim=0)
    utils.gems_assert_equal(values.cpu(), expected)
    utils.gems_assert_equal(indices.cpu(), expected_idx)


@pytest.mark.kthvalue
def test_kthvalue_empty_tensor():
    inp = torch.randn(3, 0, dtype=torch.float32, device=flag_gems.device)
    ref_inp = _error_reference(inp)

    with pytest.raises(IndexError, match="Expected reduction dim"):
        torch.kthvalue(ref_inp, 1, dim=1)
    with pytest.raises(IndexError, match="Expected reduction dim"):
        flag_gems.kthvalue(inp, 1, dim=1)


KTHVALUE_BACKWARD_CASES = [
    ((1024, 64), 0),
    ((1, 2048, 8), 1),
    ((2, 8, 2048, 16), 2),
]


@pytest.mark.kthvalue_backward
@pytest.mark.parametrize("shape, dim", KTHVALUE_BACKWARD_CASES)
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_kthvalue_backward(shape, dim, k, keepdim, dtype):
    inp = _unique_along_dim(shape, dim, dtype, flag_gems.device)
    inp.requires_grad_(True)

    res_values, res_indices = flag_gems.kthvalue(inp, k, dim=dim, keepdim=keepdim)
    ref_inp = utils.to_reference(inp, True)
    ref_values, ref_indices = torch.kthvalue(ref_inp, k, dim=dim, keepdim=keepdim)

    out_grad = torch.randn_like(res_values)
    ref_out_grad = utils.to_reference(out_grad, True)

    (res_dinp,) = torch.autograd.grad(res_values, inp, out_grad)
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU: device aten torch.kthvalue emits corrupted int64 indices, "
            "so the reference autograd backward scatters with invalid indices"
        )
    (ref_dinp,) = torch.autograd.grad(ref_values, ref_inp, ref_out_grad)
    utils.gems_assert_close(res_dinp, ref_dinp, dtype)

    res_dinp_direct = flag_gems.kthvalue_backward(
        out_grad, res_indices, shape, dim, keepdim
    )
    utils.gems_assert_close(res_dinp_direct, ref_dinp, dtype)


@pytest.mark.kthvalue
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin radix and peel paths"
)
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32]
)
@pytest.mark.parametrize("k", [5, 9])
def test_klx_kthvalue_radix_keys(dtype, k):
    keys = [-7, 4, 0, -2, 3, -4, 0, 8, 1]
    if dtype.is_floating_point:
        keys[2] = -0.0
        keys[7] = float("nan")
    x = torch.tensor([keys, keys[::-1]], dtype=dtype)
    v, i = flag_gems.kthvalue(x.to(flag_gems.device), k, dim=1)
    # Signed zeros tie. Check that the returned index points at the selected value.
    want = x.float().sort(dim=1).values[:, k - 1].to(dtype)
    torch.testing.assert_close(v.cpu(), want, equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(
        x.gather(1, i.cpu()[:, None])[:, 0], v.cpu(), equal_nan=True, rtol=0, atol=0
    )


@pytest.mark.kthvalue
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin multi-tile peel"
)
def test_klx_kthvalue_peel_tail():
    x = torch.arange(520, -1, -1, dtype=torch.float32).view(1, -1)
    v, i = flag_gems.kthvalue(x.to(flag_gems.device), 4, dim=1)
    want = torch.kthvalue(x, 4, dim=1)
    torch.testing.assert_close(v.cpu(), want.values)
    torch.testing.assert_close(i.cpu(), want.indices)
