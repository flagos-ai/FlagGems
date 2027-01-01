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

# Representative 5-D pooling configs: (shape, kernel_size, stride, padding,
# dilation, ceil_mode). Covers cubic/non-cubic kernels, strides,
# symmetric/asymmetric padding, dilation, ceil_mode and a batch > 1 shape.
MAXPOOL3D_WITH_INDICES_CONFIGS = [
    # Classic 3x3x3 kernel, stride 2, padding 1
    ((4, 3, 16, 16, 16), 3, 2, 1, 1, False),
    # Non-cubic kernel and stride
    ((8, 16, 12, 14, 14), (2, 3, 3), (1, 2, 2), (0, 1, 1), 1, False),
    # ceil_mode
    ((2, 4, 15, 15, 15), 3, 2, 1, 1, True),
    # dilation
    ((1, 1, 9, 9, 9), 2, 1, 0, 2, False),
    # Typical 3D CNN shape
    ((1, 64, 8, 28, 28), 3, 2, 1, 1, False),
    # No padding
    ((2, 8, 8, 16, 16), 2, 2, 0, 1, False),
    # Non-symmetric padding
    ((2, 8, 10, 16, 20), 2, 2, (0, 1, 0), 1, False),
    # Small input
    ((1, 1, 5, 5, 5), 2, 1, 0, 1, False),
]


@pytest.fixture(autouse=True)
def _cpu_reference_on_kunlunxin(monkeypatch):
    """Compute the reference on CPU on Kunlunxin.

    CI runs this file without ``--ref cpu``. torch_xmlir's on-device eager
    ``max_pool3d_with_indices`` returns all-zero indices (and raises NOT
    IMPLEMENTED for ceil_mode/dilation) on XPU, so it cannot serve as the
    device reference. Flip the shared ``--ref cpu`` switch for the duration
    of each test, so the oracle is computed on CPU like that mode does.
    """
    if flag_gems.vendor_name == "kunlunxin":
        monkeypatch.setattr(utils, "TO_CPU", True)


@pytest.mark.max_pool3d_with_indices
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation, ceil_mode",
    MAXPOOL3D_WITH_INDICES_CONFIGS,
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_pool3d_with_indices(
    shape, kernel_size, stride, padding, dilation, ceil_mode, dtype
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    has_dilation = (
        any(d != 1 for d in dilation)
        if isinstance(dilation, (list, tuple))
        else dilation != 1
    )
    ref_src = inp.cpu() if (flag_gems.vendor_name == "ascend" and has_dilation) else inp
    ref_inp = utils.to_reference(ref_src, True)

    ref_out, ref_indices = torch.ops.aten.max_pool3d_with_indices(
        ref_inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
    )

    res_out, res_indices = flag_gems.max_pool3d_with_indices(
        inp,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    # Indices are flat offsets into the input (D, H, W) volume, so an exact
    # comparison is required: a different index would select a different value.
    assert res_indices.shape == ref_indices.shape
    assert torch.equal(
        res_indices.to(torch.int64).cpu(), ref_indices.to(torch.int64).cpu()
    )


@pytest.mark.max_pool3d_with_indices
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_pool3d_with_indices_ties(dtype):
    """Repeated maxima must resolve to the same index as the reference."""
    inp = torch.ones((2, 3, 6, 6, 6), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out, ref_indices = torch.ops.aten.max_pool3d_with_indices(ref_inp, 2, 2, 0, 1)
    res_out, res_indices = flag_gems.max_pool3d_with_indices(inp, 2, 2, 0, 1)

    utils.gems_assert_close(res_out, ref_out, dtype)
    assert torch.equal(
        res_indices.to(torch.int64).cpu(), ref_indices.to(torch.int64).cpu()
    )


@pytest.mark.max_pool3d_with_indices
def test_max_pool3d_with_indices_log(caplog):
    """Verify public dispatch emits the expected backend DEBUG log."""
    inp = torch.randn((1, 2, 4, 4, 4), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_out, ref_indices = torch.ops.aten.max_pool3d_with_indices(
        ref_inp, 2, 2, 0, 1, False
    )
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.max_pool3d_with_indices)
    ):
        res_out, res_indices = flag_gems.max_pool3d_with_indices(inp, 2, 2, 0, 1, False)
    expected = (
        f"{utils.gems_log_prefix(flag_gems.max_pool3d_with_indices)} "
        "MAX_POOL3D_WITH_INDICES"
    )
    assert expected in caplog.text
    utils.gems_assert_close(res_out, ref_out, torch.float32)
    utils.gems_assert_equal(res_indices.to(torch.int64), ref_indices.to(torch.int64))


@pytest.mark.max_pool3d_with_indices
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_pool3d_with_indices_non_contiguous_and_readonly(dtype):
    """Verify non-contiguous 5-D views match reference and do not mutate input."""
    base = torch.randn((2, 4, 8, 10, 12), dtype=dtype, device=flag_gems.device)
    inp = base.permute(0, 1, 2, 4, 3)[:, :, ::1, 1:9, 1:9]
    assert not inp.is_contiguous()
    inp_snapshot = utils.to_reference(inp.clone())
    ref_inp = utils.to_reference(inp, True)

    ref_out, ref_indices = torch.ops.aten.max_pool3d_with_indices(
        ref_inp, 3, 2, 1, 1, False
    )
    res_out, res_indices = flag_gems.max_pool3d_with_indices(inp, 3, 2, 1, 1, False)

    utils.gems_assert_equal(inp, inp_snapshot)
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_equal(res_indices.to(torch.int64), ref_indices.to(torch.int64))


@pytest.mark.max_pool3d_with_indices
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_pool3d_with_indices_empty(dtype):
    """Verify empty 5-D batch tensors return properly shaped empty outputs."""
    inp = torch.empty((0, 3, 8, 8, 8), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out, ref_indices = torch.ops.aten.max_pool3d_with_indices(
        ref_inp, 3, 2, 1, 1, False
    )
    res_out, res_indices = flag_gems.max_pool3d_with_indices(inp, 3, 2, 1, 1, False)

    assert res_out.shape == ref_out.shape
    assert res_indices.shape == ref_indices.shape
    assert res_indices.dtype == torch.int64


@pytest.mark.max_pool3d_with_indices
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_pool3d_with_indices_ascend_edge_contracts(dtype):
    """Verify NaN propagation, all -inf windows, 4-D input, empty stride, and padded dilation."""
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend-specific edge contract coverage")

    # 1. NaN propagation (last NaN in scan order) & all -inf (first valid index)
    inp_special = torch.tensor(
        [
            [
                [
                    [[float("nan"), 5.0], [10.0, float("nan")]],
                    [[1.0, 2.0], [3.0, 4.0]],
                ],
                [
                    [[float("-inf"), float("-inf")], [float("-inf"), float("-inf")]],
                    [[float("-inf"), float("-inf")], [float("-inf"), float("-inf")]],
                ],
            ]
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_out, ref_idx = torch.ops.aten.max_pool3d_with_indices(
        inp_special.cpu().to(torch.float32), 2, 2, 0, 1, False
    )
    res_out, res_idx = flag_gems.max_pool3d_with_indices(inp_special, 2, 2, 0, 1, False)
    utils.gems_assert_equal(res_out.to(torch.float32), ref_out, equal_nan=True)
    utils.gems_assert_equal(res_idx.to(torch.int64), ref_idx.to(torch.int64))

    # 2. 4-D (C, D, H, W) input and empty stride=[] (ATen default = kernel_size)
    inp_4d = torch.randn((4, 6, 8, 8), dtype=dtype, device=flag_gems.device)
    ref_out4, ref_idx4 = torch.ops.aten.max_pool3d_with_indices(
        inp_4d.cpu().to(torch.float32), [2, 2, 2], [], [0, 0, 0], [1, 1, 1], False
    )
    res_out4, res_idx4 = flag_gems.max_pool3d_with_indices(
        inp_4d, [2, 2, 2], [], [0, 0, 0], [1, 1, 1], False
    )
    utils.gems_assert_close(res_out4, ref_out4, dtype)
    utils.gems_assert_equal(res_idx4.to(torch.int64), ref_idx4.to(torch.int64))

    # 3. Padded dilation (exercises general fallback kernel cleanly)
    inp_dil = torch.randn((1, 2, 7, 7, 7), dtype=dtype, device=flag_gems.device)
    ref_od, ref_id = torch.ops.aten.max_pool3d_with_indices(
        inp_dil.cpu().to(torch.float32), 2, 1, 1, 2, False
    )
    res_od, res_id = flag_gems.max_pool3d_with_indices(inp_dil, 2, 1, 1, 2, False)
    utils.gems_assert_close(res_od, ref_od, dtype)
    utils.gems_assert_equal(res_id.to(torch.int64), ref_id.to(torch.int64))


@pytest.mark.max_pool3d_with_indices
@pytest.mark.parametrize(
    "shape, kernel_size, stride",
    [((1, 1, 2, 8, 2200), 2, 2), ((1, 1, 2, 4, 1500), 2, 2)],
)
def test_max_pool3d_with_indices_large_axis_branches(shape, kernel_size, stride):
    """Exercise inner-slice and fp32 intermediate-index branches."""
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(
        inp.cpu() if flag_gems.vendor_name == "ascend" else inp
    )
    ref_out, ref_indices = torch.ops.aten.max_pool3d_with_indices(
        ref_inp, kernel_size, stride, 0, 1, False
    )
    result, indices = flag_gems.max_pool3d_with_indices(
        inp, kernel_size, stride, 0, 1, False
    )
    utils.gems_assert_close(result, ref_out, torch.float32)
    assert torch.equal(indices.to(torch.int64).cpu(), ref_indices.to(torch.int64).cpu())
