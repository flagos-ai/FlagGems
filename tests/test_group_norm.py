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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.native_group_norm
# Cover one-, two-, and three-dimensional spatial normalization inputs.
@pytest.mark.parametrize(
    "shape, num_groups",
    [((2, 4, 8), 2), ((2, 4, 4, 4), 2), ((2, 4, 2, 2, 2), 2)],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_group_norm(shape, num_groups, dtype, affine, caplog):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    channel_count = shape[1]
    weight = (
        torch.randn(channel_count, dtype=dtype, device=flag_gems.device)
        if affine
        else None
    )
    bias = torch.randn_like(weight) if affine else None
    batch_count = shape[0]
    spatial_size = math.prod(shape[2:])
    eps = 1e-5

    ref_result = torch.ops.aten.native_group_norm.default(
        utils.to_reference(inp, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        batch_count,
        channel_count,
        spatial_size,
        num_groups,
        eps,
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.native_group_norm)
    ):
        result = flag_gems.native_group_norm(
            inp,
            weight,
            bias,
            batch_count,
            channel_count,
            spatial_size,
            num_groups,
            eps,
        )

    assert (
        f"{utils.gems_log_prefix(flag_gems.native_group_norm)} NATIVE_GROUP_NORM"
        in caplog.text
    )
    assert len(result) == len(ref_result) == 3
    reduce_dim = (channel_count // num_groups) * spatial_size
    for actual, expected in zip(result, ref_result):
        utils.gems_assert_close(actual, expected, dtype, reduce_dim=reduce_dim)


@pytest.mark.group_norm
@pytest.mark.parametrize(
    "N, C, H, W, num_groups",
    [
        (16, 3, 16, 16, 1),
        (32, 32, 32, 32, 8),
        (1, 32, 32, 32, 8),
        (1, 32, 32, 32, 16),
        (1, 64, 32, 32, 16),
        (1, 64, 32, 32, 32),
        (1, 64, 32, 32, 64),
    ],
)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_group_norm(N, C, H, W, num_groups, dtype, wb_none):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    res_inp = torch.randn(size=(N, C, H, W), dtype=dtype, device=flag_gems.device)
    if wb_none:
        res_weight = None
        res_bias = None
    else:
        res_weight = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
        res_bias = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(res_inp, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_bias = utils.to_reference(res_bias, True)

    ref_out = torch.nn.functional.group_norm(
        ref_inp, num_groups, weight=ref_weight, bias=ref_bias, eps=eps
    )

    res_out, _, _ = flag_gems.group_norm(
        res_inp,
        res_weight,
        res_bias,
        N,
        C,
        H * W,
        num_groups,
        eps,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.group_norm_backward
@pytest.mark.native_group_norm_backward
@pytest.mark.parametrize(
    "N, C, H, W, num_groups",
    [
        (16, 3, 16, 16, 1),
        (32, 32, 32, 32, 8),
        (1, 32, 32, 32, 8),
        (1, 32, 32, 32, 16),
        (1, 64, 32, 32, 16),
        (1, 64, 32, 32, 32),
        (1, 64, 32, 32, 64),
    ],
)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_group_norm_backward(N, C, H, W, num_groups, dtype, wb_none):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    res_inp = torch.randn(size=(N, C, H, W), dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_inp)
    res_mean = torch.randn([N, num_groups], dtype=dtype, device=flag_gems.device)
    res_rstd = torch.randn([N, num_groups], dtype=dtype, device=flag_gems.device)

    if wb_none:
        res_weight = None
        output_mask = [True, False, False]
    else:
        res_weight = torch.randn(C, dtype=dtype, device=flag_gems.device)
        output_mask = [True, True, True]

    ref_inp = utils.to_reference(res_inp, True)
    ref_grad = utils.to_reference(res_grad, True)
    ref_mean = utils.to_reference(res_mean, True)
    ref_rstd = utils.to_reference(res_rstd, True)
    ref_weight = utils.to_reference(res_weight, True)

    group_size = C // num_groups
    HxW = H * W

    (
        ref_in_grad,
        ref_weight_grad,
        ref_bias_grad,
    ) = torch.ops.aten.native_group_norm_backward(
        ref_grad,
        ref_inp,
        ref_mean,
        ref_rstd,
        ref_weight,
        N,
        C,
        HxW,
        num_groups,
        output_mask,
    )
    (
        res_in_grad,
        res_weight_grad,
        res_bias_grad,
    ) = flag_gems.group_norm_backward(
        res_grad,
        res_inp,
        res_mean,
        res_rstd,
        res_weight,
        N,
        C,
        HxW,
        num_groups,
        output_mask,
    )
    utils.gems_assert_close(
        res_in_grad, ref_in_grad, dtype, reduce_dim=group_size * HxW
    )
    if not wb_none:
        utils.gems_assert_close(
            res_weight_grad, ref_weight_grad, dtype, reduce_dim=N * HxW
        )
        utils.gems_assert_close(res_bias_grad, ref_bias_grad, dtype, reduce_dim=N * HxW)


@pytest.mark.group_norm
@pytest.mark.parametrize(
    "N, C, H, W, num_groups",
    [
        (1, 6, 2, 2, 2),
        (2, 12, 4, 4, 4),
        (2, 15, 3, 5, 3),
        (2, 24, 4, 4, 4),
        (2, 21, 2, 7, 3),
    ],
)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_group_norm_non_pow2_group_size_multi_group(
    N, C, H, W, num_groups, dtype, wb_none
):
    torch.manual_seed(0)
    group_size = C // num_groups
    res_inp = torch.randn(size=(N, C, H, W), dtype=dtype, device=flag_gems.device)
    # Give adjacent groups distinct offsets so any cross-group read or write race is unmistakable.
    for g in range(num_groups):
        res_inp[:, g * group_size : (g + 1) * group_size] += (g + 1) * 10.0

    if wb_none:
        res_weight = None
        res_bias = None
    else:
        res_weight = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
        res_bias = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(res_inp, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_bias = utils.to_reference(res_bias, True)

    ref_out, ref_mean, ref_rstd = torch.ops.aten.native_group_norm(
        ref_inp, ref_weight, ref_bias, N, C, H * W, num_groups, eps
    )
    res_out, res_mean, res_rstd = flag_gems.group_norm(
        res_inp, res_weight, res_bias, N, C, H * W, num_groups, eps
    )

    reduce_dim = group_size * H * W
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(res_mean, ref_mean, dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(res_rstd, ref_rstd, dtype, reduce_dim=reduce_dim)


@pytest.mark.group_norm_backward
@pytest.mark.parametrize(
    "N, C, H, W, num_groups",
    [
        (1, 6, 2, 2, 2),
        (2, 12, 4, 4, 4),
        (2, 15, 10, 15, 3),
    ],
)
@pytest.mark.parametrize("wb_none", [False, True])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_group_norm_backward_kernel_non_pow2_group_size_multi_group(
    N, C, H, W, num_groups, dtype, wb_none
):
    import triton

    from flag_gems.ops.groupnorm import (  # noqa: flag_gems_dispatch
        group_norm_backward_kernel,
    )

    torch.manual_seed(0)
    group_size = C // num_groups
    HxW = H * W
    res_inp = torch.randn(size=(N, C, H, W), dtype=dtype, device=flag_gems.device)
    for g in range(num_groups):
        res_inp[:, g * group_size : (g + 1) * group_size] += (g + 1) * 10.0
    res_grad = torch.randn_like(res_inp)
    res_weight = (
        None
        if wb_none
        else torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
    )

    ref_inp = utils.to_reference(res_inp, True)
    ref_grad = utils.to_reference(res_grad, True)
    ref_weight = utils.to_reference(res_weight, True)

    _, computed_mean, computed_rstd = torch.ops.aten.native_group_norm(
        ref_inp, ref_weight, None, N, C, HxW, num_groups, 1e-5
    )
    res_mean = computed_mean.to(device=flag_gems.device, dtype=dtype).contiguous()
    res_rstd = computed_rstd.to(device=flag_gems.device, dtype=dtype).contiguous()
    ref_mean = utils.to_reference(res_mean, True)
    ref_rstd = utils.to_reference(res_rstd, True)
    ref_in_grad, _, _ = torch.ops.aten.native_group_norm_backward(
        ref_grad,
        ref_inp,
        ref_mean,
        ref_rstd,
        ref_weight,
        N,
        C,
        HxW,
        num_groups,
        [True, False, False],
    )

    res_in_grad = torch.empty_like(res_inp)
    group_norm_backward_kernel[(N * num_groups,)](
        res_grad.contiguous(),
        res_inp.contiguous(),
        None if res_weight is None else res_weight.contiguous(),
        res_mean,
        res_rstd,
        num_groups,
        group_size,
        res_in_grad,
        C,
        HxW,
        BLOCK_GROUP_SIZE=triton.next_power_of_2(group_size),
        BLOCK_HW_SIZE=128,
    )
    utils.gems_assert_close(
        res_in_grad, ref_in_grad, dtype, reduce_dim=group_size * HxW
    )
