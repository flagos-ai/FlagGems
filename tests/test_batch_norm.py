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
    DIMS_LIST = [1]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]

SHAPES = [
    (16, 3),
    (32, 32, 32),
    (8, 32, 224, 224),
    (2050, 16, 32, 32),
    (8, 16, 3, 224, 224),
]


@pytest.mark.native_batch_norm
# Cover representative 3D and 4D batch-normalization inputs.
@pytest.mark.parametrize("shape", [(4, 3, 8, 8), (2, 4, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_batch_norm(shape, dtype, affine, caplog):
    channel_count = shape[1]
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(channel_count, dtype=dtype, device=flag_gems.device)
        if affine
        else None
    )
    bias = torch.randn_like(weight) if affine else None
    running_mean = torch.zeros(channel_count, dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(channel_count, dtype=dtype, device=flag_gems.device)

    # KLX eager updates running_var with the biased variance. The PyTorch
    # training contract uses the unbiased estimate for this in-place update.
    def reference(t):
        if t is not None and flag_gems.vendor_name == "kunlunxin":
            return t.cpu().double()
        return utils.to_reference(t, True)

    ref_inp = reference(inp)
    ref_weight = reference(weight)
    ref_bias = reference(bias)
    ref_running_mean = reference(running_mean)
    ref_running_var = reference(running_var)
    ref_result = torch.ops.aten.native_batch_norm.default(
        ref_inp,
        ref_weight,
        ref_bias,
        ref_running_mean,
        ref_running_var,
        True,
        0.1,
        1e-5,
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.native_batch_norm)
    ):
        result = flag_gems.native_batch_norm(
            inp,
            weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
        )

    assert (
        f"{utils.gems_log_prefix(flag_gems.native_batch_norm)} NATIVE_BATCH_NORM"
        in caplog.text
    )
    assert len(result) == len(ref_result) == 3
    reduce_dim = math.prod(shape) // channel_count
    utils.gems_assert_close(result[0], ref_result[0], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(result[1], ref_result[1], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(result[2], ref_result[2], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


@pytest.mark.batch_norm
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_batch_norm(shape, dtype, affine):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(23)
        torch.mlu.manual_seed_all(23)

    C = shape[1]
    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    weight = None
    bias = None
    if affine:
        weight = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
        bias = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)

    running_mean = torch.zeros(size=(C,), dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(size=(C,), dtype=dtype, device=flag_gems.device)

    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    ref_out = torch.nn.functional.batch_norm(
        ref_inp,
        ref_running_mean,
        ref_running_var,
        weight=ref_weight,
        bias=ref_bias,
        eps=eps,
    )

    res_out = flag_gems.native_batch_norm(
        inp,
        weight,
        bias,
        running_mean,
        running_var,
        False,
        0.1,
        eps,
    )[0]

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


@pytest.mark.batch_norm_backward
@pytest.mark.native_batch_norm_backward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_batch_norm_backward(shape, dtype, affine):
    C = shape[1]
    res_grad = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    res_inp = torch.randn_like(res_grad)
    res_weight = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    res_running_mean = torch.zeros(size=(C,), dtype=dtype, device=flag_gems.device)
    res_running_var = torch.ones(size=(C,), dtype=dtype, device=flag_gems.device)
    res_save_mean = torch.randn(C, dtype=torch.float32, device=flag_gems.device)
    res_save_invstd = torch.randn(C, dtype=torch.float32, device=flag_gems.device)

    ref_grad = utils.to_reference(res_grad, True)
    ref_inp = utils.to_reference(res_inp, True)
    ref_weight = utils.to_reference(res_weight, True)
    ref_running_mean = utils.to_reference(res_running_mean, True)
    ref_running_var = utils.to_reference(res_running_var, True)
    ref_save_mean = utils.to_reference(res_save_mean, True)
    ref_save_invstd = utils.to_reference(res_save_invstd, True)

    train = True
    eps = 1e-05
    if affine:
        output_mask = [True, True, True]
    else:
        output_mask = [True, False, False]

    (
        ref_in_grad,
        ref_weight_grad,
        ref_bias_grad,
    ) = torch.ops.aten.native_batch_norm_backward(
        ref_grad,
        ref_inp,
        ref_weight,
        ref_running_mean,
        ref_running_var,
        ref_save_mean,
        ref_save_invstd,
        train,
        eps,
        output_mask,
    )
    (
        res_in_grad,
        res_weight_grad,
        res_bias_grad,
    ) = flag_gems.batch_norm_backward(
        res_grad,
        res_inp,
        res_weight,
        res_running_mean,
        res_running_var,
        res_save_mean,
        res_save_invstd,
        train,
        eps,
        output_mask,
    )

    reduce_dim = math.prod(shape) // C
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=reduce_dim)
    if affine:
        utils.gems_assert_close(
            res_weight_grad, ref_weight_grad, dtype, reduce_dim=reduce_dim
        )
        utils.gems_assert_close(
            res_bias_grad, ref_bias_grad, dtype, reduce_dim=reduce_dim
        )


@pytest.mark.native_batch_norm
@pytest.mark.parametrize("shape", [(4, 3, 8, 8), (2, 4, 16)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_native_batch_norm_no_running_stats(shape, dtype, affine):
    channel_count = shape[1]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    original = utils.to_reference(inp).clone()

    weight = (
        torch.randn(channel_count, dtype=dtype, device=flag_gems.device)
        if affine
        else None
    )
    bias = torch.randn_like(weight) if affine else None

    ref_result = torch.ops.aten.native_batch_norm.default(
        utils.to_reference(inp, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True),
        None,
        None,
        True,
        0.1,
        1e-5,
    )

    result = flag_gems.native_batch_norm(
        inp,
        weight,
        bias,
        None,
        None,
        True,
        0.1,
        1e-5,
    )

    for actual, expected in zip(result, ref_result):
        utils.gems_assert_close(actual, expected, dtype)

    utils.gems_assert_equal(inp, original)


@pytest.mark.native_batch_norm
@pytest.mark.parametrize("missing", ["mean", "var"])
def test_native_batch_norm_mismatched_running_stats(missing):
    channel_count = 3
    inp = torch.randn(
        (4, channel_count, 8, 8),
        dtype=torch.float32,
        device=flag_gems.device,
    )

    running_mean = torch.zeros(
        channel_count, dtype=torch.float32, device=flag_gems.device
    )
    running_var = torch.ones(
        channel_count, dtype=torch.float32, device=flag_gems.device
    )

    if missing == "mean":
        running_mean = None
    else:
        running_var = None

    with pytest.raises(
        ValueError,
        match="running_mean and running_var must either both be None or neither be None",
    ):
        flag_gems.native_batch_norm(
            inp,
            None,
            None,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
        )


@pytest.mark.native_batch_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="the per-dtype fused plan budget is a kunlunxin path",
)
@pytest.mark.parametrize(
    "dtype, expected_plan",
    [
        pytest.param(torch.float32, (64, 16, 1, 11), id="float32"),
        pytest.param(torch.float16, (64, 16, 1, 11), id="float16"),
        pytest.param(torch.bfloat16, None, id="bfloat16"),
    ],
)
def test_native_batch_norm_fused_plan_budget(dtype, expected_plan, caplog, monkeypatch):
    import sys

    nbn_impl = sys.modules[flag_gems.native_batch_norm.__module__]
    shape = (16, 16, 8, 88)  # N=16, C=16, S=704
    batch_dim, feat_dim = shape[0], shape[1]
    spatial_dim = math.prod(shape[2:])
    assert (
        nbn_impl._nbn_fused_plan(
            batch_dim,
            feat_dim,
            spatial_dim,
            max_nit=nbn_impl._nbn_max_nit(dtype),
        )
        == expected_plan
    )

    # Track real launches of the fused kernel: fp32/fp16 must take the
    # S=704 plan, while bfloat16 must stay on the two-launch fallback.
    fused_calls = []
    real_fused_kernel = nbn_impl.native_batch_norm_fused_kernel

    class _CountingFusedKernel:
        def __getitem__(self, grid):
            fused_calls.append(grid)
            return real_fused_kernel[grid]

    monkeypatch.setattr(
        nbn_impl,
        "native_batch_norm_fused_kernel",
        _CountingFusedKernel(),
    )

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(feat_dim, dtype=dtype, device=flag_gems.device)
    bias = torch.randn_like(weight)
    running_mean = torch.zeros(feat_dim, dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(feat_dim, dtype=dtype, device=flag_gems.device)

    # Match test_native_batch_norm: KLX eager updates running_var with the
    # biased variance, so the reference uses the CPU training contract.
    ref_inp = inp.cpu().double()
    ref_weight = weight.cpu().double()
    ref_bias = bias.cpu().double()
    ref_running_mean = running_mean.cpu().double()
    ref_running_var = running_var.cpu().double()
    ref_result = torch.ops.aten.native_batch_norm.default(
        ref_inp,
        ref_weight,
        ref_bias,
        ref_running_mean,
        ref_running_var,
        True,
        0.1,
        1e-5,
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.native_batch_norm)
    ):
        result = flag_gems.native_batch_norm(
            inp,
            weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
        )

    assert (
        f"{utils.gems_log_prefix(flag_gems.native_batch_norm)} NATIVE_BATCH_NORM"
        in caplog.text
    )
    assert fused_calls == ([] if expected_plan is None else [(1,)])
    assert len(result) == len(ref_result) == 3
    reduce_dim = math.prod(shape) // feat_dim
    utils.gems_assert_close(result[0], ref_result[0], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(result[1], ref_result[1], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(result[2], ref_result[2], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)
