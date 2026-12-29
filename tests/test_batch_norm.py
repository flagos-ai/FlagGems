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


def _expected_stats_dtype(fn, dtype):
    if fn.__module__.startswith("flag_gems.ops."):
        return torch.promote_types(dtype, torch.float32)
    return dtype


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

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)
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
    stats_dtype = _expected_stats_dtype(flag_gems.native_batch_norm, dtype)
    utils.gems_assert_close(result[0], ref_result[0], dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(
        result[1], ref_result[1], stats_dtype, reduce_dim=reduce_dim
    )
    utils.gems_assert_close(
        result[2], ref_result[2], stats_dtype, reduce_dim=reduce_dim
    )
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

    stats_dtype = _expected_stats_dtype(flag_gems.native_batch_norm, dtype)
    for actual, expected, expected_dtype in zip(
        result, ref_result, (dtype, stats_dtype, stats_dtype)
    ):
        utils.gems_assert_close(actual, expected, expected_dtype)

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


@pytest.mark.batch_norm
@pytest.mark.native_batch_norm
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "training,with_running_stats", [(True, True), (True, False), (False, True)]
)
def test_batch_norm_saved_stats_dtype(dtype, training, with_running_stats):
    if dtype == torch.float64 and not flag_gems.runtime.device.support_fp64:
        pytest.skip("FP64 not supported")
    if not flag_gems.batch_norm.__module__.startswith("flag_gems.ops."):
        pytest.skip("backend uses vendor batch_norm override")

    device = flag_gems.device
    stats_dtype = torch.promote_types(dtype, torch.float32)
    shape = (4, 8, 12)
    channels = shape[1]
    rng = torch.Generator(device=device).manual_seed(13004)
    x = (torch.randn(shape, generator=rng, device=device) * 0.25 + 8.0).to(dtype)
    w = torch.linspace(0.75, 1.25, channels, device=device, dtype=dtype)
    b = torch.linspace(-0.1, 0.1, channels, device=device, dtype=dtype)
    rm = (
        torch.zeros(channels, device=device, dtype=stats_dtype)
        if with_running_stats
        else None
    )
    rv = (
        torch.ones(channels, device=device, dtype=stats_dtype)
        if with_running_stats
        else None
    )

    _, aten_mean, aten_invstd = torch.ops.aten.native_batch_norm(
        x,
        w,
        b,
        None if rm is None else rm.clone(),
        None if rv is None else rv.clone(),
        training,
        0.1,
        1e-5,
    )
    assert aten_mean.dtype == stats_dtype
    assert aten_invstd.dtype == stats_dtype

    for fn in (flag_gems.batch_norm, flag_gems.native_batch_norm):
        out, save_mean, save_invstd = fn(
            x,
            w,
            b,
            None if rm is None else rm.clone(),
            None if rv is None else rv.clone(),
            training,
            0.1,
            1e-5,
        )
        assert out.dtype == dtype
        assert save_mean.dtype == stats_dtype
        assert save_invstd.dtype == stats_dtype
        assert save_mean.shape == (channels,)
        assert save_invstd.shape == (channels,)
        if training:
            # Verify saved statistics preserve FP32/FP64 precision and satisfy
            # ATen native_batch_norm_backward's saved-statistics dtype check.
            utils.gems_assert_close(
                save_mean, utils.to_reference(aten_mean), stats_dtype
            )
            utils.gems_assert_close(
                save_invstd, utils.to_reference(aten_invstd), stats_dtype
            )
            grad_out = torch.randn_like(x)
            dx, dw, db = torch.ops.aten.native_batch_norm_backward(
                grad_out,
                x,
                w,
                None if rm is None else rm.to(dtype),
                None if rv is None else rv.to(dtype),
                save_mean,
                save_invstd,
                True,
                1e-5,
                [True, True, True],
            )
            assert dx.dtype == dtype
            assert dw.dtype == dtype
            assert db.dtype == dtype


@pytest.mark.batch_norm
@pytest.mark.native_batch_norm
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_batch_norm_saved_stats_shapes_and_empty(dtype):
    if dtype == torch.float64 and not flag_gems.runtime.device.support_fp64:
        pytest.skip("FP64 not supported")
    if not flag_gems.batch_norm.__module__.startswith("flag_gems.ops."):
        pytest.skip("backend uses vendor batch_norm override")

    device = flag_gems.device
    stats_dtype = torch.promote_types(dtype, torch.float32)
    cases = [
        torch.randn((4, 8), device=device, dtype=dtype),
        torch.randn((4, 8, 12), device=device, dtype=dtype),
        torch.randn((4, 12, 8), device=device, dtype=dtype).transpose(1, 2),
        torch.randn((2, 8, 4, 4), device=device, dtype=dtype),
        torch.randn((2, 8, 4, 4), device=device, dtype=dtype).to(
            memory_format=torch.channels_last
        ),
        torch.randn((2, 8, 2, 3, 3), device=device, dtype=dtype),
        torch.empty((4, 0, 6), device=device, dtype=dtype),
    ]
    for x in cases:
        channels = x.shape[1]
        for training in (True, False):
            for affine in (True, False):
                w = torch.ones(channels, device=device, dtype=dtype) if affine else None
                b = (
                    torch.zeros(channels, device=device, dtype=dtype)
                    if affine
                    else None
                )
                rm = torch.zeros(channels, device=device, dtype=stats_dtype)
                rv = torch.ones(channels, device=device, dtype=stats_dtype)
                out, save_mean, save_invstd = flag_gems.batch_norm(
                    x, w, b, rm, rv, training, 0.1, 1e-5
                )
                assert out.shape == x.shape
                assert out.dtype == dtype
                assert save_mean.shape == (channels,)
                assert save_invstd.shape == (channels,)
                assert save_mean.dtype == stats_dtype
                assert save_invstd.dtype == stats_dtype


@pytest.mark.batch_norm
@pytest.mark.batch_norm_backward
@pytest.mark.native_batch_norm_backward
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("spatial", [8, 32])
@pytest.mark.parametrize("seed", [920101, 920102])
def test_batch_norm_shifted_low_precision_backward_accuracy(dtype, spatial, seed):
    if not flag_gems.batch_norm.__module__.startswith("flag_gems.ops."):
        pytest.skip("backend uses vendor batch_norm override")

    device = flag_gems.device
    rng = torch.Generator(device=device).manual_seed(seed)
    shape = (4, 16, spatial)
    x = (torch.randn(shape, generator=rng, device=device) * 0.25 + 8.0).to(dtype)
    grad_out = torch.randn(shape, generator=rng, device=device).to(dtype)
    w = torch.linspace(0.75, 1.25, 16, device=device, dtype=dtype)
    b = torch.linspace(-0.1, 0.1, 16, device=device, dtype=dtype)
    rm0 = torch.zeros(16, device=device, dtype=torch.float32)
    rv0 = torch.ones(16, device=device, dtype=torch.float32)

    y, save_mean, save_invstd = flag_gems.batch_norm(
        x, w, b, rm0.clone(), rv0.clone(), True, 0.1, 1e-5
    )
    assert save_mean.dtype == torch.float32
    assert save_invstd.dtype == torch.float32

    dx, dw, db = flag_gems.batch_norm_backward(
        grad_out,
        x,
        w,
        rm0.clone(),
        rv0.clone(),
        save_mean,
        save_invstd,
        True,
        1e-5,
        [True, True, True],
    )

    ref_args = [v.to(torch.float64).detach().requires_grad_() for v in (x, w, b)]
    ref_out = torch.nn.functional.batch_norm(
        ref_args[0],
        rm0.clone().to(torch.float64),
        rv0.clone().to(torch.float64),
        ref_args[1],
        ref_args[2],
        True,
        0.1,
        1e-5,
    )
    ref_dx, ref_dw, ref_db = torch.autograd.grad(
        ref_out, ref_args, grad_out.to(torch.float64)
    )

    y_rel = ((y.double() - ref_out.detach()).norm() / ref_out.detach().norm()).item()
    dx_rel = ((dx.double() - ref_dx).norm() / ref_dx.norm()).item()
    dw_rel = ((dw.double() - ref_dw).norm() / ref_dw.norm()).item()
    db_rel = ((db.double() - ref_db).norm() / ref_db.norm()).item()
    dw_flips = int((dw.double() * ref_dw < 0).sum().item())

    if dtype == torch.bfloat16:
        assert y_rel < 0.005, f"bf16 y rel L2 too high: {y_rel:.6f}"
        assert dx_rel < 0.005, f"bf16 dx rel L2 too high: {dx_rel:.6f}"
        assert dw_rel < 0.008, f"bf16 dw rel L2 too high: {dw_rel:.6f}"
        assert db_rel < 0.008, f"bf16 db rel L2 too high: {db_rel:.6f}"
    else:
        assert y_rel < 0.0008, f"fp16 y rel L2 too high: {y_rel:.6f}"
        assert dx_rel < 0.0008, f"fp16 dx rel L2 too high: {dx_rel:.6f}"
        assert dw_rel < 0.0015, f"fp16 dw rel L2 too high: {dw_rel:.6f}"
        assert db_rel < 0.0015, f"fp16 db rel L2 too high: {db_rel:.6f}"
    assert dw_flips == 0, f"unexpected dw sign flips: {dw_flips}"
