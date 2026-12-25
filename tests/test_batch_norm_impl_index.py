import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _expected_stats_dtype(fn, dtype):
    if fn.__module__.startswith("flag_gems.ops."):
        return torch.promote_types(dtype, torch.float32)
    return dtype


@pytest.mark.batch_norm_impl_index
@pytest.mark.parametrize(
    "shape",
    [
        (16, 3),
        (32, 32, 32),
        (8, 32, 224, 224),
        (2050, 16, 32, 32),
        (8, 16, 3, 224, 224),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test__batch_norm_impl_index(shape, dtype, affine):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(23)
        torch.mlu.manual_seed_all(23)
    C = shape[1]

    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    bias = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    running_mean = torch.zeros(size=(C,), dtype=dtype, device=flag_gems.device)
    running_var = torch.ones(size=(C,), dtype=dtype, device=flag_gems.device)

    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    if flag_gems.vendor_name == "kunlunxin" and not utils.TO_CPU:
        # XPU's native _batch_norm_impl_index updates running_var with the
        # biased variance, while ATen's CPU/CUDA contract and the FlagGems
        # vendor kernel use the unbiased estimate (count / (count - 1)).
        # Evaluate the reference on CPU in fp64 on Kunlunxin, as the
        # --ref cpu lane does.
        ref_inp = inp.cpu().to(torch.float64)
        ref_weight = weight.cpu().to(torch.float64) if affine else None
        ref_bias = bias.cpu().to(torch.float64) if affine else None
        ref_running_mean = running_mean.cpu().to(torch.float64)
        ref_running_var = running_var.cpu().to(torch.float64)

    (
        ref_out,
        ref_save_mean,
        ref_save_var,
        ref_reserve,
        ref_impl_index,
    ) = torch._batch_norm_impl_index(
        ref_inp,
        ref_weight,
        ref_bias,
        ref_running_mean,
        ref_running_var,
        True,
        0.1,
        eps,
        True,
    )

    (
        res_out,
        res_save_mean,
        res_save_var,
        res_reserve,
        res_impl_index,
    ) = flag_gems._batch_norm_impl_index(
        inp,
        weight,
        bias,
        running_mean,
        running_var,
        True,
        0.1,
        eps,
        True,
    )

    stats_dtype = _expected_stats_dtype(flag_gems._batch_norm_impl_index, dtype)
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_save_mean, ref_save_mean, stats_dtype)
    utils.gems_assert_close(res_save_var, ref_save_var, stats_dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


@pytest.mark.batch_norm_impl_index
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_impl_index_saved_stats_dtype(dtype, training):
    if dtype == torch.float64 and not flag_gems.runtime.device.support_fp64:
        pytest.skip("FP64 not supported")
    if not flag_gems._batch_norm_impl_index.__module__.startswith("flag_gems.ops."):
        pytest.skip("backend uses vendor _batch_norm_impl_index override")

    device = flag_gems.device
    stats_dtype = torch.promote_types(dtype, torch.float32)
    x = torch.randn((4, 8, 12), dtype=dtype, device=device)
    w = torch.ones(8, dtype=dtype, device=device)
    b = torch.zeros(8, dtype=dtype, device=device)
    rm = torch.zeros(8, dtype=stats_dtype, device=device)
    rv = torch.ones(8, dtype=stats_dtype, device=device)
    out, save_mean, save_invstd, _, _ = flag_gems._batch_norm_impl_index(
        x, w, b, rm, rv, training, 0.1, 1e-5, True
    )
    assert out.dtype == dtype
    assert save_mean.dtype == stats_dtype
    assert save_invstd.dtype == stats_dtype
