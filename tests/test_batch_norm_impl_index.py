import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"
# Backends whose device torch._batch_norm_impl_index disagrees with PyTorch's
# CPU semantics: Ascend reports the variance in the save_var slot instead of
# invstd; evaluate the reference on CPU there (as Kunlunxin already does).
REFERENCE_ON_CPU = flag_gems.vendor_name in ("ascend", "kunlunxin")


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

    if REFERENCE_ON_CPU and ref_inp.device.type != "cpu":
        # Device references on these backends disagree with PyTorch's CPU
        # semantics: Ascend reports the variance in the save_var slot instead
        # of invstd, and XPU's native _batch_norm_impl_index updates running_var
        # with the biased variance, while ATen's CPU/CUDA contract and the
        # FlagGems vendor kernel use the unbiased estimate (count / (count - 1)).
        # Evaluate the reference on CPU in fp64, as the --ref cpu lane does.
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

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_save_mean, ref_save_mean, dtype)
    utils.gems_assert_close(res_save_var, ref_save_var, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


@pytest.mark.batch_norm_impl_index
@pytest.mark.skipif(
    not IS_KUNLUNXIN,
    reason="strided running-stat views are a Kunlunxin regression test",
)
@pytest.mark.parametrize("shape", [(8, 8, 4, 4), (8, 6, 4, 4), (64, 6, 4, 4)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_batch_norm_impl_index_strided_running_stats(shape, dtype):
    C = shape[1]

    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
    bias = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
    running_mean_buf = torch.zeros(2 * C, dtype=dtype, device=flag_gems.device)
    running_var_buf = torch.ones(2 * C, dtype=dtype, device=flag_gems.device)
    running_mean_buf[1::2] = 0.5
    running_var_buf[1::2] = 0.5
    running_mean = running_mean_buf[::2]
    running_var = running_var_buf[::2]
    untouched_mean = running_mean_buf[1::2].clone()
    untouched_var = running_var_buf[1::2].clone()

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    if REFERENCE_ON_CPU and ref_inp.device.type != "cpu":
        ref_inp = ref_inp.cpu()
        ref_weight = ref_weight.cpu()
        ref_bias = ref_bias.cpu()
        ref_running_mean = ref_running_mean.cpu()
        ref_running_var = ref_running_var.cpu()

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
        1e-5,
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
        1e-5,
        True,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_save_mean, ref_save_mean, dtype)
    utils.gems_assert_close(res_save_var, ref_save_var, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)
    utils.gems_assert_equal(untouched_mean.cpu(), running_mean_buf[1::2].cpu())
    utils.gems_assert_equal(untouched_var.cpu(), running_var_buf[1::2].cpu())
