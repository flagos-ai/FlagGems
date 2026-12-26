import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# A partial last spatial tile followed by more batch tiles: every Welford lane that
# the tail masks has then seen fewer samples than the tile index.
TAIL_SHAPES = [(2049, 1, 9), (4096, 2, 2, 2, 3), (128, 3, 9, 9), (100, 64, 7, 7)]


@pytest.mark.batch_norm_impl_index
@pytest.mark.parametrize("shape", TAIL_SHAPES)
def test__batch_norm_impl_index_spatial_tail(shape):
    C = shape[1]
    inp = torch.randn(size=shape, dtype=torch.float32, device=flag_gems.device)
    weight = torch.randn(size=(C,), dtype=torch.float32, device=flag_gems.device)
    bias = torch.randn(size=(C,), dtype=torch.float32, device=flag_gems.device)
    running_mean = torch.zeros(size=(C,), dtype=torch.float32, device=flag_gems.device)
    running_var = torch.ones(size=(C,), dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    if flag_gems.vendor_name in ("ascend", "kunlunxin") and not utils.TO_CPU:
        # torch_npu saves the batch variance where ATen saves the inverse
        # standard deviation, and the XPU op updates the running variance
        # with the biased estimate, so evaluate the reference on CPU in
        # fp64 there, as the --ref cpu lane does.
        ref_inp = inp.cpu().to(torch.float64)
        ref_weight = weight.cpu().to(torch.float64)
        ref_bias = bias.cpu().to(torch.float64)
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
        inp, weight, bias, running_mean, running_var, True, 0.1, 1e-5, True
    )

    dtype = torch.float32
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_save_mean, ref_save_mean, dtype)
    utils.gems_assert_close(res_save_var, ref_save_var, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)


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

    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU:
        # torch_npu saves the batch variance where ATen saves the inverse
        # standard deviation, so evaluate the reference on CPU in fp64 on
        # Ascend, as the --ref cpu lane does.
        ref_inp = inp.cpu().to(torch.float64)
        ref_weight = weight.cpu().to(torch.float64) if affine else None
        ref_bias = bias.cpu().to(torch.float64) if affine else None
        ref_running_mean = running_mean.cpu().to(torch.float64)
        ref_running_var = running_var.cpu().to(torch.float64)
    else:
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

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_save_mean, ref_save_mean, dtype)
    utils.gems_assert_close(res_save_var, ref_save_var, dtype)
    utils.gems_assert_close(running_mean, ref_running_mean, dtype)
    utils.gems_assert_close(running_var, ref_running_var, dtype)
