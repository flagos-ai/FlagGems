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
from . import conftest as cfg


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize(
    "shape",
    [
        (0,),
        (1,),
        (2, 3),
        (32, 17),
        (4, 8, 16),
        (2, 3, 16, 16),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss(shape, dtype, reduction, beta):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if len(shape) >= 2 and shape[0] > 0:
        inp = inp.transpose(0, 1).contiguous().transpose(0, 1)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.ops.aten.smooth_l1_loss(ref_inp, ref_target, reduction, beta).to(
        dtype
    )

    res_out = flag_gems.smooth_l1_loss(inp, target, reduction, beta)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss_backward
@pytest.mark.parametrize(
    "shape,target_shape",
    [
        ((0,), (0,)),
        ((1,), (1,)),
        ((2, 3), (2, 3)),
        ((32, 17), (32, 17)),
        ((4, 8, 16), (4, 8, 16)),
        ((2, 3, 16, 16), (2, 3, 16, 16)),
        ((2, 3, 4), (4,)),
        ((2, 1, 4), (3, 4)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_backward(shape, target_shape, dtype, reduction, beta):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn(target_shape, dtype=dtype, device=flag_gems.device)
    if beta == 0.0:
        inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
        target = torch.ones(target_shape, dtype=dtype, device=flag_gems.device)
    out_shape = torch.broadcast_shapes(shape, target_shape)

    if len(shape) >= 2 and shape[0] > 0:
        inp = inp.transpose(0, 1).contiguous().transpose(0, 1)

    if reduction == 0:
        grad_output = torch.randn(out_shape, dtype=dtype, device=flag_gems.device)
        if len(out_shape) >= 2 and out_shape[0] > 0:
            grad_output = grad_output.transpose(0, 1).contiguous().transpose(0, 1)
    else:
        grad_output = torch.randn((), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_grad_output = utils.to_reference(grad_output).to(torch.float32)
    ref_out = torch.ops.aten.smooth_l1_loss_backward(
        ref_grad_output, ref_inp, ref_target, reduction, beta
    ).to(dtype)

    res_out = flag_gems.smooth_l1_loss_backward(
        grad_output, inp, target, reduction, beta
    )

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_backward_scalar_grad_output():
    inp = torch.tensor([-1.0, -0.5, 1.0], device=flag_gems.device)
    target = torch.zeros_like(inp)
    grad_output = torch.tensor(2.0, device=flag_gems.device)
    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_grad_output = utils.to_reference(grad_output).to(torch.float32)

    ref_out = torch.ops.aten.smooth_l1_loss_backward(
        ref_grad_output, ref_inp, ref_target, 0, 0.0
    )
    res_out = flag_gems.smooth_l1_loss_backward(grad_output, inp, target, 0, 0.0)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.smooth_l1_loss_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_backward_beta_zero_equal_inputs_cuda_behavior():
    if cfg.TO_CPU:
        pytest.skip("PyTorch CPU and CUDA differ for beta=0 with equal inputs.")

    inp = torch.zeros((4,), dtype=torch.float32, device=flag_gems.device)
    target = torch.zeros_like(inp)
    grad_output = torch.ones_like(inp)
    ref_out = torch.ops.aten.smooth_l1_loss_backward(grad_output, inp, target, 0, 0.0)

    res_out = flag_gems.smooth_l1_loss_backward(grad_output, inp, target, 0, 0.0)

    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_broadcast(dtype, reduction):
    inp = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device)
    target = torch.randn((4,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.ops.aten.smooth_l1_loss(ref_inp, ref_target, reduction, 1.0).to(
        dtype
    )

    res_out = flag_gems.smooth_l1_loss(inp, target, reduction, 1.0)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_smooth_l1_loss_scalar_promotion_result_dtype(reduction):
    inp = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float16, device=flag_gems.device)
    target = torch.tensor(0.25, dtype=torch.float32, device=flag_gems.device)
    ref_out = torch.ops.aten.smooth_l1_loss(
        utils.to_reference(inp), utils.to_reference(target), reduction, 1.0
    )
    result = flag_gems.smooth_l1_loss(inp, target, reduction, 1.0)
    assert result.dtype == ref_out.dtype == torch.float16
    utils.gems_assert_close(result, ref_out, torch.float16, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_special_values(dtype):
    inp = torch.tensor(
        [0.0, -0.0, 1.0, -2.0, float("inf"), float("-inf"), float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )
    target = torch.tensor(
        [0.0, 1.0, -1.0, -2.0, 1.0, float("-inf"), 0.0],
        dtype=dtype,
        device=flag_gems.device,
    )

    ref_out = torch.ops.aten.smooth_l1_loss(
        utils.to_reference(inp).to(torch.float32),
        utils.to_reference(target).to(torch.float32),
        0,
        1.0,
    ).to(dtype)
    res_out = flag_gems.smooth_l1_loss(inp, target, 0, 1.0)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_out():
    inp = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    out = torch.empty_like(inp)
    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.empty_like(ref_inp)

    torch.ops.aten.smooth_l1_loss.out(ref_inp, ref_target, 0, 0.5, out=ref_out)
    res_out = flag_gems.smooth_l1_loss_out(inp, target, 0, 0.5, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, torch.float32)


@pytest.mark.smooth_l1_loss
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_out_reduced():
    inp = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    out = torch.empty_like(inp)
    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.empty_like(ref_inp)

    torch.ops.aten.smooth_l1_loss.out(ref_inp, ref_target, 1, 1.0, out=ref_out)
    res_out = flag_gems.smooth_l1_loss_out(inp, target, 1, 1.0, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, torch.float32)


@pytest.mark.smooth_l1_loss
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_functional():
    inp = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)

    ref_out = torch.nn.functional.smooth_l1_loss(
        ref_inp, ref_target, reduction="mean", beta=0.5
    )
    res_out = flag_gems.smooth_l1_loss(inp, target, reduction="mean", beta=0.5)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.smooth_l1_loss
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_negative_beta():
    inp = torch.randn((8,), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((8,), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="negative"):
        flag_gems.smooth_l1_loss(inp, target, 1, -1.0)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_out_variants(dtype, reduction, beta, caplog):
    inp = torch.randn((17, 31), dtype=dtype, device=flag_gems.device)
    target = torch.randn((17, 31), dtype=dtype, device=flag_gems.device)
    inp_orig = utils.to_reference(inp.clone())
    target_orig = utils.to_reference(target.clone())

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.empty_like(ref_inp)
    torch.ops.aten.smooth_l1_loss.out(ref_inp, ref_target, reduction, beta, out=ref_out)
    ref_out = ref_out.to(dtype)

    out = torch.empty((31, 17), dtype=dtype, device=flag_gems.device).transpose(0, 1)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.smooth_l1_loss_out)
    ):
        res_out = flag_gems.smooth_l1_loss_out(inp, target, reduction, beta, out=out)

    assert res_out is out
    assert (
        f"{utils.gems_log_prefix(flag_gems.smooth_l1_loss_out)} SMOOTH_L1_LOSS_OUT"
        in caplog.text
    )
    utils.gems_assert_close(out, ref_out, dtype, equal_nan=True, atol=2e-2)
    utils.gems_assert_equal(inp, inp_orig)
    utils.gems_assert_equal(target, target_orig)


@pytest.mark.smooth_l1_loss
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_log_and_alias(caplog):
    inp = torch.randn((64, 37), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((64, 37), dtype=torch.float32, device=flag_gems.device)
    ref_out = torch.ops.aten.smooth_l1_loss(
        utils.to_reference(inp), utils.to_reference(target), 0, 1.0
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.smooth_l1_loss)
    ):
        res_out = flag_gems.smooth_l1_loss(inp, target, 0, 1.0)
    assert (
        f"{utils.gems_log_prefix(flag_gems.smooth_l1_loss)} SMOOTH_L1_LOSS"
        in caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, torch.float32)

    alias_out = inp.clone()
    res_alias = flag_gems.smooth_l1_loss_out(alias_out, target, 0, 1.0, out=alias_out)
    assert res_alias is alias_out
    utils.gems_assert_close(alias_out, ref_out, torch.float32)


@pytest.mark.smooth_l1_loss_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_backward_negative_beta():
    grad_output = torch.randn((), dtype=torch.float32, device=flag_gems.device)
    inp = torch.randn((8,), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((8,), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="negative"):
        flag_gems.smooth_l1_loss_backward(grad_output, inp, target, 1, -1.0)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("shape", [(1024, 513), (262144,)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_large_shapes(shape, dtype, reduction, beta):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.ops.aten.smooth_l1_loss(ref_inp, ref_target, reduction, beta).to(
        dtype
    )

    res_out = flag_gems.smooth_l1_loss(inp, target, reduction, beta)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss_backward
@pytest.mark.parametrize("shape", [(1024, 513), (262144,)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_backward_large_shapes(shape, dtype, reduction, beta):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if beta == 0.0:
        inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
        target = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    if reduction == 0:
        grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        grad_output = torch.randn((), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_grad_output = utils.to_reference(grad_output).to(torch.float32)
    ref_out = torch.ops.aten.smooth_l1_loss_backward(
        ref_grad_output, ref_inp, ref_target, reduction, beta
    ).to(dtype)

    res_out = flag_gems.smooth_l1_loss_backward(
        grad_output, inp, target, reduction, beta
    )

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("non_contig_out", [False, True])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_out_resize_and_noncontig(dtype, reduction, non_contig_out):
    inp = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    target = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    if reduction == 0 and non_contig_out:
        out = torch.empty((64, 32), dtype=dtype, device=flag_gems.device).transpose(
            0, 1
        )
    else:
        out = torch.empty((1,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.empty((1,), dtype=torch.float32, device=ref_inp.device)

    torch.ops.aten.smooth_l1_loss.out(ref_inp, ref_target, reduction, 0.5, out=ref_out)
    res_out = flag_gems.smooth_l1_loss_out(inp, target, reduction, 0.5, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out.to(dtype), dtype, equal_nan=True, atol=2e-2)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_out_empty(reduction):
    inp = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)
    target = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)
    out = torch.empty((4,), dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_target = utils.to_reference(target)
    ref_out = torch.empty((4,), dtype=torch.float32, device=ref_inp.device)

    torch.ops.aten.smooth_l1_loss.out(ref_inp, ref_target, reduction, 1.0, out=ref_out)
    res_out = flag_gems.smooth_l1_loss_out(inp, target, reduction, 1.0, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_string_reductions(reduction):
    inp = torch.randn((16, 32), dtype=torch.float32, device=flag_gems.device)
    target = torch.randn((16, 32), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_target = utils.to_reference(target)

    ref_out = torch.nn.functional.smooth_l1_loss(
        ref_inp, ref_target, reduction=reduction, beta=0.5
    )
    res_out = flag_gems.smooth_l1_loss(inp, target, reduction=reduction, beta=0.5)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.smooth_l1_loss
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_mixed_dtype(reduction):
    inp = torch.randn((32, 64), dtype=torch.float16, device=flag_gems.device)
    target = torch.randn((32, 64), dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).to(torch.float32)
    ref_target = utils.to_reference(target).to(torch.float32)
    ref_out = torch.ops.aten.smooth_l1_loss(ref_inp, ref_target, reduction, 1.0)

    res_out = flag_gems.smooth_l1_loss(inp, target, reduction, 1.0)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, atol=2e-2)


@pytest.mark.smooth_l1_loss_backward
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_smooth_l1_loss_backward_invalid_broadcast_shapes(reduction):
    """Incompatible grad_output shapes must raise RuntimeError rather than reading OOB."""
    inp = torch.ones((3,), dtype=torch.float32, device=flag_gems.device)
    target = torch.zeros((3,), dtype=torch.float32, device=flag_gems.device)
    bad_grad = torch.ones((2,), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.smooth_l1_loss_backward(bad_grad, inp, target, reduction, 1.0)

    empty_inp = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    empty_tgt = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.smooth_l1_loss_backward(
            bad_grad, empty_inp, empty_tgt, reduction, 1.0
        )

    b_inp = torch.ones((2, 3), dtype=torch.float32, device=flag_gems.device)
    b_tgt = torch.zeros((3,), dtype=torch.float32, device=flag_gems.device)
    bad_2d = torch.ones((2, 2), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.smooth_l1_loss_backward(bad_2d, b_inp, b_tgt, reduction, 1.0)

    # Valid extra-dimension broadcast of grad_output matches native ATen.
    extra_grad = torch.ones((2, 3), dtype=torch.float32, device=flag_gems.device)
    ref = torch.ops.aten.smooth_l1_loss_backward(
        utils.to_reference(extra_grad),
        utils.to_reference(inp),
        utils.to_reference(target),
        reduction,
        1.0,
    )
    res = flag_gems.smooth_l1_loss_backward(extra_grad, inp, target, reduction, 1.0)
    assert tuple(res.shape) == tuple(ref.shape)
    utils.gems_assert_close(res, ref, torch.float32)
