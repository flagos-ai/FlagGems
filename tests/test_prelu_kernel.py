import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _prelu_reference(inp1, inp2):
    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU:
        # Ascend aclnnPrelu only accepts scalar or per-channel 1-D weights and
        # rejects same-shape / general broadcast weights with 161002.
        return torch.ops.aten._prelu_kernel(inp1.cpu(), inp2.cpu())
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        # Enflame device aten _prelu_kernel aborts on two-axis broadcast and uses x >= 0 at x == 0.
        return torch.ops.aten._prelu_kernel(inp1.cpu(), inp2.cpu())
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)
    return torch.ops.aten._prelu_kernel(ref_inp1, ref_inp2)


@pytest.mark.prelu_kernel
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel(shape, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = _prelu_reference(inp1, inp2)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems._prelu_kernel)
    ):
        res_out = flag_gems._prelu_kernel(inp1, inp2)

    assert (
        f"{utils.gems_log_prefix(flag_gems._prelu_kernel)} _PRELU_KERNEL" in caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.prelu_kernel
@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((8, 16, 32), (1,)),
        ((8, 16, 32), ()),
        ((64, 128), (1, 128)),
        ((4, 16, 64), (1, 16, 1)),
        ((16, 1), (1, 32)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_broadcast(shape1, shape2, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and shape1 == (16, 1)
        and shape2 == (1, 32)
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side ATen _prelu_kernel aborts on broadcast "
            "shape (16, 1) x (1, 32); passes under --ref cpu"
        )
    inp1 = torch.randn(shape1, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape2, dtype=dtype, device=flag_gems.device)

    ref_out = _prelu_reference(inp1, inp2)
    res_out = flag_gems._prelu_kernel(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.prelu_kernel
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_noncontiguous_and_empty(dtype):
    base1 = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    base2 = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    inp1 = base1.t()[::2, ::3]
    inp2 = base2.t()[::2, ::3]

    ref_out = _prelu_reference(inp1, inp2)
    res_out = flag_gems._prelu_kernel(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)

    empty1 = torch.empty((0, 16), dtype=dtype, device=flag_gems.device)
    empty2 = torch.empty((0, 16), dtype=dtype, device=flag_gems.device)
    res_empty = flag_gems._prelu_kernel(empty1, empty2)
    assert res_empty.shape == (0, 16)
    assert res_empty.dtype == dtype


@pytest.mark.prelu_kernel
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_prelu_kernel_special_values(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen _prelu_kernel uses x >= 0 for zero "
            "inputs, diverging from CPU ATen x > 0 semantics"
        )
    xs = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            1.0,
            -1.0,
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    ws = torch.tensor(
        [
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            0.25,
            0.25,
            0.25,
            float("inf"),
            float("inf"),
            0.0,
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_out = _prelu_reference(xs, ws)
    res_out = flag_gems._prelu_kernel(xs, ws)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.prelu_kernel
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend int16 support regression (aclnnPrelu rejects DT_INT16)",
)
@pytest.mark.parametrize("shape", [(17,), (64, 64), (4, 16, 32)])
def test_prelu_kernel_ascend_int16(shape):
    inp1_cpu = torch.randint(-32768, 32768, shape, dtype=torch.int16)
    inp2_cpu = torch.randint(-128, 128, shape, dtype=torch.int16)
    if inp1_cpu.numel() >= 4:
        flat1 = inp1_cpu.reshape(-1)
        flat2 = inp2_cpu.reshape(-1)
        flat1[0], flat2[0] = -32768, -1
        flat1[1], flat2[1] = 0, -32768
        flat1[2], flat2[2] = 1, -32768
        flat1[3], flat2[3] = 32767, 0
    ref_out = torch.where(
        inp1_cpu.to(torch.int32) > 0,
        inp1_cpu.to(torch.int32),
        inp1_cpu.to(torch.int32) * inp2_cpu.to(torch.int32),
    ).to(torch.int16)

    res_out = flag_gems._prelu_kernel(
        inp1_cpu.to(flag_gems.device), inp2_cpu.to(flag_gems.device)
    )
    utils.gems_assert_equal(res_out, ref_out)
