import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

LOGDET_SHAPES = (
    [(2, 2), (16, 16)]
    if QUICK_MODE
    else [
        (1, 1),
        (2, 2),
        (3, 3),
        (5, 5),
        (8, 8),
        (16, 16),
    ]
)
LOGDET_BATCH_SHAPES = (
    [(2, 3, 8, 8)]
    if QUICK_MODE
    else [(2, 3, 3), (4, 8, 8), (2, 3, 16, 16), (128, 8, 8)]
)
REAL_DTYPES = [torch.float32] + ([torch.float64] if utils.fp64_is_supported else [])
COMPLEX_DTYPES = [torch.complex64] + (
    [torch.complex128] if utils.fp64_is_supported else []
)


def _positive_definite(shape, dtype):
    n = shape[-1]
    matrix = torch.randn(shape, dtype=dtype, device=flag_gems.device) / math.sqrt(n)
    eye = torch.eye(n, dtype=dtype, device=flag_gems.device)
    return matrix @ matrix.transpose(-2, -1) + eye


def _reference_logdet(inp):
    if (
        flag_gems.vendor_name == "mthreads"
        and inp.device.type == "cpu"
        and not torch._C.has_lapack
    ):
        # The MUSA PyTorch CPU build has no LAPACK. slogdet preserves tiny
        # determinants and distinguishes negative from singular matrices.
        import numpy as np

        matrix = inp.numpy()
        sign, logabsdet = np.linalg.slogdet(matrix)
        reference = np.asarray(
            np.where(sign < 0, np.nan, logabsdet), dtype=matrix.dtype
        )
        return torch.from_numpy(reference)
    return torch.logdet(inp)


def _assert_logdet_close(result, reference, dtype, n):
    utils.gems_assert_close(result, reference, dtype, reduce_dim=n)


@pytest.mark.logdet
@pytest.mark.parametrize("shape", LOGDET_SHAPES)
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_positive_definite(shape, dtype):
    inp = _positive_definite(shape, dtype)
    ref_inp = utils.to_reference(inp)
    reference = _reference_logdet(ref_inp)

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    _assert_logdet_close(result, reference, dtype, shape[-1])


@pytest.mark.logdet
@pytest.mark.parametrize("shape", LOGDET_BATCH_SHAPES)
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_batch(shape, dtype):
    inp = _positive_definite(shape, dtype)
    ref_inp = utils.to_reference(inp)
    reference = _reference_logdet(ref_inp)

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    _assert_logdet_close(result, reference, dtype, shape[-1])


@pytest.mark.logdet
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is not supported")
def test_logdet_fp64_large_batch_4x4():
    inp = _positive_definite((4096, 4, 4), torch.float64)
    scales = torch.where(
        torch.arange(4096, device=flag_gems.device) % 2 == 0,
        torch.tensor(1e100, dtype=torch.float64, device=flag_gems.device),
        torch.tensor(1e-100, dtype=torch.float64, device=flag_gems.device),
    )
    inp *= scales[:, None, None]
    ref_inp = utils.to_reference(inp)
    reference = _reference_logdet(ref_inp)

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    _assert_logdet_close(result, reference, torch.float64, 4)


@pytest.mark.logdet
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is not supported")
def test_logdet_fp64_large_batch_4x4_nonfinite():
    diagonal = torch.ones((4096, 4), dtype=torch.float64, device=flag_gems.device)
    diagonal[:, 0] = float("inf")
    inp = torch.diag_embed(diagonal)
    reference = _reference_logdet(utils.to_reference(inp))

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    utils.gems_assert_equal(result, reference)


@pytest.mark.logdet
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is not supported")
@pytest.mark.parametrize("case", ["permuted_inf", "ill_conditioned"])
def test_logdet_fp64_large_batch_4x4_stable_lu(case):
    inp = torch.eye(4, dtype=torch.float64, device=flag_gems.device)
    if case == "permuted_inf":
        inp[0, 0] = float("inf")
        inp = inp[[1, 2, 0, 3]]
    else:
        inp.fill_(1.0)
        inp[1, 1] += 1e-7
        inp[2, 2] += 1e-7
        inp[3, 3] += 1e-7
    inp = inp.repeat(4096, 1, 1)
    reference = _reference_logdet(utils.to_reference(inp))
    result = flag_gems.logdet(inp)
    assert result.device == inp.device
    utils.gems_assert_close(result, reference, torch.float64, equal_nan=True)


@pytest.mark.logdet
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is not supported")
def test_logdet_fp64_large_batch_4x4_pathological():
    inp = torch.eye(4, dtype=torch.float64, device=flag_gems.device).repeat(4096, 1, 1)
    inp[:1366, 3, 3] = 1e-200
    inp[1366:2731, 0, 0] = -1.0
    inp[2731:, 3, :] = 0.0
    reference = _reference_logdet(utils.to_reference(inp))

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    utils.gems_assert_close(
        result, reference, torch.float64, equal_nan=True, reduce_dim=4
    )


@pytest.mark.logdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_negative_and_singular(dtype):
    positive = _positive_definite((3, 4, 4), dtype)
    negative = positive.clone()
    negative[..., [0, 1], :] = negative[..., [1, 0], :]
    singular = positive.clone()
    singular[..., 0, :] = 0
    inp = torch.cat((negative, singular), dim=0)
    ref_inp = utils.to_reference(inp)
    reference = _reference_logdet(ref_inp)

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    utils.gems_assert_equal(result, reference, equal_nan=True)


@pytest.mark.logdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_tiny_nonzero_pivots(dtype):
    tiny = 1e-20 if dtype == torch.float32 else 1e-200
    diagonal = torch.tensor([tiny, 2.0, 3.0], dtype=dtype, device=flag_gems.device)
    inp = torch.diag(diagonal)
    if flag_gems.vendor_name == "ascend":
        # Independent analytic reference, without a native NPU determinant.
        reference = torch.tensor(math.log(tiny) + math.log(6.0), dtype=dtype)
    else:
        reference = _reference_logdet(utils.to_reference(inp))

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    _assert_logdet_close(result, reference, dtype, 3)
    assert torch.isfinite(result)


@pytest.mark.logdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_noncontiguous_and_exported_api(dtype):
    base = _positive_definite((3, 7, 7), dtype)
    inp = base.transpose(-2, -1)
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp)
    reference = _reference_logdet(ref_inp)

    result = flag_gems.logdet(inp)
    assert result.device == inp.device

    _assert_logdet_close(result, reference, dtype, 7)


@pytest.mark.logdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_empty(dtype):
    for shape in ((0, 0), (3, 0, 0), (0, 4, 4)):
        inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
        if flag_gems.vendor_name == "ascend":
            reference = torch.zeros(shape[:-2], dtype=dtype)
        else:
            reference = _reference_logdet(utils.to_reference(inp))

        result = flag_gems.logdet(inp)
        assert result.device == inp.device

        utils.gems_assert_equal(result, reference)
        if flag_gems.vendor_name == "ascend":
            assert not torch.signbit(result.cpu()).any()


@pytest.mark.logdet
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend pivot selection")
def test_logdet_ascend_pivot_signs():
    diag = torch.tensor([1e-20, -1e-20, 0.0, float("nan")], dtype=torch.float32)
    inp = torch.diag_embed(torch.stack((diag, torch.ones_like(diag)), dim=1))
    # Swapping rows reverses the sign without changing the log magnitude.
    inp = torch.cat((inp, inp.flip(1)))
    reference = torch.logdet(inp.double())
    result = flag_gems.logdet(inp.to(flag_gems.device))
    utils.gems_assert_close(result, reference, torch.float32, equal_nan=True)


@pytest.mark.logdet
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend cannot construct the complex eye input for this rejection test",
)
def test_logdet_rejects_complex(dtype):
    input_device = "cpu" if flag_gems.vendor_name == "ascend" else flag_gems.device
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    real = torch.randn((2, 4, 4), dtype=real_dtype, device=input_device)
    imag = torch.randn_like(real)
    inp = torch.complex(real, imag) + 4 * torch.eye(4, dtype=dtype, device=input_device)
    if flag_gems.vendor_name == "ascend":
        inp = inp.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="complex inputs are not supported"):
        flag_gems.logdet(inp)


@pytest.mark.logdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_logdet_rejects_autograd(dtype):
    inp = _positive_definite((4, 4), dtype).detach().requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd is not supported"):
        flag_gems.logdet(inp)


@pytest.mark.logdet
def test_logdet_errors():
    invalid_inputs = [
        torch.randn((3,), device=flag_gems.device),
        torch.randn((3, 4), device=flag_gems.device),
        torch.ones((3, 3), dtype=torch.int32, device=flag_gems.device),
        torch.randn((3, 3), dtype=torch.float16, device=flag_gems.device),
        torch.randn((64, 64), dtype=torch.float32, device=flag_gems.device),
    ]
    if utils.fp64_is_supported:
        invalid_inputs.append(
            torch.randn((32, 32), dtype=torch.float64, device=flag_gems.device)
        )
    for inp in invalid_inputs:
        with pytest.raises(RuntimeError):
            flag_gems.logdet(inp)
