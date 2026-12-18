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

# Batched, small and medium square matrices. 64 is the register/tiled boundary
# in the implementation, so it is covered on both sides.
SLOGDET_SHAPES = [(2, 3, 3), (4, 4), (8, 8), (16, 16), (32, 32), (64, 64)]

# Only collect the dtypes the current device can actually run: complex128 needs
# both complex and fp64 support. Ascend slogdet implements fp64 and complex via
# double-float / interleaved Triton-TLE kernels, so all four dtypes are tested.
_ASCEND_FULL = flag_gems.vendor_name == "ascend"

REAL_DTYPES = [torch.float32]
if utils.fp64_is_supported or _ASCEND_FULL:
    REAL_DTYPES.append(torch.float64)

COMPLEX_DTYPES = []
if utils.complex_is_supported or _ASCEND_FULL:
    COMPLEX_DTYPES.append(torch.complex64)
    if utils.fp64_is_supported or _ASCEND_FULL:
        COMPLEX_DTYPES.append(torch.complex128)


class _MusaCpuSlogdet(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        import numpy as np

        values = inp.detach().resolve_conj().resolve_neg().numpy()
        sign, logabsdet = np.linalg.slogdet(values)
        ctx.save_for_backward(inp)
        sign = torch.from_numpy(np.asarray(sign))
        logabsdet = torch.from_numpy(np.asarray(logabsdet))
        ctx.mark_non_differentiable(sign)
        return sign, logabsdet

    @staticmethod
    def backward(ctx, _grad_sign, grad_logabsdet):
        import numpy as np

        (inp,) = ctx.saved_tensors
        values = inp.detach().resolve_conj().resolve_neg().numpy()
        inverse = torch.from_numpy(np.linalg.inv(values))
        return grad_logabsdet[..., None, None] * inverse.mH


def _reference_slogdet(inp):
    if flag_gems.vendor_name == "mthreads":
        # The MUSA solver does not support complex inputs.
        if inp.is_complex():
            inp = inp.cpu()
        if inp.device.type == "cpu" and not torch._C.has_lapack:
            return torch.return_types.linalg_slogdet(_MusaCpuSlogdet.apply(inp))
    return torch.linalg.slogdet(inp)


def _eye(n, dtype, device):
    """Build an identity matrix, falling back to CPU for Ascend FP64/complex."""
    if flag_gems.vendor_name == "ascend" and dtype != torch.float32:
        return torch.eye(n, dtype=dtype, device="cpu").to(device)
    return torch.eye(n, dtype=dtype, device=device)


def _tols(dtype, n):
    """Tolerances scaled by matrix size: LU error grows with the pivot count."""
    if dtype in (torch.float32, torch.complex64):
        return {"rtol": 2e-4 * max(1, n / 8), "atol": 2e-4 * max(1, n / 8)}
    return {"rtol": 1e-9, "atol": 1e-9}


@pytest.mark.slogdet
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet(shape, dtype):
    """Accuracy against the ATen reference for real dtypes."""
    A = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_A = utils.to_reference(A)

    ref = _reference_slogdet(ref_A)
    res_sign, res_logabsdet = flag_gems.slogdet(A)

    n = shape[-1]
    torch.testing.assert_close(
        res_sign.cpu(), ref.sign.cpu().to(res_sign.dtype), **_tols(dtype, n)
    )
    torch.testing.assert_close(
        res_logabsdet.cpu(),
        ref.logabsdet.cpu().to(res_logabsdet.dtype),
        **_tols(dtype, n),
    )


@pytest.mark.slogdet
@pytest.mark.parametrize("shape", [(3, 3), (8, 8), (2, 4, 4)])
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_slogdet_complex(shape, dtype):
    """Complex input: sign is a unit-modulus complex number, logabsdet is real."""
    A = utils.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_A = utils.to_reference(A)

    ref = _reference_slogdet(ref_A)
    res_sign, res_logabsdet = flag_gems.slogdet(A)

    n = shape[-1]
    assert res_sign.dtype == dtype
    assert res_logabsdet.dtype == (
        torch.float32 if dtype == torch.complex64 else torch.float64
    )
    torch.testing.assert_close(res_sign.cpu(), ref.sign.cpu(), **_tols(dtype, n))
    torch.testing.assert_close(
        res_logabsdet.cpu(), ref.logabsdet.cpu(), **_tols(dtype, n)
    )
    # sign * exp(logabsdet) reconstructs the determinant.
    torch.testing.assert_close(
        (res_sign.cpu() * torch.exp(res_logabsdet.cpu()).to(dtype)),
        (ref.sign.cpu() * torch.exp(ref.logabsdet.cpu()).to(dtype)),
        **_tols(dtype, n),
    )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_near_singular_scaled(dtype):
    """A tiny-but-nonzero pivot is not singular.

    diag([1e-11, 1]) has determinant 1e-11: ATen returns a finite logabsdet, so
    classifying it as singular with a fixed 1e-10 threshold is wrong.
    """
    for small in (1e-8, 1e-11, 1e-12, 1e-20):
        vals = torch.tensor([small, 1.0], dtype=dtype, device=flag_gems.device)
        A = torch.diag(vals)
        ref = _reference_slogdet(utils.to_reference(A))
        res_sign, res_logabsdet = flag_gems.slogdet(A)

        assert torch.isfinite(
            res_logabsdet
        ), f"diag([{small}, 1]) is non-singular, got logabsdet={res_logabsdet.item()}"
        assert res_sign.item() == pytest.approx(1.0)
        torch.testing.assert_close(
            res_logabsdet.cpu(),
            ref.logabsdet.cpu().to(res_logabsdet.dtype),
            **_tols(dtype, 2),
        )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize("scale", [1e-3, 1e-2, 1e2, 1e3])
def test_slogdet_scaled_identity(dtype, scale):
    """Uniformly scaled matrices stay accurate away from unit magnitude."""
    n = 4
    A = _eye(n, dtype, flag_gems.device) * scale
    ref = _reference_slogdet(utils.to_reference(A))
    res_sign, res_logabsdet = flag_gems.slogdet(A)

    torch.testing.assert_close(
        res_logabsdet.cpu(),
        ref.logabsdet.cpu().to(res_logabsdet.dtype),
        rtol=1e-4,
        atol=1e-4,
    )
    assert res_sign.item() == pytest.approx(1.0)


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_singular(dtype):
    """Exactly singular matrices give sign 0 and logabsdet -inf."""
    cases = {
        "zeros": torch.zeros((4, 4), dtype=dtype, device=flag_gems.device),
        "zero_diag_entry": torch.diag(
            torch.tensor([0.0, 1.0, 2.0], dtype=dtype, device=flag_gems.device)
        ),
        "rank_deficient": torch.tensor(
            [[1.0, 2.0], [2.0, 4.0]], dtype=dtype, device=flag_gems.device
        ),
        "zero_row": torch.tensor(
            [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [4.0, 5.0, 7.0]],
            dtype=dtype,
            device=flag_gems.device,
        ),
        "zero_column": torch.tensor(
            [[1.0, 0.0, 3.0], [2.0, 0.0, 1.0], [4.0, 0.0, 7.0]],
            dtype=dtype,
            device=flag_gems.device,
        ),
    }
    # These are exactly singular in floating point: elimination leaves a hard
    # zero pivot rather than a rounding-level residue. (A matrix like
    # [[1,2,3],[1,2,3],[4,5,7]] is mathematically singular but ATen still
    # reports a finite logabsdet for it, so it is not usable here.)
    for name, A in cases.items():
        ref = _reference_slogdet(utils.to_reference(A))
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        assert res_sign.item() == 0.0, f"{name}: expected sign 0"
        assert res_logabsdet.item() == float("-inf"), f"{name}: expected -inf"
        assert ref.logabsdet.item() == float("-inf"), f"{name}: reference disagrees"


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_1x1(dtype):
    """1x1 matrices: sign(a), log|a|."""
    for val in (2.5, -2.5, 1.0):
        A = torch.tensor([[val]], dtype=dtype, device=flag_gems.device)
        ref = _reference_slogdet(utils.to_reference(A))
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        torch.testing.assert_close(
            res_sign.cpu(), ref.sign.cpu().to(res_sign.dtype), rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            res_logabsdet.cpu(),
            ref.logabsdet.cpu().to(res_logabsdet.dtype),
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_empty_matrix(dtype):
    """A 0x0 matrix is an empty product: sign 1, logabsdet 0."""
    if flag_gems.vendor_name == "mthreads" and not utils.TO_CPU:
        pytest.skip("MUSA native slogdet reports sign 0 for an empty matrix")
    for shape in [(0, 0), (2, 0, 0)]:
        A = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        ref_inp = (
            A.cpu() if flag_gems.vendor_name == "mthreads" else utils.to_reference(A)
        )
        ref = _reference_slogdet(ref_inp)
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        if flag_gems.vendor_name == "mthreads":
            assert res_sign.device == A.device
            assert res_logabsdet.device == A.device
        assert res_sign.shape == ref.sign.shape
        assert torch.all(res_sign.cpu() == 1)
        assert torch.all(res_logabsdet.cpu() == 0)


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_empty_batch(dtype):
    """An empty batch returns empty outputs with the right shape."""
    for shape in [(0, 3, 3), (0, 2, 4, 4)]:
        A = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        ref = _reference_slogdet(utils.to_reference(A))
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        assert res_sign.shape == ref.sign.shape
        assert res_logabsdet.shape == ref.logabsdet.shape
        assert res_sign.numel() == 0


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize("batch_shape", [(2,), (2, 3), (2, 3, 2)])
def test_slogdet_multi_dim_batch(dtype, batch_shape):
    """Multi-dimensional batches reduce over the trailing two dims only."""
    n = 4
    A = torch.randn(*batch_shape, n, n, dtype=dtype, device=flag_gems.device)
    ref = _reference_slogdet(utils.to_reference(A))
    res_sign, res_logabsdet = flag_gems.slogdet(A)

    assert res_sign.shape == batch_shape
    assert res_logabsdet.shape == batch_shape
    torch.testing.assert_close(
        res_sign.cpu(), ref.sign.cpu().to(res_sign.dtype), **_tols(dtype, n)
    )
    torch.testing.assert_close(
        res_logabsdet.cpu(),
        ref.logabsdet.cpu().to(res_logabsdet.dtype),
        **_tols(dtype, n),
    )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_non_contiguous(dtype):
    """Transposed and strided views must match, and must not be mutated."""
    n = 6
    base = torch.randn(n, n, dtype=dtype, device=flag_gems.device)

    transposed = base.t()
    before = transposed.clone()
    ref = _reference_slogdet(utils.to_reference(transposed))
    res_sign, res_logabsdet = flag_gems.slogdet(transposed)
    assert not transposed.is_contiguous()
    torch.testing.assert_close(
        res_logabsdet.cpu(),
        ref.logabsdet.cpu().to(res_logabsdet.dtype),
        **_tols(dtype, n),
    )
    assert torch.equal(transposed, before), "input was mutated"

    wide = torch.randn(4, 8, dtype=dtype, device=flag_gems.device)
    strided = wide[:, ::2]
    assert not strided.is_contiguous()
    ref2 = _reference_slogdet(utils.to_reference(strided))
    _, res2 = flag_gems.slogdet(strided)
    torch.testing.assert_close(
        res2.cpu(), ref2.logabsdet.cpu().to(res2.dtype), **_tols(dtype, 4)
    )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_nan_inf(dtype):
    """Non-finite inputs must not produce a finite logabsdet; sign is backend-defined."""
    inf_cases = {
        "inf": ([[float("inf"), 0.0], [0.0, 1.0]], 1.0),
        "neg_inf": ([[float("-inf"), 0.0], [0.0, 1.0]], -1.0),
    }
    for name, (vals, want_sign) in inf_cases.items():
        A = torch.tensor(vals, dtype=dtype, device=flag_gems.device)
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        assert res_logabsdet.item() == float(
            "inf"
        ), f"{name}: expected +inf, got {res_logabsdet.item()}"
        assert res_sign.item() == pytest.approx(want_sign)

    nan_cases = {
        "nan_diag": [[float("nan"), 0.0], [0.0, 1.0]],
        "nan_offdiag": [[1.0, float("nan")], [0.0, 1.0]],
    }
    for name, vals in nan_cases.items():
        A = torch.tensor(vals, dtype=dtype, device=flag_gems.device)
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        # ATen's LU backends do not agree on the value for a NaN input:
        # CUDA can return sign=1.0/logabsdet=0.0 while CPU/Ascend returns
        # nan/-inf. The portable contract is a non-finite logabsdet and a
        # valid slogdet sign; an exact value is not portable.
        res_sign_value = res_sign.item()
        assert res_sign_value != res_sign_value or res_sign_value in (
            -1.0,
            0.0,
            1.0,
        ), f"{name}: invalid slogdet sign for a NaN input: {res_sign_value}"
        assert not torch.isfinite(res_logabsdet).item(), (
            f"{name}: a NaN input must not produce a finite logabsdet, got "
            f"{res_logabsdet.item()}"
        )


@pytest.mark.slogdet
@pytest.mark.skipif(
    not (utils.fp64_is_supported or _ASCEND_FULL),
    reason="tiled-path parity is checked at fp64 precision",
)
@pytest.mark.parametrize("n", [65, 128, 257])
def test_slogdet_large(n):
    """Matrices above the register-tile boundary use the tiled path.

    Rounding both dimensions up to a power of two would make n=1025 build a
    2048x2048 block and exceed Triton's maximum tensor size.
    """
    dtype = torch.float64
    torch.manual_seed(0)
    # A diagonally dominant matrix keeps the LU well conditioned so the
    # comparison tests the tiling rather than float noise.
    A = torch.randn(n, n, dtype=dtype, device=flag_gems.device) + n * _eye(
        n, dtype, flag_gems.device
    )
    ref = _reference_slogdet(utils.to_reference(A))
    res_sign, res_logabsdet = flag_gems.slogdet(A)

    assert res_sign.item() == pytest.approx(ref.sign.item())
    torch.testing.assert_close(
        res_logabsdet.cpu(), ref.logabsdet.cpu(), rtol=1e-8, atol=1e-8
    )


@pytest.mark.slogdet
@pytest.mark.skipif(
    not (utils.fp64_is_supported or _ASCEND_FULL),
    reason="tiled-path parity is checked at fp64 precision",
)
def test_slogdet_large_1025():
    """The exact size called out in review: 1025x1025."""
    n = 1025
    dtype = torch.float64
    torch.manual_seed(0)
    A = torch.randn(n, n, dtype=dtype, device=flag_gems.device) + n * _eye(
        n, dtype, flag_gems.device
    )
    ref = _reference_slogdet(utils.to_reference(A))
    res_sign, res_logabsdet = flag_gems.slogdet(A)
    assert res_sign.item() == pytest.approx(ref.sign.item())
    torch.testing.assert_close(
        res_logabsdet.cpu(), ref.logabsdet.cpu(), rtol=1e-7, atol=1e-7
    )


@pytest.mark.slogdet
def test_slogdet_invalid_inputs():
    """Invalid inputs raise, matching the ATen conditions."""
    dev = flag_gems.device
    with pytest.raises(RuntimeError, match="at least 2 dimensions|nonempty least 2D"):
        flag_gems.slogdet(torch.randn(5, dtype=torch.float32, device=dev))
    with pytest.raises(RuntimeError, match="at least 2 dimensions|nonempty least 2D"):
        flag_gems.slogdet(torch.randn((), dtype=torch.float32, device=dev))
    with pytest.raises(RuntimeError, match="square"):
        flag_gems.slogdet(torch.randn(3, 4, dtype=torch.float32, device=dev))
    with pytest.raises(RuntimeError, match="Low precision"):
        flag_gems.slogdet(torch.randn(3, 3, dtype=torch.float16, device=dev))
    with pytest.raises(RuntimeError, match="Low precision"):
        flag_gems.slogdet(torch.randn(3, 3, dtype=torch.bfloat16, device=dev))
    with pytest.raises(RuntimeError, match="floating point or complex"):
        flag_gems.slogdet(torch.ones(3, 3, dtype=torch.int16, device=dev))
    with pytest.raises(RuntimeError, match="floating point or complex"):
        flag_gems.slogdet(torch.ones(3, 3, dtype=torch.int32, device=dev))


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_backward(dtype):
    """d logabsdet / dA == inv(A)^T, matching ATen."""
    n = 5
    torch.manual_seed(0)
    A = torch.randn(n, n, dtype=dtype, device=flag_gems.device) + n * _eye(
        n, dtype, flag_gems.device
    )

    use_cpu_oracle = flag_gems.vendor_name == "iluvatar" and dtype == torch.float64
    ref_input = A.cpu() if use_cpu_oracle else utils.to_reference(A)
    ref_A = ref_input.clone().requires_grad_(True)
    ref = _reference_slogdet(ref_A)
    ref.logabsdet.backward()

    gems_A = A.clone().requires_grad_(True)
    _, logabsdet = flag_gems.slogdet(gems_A)
    assert logabsdet.device == gems_A.device
    if use_cpu_oracle:
        # Create the loss seed on CPU and bypass unreliable FP64 leaf accumulation.
        try:
            (gems_grad,) = torch.autograd.grad(logabsdet.cpu(), gems_A)
        except RuntimeError as error:
            if "CUBLAS_STATUS_NOT_SUPPORTED" not in str(error):
                raise
            pytest.xfail("Iluvatar ATen does not support FP64 LU in slogdet backward")
    else:
        logabsdet.backward()
        gems_grad = gems_A.grad

    assert gems_grad.device == gems_A.device
    assert gems_grad.dtype == gems_A.dtype
    torch.testing.assert_close(
        gems_grad.cpu(), ref_A.grad.cpu().to(gems_grad.dtype), **_tols(dtype, n)
    )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_batched_backward(dtype):
    """Batched backward parity."""
    n = 4
    torch.manual_seed(0)
    A = torch.randn(3, n, n, dtype=dtype, device=flag_gems.device) + n * _eye(
        n, dtype, flag_gems.device
    )

    use_cpu_oracle = flag_gems.vendor_name == "iluvatar" and dtype == torch.float64
    ref_input = A.cpu() if use_cpu_oracle else utils.to_reference(A)
    ref_A = ref_input.clone().requires_grad_(True)
    ref = _reference_slogdet(ref_A)
    ref.logabsdet.sum().backward()

    gems_A = A.clone().requires_grad_(True)
    _, logabsdet = flag_gems.slogdet(gems_A)
    assert logabsdet.device == gems_A.device
    if use_cpu_oracle:
        # Create the loss seed on CPU and bypass unreliable FP64 leaf accumulation.
        try:
            (gems_grad,) = torch.autograd.grad(logabsdet.cpu().sum(), gems_A)
        except RuntimeError as error:
            if "CUBLAS_STATUS_NOT_SUPPORTED" not in str(error):
                raise
            pytest.xfail("Iluvatar ATen does not support FP64 LU in slogdet backward")
    else:
        logabsdet.sum().backward()
        gems_grad = gems_A.grad

    assert gems_grad.device == gems_A.device
    assert gems_grad.dtype == gems_A.dtype
    torch.testing.assert_close(
        gems_grad.cpu(), ref_A.grad.cpu().to(gems_grad.dtype), **_tols(dtype, n)
    )


@pytest.mark.slogdet
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_slogdet_identity(dtype):
    """The identity has sign 1 and logabsdet 0."""
    for n in (1, 3, 8, 65):
        A = _eye(n, dtype, flag_gems.device)
        res_sign, res_logabsdet = flag_gems.slogdet(A)
        assert res_sign.item() == pytest.approx(1.0)
        assert res_logabsdet.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.slogdet
def test_slogdet_api_log(caplog):
    """Verify debug API log emitted by the active slogdet implementation."""
    A = torch.randn(4, 4, dtype=torch.float32, device=flag_gems.device)
    ref = _reference_slogdet(utils.to_reference(A))
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.slogdet)):
        res_sign, res_logabsdet = flag_gems.slogdet(A)
    assert f"{utils.gems_log_prefix(flag_gems.slogdet)} SLOGDET" in caplog.text
    torch.testing.assert_close(
        res_sign.cpu(), ref.sign.cpu().to(res_sign.dtype), **_tols(torch.float32, 4)
    )
    torch.testing.assert_close(
        res_logabsdet.cpu(),
        ref.logabsdet.cpu().to(res_logabsdet.dtype),
        **_tols(torch.float32, 4),
    )
