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

# FlagGems' native SVD only implements float32 CUDA matrices
# (src/flag_gems/ops/svd.py gates on input.is_cuda); every call on Ascend
# raises NotImplementedError.
pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "FlagGems native SVD is not implemented for Ascend "
        "(src/flag_gems/ops/svd.py only supports CUDA matrices)"
    ),
)

if cfg.QUICK_MODE:
    SVD_RANK2_BOUNDARY_SHAPES = [(1025, 2)]
    SVD_COMPLEX64_SHAPES = [(3, 3)]
    SVD_SOME_FALSE_SHAPES = [(3, 5)]
else:
    SVD_RANK2_BOUNDARY_SHAPES = [(1025, 2), (2, 1025)]
    SVD_COMPLEX64_SHAPES = [(3, 3), (2, 3, 3)]
    SVD_SOME_FALSE_SHAPES = [(3, 5), (5, 3), (4, 4)]


@pytest.fixture(autouse=True)
def _fp32_matmul_ieee():
    # The reconstruction and orthonormality checks run torch matmuls on the
    # device and the reconstruction is compared at atol=2e-3. On runners where
    # cuBLAS TF32 is enabled globally (e.g. TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1)
    # those matmuls carry ~1e-3 absolute error on a ~N(0,1) input, so a random
    # draw crosses the tolerance (issue #10017: 1/128 elements, 2.09e-3 > 2e-3)
    # while the SVD itself reconstructs at ~1e-6. Pin both precision APIs to
    # ieee for the module and restore afterwards; mirrors
    # tests/test_chain_matmul.py.
    saved_precision = None
    try:
        saved_precision = torch.backends.cuda.matmul.fp32_precision
    except (AttributeError, RuntimeError):
        pass
    saved_tf32 = None
    try:
        saved_tf32 = torch.backends.cuda.matmul.allow_tf32
    except RuntimeError:
        pass
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except AttributeError:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    if saved_precision is not None:
        try:
            torch.backends.cuda.matmul.fp32_precision = saved_precision
        except RuntimeError:
            pass
    if saved_tf32 is not None:
        try:
            torch.backends.cuda.matmul.allow_tf32 = saved_tf32
        except RuntimeError:
            pass


def _make_spectrum_input(shape, singular_values, seed=0):
    torch.manual_seed(seed)
    *batch_shape, m, n = shape
    k = min(m, n)
    left, _ = torch.linalg.qr(
        torch.randn((*batch_shape, m, m), dtype=torch.float32, device=flag_gems.device)
    )
    right, _ = torch.linalg.qr(
        torch.randn((*batch_shape, n, n), dtype=torch.float32, device=flag_gems.device)
    )
    sigma = torch.zeros(shape, dtype=torch.float32, device=flag_gems.device)
    diag = torch.as_tensor(
        singular_values[:k], dtype=torch.float32, device=flag_gems.device
    )
    idx = torch.arange(k, device=flag_gems.device)
    sigma[..., idx, idx] = diag
    return left @ sigma @ right.mH


def _make_input(shape, dtype, seed=0):
    # Deterministic draws: a CI failure must be replayable from its test id
    # alone, which an unseeded RNG does not allow (issue #10017). Mirrors the
    # _make_spectrum_input(seed=...) convention above.
    torch.manual_seed(seed)
    if dtype.is_complex:
        real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        return (real + 1j * imag).to(dtype)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _svd_reference_input(inp, dtype=None):
    # MACA's device torch.svd is unreliable as the test oracle: it raises
    # LinAlgError on (32, 64) and aborts the process on (1, 1025), while the
    # CPU ATen kernel serves the same reference (measured under --ref cpu:
    # 47 passed). PPU (thead) uses the CPU reference for the same reason.
    if flag_gems.vendor_name in ("thead", "metax"):
        ref = inp.cpu()
        return ref if dtype is None else ref.to(dtype)
    return utils.to_reference(inp if dtype is None else inp.to(dtype), False)


def _candidate_svd(inp, **kwargs):
    result = flag_gems.svd(inp, **kwargs)
    for output in result:
        assert output.device == inp.device
    return result


def _reconstruct(u, s, v):
    if flag_gems.vendor_name == "thead" and u.is_complex():
        # PPU does not implement complex GEMM.
        u, s, v = u.cpu(), s.cpu(), v.cpu()
    k = s.shape[-1]
    return u[..., :, :k] @ torch.diag_embed(s).to(u.dtype) @ v[..., :, :k].mH


def _assert_same_shape(actual, expected):
    actual_shape = torch.tensor(tuple(actual.shape))
    expected_shape = torch.tensor(tuple(expected.shape))
    utils.gems_assert_equal(actual_shape, expected_shape)


def _assert_finite(*actuals):
    for actual in actuals:
        finite = torch.isfinite(actual)
        expected = utils.to_reference(torch.ones_like(finite), False)
        utils.gems_assert_equal(finite, expected)


def _assert_orthonormal(actual, atol=2e-2):
    if flag_gems.vendor_name == "thead" and actual.is_complex():
        actual = actual.cpu()
    if actual.numel() == 0:
        return
    k = actual.shape[-1]
    eye = torch.eye(k, dtype=actual.dtype, device=actual.device)
    gram = actual.mH @ actual
    expected = utils.to_reference(eye.expand_as(gram), False)
    utils.gems_assert_close(gram, expected, gram.dtype, atol=atol)


# Capability-limited sub-cases on Kunlunxin (issue #6858 / #7000). Each entry
# records the exact shape, dtype and first traceback category observed on P800
# so that only the demonstrated unsupported sub-cases are skipped while the
# supported real-valued matrices keep running as ordinary correctness tests.
_KUNLUNXIN_SVD_UNSUPPORTED = {
    (16, 8): "RuntimeError: Failed to tune buffer size (small-Jacobi compile)",
    (8, 16): "RuntimeError: Failed to tune buffer size (small-Jacobi compile)",
    (64, 32): "RuntimeError: failed to legalize 'tt.reduce' (svd.py:1755 alpha)",
    (32, 64): "RuntimeError: failed to legalize 'tt.reduce' (svd.py:1755 alpha)",
    (1025, 1): "numeric mismatch: rank-1 reduction miscomputes S (12.61 abs diff)",
    (1, 1025): "numeric mismatch: rank-1 reduction miscomputes S (12.61 abs diff)",
}


def _skip_kunlunxin_svd(shape, dtype, detail=None):
    if flag_gems.vendor_name != "kunlunxin":
        return
    reason = detail or _KUNLUNXIN_SVD_UNSUPPORTED.get(shape)
    if reason:
        pytest.skip(
            f"Issue #6858 [Kunlunxin capability] shape={shape}, "
            f"dtype={dtype}: {reason}"
        )


@pytest.mark.svd
@pytest.mark.parametrize("shape", utils.SVD_FAST_SHAPES)
def test_accuracy_svd_fast_float32(shape):
    _skip_kunlunxin_svd(shape, torch.float32)
    inp = _make_input(shape, torch.float32)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)
    _assert_orthonormal(res_u)
    _assert_orthonormal(res_v)


@pytest.mark.svd
@pytest.mark.parametrize("shape", utils.SVD_RANK1_SHAPES)
def test_accuracy_svd_rank1_float32(shape):
    _skip_kunlunxin_svd(shape, torch.float32)
    inp = _make_input(shape, torch.float32)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)


@pytest.mark.svd
@pytest.mark.parametrize("shape", utils.SVD_RANK1_SHAPES)
def test_accuracy_svd_rank1_zero_basis(shape):
    inp = torch.zeros(shape, dtype=torch.float32, device=flag_gems.device)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    expected_s = utils.to_reference(torch.zeros_like(res_s), False)
    utils.gems_assert_equal(res_s, expected_s)
    if shape[-1] == 1:
        expected_u = utils.to_reference(torch.zeros_like(res_u), False)
        expected_v = utils.to_reference(torch.ones_like(res_v), False)
    else:
        expected_u = utils.to_reference(torch.ones_like(res_u), False)
        expected_v = utils.to_reference(torch.zeros_like(res_v), False)
    utils.gems_assert_close(res_u, expected_u, res_u.dtype)
    utils.gems_assert_close(res_v, expected_v, res_v.dtype)


@pytest.mark.svd
@pytest.mark.parametrize("shape", utils.SVD_GRAM_ILL_CONDITIONED_SHAPES)
def test_accuracy_svd_gram_ill_conditioned_orthonormal(shape):
    _skip_kunlunxin_svd(
        shape,
        torch.float32,
        "RuntimeError: failed to legalize 'tt.reduce' (svd.py:1755 alpha; "
        "Gram path) for ill-conditioned spectrum",
    )
    k = min(shape[-2:])
    singular_values = torch.logspace(0, -5, steps=k).tolist()
    inp = _make_spectrum_input(shape, singular_values, seed=7)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)
    _assert_orthonormal(res_u)
    _assert_orthonormal(res_v)


@pytest.mark.svd
def test_accuracy_svd_cyclic_jacobi_batched_repeated_singular_values():
    # A batch above 32 goes through the pair kernel instead of the serial one.
    inp = _make_spectrum_input((40, 17, 17), [4, 4, 2, 2, *([1] * 13)], seed=11)
    ref_inp = utils.to_reference(inp, False)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = flag_gems.svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_s, ref_s)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)


@pytest.mark.svd
@pytest.mark.parametrize("case", ["zero", "repeated"])
def test_accuracy_svd_gram_zero_and_repeated_singular_values(case):
    _skip_kunlunxin_svd(
        (17, 17),
        torch.float32,
        "RuntimeError: failed to legalize 'tt.reduce' (svd.py:1755 alpha; "
        f"Gram path, case={case})",
    )
    if case == "zero":
        inp = torch.zeros((17, 17), dtype=torch.float32, device=flag_gems.device)
    else:
        inp = _make_spectrum_input((17, 17), [4, 4, 2, 2, *([1] * 13)], seed=11)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)
    _assert_orthonormal(res_u)
    _assert_orthonormal(res_v)


@pytest.mark.svd
@pytest.mark.parametrize("case", utils.SVD_TINY_RANK_DEGENERATE_CASES)
def test_accuracy_svd_tiny_rank_degenerate_inputs(case):
    if case == "zero_2x2":
        inp = torch.zeros((2, 2), dtype=torch.float32, device=flag_gems.device)
    elif case == "repeated_2x2":
        inp = torch.diag(torch.ones(2, dtype=torch.float32, device=flag_gems.device))
    elif case == "zero_column_8x2":
        inp = torch.cat(
            [
                torch.ones((8, 1), dtype=torch.float32, device=flag_gems.device),
                torch.zeros((8, 1), dtype=torch.float32, device=flag_gems.device),
            ],
            dim=-1,
        )
    else:
        inp = torch.cat(
            [
                torch.ones((1, 8), dtype=torch.float32, device=flag_gems.device),
                torch.zeros((1, 8), dtype=torch.float32, device=flag_gems.device),
            ],
            dim=-2,
        )
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_finite(res_u, res_s, res_v)
    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)


@pytest.mark.svd
@pytest.mark.parametrize("shape", SVD_RANK2_BOUNDARY_SHAPES)
@pytest.mark.parametrize("case", ["zero", "rankdef", "scaled"])
def test_accuracy_svd_rank2_boundary_degenerate_inputs(shape, case):
    if case == "zero":
        inp = torch.zeros(shape, dtype=torch.float32, device=flag_gems.device)
    else:
        length = max(shape)
        vec = torch.linspace(1.0, 2.0, length, device=flag_gems.device)
        small = torch.linspace(-0.5, 0.5, length, device=flag_gems.device)
        if shape[-2] >= shape[-1]:
            inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            inp[:, 0] = vec
            inp[:, 1] = 0.0 if case == "rankdef" else small * 1.0e-4
        else:
            inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            inp[0, :] = vec
            inp[1, :] = 0.0 if case == "rankdef" else small * 1.0e-4

    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_finite(res_u, res_s, res_v)
    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)
    _assert_orthonormal(res_u)
    _assert_orthonormal(res_v)


@pytest.mark.svd
@pytest.mark.parametrize("shape", utils.SVD_FALLBACK_SHAPES)
@pytest.mark.parametrize("some", [True, False])
def test_accuracy_svd_fallback_modes(shape, some):
    inp = _make_input(shape, torch.float32)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=some, compute_uv=False)

    res_u, res_s, res_v = _candidate_svd(inp, some=some, compute_uv=False)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=5e-4)


@pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise",
    reason="Issue #3856:sunrise does not support complex dtype",
)
@pytest.mark.svd
@pytest.mark.parametrize(
    "case", ["noncontiguous", "empty_0x3", "empty_batch_zero", "complex64"]
)
def test_accuracy_svd_non_contiguous_empty_and_complex(case):
    if case == "noncontiguous":
        _skip_kunlunxin_svd(
            (5, 3),
            torch.float32,
            "float32 small-Jacobi path miscomputes S for the transposed "
            "non-contiguous (5,3) input (numeric: 3/3 elements differ, max "
            "abs diff 0.636; same result for a contiguous copy)",
        )
    if case == "complex64":
        _skip_kunlunxin_svd(
            (3, 3),
            torch.complex64,
            "complex64 SVD is unsupported on Kunlunxin: the real-embedding "
            "6x6 call raises NotImplementedError after the small-Jacobi "
            "kernel fails with 'Failed to tune buffer size'",
        )
    if case == "noncontiguous":
        inp = _make_input((3, 5), torch.float32).mT
    elif case == "empty_0x3":
        inp = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    elif case == "empty_batch_zero":
        inp = torch.empty((2, 3, 0), dtype=torch.float32, device=flag_gems.device)
    else:
        inp = _make_input((3, 3), torch.complex64)

    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp)
    res_u, res_s, res_v = _candidate_svd(inp)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)


@pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise",
    reason="Issue #3856:sunrise does not support complex dtype",
)
@pytest.mark.svd
@pytest.mark.parametrize("shape", SVD_COMPLEX64_SHAPES)
def test_accuracy_svd_complex64_reconstruction(shape):
    _skip_kunlunxin_svd(
        shape,
        torch.complex64,
        "complex64 SVD unsupported on Kunlunxin (no complex XPU path; "
        "real-embedding call raises NotImplementedError after "
        "'Failed to tune buffer size')",
    )
    inp = _make_input(shape, torch.complex64)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-2)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-2)


@pytest.mark.svd
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_accuracy_svd_low_precision_float32_route(dtype):
    if dtype is torch.bfloat16 and not utils.bf16_is_supported:
        pytest.skip("bfloat16 is not supported on this device")
    _skip_kunlunxin_svd(
        (5, 3),
        dtype,
        "low-precision -> float32 route reconstruction mismatch on Kunlunxin "
        "(numeric: 40% elements differ, max abs diff 1.90/3.91)",
    )

    inp = _make_input((5, 3), dtype)
    ref_inp = _svd_reference_input(inp, dtype=torch.float32)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=True, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=True, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    assert res_u.dtype == dtype
    assert res_s.dtype == dtype
    assert res_v.dtype == dtype
    atol = 7e-2 if dtype is torch.bfloat16 else 8e-3
    reconstructed = _reconstruct(
        res_u.to(torch.float32),
        res_s.to(torch.float32),
        res_v.to(torch.float32),
    )
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=atol)


@pytest.mark.svd
@pytest.mark.parametrize("shape", SVD_SOME_FALSE_SHAPES)
def test_accuracy_svd_some_false_reconstruction(shape):
    _skip_kunlunxin_svd(
        shape,
        torch.float32,
        "some=False thin reconstruction lowering failures on Kunlunxin "
        "(arith.select shape mismatch at svd.py:3380 / tt.reduce / "
        "'Failed to tune buffer size')",
    )
    inp = _make_input(shape, torch.float32)
    ref_inp = _svd_reference_input(inp)
    ref_u, ref_s, ref_v = torch.svd(ref_inp, some=False, compute_uv=True)

    res_u, res_s, res_v = _candidate_svd(inp, some=False, compute_uv=True)

    _assert_same_shape(res_u, ref_u)
    _assert_same_shape(res_s, ref_s)
    _assert_same_shape(res_v, ref_v)
    utils.gems_assert_close(res_s, ref_s, res_s.dtype, atol=2e-3)
    reconstructed = _reconstruct(res_u, res_s, res_v)
    utils.gems_assert_close(reconstructed, ref_inp, reconstructed.dtype, atol=2e-3)
    _assert_orthonormal(res_u)
    _assert_orthonormal(res_v)
