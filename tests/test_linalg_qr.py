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
from .accuracy_utils import _SKIP_FP64

DEVICE = flag_gems.device

# fp64 cases are skipped at runtime on backends that do not support fp64.
_TEST_DTYPES = [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]

# Shapes covering every routing path of the op, one representative per
# scenario (the out= variant uses its own smaller list below; specialised
# edge cases -- rank deficiency, non-contiguous, transposed views -- live in
# the dedicated tests further down).
QR_SHAPES = [
    # degenerate: single row / single column
    (1, 1),
    (1, 7),
    (7, 1),
    # fused single-kernel path: even/odd square, tall, wide
    (8, 8),
    (33, 33),
    (8, 3),
    (3, 8),
    # blocked path: two-panel tall, wide multi-panel, wide single-panel
    (512, 64),
    (64, 256),
    (8, 2048),
    # tall-skinny TSQR path
    (1024, 16),
    (4096, 4),
    # regression: partial last panel on the multi-CTA path used to index the
    # sync scratch with kk // ib_active (out of bounds) and corrupt memory
    (2048, 1030),
    (4096, 1000),
    # regression: wide-n tall matrices must take the blocked path (TSQR legacy
    # kernels are only safe for narrow n)
    (4096, 128),
    # batched, and batched with extra dims
    (2, 8, 8),
    (2, 4, 4, 4),
    (64, 8, 8),
    (4, 128, 32),
    (2048, 64),
]

# The out= variant uses a smaller set: its job is to exercise the out
# plumbing (in-place write, full overwrite, no input mutation) once per
# major routing path, not to re-cover every scenario.
QR_OUT_SHAPES = [
    (8, 8),  # fused
    (512, 64),  # blocked, tall
    (64, 256),  # blocked, wide multi-panel
    (1024, 16),  # TSQR
    (2048, 1030),  # blocked, multi-CTA with partial last panel
    (2, 8, 8),  # batched
]

QR_MODES = ["reduced", "complete", "r"]


def _skip_broken_reference(shape):
    # Iluvatar's own torch.linalg.qr returns A as Q for 1-row inputs (Q must
    # be +/-1), so the reference itself -- not our output -- is wrong there.
    # On thead these shapes fail with a runtime error instead.
    if shape not in [(1, 1), (1, 7)]:
        return
    if flag_gems.vendor_name == "iluvatar":
        pytest.skip(
            "iluvatar torch.linalg.qr is broken for 1-row inputs "
            "(returns A as Q); the reference is wrong"
        )
    if flag_gems.vendor_name == "thead":
        pytest.skip(
            "thead torch.linalg.qr fails with a runtime error " "for 1-row inputs"
        )


def _harmonise_r_sign(res_R, ref_R):
    """Align R's column signs to the reference (QR sign ambiguity)."""
    ref_R = ref_R.to(device=res_R.device)
    rows = res_R.shape[-2]
    k = min(rows, res_R.shape[-1])
    sgn = torch.sign(res_R.diagonal(dim1=-2, dim2=-1)[..., :k]) * torch.sign(
        ref_R.diagonal(dim1=-2, dim2=-1)[..., :k]
    )
    full = torch.ones(*res_R.shape[:-2], rows, dtype=res_R.dtype, device=res_R.device)
    full[..., :k] = sgn
    return res_R * full.unsqueeze(-1)


def _verification_tensor(t):
    """Copy a candidate output to the CPU for the numerical checks.

    With ``--ref cpu`` the reference already lives on the CPU and the
    reconstruction / orthonormality products carry no device semantics, so the
    auxiliary checks are computed where the reference is.  This also avoids the
    XPU aten GEMM that an explicit matmul-precision setting selects (the test
    suite sets ``allow_tf32 = False`` while collecting unrelated modules) and
    that takes minutes to build for the first shape.  The candidate's device
    contract is asserted before the copy; only the values are moved.
    """
    if flag_gems.vendor_name == "kunlunxin" and utils.TO_CPU:
        assert t.device.type == flag_gems.device
        return t.cpu()
    # Other platforms keep the original TF32 policy: it inflates the
    # verification matmuls on NVIDIA Ampere+.
    torch.backends.cuda.matmul.allow_tf32 = False
    return t


def _assert_qr_valid(res_Q, res_R, ref_Q, ref_R, mode, dtype):
    """Check a gems (Q, R) factorisation against the torch reference.

    Verifies that R matches torch's R (sign-harmonised) and is upper
    triangular, and (for non-"r" modes) that Q @ R reconstructs the reference
    factorisation and Q is orthonormal.
    """
    res_Q = _verification_tensor(res_Q)
    res_R = _verification_tensor(res_R)

    res_R_h = _harmonise_r_sign(res_R, ref_R.to(res_R.dtype))
    utils.gems_assert_close(res_R_h, ref_R.to(res_R.dtype), dtype)
    zeros = utils.to_reference(torch.zeros_like(res_R))
    utils.gems_assert_close(res_R.tril(-1), zeros, dtype)

    if mode == "r":
        return

    k = min(res_R.shape[-2], res_R.shape[-1])
    recon = res_Q @ res_R
    ref_recon = ref_Q @ ref_R
    utils.gems_assert_close(recon, ref_recon, dtype, reduce_dim=k)
    gram = res_Q.transpose(-1, -2) @ res_Q
    eye = torch.eye(res_Q.shape[-1], dtype=res_Q.dtype, device=res_Q.device).expand_as(
        gram
    )
    expected_eye = utils.to_reference(eye)
    utils.gems_assert_close(gram, expected_eye, dtype, reduce_dim=res_Q.shape[-1])


@pytest.mark.linalg_qr
@pytest.mark.parametrize("shape", QR_SHAPES)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("mode", QR_MODES)
def test_linalg_qr(shape, dtype, mode):
    _skip_broken_reference(shape)
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    ref_inp = utils.to_reference(inp)

    ref_Q, ref_R = torch.linalg.qr(ref_inp, mode=mode)
    res_Q, res_R = flag_gems.linalg_qr(inp, mode=mode)

    _assert_qr_valid(res_Q, res_R, ref_Q, ref_R, mode, dtype)


def _qr_out_shapes(shape, mode):
    """Output (Q, R) shapes of torch.linalg.qr's out= variant per mode."""
    *batch, m, n = shape
    k = min(m, n)
    if mode == "complete":
        return (*batch, m, m), (*batch, m, n)
    if mode == "r":
        return (0,), (*batch, k, n)
    return (*batch, m, k), (*batch, k, n)


@pytest.mark.linalg_qr_out
@pytest.mark.parametrize("shape", QR_OUT_SHAPES)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("mode", QR_MODES)
def test_linalg_qr_out(shape, dtype, mode):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")

    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    inp_before = inp.clone()
    ref_inp = utils.to_reference(inp)

    # The reference also goes through the out= contract, so both sides are
    # exercised the same way (and the gems side must accept exactly the
    # shapes torch's out variant produces).
    ref_Q = ref_inp.new_empty(_qr_out_shapes(shape, mode)[0])
    ref_R = ref_inp.new_empty(_qr_out_shapes(shape, mode)[1])
    torch.linalg.qr(ref_inp, mode=mode, out=(ref_Q, ref_R))

    # Pre-fill the out tensors with NaN so any element the op fails to write
    # is caught instead of going unnoticed.
    res_Q = torch.full(ref_Q.shape, float("nan"), dtype=dtype, device=DEVICE)
    res_R = torch.full(ref_R.shape, float("nan"), dtype=dtype, device=DEVICE)
    out_Q, out_R = flag_gems.linalg_qr_out(inp, mode=mode, Q=res_Q, R=res_R)

    # The out variant must write in place and return the same tensors.
    assert out_Q.data_ptr() == res_Q.data_ptr()
    assert out_R.data_ptr() == res_R.data_ptr()
    # Every element of the out tensors must have been overwritten.
    assert not torch.isnan(out_Q).any() and not torch.isnan(out_R).any()
    # The input must not be mutated.
    assert torch.equal(inp, inp_before)

    _assert_qr_valid(out_Q, out_R, ref_Q, ref_R, mode, dtype)


@pytest.mark.linalg_qr_out
@pytest.mark.parametrize("shape", [(8, 8), (2, 4, 4)])
@pytest.mark.parametrize("mode", QR_MODES)
@pytest.mark.parametrize("bad", ["q_dtype", "r_dtype", "q_shape", "r_shape"])
def test_linalg_qr_out_invalid(shape, mode, bad):
    """out= tensors must match the input dtype and the exact output shapes.

    torch raises on a dtype mismatch; gems raises on shape mismatches too
    (torch's implicit resize is deprecated) -- including wrong shapes whose
    element count happens to make them reshapeable onto the expected one.
    """
    dtype = torch.float32
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    q_shape, r_shape = _qr_out_shapes(shape, mode)
    out_Q = torch.empty(q_shape, dtype=dtype, device=DEVICE)
    out_R = torch.empty(r_shape, dtype=dtype, device=DEVICE)
    if bad == "q_dtype":
        out_Q = torch.empty(q_shape, dtype=torch.bfloat16, device=DEVICE)
    elif bad == "r_dtype":
        out_R = torch.empty(r_shape, dtype=torch.bfloat16, device=DEVICE)
    elif bad == "q_shape":
        # wrong rank but reshapeable onto the expected (B, ...) layout
        out_Q = torch.empty((1,) + tuple(q_shape), dtype=dtype, device=DEVICE)
    else:
        out_R = torch.empty((1,) + tuple(r_shape), dtype=dtype, device=DEVICE)
    with pytest.raises(RuntimeError):
        flag_gems.linalg_qr_out(inp, mode=mode, Q=out_Q, R=out_R)


@pytest.mark.linalg_qr
@pytest.mark.parametrize("shape", [(33, 33), (4, 64, 40), (4, 8, 32)])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_non_contiguous(shape, dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")
    full = torch.randn(
        shape[:-2] + (shape[-2] * 2, shape[-1] * 2), dtype=dtype, device=DEVICE
    )
    inp = full[..., ::2, ::2]
    assert not inp.is_contiguous()
    if flag_gems.vendor_name == "kunlunxin" and utils.TO_CPU:
        # XPU -> CPU copies of a strided view can stall on this backend; move
        # the contiguous backing storage and slice on the CPU so the reference
        # keeps the same values, shape and strides.
        ref_inp = full.to("cpu")[..., ::2, ::2]
    else:
        ref_inp = utils.to_reference(inp)

    ref_Q, ref_R = torch.linalg.qr(ref_inp)
    res_Q, res_R = flag_gems.linalg_qr(inp)

    _assert_qr_valid(res_Q, res_R, ref_Q, ref_R, "reduced", dtype)


@pytest.mark.linalg_qr
def test_linalg_qr_invalid_mode():
    inp = torch.randn(4, 4, device=DEVICE)
    with pytest.raises(ValueError):
        flag_gems.linalg_qr(inp, mode="nonsense")


@pytest.mark.linalg_qr
@pytest.mark.parametrize(
    "shape",
    [
        (64, 32),  # fused path
        (512, 512),  # blocked path
        (2048, 1030),  # blocked, multi-CTA panels + partial last panel
        (16384, 64),  # TSQR path (local + tree/apply pipeline)
    ],
)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_input_not_mutated(shape, dtype):
    """linalg_qr must not modify its input tensor (matches torch.linalg.qr).

    The blocked path factors a clone, but the TSQR local kernel used to
    write R into the input's own storage.
    """
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    orig = inp.clone()

    flag_gems.linalg_qr(inp, mode="reduced")

    assert torch.equal(inp, orig)


@pytest.mark.linalg_qr
@pytest.mark.parametrize("shape", [(64, 32), (256, 128), (600, 64)])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_zero_column(shape, dtype):
    """Inputs with an exact zero column must not produce NaN.

    A zero column has a zero Householder tail norm (tau == 0); an unguarded
    0/0 reflector tail used to leak NaN into the fused kernel's Q assembly.
    R row signs are arbitrary for a zero diagonal, so this checks
    reconstruction and orthonormality instead of R equality.
    """
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    inp[..., 1] = 0

    res_Q, res_R = flag_gems.linalg_qr(inp, mode="reduced")

    assert not torch.isnan(res_Q).any() and not torch.isnan(res_R).any()
    res_Q = _verification_tensor(res_Q)
    res_R = _verification_tensor(res_R)
    k = min(shape[-2], shape[-1])
    utils.gems_assert_close(res_Q @ res_R, utils.to_reference(inp), dtype, reduce_dim=k)
    gram = res_Q.transpose(-1, -2) @ res_Q
    eye = torch.eye(res_Q.shape[-1], dtype=res_Q.dtype, device=res_Q.device)
    utils.gems_assert_close(
        gram, utils.to_reference(eye), dtype, reduce_dim=res_Q.shape[-1]
    )
    zeros = utils.to_reference(torch.zeros_like(res_R))
    utils.gems_assert_close(res_R.tril(-1), zeros, dtype)


@pytest.mark.linalg_qr
@pytest.mark.parametrize(
    "shape",
    [
        (64, 32),  # fused path
        (256, 128),  # blocked path (small)
        (512, 512),  # blocked path
        (2048, 1030),  # blocked, multi-CTA panels
        (1024, 16),  # TSQR path
        (8192, 8),  # TSQR path
    ],
)
@pytest.mark.parametrize("kind", ["zero_col", "dup_col", "rank1"])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_rank_deficient(shape, kind, dtype):
    """Exactly rank-deficient inputs must give a valid factorisation (no NaN).

    R is not unique for rank-deficient inputs, so this checks the
    factorisation properties (reconstruction, orthonormal Q, triangular R)
    rather than equality with torch's R.
    """
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")
    m, n = shape
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    if kind == "zero_col":
        inp[..., n // 2] = 0
    elif kind == "dup_col":
        inp[..., -1] = inp[..., 0] * 2
        inp[..., n // 2] = inp[..., 1] - inp[..., 0]
    elif flag_gems.vendor_name == "kunlunxin":
        # Build the rank-1 input on the CPU on kunlunxin: the device GEMM
        # selected by an explicit matmul-precision setting is prohibitively
        # slow to build here (see _verification_tensor); the values are random
        # either way.
        inp = (torch.randn(m, 1, dtype=dtype) @ torch.randn(1, n, dtype=dtype)).to(
            DEVICE
        )
    else:
        inp = torch.randn(m, 1, dtype=dtype, device=DEVICE) @ torch.randn(
            1, n, dtype=dtype, device=DEVICE
        )

    res_Q, res_R = flag_gems.linalg_qr(inp, mode="reduced")

    assert not torch.isnan(res_Q).any() and not torch.isnan(res_R).any()
    res_Q = _verification_tensor(res_Q)
    res_R = _verification_tensor(res_R)
    k = min(m, n)
    utils.gems_assert_close(res_Q @ res_R, utils.to_reference(inp), dtype, reduce_dim=k)
    gram = res_Q.transpose(-1, -2) @ res_Q
    eye = torch.eye(res_Q.shape[-1], dtype=res_Q.dtype, device=res_Q.device)
    utils.gems_assert_close(
        gram, utils.to_reference(eye), dtype, reduce_dim=res_Q.shape[-1]
    )
    zeros = utils.to_reference(torch.zeros_like(res_R))
    utils.gems_assert_close(res_R.tril(-1), zeros, dtype)


@pytest.mark.linalg_qr
@pytest.mark.parametrize("shape", [(0, 0), (5, 0), (0, 5), (2, 0, 4)])
@pytest.mark.parametrize("mode", QR_MODES)
def test_linalg_qr_empty(shape, mode):
    """Degenerate (zero-size) inputs return torch-compatible empty factors."""
    inp = torch.randn(shape, device=DEVICE)

    # MUSA native QR still calls muSOLVER geqrf for empty inputs; that API
    # rejects m=0 or n=0. Move the reference to CPU so LAPACK can produce it.
    ref_inp = inp.cpu() if DEVICE == "musa" else inp
    ref_Q, ref_R = torch.linalg.qr(ref_inp, mode=mode)
    res_Q, res_R = flag_gems.linalg_qr(inp, mode=mode)

    assert res_Q.shape == ref_Q.shape
    assert res_R.shape == ref_R.shape
    if mode == "complete" and res_Q.numel() > 0:
        eye = torch.eye(res_Q.shape[-1], device=DEVICE).expand_as(res_Q)
        assert torch.equal(res_Q, eye)

    # The degenerate branch also serves the out= variant (same buffers back).
    out_Q = torch.empty(ref_Q.shape, device=DEVICE)
    out_R = torch.empty(ref_R.shape, device=DEVICE)
    ret_Q, ret_R = flag_gems.linalg_qr_out(inp, mode=mode, Q=out_Q, R=out_R)
    assert ret_Q.data_ptr() == out_Q.data_ptr()
    assert ret_R.data_ptr() == out_R.data_ptr()


@pytest.mark.linalg_qr
@pytest.mark.parametrize("shape", [(256, 64), (64, 512), (4, 128, 32)])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_transposed_input(shape, dtype):
    """Transposed views (non-contiguous, swapped strides) must work."""
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("fp64 is not supported on this device")
    full = torch.randn(shape[:-2] + (shape[-1], shape[-2]), dtype=dtype, device=DEVICE)
    inp = full.transpose(-1, -2)
    assert not inp.is_contiguous()
    if flag_gems.vendor_name == "kunlunxin" and utils.TO_CPU:
        # Same as non_contiguous: move the contiguous backing storage and
        # transpose on the CPU to preserve the exact layout without a strided
        # XPU -> CPU copy.
        ref_inp = full.to("cpu").transpose(-1, -2)
    else:
        ref_inp = utils.to_reference(inp)

    ref_Q, ref_R = torch.linalg.qr(ref_inp)
    res_Q, res_R = flag_gems.linalg_qr(inp)

    _assert_qr_valid(res_Q, res_R, ref_Q, ref_R, "reduced", dtype)


@pytest.mark.linalg_qr
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float16, torch.bfloat16])
def test_linalg_qr_unsupported_dtype(dtype):
    """Unsupported dtypes raise NotImplementedError (not a wrong result)."""
    inp = torch.randn(8, 8, device=DEVICE).to(dtype)
    with pytest.raises(NotImplementedError):
        flag_gems.linalg_qr(inp)


@pytest.mark.linalg_qr
def test_linalg_qr_dim_lt_2():
    inp = torch.randn(8, device=DEVICE)
    with pytest.raises(RuntimeError):
        flag_gems.linalg_qr(inp)


_KUNLUNXIN_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="covers the kunlunxin-specific linalg_qr kernel paths",
)


@pytest.mark.linalg_qr
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize(
    "shape,mode",
    [
        ((16384, 64), "reduced"),  # TSQR Q assembly
        ((16384, 64), "r"),  # TSQR R-only (Q must be empty, not None)
        ((4096, 4), "complete"),  # low-rank complete Q = I - X V^T
        ((2048, 64), "complete"),  # blocked complete-Q assembly
    ],
)
def test_linalg_qr_kunlunxin_paths(shape, mode):
    """Exercise the kunlunxin-specific TSQR / low-rank / complete paths."""
    dtype = torch.float32
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    ref_inp = utils.to_reference(inp)
    ref_Q, ref_R = torch.linalg.qr(ref_inp, mode=mode)
    res_Q, res_R = flag_gems.linalg_qr(inp, mode=mode)
    assert res_Q.shape == ref_Q.shape
    assert res_R.shape == ref_R.shape
    assert res_Q.device.type == flag_gems.device
    assert res_R.device.type == flag_gems.device
    _assert_qr_valid(res_Q, res_R, ref_Q, ref_R, mode, dtype)


@pytest.mark.linalg_qr_out
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("mode", ["reduced", "r"])
def test_linalg_qr_out_kunlunxin_tsqr(mode):
    """The out= variant must also handle the m > 8192 TSQR path."""
    shape = (16384, 64)
    dtype = torch.float32
    inp = torch.randn(shape, dtype=dtype, device=DEVICE)
    inp_before = inp.clone()
    ref_inp = utils.to_reference(inp)
    q_shape, r_shape = _qr_out_shapes(shape, mode)
    ref_Q = ref_inp.new_empty(q_shape)
    ref_R = ref_inp.new_empty(r_shape)
    torch.linalg.qr(ref_inp, mode=mode, out=(ref_Q, ref_R))

    out_Q = torch.full(q_shape, float("nan"), dtype=dtype, device=DEVICE)
    out_R = torch.full(r_shape, float("nan"), dtype=dtype, device=DEVICE)
    ret_Q, ret_R = flag_gems.linalg_qr_out(inp, mode=mode, Q=out_Q, R=out_R)

    assert ret_Q.data_ptr() == out_Q.data_ptr()
    assert ret_R.data_ptr() == out_R.data_ptr()
    assert ret_Q.shape == ref_Q.shape
    assert ret_R.shape == ref_R.shape
    assert torch.equal(inp, inp_before)
    assert not torch.isnan(ret_Q).any() and not torch.isnan(ret_R).any()
    _assert_qr_valid(ret_Q, ret_R, ref_Q, ref_R, mode, dtype)


@pytest.mark.linalg_qr
@_KUNLUNXIN_ONLY
def test_linalg_qr_tsqr_complete_not_supported():
    inp = torch.randn((16384, 64), dtype=torch.float32, device=DEVICE)
    with pytest.raises(NotImplementedError, match="complete mode above 8192 rows"):
        flag_gems.linalg_qr(inp, mode="complete")


@pytest.mark.linalg_qr
@_KUNLUNXIN_ONLY
@pytest.mark.parametrize("mode", ["reduced", "r"])
def test_linalg_qr_tsqr_wide_not_supported(mode):
    inp = torch.randn((16384, 1025), dtype=torch.float32, device=DEVICE)
    with pytest.raises(NotImplementedError, match="m > 8192 and n > 1024"):
        flag_gems.linalg_qr(inp, mode=mode)
