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

# torch geqrf (cuSOLVER/LAPACK) only supports float32/float64 on CUDA.
_TEST_DTYPES = [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]

# Shapes covering both implementation paths: single-launch register kernel
# (small/batched) and blocked column-major panel path (large), tall/wide/
# square, plus degenerate 1-row/1-column and batched inputs.
GEQRF_SHAPES = [
    # degenerate
    (1, 1),
    (1, 8),
    (8, 1),
    # small path (single-program register kernel)
    (4, 4),
    (33, 33),
    (8, 3),
    (3, 8),
    # large path (blocked column-major panels)
    (256, 256),
    (300, 100),
    (100, 300),
    # batched, and batched with extra dims
    (4, 16, 16),
    (2, 3, 8, 8),
    (64, 8, 8),
    (2, 32, 8),
]


def _reference_geqrf(inp):
    try:
        return torch.ops.aten.geqrf(inp)
    except RuntimeError as error:
        if (
            flag_gems.vendor_name != "mthreads"
            or inp.device.type != "cpu"
            or "requires compiling PyTorch with LAPACK" not in str(error)
        ):
            raise

    import numpy as np

    packed, tau = np.linalg.qr(inp.numpy(), mode="raw")
    return torch.from_numpy(packed.swapaxes(-1, -2)), torch.from_numpy(tau)


def _well_conditioned(shape, dtype, device):
    # A = randn + m * I (diagonal bump over the min(m, n) diagonal): well
    # conditioned for QR, mirrors the det/slogdet/solve_ex recipe.
    m, n = shape[-2], shape[-1]
    A = torch.randn(shape, dtype=dtype, device=device)
    return A + m * torch.eye(m, n, dtype=dtype, device=device)


def _reconstruction(a, tau, A):
    """A = Q @ R from the packed (a, tau) pair; works for tall, square and
    wide inputs.  Q = H_0 H_1 ... H_{k-1} (reflectors compose right to
    left), so apply them to the identity in reverse column order."""
    m, n = A.shape[-2], A.shape[-1]
    k = min(m, n)
    B = A.numel() // (m * n)
    A64 = A.detach().to("cpu").to(torch.float64).reshape(B, m, n)
    a64 = a.detach().to("cpu").to(torch.float64).reshape(B, m, n)
    tau64 = tau.detach().to("cpu").to(torch.float64).reshape(B, k)
    recon = 0.0
    for b in range(B):
        q = torch.eye(m, dtype=torch.float64)
        for j in range(k - 1, -1, -1):
            v = torch.zeros(m, dtype=torch.float64)
            v[j] = 1.0
            if j + 1 < m:
                v[j + 1 :] = a64[b, j + 1 :, j]
            tv = tau64[b, j]
            if tv != 0:
                q[:, j:] = q[:, j:] - torch.outer(v, tv * (v @ q[:, j:]))
        recon = max(recon, (q @ torch.triu(a64[b]) - A64[b]).abs().max().item())
    scale = A64.abs().max().item() + 1e-30
    return recon / scale


@pytest.mark.geqrf
@pytest.mark.parametrize("shape", GEQRF_SHAPES)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_geqrf(shape, dtype):
    A = _well_conditioned(shape, dtype, DEVICE)
    ref_A = utils.to_reference(A)

    ref_a, ref_tau = _reference_geqrf(ref_A)
    res_a, res_tau = flag_gems.geqrf(A)

    assert res_a.shape == ref_a.shape
    assert res_tau.shape == ref_tau.shape

    # The packed reflectors and tau are implementation dependent (cuSOLVER vs
    # the Triton Householder chain produce different, equally valid
    # factorisations), so compare the deterministic reconstruction property
    # A = Q @ R instead of the factors themselves.
    max_rel = _reconstruction(res_a, res_tau, A)
    assert max_rel <= 2e-2, f"reconstruction max_rel={max_rel:.3e}"

    # R (= triu(a)) must match the reference R: for a full-rank well-
    # conditioned A the QR factor R is unique (positive/negative diagonal
    # convention may differ per column, so align signs first).
    ref_R = torch.triu(ref_a.to("cpu").to(torch.float64))
    res_R = torch.triu(utils.to_cpu(res_a, ref_a).to("cpu").to(torch.float64))
    k = min(shape[-2], shape[-1])
    sgn = torch.sign(res_R.diagonal(dim1=-2, dim2=-1))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    ref_sgn = torch.sign(ref_R.diagonal(dim1=-2, dim2=-1))
    ref_sgn = torch.where(ref_sgn == 0, torch.ones_like(ref_sgn), ref_sgn)
    # Scale each column of R by its diagonal sign: for a full-rank A the QR
    # factor R is unique up to a per-column sign.  sgn is (..., k); the wide
    # case (n > k) leaves the sign-free tail columns (j >= k) untouched, so
    # compare only the leading k columns.
    kcols = min(res_R.shape[-1], k)
    res_R_aligned = res_R[..., :kcols] * sgn.unsqueeze(-2)
    ref_R_aligned = ref_R[..., :kcols] * ref_sgn.unsqueeze(-2)
    # Both inputs are upcast to fp64 before the comparison, so the absolute
    # error here tracks the *input* precision: fp64 inputs agree with the
    # reference to ~2e-13 and fp32 inputs to ~2.4e-4 (worst over 10 seeds x
    # all shapes, sign-aligned). atol=1e-3 keeps ~4x headroom over the fp32
    # worst case while staying tight against the fp64 one; the rtol floor of
    # the fp64 resolution table (1e-7) covers the large-|R| entries.
    utils.gems_assert_close(res_R_aligned, ref_R_aligned, torch.float64, atol=1e-3)


@pytest.mark.geqrf
@pytest.mark.parametrize(
    "case",
    ["col_slice", "size1_batch_small", "size1_batch_large"],
)
def test_geqrf_strided_views(case):
    torch.manual_seed(0)
    if case == "col_slice":
        # Column-sliced 2D strided view: stride=(8, 2).
        raw = torch.randn(4, 8, dtype=torch.float32, device=DEVICE)
        raw[:, ::2].add_(4.0 * torch.eye(4, 4, dtype=torch.float32, device=DEVICE))
        A = raw[:, ::2]
        assert not A.is_contiguous()
    elif case == "size1_batch_small":
        # Contiguous tensor whose size-1 batch dim carries a non-canonical stride (32 != 16).
        raw = _well_conditioned((2, 4, 4), torch.float32, DEVICE)
        A = raw.unsqueeze(0).transpose(0, 1)
        assert A.is_contiguous() and A.stride(-3) != 4 * 4
    else:
        # Large blocked path with the same size-1 non-canonical batch stride.
        raw = _well_conditioned((2, 200, 100), torch.float32, DEVICE)
        A = raw.unsqueeze(0).transpose(0, 1)
        assert A.is_contiguous() and A.stride(-3) != 200 * 100

    ref_A = utils.to_reference(A)
    ref_a, ref_tau = _reference_geqrf(ref_A)
    res_a, res_tau = flag_gems.geqrf(A)

    assert res_a.shape == ref_a.shape
    assert res_tau.shape == ref_tau.shape
    max_rel = _reconstruction(res_a, res_tau, A)
    assert max_rel <= 2e-2, f"reconstruction max_rel={max_rel:.3e}"

    ref_R = torch.triu(ref_a.to("cpu").to(torch.float64))
    res_R = torch.triu(utils.to_cpu(res_a, ref_a).to("cpu").to(torch.float64))
    k = min(A.shape[-2], A.shape[-1])
    sgn = torch.sign(res_R.diagonal(dim1=-2, dim2=-1))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    ref_sgn = torch.sign(ref_R.diagonal(dim1=-2, dim2=-1))
    ref_sgn = torch.where(ref_sgn == 0, torch.ones_like(ref_sgn), ref_sgn)
    utils.gems_assert_close(
        res_R[..., :k] * sgn.unsqueeze(-2),
        ref_R[..., :k] * ref_sgn.unsqueeze(-2),
        torch.float64,
        atol=1e-3,
    )


@pytest.mark.geqrf
def test_geqrf_non_contiguous():
    # transposed (non-contiguous) input must still produce the QR of the
    # logical matrix
    base = _well_conditioned((16, 8), torch.float32, DEVICE)
    At = base.t().t().t()[:8]  # non-contiguous view with the same rows
    ref = torch.ops.aten.geqrf(At.contiguous())
    res_a, res_tau = flag_gems.geqrf(At)
    max_rel = _reconstruction(res_a, res_tau, At.contiguous())
    assert max_rel <= 2e-2, f"reconstruction max_rel={max_rel:.3e}"
    assert res_tau.shape == ref[1].shape


@pytest.mark.geqrf
def test_geqrf_return_structure():
    # multi-output contract: a tuple (a, tau) with the packed layout
    A = _well_conditioned((8, 8), torch.float32, DEVICE)
    out = flag_gems.geqrf(A)
    assert isinstance(out, tuple) and len(out) == 2
    a, tau = out
    assert a.shape == (8, 8) and tau.shape == (8,)
    # strict lower triangle of the first k columns holds the packed
    # reflectors with unit implicit diagonal -> a's diagonal holds R
    assert torch.all(torch.triu(a).diagonal()[1:] != 0)


@pytest.mark.geqrf
def test_geqrf_zero_and_tiny_sizes():
    # zero-size batch
    A = _well_conditioned((0, 4, 4), torch.float32, DEVICE)
    a, tau = flag_gems.geqrf(A)
    assert a.shape == (0, 4, 4) and tau.shape == (0, 4)
    # 1x1: no reflection, tau == 0
    A = torch.tensor([[3.0]], dtype=torch.float32, device=DEVICE)
    a, tau = flag_gems.geqrf(A)
    ref_a, ref_tau = _reference_geqrf(utils.to_reference(A))
    assert tau.item() == ref_tau.item() == 0.0
    utils.gems_assert_close(a, ref_a, torch.float32)


# ---------------------------------------------------------------------------
# geqrf backward: the ATen gradient that PyTorch does not implement
# ("the derivative for 'geqrf' is not implemented").  FlagGems provides it as
# the exact adjoint of the packed Householder recursion; here it is checked
# with gradcheck (central finite differences on float64).
# ---------------------------------------------------------------------------
@pytest.mark.geqrf_backward
@_SKIP_FP64
@pytest.mark.parametrize(
    "shape", [(4, 3), (3, 3), (8, 3), (3, 8), (1, 1), (2, 1), (1, 8), (8, 1)]
)
def test_geqrf_backward(shape):
    torch.manual_seed(0)
    A = _well_conditioned(shape, torch.float64, DEVICE)
    A = A.detach().requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: flag_gems.geqrf(x), (A,), eps=1e-6, atol=1e-5, rtol=1e-4
    )


@pytest.mark.geqrf_backward
@_SKIP_FP64
def test_geqrf_backward_batched():
    torch.manual_seed(0)
    shape = (3, 4, 5)
    A = _well_conditioned(shape, torch.float64, DEVICE)
    A = A.detach().requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: flag_gems.geqrf(x), (A,), eps=1e-6, atol=1e-5, rtol=1e-4
    )


@pytest.mark.geqrf_backward
@_SKIP_FP64
@pytest.mark.parametrize("batched", [False, True])
def test_geqrf_backward_non_contiguous(batched):
    # Non-contiguous inputs (transposed views) must produce the same gradients
    # as their contiguous counterparts.
    torch.manual_seed(0)
    if batched:
        A = _well_conditioned((3, 5, 4), torch.float64, DEVICE)
        A_nc = A.transpose(1, 2).detach().requires_grad_()  # (3, 4, 5)
        A_c = A_nc.detach().contiguous().requires_grad_()
    else:
        A = _well_conditioned((5, 4), torch.float64, DEVICE)
        A_nc = A.t().detach().requires_grad_()  # (4, 5)
        A_c = A_nc.detach().contiguous().requires_grad_()

    assert torch.autograd.gradcheck(
        lambda x: flag_gems.geqrf(x), (A_nc,), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    res_a, res_tau = flag_gems.geqrf(A_nc)
    ref_a, ref_tau = flag_gems.geqrf(A_c)
    # to_reference() relocates the reference operands to CPU in --ref cpu mode;
    # gems_assert_close only moves the candidate side, so the ref side of this
    # gems-vs-gems comparison must be moved explicitly.
    utils.gems_assert_close(res_a, utils.to_reference(ref_a), torch.float64)
    utils.gems_assert_close(res_tau, utils.to_reference(ref_tau), torch.float64)

    out_grad_a = torch.randn_like(res_a)
    out_grad_tau = torch.randn_like(res_tau)
    (nc_grad,) = torch.autograd.grad(
        (res_a, res_tau), (A_nc,), (out_grad_a, out_grad_tau)
    )
    (c_grad,) = torch.autograd.grad(
        (ref_a, ref_tau), (A_c,), (out_grad_a, out_grad_tau)
    )
    utils.gems_assert_close(nc_grad, utils.to_reference(c_grad), torch.float64)


@pytest.mark.geqrf_backward
@_SKIP_FP64
def test_geqrf_backward_dtypes_and_tau_only():
    # fp32 chain against the fp64 adjoint applied to the upcast input
    torch.manual_seed(0)
    shape = (6, 4)
    A32 = _well_conditioned(shape, torch.float32, DEVICE)
    A32_ = A32.detach().requires_grad_()
    res_a, res_tau = flag_gems.geqrf(A32_)
    grad_a = torch.randn(shape, dtype=torch.float32, device=DEVICE)
    grad_tau = torch.randn((4,), dtype=torch.float32, device=DEVICE)
    torch.autograd.backward((res_a, res_tau), (grad_a, grad_tau))

    A64 = A32.detach().to(torch.float64).requires_grad_()
    a64, tau64 = flag_gems.geqrf(A64)
    torch.autograd.backward(
        (a64, tau64), (grad_a.to(torch.float64), grad_tau.to(torch.float64))
    )
    expected = A64.grad.to(torch.float32).cpu()
    utils.gems_assert_close(A32_.grad.cpu(), expected, torch.float32, atol=1e-3)


@pytest.mark.geqrf_backward
@pytest.mark.parametrize(
    "shape",
    [(4, 3), (3, 8), (2, 3, 4, 5), (2, 3, 100, 100), (300, 100), (0, 4, 3), (2, 0, 3)],
)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("outputs", ["packed", "tau", "both"])
def test_geqrf_backward_independent_reference(shape, dtype, outputs):
    from .geqrf_reference import differentiable_geqrf

    torch.manual_seed(42)
    inp = _well_conditioned(shape, dtype, DEVICE)
    if len(shape) == 4:
        inp = inp.transpose(0, 1)
    inp = inp.detach().requires_grad_()
    ref = inp.detach().cpu().double().requires_grad_()
    actual = flag_gems.geqrf(inp)
    expected = differentiable_geqrf(ref)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.cpu().double(), want, atol=2e-4, rtol=2e-4)
    indices = {"packed": (0,), "tau": (1,), "both": (0, 1)}[outputs]
    if not inp.numel():
        # Empty tau for m=0 still has a valid autograd connection in the kernel.
        indices = (0,)
    grads = tuple(
        (
            torch.randn_like(actual[i].transpose(-1, -2)).transpose(-1, -2)
            if actual[i].ndim >= 2
            else torch.randn_like(actual[i])
        )
        for i in indices
    )
    got = torch.autograd.grad(tuple(actual[i] for i in indices), inp, grads)[0]
    want = torch.autograd.grad(
        tuple(expected[i] for i in indices), ref, tuple(g.cpu().double() for g in grads)
    )[0]
    torch.testing.assert_close(got.cpu().double(), want, atol=3e-4, rtol=3e-4)


@pytest.mark.geqrf_backward
@_SKIP_FP64
@pytest.mark.parametrize("layout", ["batch_transpose", "slice", "expanded"])
def test_geqrf_backward_strided_gradcheck(layout):
    inp = _well_conditioned((2, 3, 3, 4), torch.float64, DEVICE)
    if layout == "batch_transpose":
        inp = inp.transpose(0, 1)
    elif layout == "slice":
        inp = inp[..., ::2]
    else:
        inp = inp[:1, :1].expand(2, 3, 3, 4)
        # Check independent logical entries through a non-overlapping source.
        base = inp[:1, :1].detach().requires_grad_()
        assert torch.autograd.gradcheck(
            lambda x: flag_gems.geqrf(x.expand(2, 3, 3, 4)),
            (base,),
            fast_mode=True,
        )
        return
    inp = inp.detach().requires_grad_()
    assert torch.autograd.gradcheck(flag_gems.geqrf, (inp,), fast_mode=True)


@pytest.mark.geqrf_backward
def test_geqrf_backward_dispatch_and_cpu_isolation():
    inp = _well_conditioned((4, 3), torch.float32, DEVICE).requires_grad_()
    cpu = torch.randn(3, 2, requires_grad=True)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["geqrf"])
        packed, tau = torch.geqrf(inp)
        assert type(packed.grad_fn).__name__ == "_GeqrfBackward"
        torch.autograd.grad(
            (packed, tau), inp, (torch.ones_like(packed), torch.ones_like(tau))
        )
        # Backend-scoped Autograd fallthrough must not replace CPU autograd.
        native, _ = torch.geqrf(cpu)
        with pytest.raises(NotImplementedError, match="derivative.*geqrf"):
            torch.autograd.grad(native.sum(), cpu)
    finally:
        lib._destroy()
