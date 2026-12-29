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

torch.backends.cuda.matmul.allow_tf32 = False

import flag_gems  # noqa: E402

from . import accuracy_utils as utils  # noqa: E402

# The native linear algebra reference does not support float16/bfloat16.
DTYPES = [torch.float32]
if flag_gems.runtime.device.support_fp64:
    DTYPES.append(torch.float64)

# Stored on the diagonal when a case asks for unitriangular=True.  The flag
# means the diagonal is *not* referenced, so a correct op ignores this value
# and an op that drops the flag does not.  Both the forward solution and the
# (zero) diagonal of grad_A are checked, which makes the flag observable.
_UNITRI_DIAG_DECOY = 7.0


def _make_triangular(n, dtype, device, upper, unitriangular):
    """A well-conditioned triangular matrix: ``I + 0.1 * tri(randn)``."""
    A = torch.randn(n, n, dtype=dtype, device=device)
    A = A.triu(diagonal=1) if upper else A.tril(diagonal=-1)
    A.mul_(0.1)
    A.add_(torch.eye(n, dtype=dtype, device=device))
    if unitriangular:
        A.diagonal(0, -2, -1).fill_(_UNITRI_DIAG_DECOY)
    return A


def _check_backward(A, B, dtype, *, upper, left, unitriangular, grad_wrt=("A", "B")):
    """Compare the full autograd chain of ``flag_gems.linalg_solve_triangular``.

    The reference forward runs through PyTorch; the FlagGems forward is called
    directly (not through ``use_gems``).  Both sides start from independent
    leaves and share the same upstream gradient.  Every differentiable input
    requested by ``grad_wrt`` is compared, not just the forward output.
    """
    ref_A = utils.to_reference(A.detach().clone())
    ref_B = utils.to_reference(B.detach().clone())
    ref_A.requires_grad_("A" in grad_wrt)
    ref_B.requires_grad_("B" in grad_wrt)

    ref_out = torch.linalg.solve_triangular(
        ref_A, ref_B, upper=upper, left=left, unitriangular=unitriangular
    )
    grad_out = torch.randn_like(ref_out)

    named_ref = ((ref_A, "A"), (ref_B, "B"))
    ref_inputs = [tensor for tensor, name in named_ref if name in grad_wrt]
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, grad_out)

    res_A = A.detach().requires_grad_("A" in grad_wrt)
    res_B = B.detach().requires_grad_("B" in grad_wrt)
    res_out = flag_gems.linalg_solve_triangular(
        res_A, res_B, upper=upper, left=left, unitriangular=unitriangular
    )
    named_res = ((res_A, "A"), (res_B, "B"))
    res_inputs = [tensor for tensor, name in named_res if name in grad_wrt]
    res_grads = torch.autograd.grad(res_out, res_inputs, grad_out.to(res_out.device))

    utils.gems_assert_close(res_out, ref_out, dtype)
    for res_grad, ref_grad in zip(res_grads, ref_grads):
        utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.linalg_solve_triangular_backward
@pytest.mark.parametrize("n,k", [(1, 1), (4, 3), (16, 5), (17, 33), (64, 16)])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unitriangular", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_left_triangular_backward(n, k, upper, unitriangular, dtype):
    A = _make_triangular(n, dtype, flag_gems.device, upper, unitriangular)
    B = torch.randn(n, k, dtype=dtype, device=flag_gems.device)
    _check_backward(A, B, dtype, upper=upper, left=True, unitriangular=unitriangular)


@pytest.mark.linalg_solve_triangular_backward
@pytest.mark.parametrize("m,n", [(1, 1), (4, 3), (16, 5), (33, 48), (48, 33)])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unitriangular", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_right_triangular_backward(m, n, upper, unitriangular, dtype):
    A = _make_triangular(n, dtype, flag_gems.device, upper, unitriangular)
    B = torch.randn(m, n, dtype=dtype, device=flag_gems.device)
    _check_backward(A, B, dtype, upper=upper, left=False, unitriangular=unitriangular)


@pytest.mark.linalg_solve_triangular_backward
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_batched_triangular_backward(left, upper, dtype):
    n, k = 17, 5
    batch = (2, 3)
    A = _make_triangular(n, dtype, flag_gems.device, upper, False).repeat(*batch, 1, 1)
    B_shape = (*batch, n, k) if left else (*batch, k, n)
    B = torch.randn(B_shape, dtype=dtype, device=flag_gems.device)
    _check_backward(A, B, dtype, upper=upper, left=left, unitriangular=False)


@pytest.mark.linalg_solve_triangular_backward
@pytest.mark.parametrize("dtype", DTYPES)
def test_non_contiguous_strided_backward(dtype):
    n, k = 33, 5
    A = _make_triangular(n, dtype, flag_gems.device, False, False)
    B = torch.randn(n, k, dtype=dtype, device=flag_gems.device)
    # repeat_interleave -> [a0, a0, a1, a1, ...]; [::2] recovers the original
    # rows with a doubled row stride, so both leaves are strided views.
    A_nc = A.repeat_interleave(2, dim=0)[::2]
    B_nc = B.repeat_interleave(2, dim=0)[::2]
    assert not A_nc.is_contiguous() and not B_nc.is_contiguous()
    _check_backward(A_nc, B_nc, dtype, upper=False, left=True, unitriangular=False)


@pytest.mark.linalg_solve_triangular_backward
@pytest.mark.parametrize("dtype", DTYPES)
def test_non_contiguous_transposed_triangle_backward(dtype):
    n, k = 33, 7
    lower = _make_triangular(n, dtype, flag_gems.device, False, False)
    A = lower.mT  # upper triangular, non-contiguous
    assert not A.is_contiguous()
    B = torch.randn(n, k, dtype=dtype, device=flag_gems.device)
    _check_backward(A, B, dtype, upper=True, left=True, unitriangular=False)


@pytest.mark.linalg_solve_triangular_backward
@pytest.mark.parametrize("grad_wrt", [("A",), ("B",)])
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_partial_grad_backward(grad_wrt, left, dtype):
    n, k = 17, 5
    A = _make_triangular(n, dtype, flag_gems.device, False, False)
    B_shape = (n, k) if left else (k, n)
    B = torch.randn(B_shape, dtype=dtype, device=flag_gems.device)
    _check_backward(
        A, B, dtype, upper=False, left=left, unitriangular=False, grad_wrt=grad_wrt
    )
