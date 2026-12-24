# Copyright 2026, The FlagOS Contributors.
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

"""Kunlunxin-specific regressions for ``aten::linalg_cholesky_ex``.

The vendor override factors one column per kernel launch, so these cases cover
the properties that depend on that layout: device-only dispatch, per-batch
error status, ignored triangles and the FlagGems autograd path.
"""

import sys

import pytest
import torch

import flag_gems
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="XPU regression"
)

DEVICE = flag_gems.device


def _reference_cholesky_ex(inp, *, upper):
    return torch.ops.aten.linalg_cholesky_ex.default(
        inp, upper=upper, check_errors=False
    )


@pytest.mark.linalg_cholesky_ex
@pytest.mark.parametrize("n", [16, 32, 46, 48, 64])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("seed", [0, 17])
def test_linalg_cholesky_ex_column_dependencies(n, upper, seed):
    from torch.utils._python_dispatch import TorchDispatchMode

    class AllocationOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func == torch.ops.aten.empty.memory_format, func
            return func(*args, **(kwargs or {}))

    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn((2, 3, n, n), generator=generator, dtype=torch.float64)
    matrix = (raw @ raw.transpose(-1, -2) + 2.0 * torch.eye(n)).float().to(DEVICE)
    inp = matrix.permute(1, 0, 3, 2)
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp, upcast=True)
    ref_L, ref_info = _reference_cholesky_ex(ref_inp, upper=upper)

    with AllocationOnly():
        res_L, res_info = flag_gems.linalg_cholesky_ex(inp, upper=upper)

    utils.gems_assert_close(res_L, ref_L, torch.float32, reduce_dim=n * n, atol=1e-5)
    utils.gems_assert_equal(res_info, ref_info)
    factor = res_L.cpu().to(torch.float64)
    reconstruction = (
        factor.transpose(-1, -2) @ factor
        if upper
        else factor @ factor.transpose(-1, -2)
    )
    utils.gems_assert_close(
        reconstruction.to(torch.float32),
        ref_inp.cpu().to(torch.float32),
        torch.float32,
        reduce_dim=n * n,
        atol=1e-4,
    )


@pytest.mark.linalg_cholesky_ex
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("n", [16, 64])
def test_linalg_cholesky_ex_column_failure_info(n, upper):
    matrix = torch.eye(n).repeat(4, 1, 1)
    matrix[1, n // 2, n // 2] = -1.0
    matrix[2, n - 1, n - 1] = 0.0
    matrix[3, 0, 0] = float("nan")
    inp = matrix.to(DEVICE)
    _, info = flag_gems.linalg_cholesky_ex(inp, upper=upper)
    utils.gems_assert_equal(
        info, torch.tensor([0, n // 2 + 1, n, 1], dtype=torch.int32)
    )
    with pytest.raises(torch.linalg.LinAlgError, match=f"order {n // 2 + 1}"):
        flag_gems.linalg_cholesky_ex(inp, upper=upper, check_errors=True)


@pytest.mark.linalg_cholesky_ex
@pytest.mark.parametrize("n", [16, 64])
@pytest.mark.parametrize("upper", [False, True])
def test_linalg_cholesky_ex_ignores_other_triangle(n, upper):
    generator = torch.Generator().manual_seed(23)
    raw = torch.randn((n, n), generator=generator)
    matrix = (raw @ raw.T + 2.0 * torch.eye(n)).to(DEVICE)
    mask = torch.ones((n, n), dtype=torch.bool, device=DEVICE)
    mask = mask.tril(-1) if upper else mask.triu(1)
    matrix.masked_fill_(mask, float("nan"))
    ref_inp = utils.to_reference(matrix, upcast=True)
    ref_L, ref_info = _reference_cholesky_ex(ref_inp, upper=upper)
    res_L, res_info = flag_gems.linalg_cholesky_ex(
        matrix, upper=upper, check_errors=True
    )
    utils.gems_assert_close(res_L, ref_L, torch.float32, reduce_dim=n * n, atol=1e-5)
    utils.gems_assert_equal(res_info, ref_info)
    unused = res_L.cpu().tril(-1) if upper else res_L.cpu().triu(1)
    assert torch.count_nonzero(unused) == 0


@pytest.mark.linalg_cholesky_ex_backward
@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("upper", [False, True])
def test_linalg_cholesky_ex_column_autograd(n, upper, monkeypatch):
    generator = torch.Generator().manual_seed(17)
    raw = torch.randn((2, n, n), generator=generator)
    matrix = raw @ raw.transpose(-1, -2) + n * torch.eye(n)
    inp = matrix.to(DEVICE).requires_grad_()
    ref_inp = utils.to_reference(inp.detach(), upcast=True).requires_grad_()
    grad_out = torch.randn((2, n, n), generator=generator)
    res_L, info = flag_gems.linalg_cholesky_ex(inp, upper=upper)
    ref_L, _ = _reference_cholesky_ex(ref_inp, upper=upper)
    module = sys.modules[flag_gems.linalg_cholesky_ex.__module__]
    backward = module.linalg_cholesky_ex_backward
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return backward(*args, **kwargs)

    monkeypatch.setattr(module, "linalg_cholesky_ex_backward", counting)
    (grad,) = torch.autograd.grad(res_L, inp, grad_out.to(DEVICE))
    (ref_grad,) = torch.autograd.grad(
        ref_L, ref_inp, grad_out.to(device=ref_inp.device, dtype=ref_inp.dtype)
    )
    utils.gems_assert_close(grad, ref_grad, torch.float32, reduce_dim=n * n, atol=1e-5)
    assert not info.requires_grad
    assert res_L.grad_fn is not None
    assert calls == [1]
