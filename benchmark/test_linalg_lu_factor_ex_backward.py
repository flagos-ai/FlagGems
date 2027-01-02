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
"""Backward benchmark for ``linalg_lu_factor_ex``.

ATen registers no ``linalg_lu_factor_ex_backward`` schema; the operator is
differentiated through the ``torch.autograd.Function`` attached to the FlagGems
forward.  ``base.Benchmark``'s single-output ``is_backward`` path cannot express
a forward that also returns the integer ``pivots``/``info`` tensors, so this
class keeps the default shape resolution and times the real backward closure:
``torch.autograd.grad`` over ``LU`` with respect to the input matrix.

The candidate path calls ``flag_gems.linalg_lu_factor_ex`` directly (which
routes through the custom autograd node); the reference path calls
``torch.linalg.lu_factor_ex``.  The factorization and the first forward stay
outside the timed closure, so the reported latency is the backward pass,
including the autograd call overhead.
"""

import math

import pytest
import torch

import flag_gems

from . import base

# Square, tall, wide and batched shapes cover each branch of the LU gradient.
LINALG_LU_FACTOR_EX_BACKWARD_SHAPES = [
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 128),
    (128, 64),
    (64, 128),
    (4, 8, 8),
]
if flag_gems.vendor_name == "nvidia":
    # Native linear algebra requires float32/float64; other backends may lack fp64.
    LINALG_LU_FACTOR_EX_BACKWARD_DTYPES = [torch.float32, torch.float64]
else:
    # Native linear algebra requires float32/float64; other backends may lack fp64.
    LINALG_LU_FACTOR_EX_BACKWARD_DTYPES = [torch.float32]


def _rule_from_factors(grad_lu, LU, pivots, pivot):
    """ATen's derivative rule evaluated in float64 from the timed factors."""
    LU64 = LU.detach().double()
    grad64 = grad_lu.detach().double()
    _, lower, upper = torch.lu_unpack(
        LU64, pivots.detach(), unpack_data=True, unpack_pivots=pivot
    )
    m, n = LU64.shape[-2], LU64.shape[-1]
    k = min(m, n)
    grad_l = grad64[..., :, :k]
    grad_u = grad64[..., :k, :]
    if m == n:
        a_grad = (lower.mH @ grad_l).tril(-1) + (grad_u @ upper.mH).triu()
        a_grad = torch.linalg.solve_triangular(
            upper.mH, a_grad, upper=False, left=False
        )
        a_grad = torch.linalg.solve_triangular(
            lower.mH, a_grad, upper=True, left=True, unitriangular=True
        )
    elif m < n:
        upper1 = upper[..., :, :k]
        a_grad = lower.mH @ grad_l - grad_u.triu() @ upper.mH
        a_grad = torch.linalg.solve_triangular(
            upper1.mH, a_grad.tril(-1), upper=False, left=False
        )
        a_grad = torch.cat(
            [a_grad + grad_u[..., :, :k].triu(), grad_u[..., :, k:]], dim=-1
        )
        a_grad = torch.linalg.solve_triangular(
            lower.mH, a_grad, upper=True, left=True, unitriangular=True
        )
    else:
        lower1 = lower[..., :k, :]
        a_grad = grad_u @ upper.mH - lower.mH @ grad_l.tril(-1)
        a_grad = torch.linalg.solve_triangular(
            lower1.mH, a_grad.triu(), upper=True, left=True, unitriangular=True
        )
        a_grad = torch.cat(
            [a_grad + grad_l[..., :k, :].tril(-1), grad_l[..., k:, :]], dim=-2
        )
        a_grad = torch.linalg.solve_triangular(
            upper.mH, a_grad, upper=False, left=False
        )
    if pivot:
        permutation = torch.lu_unpack(
            LU64, pivots.detach(), unpack_data=False, unpack_pivots=True
        )[0]
        a_grad = permutation @ a_grad
    return a_grad.to(LU.dtype)


class LinalgLUFactorExBackwardBenchmark(base.Benchmark):
    """Times the autograd backward of the compact LU factorization."""

    DEFAULT_SHAPE_DESC = "(*B), M, N"

    def set_shapes(self, shape_file_path=None):
        self.shapes = LINALG_LU_FACTOR_EX_BACKWARD_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            inp = torch.randn(shape, dtype=cur_dtype, device=self.device)
            yield (inp,)

    def get_latency(self, op, *args, **kwargs):
        inp = args[0]
        work = inp.detach().clone().requires_grad_(True)
        res = op(work)
        grad_lu = torch.randn_like(res.LU)

        def run():
            return torch.autograd.grad(res.LU, (work,), (grad_lu,), retain_graph=True)

        # Correctness gate before timing: a stale or broken kernel must not be
        # timed as a fast candidate.  The reference is float64 on the same
        # factors, so it is independent of the forward's own rounding.
        grad_a = run()[0]
        expected = _rule_from_factors(grad_lu, res.LU, res.pivots, True)
        rel = float((grad_a.to(expected.dtype) - expected).norm() / expected.norm())
        if not math.isfinite(rel) or rel > 5e-4:
            pytest.fail(
                f"linalg_lu_factor_ex backward relative error {rel:.3e} " "exceeds 5e-4"
            )

        return self._time_callable(run, None)


@pytest.mark.linalg_lu_factor_ex_backward
def test_linalg_lu_factor_ex_backward():
    bench = LinalgLUFactorExBackwardBenchmark(
        op_name="linalg_lu_factor_ex_backward",
        torch_op=torch.linalg.lu_factor_ex,
        gems_op=flag_gems.linalg_lu_factor_ex,
        dtypes=LINALG_LU_FACTOR_EX_BACKWARD_DTYPES,
        is_backward=True,
    )
    bench.run()
