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

"""Backward benchmark for ``aten::linalg_lu``.

``torch.linalg.lu`` returns three outputs (``P``, ``L``, ``U``), so
``base.Benchmark``'s single-output ``is_backward`` path cannot express this
operator. The class below keeps the default shape resolution of the forward
benchmark and times the real backward closure: ``torch.autograd.grad`` over
``(L, U)`` with respect to the input matrix, using two independent upstream
gradients and reusing the graph built once outside the timed region.

The candidate path calls ``flag_gems.linalg_lu`` directly, which wraps the
public forward in the custom autograd Function; the reference path calls
``torch.linalg.lu``. Timing covers the ``torch.autograd.grad`` call only,
including the autograd engine overhead.
"""

import math

import pytest
import torch

import flag_gems

from . import base

# Square, both rectangular orientations, and a batched case.
LINALG_LU_BACKWARD_SHAPES = [
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 128),
    (16, 32),
    (32, 16),
    (4, 32, 32),
]
# Native linear algebra requires float32/float64; other backends may lack fp64.
LINALG_LU_BACKWARD_DTYPES = [torch.float32]


def _lu_backward_reference(L_grad, U_grad, P, L, U):
    """Native ``linalg_lu_backward`` rule, evaluated in float64."""
    lf = L.double()
    uf = U.double()
    gl = L_grad.double()
    gu = U_grad.double()
    p = P.double()

    m, n = lf.shape[-2], uf.shape[-1]
    k = min(m, n)
    if m == n:
        a = (lf.mH @ gl).tril(-1) + (gu @ uf.mH).triu()
        a = torch.linalg.solve_triangular(uf.mH, a, upper=False, left=False)
        a = torch.linalg.solve_triangular(
            lf.mH, a, upper=True, left=True, unitriangular=True
        )
    elif m < n:
        a = lf.mH @ gl - gu.triu() @ uf.mH
        a = torch.linalg.solve_triangular(
            uf[..., :, :k].mH, a.tril(-1), upper=False, left=False
        )
        a = torch.cat([a + gu[..., :, :k].triu(), gu[..., :, k:]], dim=-1)
        a = torch.linalg.solve_triangular(
            lf.mH, a, upper=True, left=True, unitriangular=True
        )
    else:
        a = gu @ uf.mH - lf.mH @ gl.tril(-1)
        a = torch.linalg.solve_triangular(
            lf[..., :k, :].mH, a.triu(), upper=True, left=True, unitriangular=True
        )
        a = torch.cat([a + gl[..., :k, :].tril(-1), gl[..., k:, :]], dim=-2)
        a = torch.linalg.solve_triangular(uf.mH, a, upper=False, left=False)
    return p @ a


class LinalgLuBackwardBenchmark(base.Benchmark):
    """Times the autograd backward of the LU factors w.r.t. the input."""

    DEFAULT_SHAPE_DESC = "(*B), M, N"

    def set_shapes(self, shape_file_path=None):
        self.shapes = LINALG_LU_BACKWARD_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            yield (torch.randn(shape, dtype=cur_dtype, device=self.device),)

    def get_latency(self, op, *args, **kwargs):
        inp = args[0]
        work = inp.detach().clone().requires_grad_(True)
        p, lf, uf = op(work)
        grad_l = torch.randn_like(lf)
        grad_u = torch.randn_like(uf)

        def run():
            return torch.autograd.grad(
                (lf, uf), (work,), (grad_l, grad_u), retain_graph=True
            )

        # Correctness gate before timing: a stale or broken kernel must not be
        # timed as a fast candidate. The reference is float64 on the same
        # factors, so it is independent of the forward's own rounding.
        grad_a = run()[0]
        expected = _lu_backward_reference(
            grad_l, grad_u, p.detach(), lf.detach(), uf.detach()
        )
        rel = float((grad_a.double() - expected).norm() / expected.norm())
        if not math.isfinite(rel) or rel > 5e-4:
            pytest.fail(f"linalg_lu backward relative error {rel:.3e} exceeds 5e-4")

        return self._time_callable(run, None)


@pytest.mark.linalg_lu_backward
def test_linalg_lu_backward():
    def _torch_lu(A):
        return torch.linalg.lu(A)

    bench = LinalgLuBackwardBenchmark(
        op_name="linalg_lu_backward",
        torch_op=_torch_lu,
        gems_op=flag_gems.linalg_lu,
        dtypes=LINALG_LU_BACKWARD_DTYPES,
        is_backward=True,
    )
    bench.run()
