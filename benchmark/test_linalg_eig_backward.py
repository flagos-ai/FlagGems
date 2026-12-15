# Copyright 2026 The FlagOS Contributors.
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

import math

import pytest
import torch

import flag_gems

from . import base

# The forward benchmark's shapes; the backward keeps exactly those so both
# directions are measured on the same problems.  ``linalg_eig`` keeps the whole
# matrix in a register tile, so the range stops at 64.
EIG_BENCHMARK_SHAPES = [(8, 8), (16, 16), (32, 32), (64, 64)]


class LinalgEigBackwardBenchmark(base.Benchmark):
    """Backward of ``linalg_eig`` measured through the real autograd entry.

    A single input tensor is enough: the shared measurement path sets
    ``requires_grad`` on it, runs the forward once outside the timer, and then
    times ``torch.autograd.grad`` on the two differentiable outputs.

    Because ``eig`` returns two differentiable tensors, the upstream gradients
    cannot come from the shared one-output path; they are built here once from a
    phase-invariant reconstruction loss (the only kind of eigenvector gradient
    that is well defined, and the one native ATen accepts).  They are a pure
    function of ``A`` and are therefore identical for the native baseline and
    the Gems candidate, which is what a timing comparison needs.
    """

    MAX_BACKWARD_ELEMENTS = None

    def set_shapes(self, shape_file_path=None):
        self.shapes = EIG_BENCHMARK_SHAPES

    def get_case_iter(self, dtype):
        for ordinal, shape in enumerate(self.shapes):
            yield self._case_from_plan(
                dtype,
                ordinal,
                base.BenchmarkCasePlan(
                    shape={"A": list(shape)},
                    params={},
                    builder_args=(shape,),
                ),
            )

    def build_inputs(self, case):
        plan = case.builder_args[0]
        (shape,) = plan.builder_args
        torch.manual_seed(0)
        # Orthogonal eigenvector matrix (conjugation by Q), so the eigenpairs are
        # well conditioned and both forwards decompose the same operator.  The
        # 2x2 rotation blocks give every shape a complex-conjugate spectrum.
        q, _ = torch.linalg.qr(torch.randn(shape, dtype=case.dtype, device=self.device))
        n = shape[-1]
        block = torch.zeros(shape, dtype=case.dtype, device=self.device)
        for i in range(0, n - 1, 2):
            angle = 0.3 + 0.2 * i
            c, s = math.cos(angle), math.sin(angle)
            block[i, i] = c
            block[i + 1, i + 1] = c
            block[i, i + 1] = -s
            block[i + 1, i] = s
        a = q @ block @ q.transpose(-2, -1)
        return a.contiguous(), {}

    def _benchmark_callable(self, op, *args, **kwargs):
        """Time only the eigen-decomposition backward."""
        a = args[0]
        w, v = op(a)
        grad_w, grad_v = _upstream_gradients(w, v, a)
        fn = lambda: torch.autograd.grad(
            (w, v), (a,), (grad_w, grad_v), retain_graph=True
        )
        return fn, [a]


def _upstream_gradients(w, v, a):
    """Phase-invariant upstream gradients of the eigenpairs of ``a``.

    Built from ``(w, v)`` themselves so the same numbers are handed to the
    native baseline and the Gems candidate regardless of which eigenvector
    branch each forward picked: the reconstruction ``V diag(w) V^-1`` is
    invariant under a per-column phase.
    """
    n = a.shape[-1]
    torch.manual_seed(1)
    target = torch.randn(a.shape, dtype=a.dtype, device=a.device)
    coef = torch.randn(n, dtype=a.dtype, device=a.device)
    wd = w.detach().requires_grad_(True)
    vd = v.detach().requires_grad_(True)
    rebuilt = vd @ torch.diag_embed(wd) @ torch.linalg.inv(vd)
    loss = ((rebuilt - target).abs() ** 2).sum() + (coef * wd).sum().real
    grad_w, grad_v = torch.autograd.grad(loss, (wd, vd))
    return grad_w.detach().contiguous(), grad_v.detach().contiguous()


@pytest.mark.linalg_eig_backward
def test_linalg_eig_backward():
    """Backward of ``linalg_eig`` on the forward benchmark's shapes."""
    bench = LinalgEigBackwardBenchmark(
        op_name="linalg_eig_backward",
        torch_op=torch.linalg.eig,
        gems_op=flag_gems.linalg_eig,
        # CUDA eig supports float32; the forward QR iteration uses fp32.
        # CUDA eig supports float32; the forward QR iteration uses fp32.
        # CUDA eig supports float32; the forward QR iteration uses fp32.
        # CUDA eig supports float32; the forward QR iteration uses fp32.
        # CUDA eig supports float32; the forward QR iteration uses fp32.
        dtypes=[torch.float32],
        is_backward=True,
    )
    bench.run()
