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

"""Backward performance of ``linalg_inv_ex``.

ATen exposes no standalone ``aten::linalg_inv_ex_backward`` schema, so
``is_backward=True`` is the right contract: the shared harness runs the forward
once outside the timer, then times
``torch.autograd.grad(inverse, input, grad_inverse, retain_graph=True)`` on that
graph.  The reported latency therefore covers the backward kernel plus the
autograd call overhead, not a forward+backward total.

``torch_op`` and ``gems_op`` are the two forward callables that build the graph;
both return ``(inverse, info)``, so ``_benchmark_callable`` unwraps the inverse
because the framework hands a single output to ``torch.randn_like`` for the
upstream gradient.
"""

import pytest
import torch

import flag_gems

from . import base

# LU-based inversion requires fp32+ precision; half-precision dtypes lack
# the dynamic range for pivoted elimination.
_TEST_DTYPES = (
    # Native linear algebra requires float32/float64; other backends may lack fp64.
    [torch.float32, torch.float64]
    if flag_gems.vendor_name == "nvidia"
    # Native linear algebra requires float32/float64; other backends may lack fp64.
    else [torch.float32]
)

# Small and batched square matrices cover the register-resident inverse gradients.
BACKWARD_SHAPES = [
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (48, 48),
    (64, 64),
    (2, 16, 16),
]


def _invertible(shape, dtype):
    """Well-conditioned matrices: a modest random part plus a large diagonal."""
    torch.manual_seed(0)
    n = shape[-1]
    A = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    eye = torch.eye(n, dtype=dtype, device=flag_gems.device)
    return A + n * eye


class LinalgInvExBackwardBenchmark(base.Benchmark):
    """Candidates built from the forward, timed through ``autograd.grad``."""

    def set_shapes(self, shape_file_path=None):
        self.shapes = BACKWARD_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield (_invertible(shape, dtype),)

    def _benchmark_callable(self, op, *args, **kwargs):
        # ``linalg_inv_ex`` returns ``(inverse, info)``; only the inverse takes
        # the upstream gradient, so unwrap it before the framework builds the
        # backward timing closure.
        fn = lambda: op(*args, **kwargs)[0]
        out = fn()
        dout = torch.randn_like(out)
        xs = list(filter(lambda x: torch.is_tensor(x) and x.requires_grad, args))
        fn = lambda: torch.autograd.grad(
            (out,), xs, grad_outputs=(dout,), retain_graph=True
        )
        return fn, xs


@pytest.mark.linalg_inv_ex_backward
def test_linalg_inv_ex_backward():
    bench = LinalgInvExBackwardBenchmark(
        op_name="linalg_inv_ex_backward",
        torch_op=torch.linalg.inv_ex,
        gems_op=flag_gems.linalg_inv_ex,
        dtypes=_TEST_DTYPES,
        is_backward=True,
    )
    bench.run()
