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

from . import base, consts


def _reference_linalg_polar(inp):
    """PyTorch reference of the right polar decomposition (A = U @ H)."""
    svd_U, singular_values, Vh = torch.linalg.svd(inp, full_matrices=False)
    polar_U = svd_U @ Vh
    polar_H = Vh.mH @ (singular_values.unsqueeze(-1) * Vh)
    return polar_U, polar_H


class LinalgPolarBackwardBenchmark(base.Benchmark):
    """Backward of ``linalg_polar`` measured through the real autograd entry.

    The forward pass is built once outside the timed closure.  ``linalg_polar``
    returns two differentiable tensors, which the shared one-output
    ``is_backward`` path cannot express (it calls ``randn_like(out)``), so the
    upstream gradients are built here from a fixed seed: identical shapes, so
    the native baseline and the Gems candidate run the exact same
    ``torch.autograd.grad`` call.  The timed interval covers the backward
    (autograd dispatch included), not the forward.
    """

    # Square, batched, or rectangular cases exercise the supported matrix layouts.
    CORE_SHAPES = [(4, 2), (8, 4), (16, 8), (16, 8, 4)]
    # Square, batched, or rectangular cases exercise the supported matrix layouts.
    COMPREHENSIVE_SHAPES = [(64, 8, 4), (32, 16, 8)]

    def set_shapes(self, shape_file_path=None):
        self.shapes = list(self.CORE_SHAPES)
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            self.shapes += self.COMPREHENSIVE_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield (torch.randn(shape, dtype=dtype, device=self.device),)

    def _benchmark_callable(self, op, *args, **kwargs):
        a = args[0]
        u, h = op(a)
        torch.manual_seed(0)
        grad_u = torch.randn(u.shape, dtype=u.dtype, device=u.device)
        grad_h = torch.randn(h.shape, dtype=h.dtype, device=h.device)
        fn = lambda: torch.autograd.grad(
            (u, h), (a,), (grad_u, grad_h), retain_graph=True
        )
        return fn, [a]


@pytest.mark.linalg_polar_backward
def test_linalg_polar_backward():
    bench = LinalgPolarBackwardBenchmark(
        op_name="linalg_polar_backward",
        torch_op=_reference_linalg_polar,
        # The native linear algebra reference does not support float16/bfloat16.
        dtypes=[torch.float32],
        is_backward=True,
        gems_op=flag_gems.linalg_polar,
    )
    bench.run()
