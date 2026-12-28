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


class LinalgQRBackwardBenchmark(base.Benchmark):
    """VJP of ``linalg_qr`` measured through the real autograd entry.

    The forward is built once outside the timed closure.  ``linalg_qr``
    returns two differentiable tensors, which the shared one-output
    ``is_backward`` path cannot express (it calls ``randn_like(out)``), so the
    upstream gradients are built here from a fixed seed.  Shapes and dtypes
    match between the native baseline and the Gems candidate, so both run the
    exact same ``torch.autograd.grad`` call.  The timed interval covers the
    backward (autograd dispatch included), not the forward.
    """

    CORE_CASES = [
        ((32, 32), "reduced"),
        ((64, 64), "reduced"),
        ((128, 32), "reduced"),
        ((32, 128), "reduced"),
        ((64, 256), "reduced"),
        ((2, 64, 64), "reduced"),
    ]
    COMPREHENSIVE_CASES = [
        ((256, 128), "reduced"),
        ((512, 64), "reduced"),
        ((4, 64, 64), "reduced"),
    ]

    def set_shapes(self, shape_file_path=None):
        self.cases = list(self.CORE_CASES)
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            self.cases += self.COMPREHENSIVE_CASES

    def get_input_iter(self, dtype):
        for shape, mode in self.cases:
            yield (
                torch.randn(shape, dtype=dtype, device=self.device),
                {"mode": mode},
            )

    def _benchmark_callable(self, op, *args, **kwargs):
        a = args[0]
        q, r = op(a, **kwargs)
        torch.manual_seed(0)
        grad_q = torch.randn(q.shape, dtype=q.dtype, device=q.device)
        grad_r = torch.randn(r.shape, dtype=r.dtype, device=r.device)
        fn = lambda: torch.autograd.grad(
            (q, r), (a,), (grad_q, grad_r), retain_graph=True
        )  # noqa: E731
        return fn, [a]


@pytest.mark.linalg_qr_backward
def test_linalg_qr_backward():
    bench = LinalgQRBackwardBenchmark(
        op_name="linalg_qr_backward",
        torch_op=torch.linalg.qr,
        gems_op=flag_gems.linalg_qr,
        # The native linear algebra reference does not support float16/bfloat16.
        dtypes=[torch.float32],
        is_backward=True,
    )
    bench.run()
