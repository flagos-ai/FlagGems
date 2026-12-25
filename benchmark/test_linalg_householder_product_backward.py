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

"""Backward benchmark for ``linalg_householder_product``.

ATen has no ``linalg_householder_product_backward`` schema, so the operator is
exercised through the autograd chain: the forward builds the graph once and the
timed closure is ``torch.autograd.grad`` with respect to both ``(h, tau)``.
That matches the generic ``is_backward`` path of ``base.Benchmark``, which
enables ``requires_grad`` on the floating-point inputs and differentiates the
single forward output.

``gems_op`` is set explicitly to ``flag_gems.linalg_householder_product``: there
is no ``flag_gems.linalg_householder_product_backward`` dispatch entry, and
letting the framework look one up by the benchmark's op name would fall back to
PyTorch.
"""

import pytest
import torch

import flag_gems

from . import base

# Same shapes as the forward benchmark.  geqrf/householder_product only cover
# float32 (and float64) on CUDA, and the backward kernel keeps the m-by-n
# gradient tile in registers.
LINALG_HOUSEHOLDER_BWD_SHAPES = [
    (4, 3),
    (8, 5),
    (16, 8),
    (32, 16),
    (64, 32),
    (128, 64),
]

# CUDA geqrf supports float32/float64; fp16/bfloat16 are unsupported.
LINALG_HOUSEHOLDER_BWD_DTYPES = [torch.float32]


class LinalgHouseholderProductBackwardBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = LINALG_HOUSEHOLDER_BWD_SHAPES

    def get_input_iter(self, cur_dtype):
        for m, n in self.shapes:
            # Use geqrf to generate a valid (h, tau) pair.
            a = torch.randn(m, n, dtype=cur_dtype, device=self.device)
            h, tau = torch.geqrf(a)
            yield h, tau


@pytest.mark.linalg_householder_product_backward
def test_linalg_householder_product_backward():
    bench = LinalgHouseholderProductBackwardBenchmark(
        op_name="linalg_householder_product_backward",
        torch_op=torch.linalg.householder_product,
        gems_op=flag_gems.linalg_householder_product,
        dtypes=LINALG_HOUSEHOLDER_BWD_DTYPES,
        is_backward=True,
    )
    bench.run()
