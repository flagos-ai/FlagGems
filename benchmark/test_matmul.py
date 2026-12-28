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

"""Benchmarks for ``aten::matmul`` and ``aten::matmul.out``.

``matmul`` is measured on the same ``(B, M, N, K)`` contract as ``mm`` / ``bmm``
(``BlasBenchmark``), so the numbers are comparable across the three operators:
``B == 1`` is the 2-D product, and ``B > 1`` measures the batched product.
The shapes come from the ``MatmulBenchmark`` entry in ``core_shapes.yaml``.
The shared ``BlasBenchmark`` list provides the fallback.

The ``out`` overload runs the identical product plus a write into a caller
buffer, so it reuses the same cases with a preallocated ``out`` argument.
"""

import pytest
import torch

import flag_gems

from . import base, consts


def _matmul_input_fn(b, m, n, k, cur_dtype, device, b_column_major):
    if b == 1:
        # 2-D (M, K) @ (K, N) -> (M, N)
        inp1 = torch.randn([m, k], dtype=cur_dtype, device=device)
        if b_column_major:
            inp2 = torch.randn([n, k], dtype=cur_dtype, device=device)
            yield inp1, inp2.t()
        else:
            inp2 = torch.randn([k, n], dtype=cur_dtype, device=device)
            yield inp1, inp2,
    else:
        # Batched (B, M, K) @ (B, K, N) -> (B, M, N)
        inp1 = torch.randn([b, m, k], dtype=cur_dtype, device=device)
        if b_column_major:
            inp2 = torch.randn([b, n, k], dtype=cur_dtype, device=device)
            yield inp1, inp2.transpose(-2, -1)
        else:
            inp2 = torch.randn([b, k, n], dtype=cur_dtype, device=device)
            yield inp1, inp2


def _matmul_out_input_fn(b, m, n, k, cur_dtype, device, b_column_major):
    # The out overload takes the same operands plus a preallocated buffer of
    # the result shape; no product is computed to size it.
    out_shape = [m, n] if b == 1 else [b, m, n]
    for mat1, mat2 in _matmul_input_fn(b, m, n, k, cur_dtype, device, b_column_major):
        out = torch.empty(out_shape, dtype=cur_dtype, device=device)
        yield mat1, mat2, {"out": out}


class MatmulBenchmark(base.BlasBenchmark):
    """BlasBenchmark with matmul's own tflops accounting."""

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        # The comprehensive-level cases of ``mm`` are the shapes where a tile
        # choice matters; keep a slice of them so both layouts and the
        # wide-N / wide-K regimes are covered without a minute-long run.
        return [shape for shape in base.model_shapes() if shape[2] % 4096 == 0][:6]

    def get_tflops(self, op, *args, **kwargs):
        mat1, mat2 = args[0], args[1]
        if mat1.dim() == 2:
            m, k = mat1.shape
            n = mat2.shape[-1]
            batch = 1
        else:
            batch, m, k = mat1.shape
            n = mat2.shape[-1]
        return batch * m * n * 2 * k


@pytest.mark.matmul
def test_matmul():
    bench = MatmulBenchmark(
        op_name="matmul",
        input_fn=_matmul_input_fn,
        torch_op=torch.matmul,
        gems_op=flag_gems.matmul,
        dtypes=consts.FP16_BF16_DTYPES,
    )
    bench.run()


@pytest.mark.matmul_out
def test_matmul_out():
    bench = MatmulBenchmark(
        op_name="matmul_out",
        input_fn=_matmul_out_input_fn,
        torch_op=torch.matmul,
        gems_op=flag_gems.matmul_out,
        dtypes=consts.FP16_BF16_DTYPES,
    )
    bench.run()
