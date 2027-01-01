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

HISTDD_BENCH_SHAPES = [
    (1024, 2),
    (4096, 2),
    (16384, 2),
    (4096, 3),
    (8192, 4),
]


def _histogramdd_reference(inp, bins, *, weight=None, density=False, out=None):
    # ATen histogramdd is CPU-only. Compute the same bins on the input device.
    shape = tuple(edges.numel() - 1 for edges in bins)
    index = 0
    valid = True
    for x, edges, size in zip(inp.unbind(-1), bins, shape):
        valid = valid & (x >= edges[0]) & (x <= edges[-1])
        # Interior edges belong to the bin on their right. The last is inclusive.
        index = index * size + torch.bucketize(x.contiguous(), edges[1:-1], right=True)
    hist = inp.new_zeros(shape) if out is None else out.zero_()
    values = valid.to(inp.dtype) if weight is None else weight.masked_fill(~valid, 0)
    hist.view(-1).scatter_add_(0, index.flatten(), values.flatten())
    if density:
        hist.div_(hist.sum())
        for axis, edges in enumerate(bins):
            hist.div_(edges.diff().view(-1, *([1] * (len(shape) - axis - 1))))
    return hist


def _histogramdd_input_fn(shape, dtype, device):
    """Yield (input, bins, kwargs) tuples for the benchmark variants."""
    D = shape[-1]
    inp = torch.randn(shape, dtype=dtype, device=device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, 11, dtype=dtype, device=device) for _ in range(D)
    )
    # Plain histogram (no weights).
    yield (inp, bins, {})
    # Weighted histogram.
    weight = torch.rand(shape[:-1], dtype=dtype, device=device)
    yield (inp, bins, {"weight": weight})
    # Density histogram.
    yield (inp, bins, {"density": True})


class HistogramddBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        # Override the default (gigabyte-scale) shapes with point-cloud sizes
        # that are meaningful for a multi-dimensional histogram.
        self.shapes = HISTDD_BENCH_SHAPES


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors():
    bench = HistogramddBenchmark(
        input_fn=_histogramdd_input_fn,
        op_name="histogramdd_from_bin_tensors",
        torch_op=_histogramdd_reference,
        baseline_note="PyTorch bucketize and scatter_add_ on the input device",
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems._histogramdd_from_bin_tensors)
    bench.run()


@pytest.mark.histogramdd_from_bin_tensors_out
def test_histogramdd_from_bin_tensors_out():
    def _out_input_fn(shape, dtype, device):
        D = shape[-1]
        inp = torch.randn(shape, dtype=dtype, device=device)
        bins = tuple(
            torch.linspace(-3.0, 3.0, 11, dtype=dtype, device=device) for _ in range(D)
        )
        out = torch.zeros((10,) * D, dtype=dtype, device=device)
        # ``out`` is passed as a keyword argument to the aten .out overload.
        yield (inp, bins, {"out": out})
        weight = torch.rand(shape[:-1], dtype=dtype, device=device)
        out_w = torch.zeros((10,) * D, dtype=dtype, device=device)
        yield (inp, bins, {"weight": weight, "out": out_w})

    bench = HistogramddBenchmark(
        input_fn=_out_input_fn,
        op_name="histogramdd_from_bin_tensors_out",
        torch_op=_histogramdd_reference,
        baseline_note="PyTorch bucketize and scatter_add_ on the input device",
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems._histogramdd_from_bin_tensors_out)
    bench.run()
