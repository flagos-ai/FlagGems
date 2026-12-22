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

"""Benchmarks for ``aten::random_`` and its ``from``/``to`` overloads.

``random_`` samples in place and never reads the tensor it fills, so a single
pre-allocated buffer per shape is enough: the measured work is one write-only
pass, which is what the ``gbps`` metric counts.
"""

import pytest
import torch

import flag_gems
from flag_gems.utils import shape_utils

from . import base, consts


def _empty_like_input(shape, dtype, device):
    """One uninitialised buffer: the kernel overwrites it without reading it."""
    yield (torch.empty(shape, dtype=dtype, device=device),)


def _from_input(shape, dtype, device):
    yield torch.empty(shape, dtype=dtype, device=device), 2, 9


def _to_input(shape, dtype, device):
    yield torch.empty(shape, dtype=dtype, device=device), 9


class RandomBenchmark(base.Benchmark):
    """One in-place write per sample over the original core workload."""

    def __init__(self, input_fn, **kwargs):
        self.input_fn = input_fn
        super().__init__(**kwargs)

    def set_shapes(self, shape_file_path=None):
        # Keep the original core shapes independent of the operator ID. The
        # two largest layouts exercise the same bandwidth at different ranks.
        self.shapes = [
            (1073741824,),
            (64, 64),
            (4096, 4096),
            (64, 512, 512),
            (1024, 1024, 1024),
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield from self.input_fn(shape, dtype, flag_gems.device)

    def get_gbps(self, args, latency):
        io_amount = shape_utils.size_in_bytes(args[0])
        return io_amount * 1e-9 / (latency * 1e-3)


@pytest.mark.random_
def test_random_():
    bench = RandomBenchmark(
        op_name="random_",
        gems_op=flag_gems.random_,
        input_fn=_empty_like_input,
        torch_op=torch.Tensor.random_,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.random_from_
def test_random_from_():
    bench = RandomBenchmark(
        op_name="random_from_",
        gems_op=flag_gems.random_from_,
        input_fn=_from_input,
        torch_op=torch.Tensor.random_,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.random_to_
def test_random_to_():
    bench = RandomBenchmark(
        op_name="random_to_",
        gems_op=flag_gems.random_to_,
        input_fn=_to_input,
        torch_op=torch.Tensor.random_,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
