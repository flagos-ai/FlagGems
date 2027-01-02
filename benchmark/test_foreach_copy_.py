# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems

from .generated_operator_utils import OperatorBenchmark


class ForeachCopyAuditBenchmark(OperatorBenchmark):
    DEFAULT_SHAPES = [(16, 257), (17, 4097), (32, 65536)]
    DEFAULT_SHAPE_DESC = "count, length"

    def set_shapes(self, shape_file_path=None, *, default_shapes=None):
        if default_shapes is None:
            default_shapes = self.DEFAULT_SHAPES
        super().set_shapes(shape_file_path, default_shapes=default_shapes)


def inputs(shape, dtype, device):
    count, length = shape
    dst = [torch.empty((length + i,), dtype=dtype, device=device) for i in range(count)]
    src = [torch.randn_like(t) for t in dst]
    yield dst, src


@pytest.mark.foreach_copy_
def test_foreach_copy_grouped_benchmark():
    bench = ForeachCopyAuditBenchmark(
        op_name="_foreach_copy_",
        torch_op=torch.ops.aten._foreach_copy_.default,
        input_fn=inputs,
        dtypes=[torch.float16, torch.float32],
    )
    bench.set_gems(flag_gems._foreach_copy_)
    bench.run()
