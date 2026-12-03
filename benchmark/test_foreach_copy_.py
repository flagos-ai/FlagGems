# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems

from . import base


class ForeachCopyAuditBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        self.shapes = [(16, 257), (17, 4097), (32, 65536)]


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
