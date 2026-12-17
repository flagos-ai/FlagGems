# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems

from . import base


class MetaXLinearBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 384, 6144), (1, 768, 6144), (8192, 1024, 6144)]
        self.shape_desc = "M, N, K"

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            yield (
                torch.randn((m, k), device=self.device, dtype=dtype),
                torch.randn((n, k), device=self.device, dtype=dtype),
            )


@pytest.mark.linear
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX Linear paths")
def test_metax_linear_specializations():
    bench = MetaXLinearBenchmark(
        op_name="linear",
        torch_op=torch.nn.functional.linear,
        gems_op=flag_gems.linear,
        dtypes=[torch.bfloat16],
    )
    bench.run()
