# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems
from benchmark import base


def generate(shape, dtype, device):
    n, k = shape
    a, b, c, p, y = [torch.randn((n, k), device=device, dtype=dtype) for _ in range(5)]
    yield a, b, c, torch.ones(k, device=device, dtype=dtype), p, y


def reference(a, b, c, w, p, y):
    value = a.float() + (b.float() + c.float())
    p.copy_(value)
    inv_rms = torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
    y.copy_(value * inv_rms * w.float())


class ResidualBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(8192, 4096), (16384, 4096)]


@pytest.mark.residual3_rms_norm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX only")
def test_residual3_rms_norm():
    ResidualBenchmark(
        op_name="residual3_rms_norm",
        input_fn=generate,
        torch_op=reference,
        gems_op=flag_gems.residual3_rms_norm,
        dtypes=[torch.bfloat16],
    ).run()
