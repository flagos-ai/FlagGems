import math

import pytest
import torch

from . import base, consts, utils

# Common image processing shapes for grid sampling benchmarks
# (N, C, H, W) tuples
_GRID_SHAPES = [
    (1, 3, 112, 112),
    (2, 64, 32, 32),
    (4, 256, 16, 16),
    (8, 3, 64, 64),
]


class GridSampler2dBenchmark(base.GenericBenchmark):
    @staticmethod
    def _profile_invokes_kernel(fn):
        if base.vendor_name != "ascend":
            return base.GenericBenchmark._profile_invokes_kernel(fn)
        # torch.profiler can return CPU events only on Ascend. Use the
        # benchmark's device timer, which reports zero for an empty trace.
        ms = base.triton.backends.ascend.testing.do_bench_npu(fn, warmup=1, active=2)
        return math.isfinite(ms) and ms > 0

    def set_shapes(self, shape_file_path=None):
        self.shapes = _GRID_SHAPES
        self.shape_desc = "N, C, H, W"


def _case_fn(shape, dtype):
    n, _, h, w = shape
    grid = (n, h, w, 2)
    yield base.BenchmarkCasePlan(
        shape={"input": list(shape), "grid": list(grid)},
        params={"interpolation_mode": 0, "padding_mode": 0, "align_corners": False},
        builder_args=(shape, grid),
    )


def _build_inputs_fn(plan, dtype, device):
    shape, grid_shape = plan.builder_args
    input_t = utils.generate_tensor_input(shape, dtype, device)
    grid = torch.rand(grid_shape, dtype=dtype, device=device)
    return input_t, grid, 0, 0, False


@pytest.mark.grid_sampler_2d
def test_grid_sampler_2d():
    bench = GridSampler2dBenchmark(
        op_name="grid_sampler_2d",
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs_fn,
        torch_op=torch.ops.aten.grid_sampler_2d,
        dtypes=consts.FLOAT_DTYPES,
    )

    bench.run()
