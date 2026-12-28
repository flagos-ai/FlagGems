from typing import Generator

import pytest
import torch

from . import base, consts


class GridSampler3dBackwardBenchmark(base.Benchmark):
    """Benchmark for grid_sampler_3d_backward operator."""

    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)

    def set_shapes(self, shape_file_path=None):
        # (N, C, iD, iH, iW, oD, oH, oW) configurations
        # Small to large covering typical 3D grid sampling workloads
        self.shapes = [
            (1, 3, 8, 8, 8, 4, 4, 4),
            (2, 16, 16, 16, 16, 8, 8, 8),
            (4, 32, 16, 16, 16, 8, 8, 8),
            (2, 64, 32, 32, 32, 16, 16, 16),
            (1, 128, 32, 32, 32, 16, 16, 16),
        ]

    def _make_inputs(self, config, dtype):
        n, c, id_, ih, iw, od, oh, ow = config
        grad_output = torch.randn(n, c, od, oh, ow, device=self.device, dtype=dtype)
        input_tensor = torch.randn(n, c, id_, ih, iw, device=self.device, dtype=dtype)
        # Grid values in [-1, 1].
        grid = torch.rand(n, od, oh, ow, 3, device=self.device, dtype=dtype) * 2 - 1
        return grad_output, input_tensor, grid, 0, 0, True, [True, True]

    def get_input_iter(self, cur_dtype) -> Generator:
        for config in self.shapes:
            yield self._make_inputs(config, cur_dtype)

    def get_case_iter(self, dtype):
        for ordinal, config in enumerate(self.shapes):
            n, c, id_, ih, iw, od, oh, ow = config
            yield consts.BenchmarkCaseSpec(
                case_id=self._case_id(dtype, ordinal),
                ordinal=ordinal,
                dtype=dtype,
                shape={
                    "grad_output": (n, c, od, oh, ow),
                    "input": (n, c, id_, ih, iw),
                    "grid": (n, od, oh, ow, 3),
                },
                params={
                    "interpolation_mode": 0,
                    "padding_mode": 0,
                    "align_corners": True,
                    "output_mask": [True, True],
                },
                builder_args=config,
            )

    def build_inputs(self, case):
        return self._make_inputs(case.builder_args, case.dtype)


@pytest.mark.grid_sampler_3d_backward
def test_grid_sampler_3d_backward():
    bench = GridSampler3dBackwardBenchmark(
        op_name="grid_sampler_3d_backward",
        torch_op=torch.ops.aten.grid_sampler_3d_backward.default,
        # PyTorch grid_sampler_3d_backward only supports float32/float64 on CUDA
        dtypes=[torch.float32],
    )
    bench.run()
