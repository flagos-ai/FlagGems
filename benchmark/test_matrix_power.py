from typing import Generator

import pytest
import torch

from . import base, consts

# Exponent to raise each matrix to during benchmarking.
MATRIX_POWER_N = 5


class MatrixPowerBenchmark(base.BlasBenchmark):
    def set_more_shapes(self):
        # Square matrices of increasing size.
        return [(1, m, m, m) for m in (256, 512, 1024, 2048)]

    def get_input_iter(self, dtype) -> Generator:
        for shape in self.shapes:
            m = shape[-1]
            yield from self.input_fn(m, dtype, self.device)
        if (
            self.op_name != "matrix_power_out"
            or base.Config.bench_level != consts.BenchLevel.COMPREHENSIVE
        ):
            return

        # Keep the official n=5 core grid unchanged. Exercise the vector
        # paths, batched GEMMs, odd tile tails and general exponentiation.
        cases = [
            ((2048, 2048), 0),
            ((2048, 2048), 1),
            ((4, 512, 512), 5),
            ((513, 513), 13),
        ]
        # Ascend's native inverse can run on CPU. Device-only timing
        # would omit that work and compare against just the transfers.
        if dtype == torch.float32 and (
            base.vendor_name != "ascend"
            or base.Config.mode == consts.BenchMode.OPERATOR
        ):
            cases.append(((2, 64, 64), -1))
        if base.vendor_name == "ascend":
            # Exercise short masked reductions and complete Cube waves.
            if dtype == torch.float32:
                cases.extend([((129, 129), 13), ((1536, 1536), 5)])
            if dtype in (torch.float16, torch.float32):
                cases.append(((257, 257), 5))
        for shape, exponent in cases:
            dim = shape[-1]
            inp = torch.randn(shape, dtype=dtype, device=self.device) / dim
            inp += torch.eye(dim, dtype=dtype, device=self.device)
            yield inp, exponent, {"out": torch.empty_like(inp)}


def _input_fn(m, cur_dtype, device):
    inp = torch.randn([m, m], dtype=cur_dtype, device=device)
    yield inp, MATRIX_POWER_N


def _input_fn_out(m, cur_dtype, device):
    inp = torch.randn([m, m], dtype=cur_dtype, device=device)
    out = torch.empty([m, m], dtype=cur_dtype, device=device)
    yield inp, MATRIX_POWER_N, {"out": out}


@pytest.mark.matrix_power
def test_matrix_power():
    bench = MatrixPowerBenchmark(
        op_name="matrix_power",
        input_fn=_input_fn,
        torch_op=torch.matrix_power,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.matrix_power_out
def test_matrix_power_out():
    bench = MatrixPowerBenchmark(
        op_name="matrix_power_out",
        input_fn=_input_fn_out,
        torch_op=torch.matrix_power,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
