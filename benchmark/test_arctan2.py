import pytest
import torch

import flag_gems

from . import base, consts


@pytest.mark.arctan2
def test_arctan2():
    bench = base.BinaryPointwiseBenchmark(
        op_name="arctan2",
        torch_op=torch.arctan2,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


class InplaceArctan2Benchmark(base.BinaryPointwiseBenchmark):
    def _benchmark_callable(self, op, input, other):
        # Native and FlagGems start from the same input before device timing.
        return super()._benchmark_callable(op, input.clone(), other)


@pytest.mark.arctan2_
def test_arctan2_():
    bench = InplaceArctan2Benchmark(
        op_name="arctan2_",
        torch_op=lambda a, b: a.arctan2_(b),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    # Keep setup copies native, including tensors larger than the Triton
    # clone launch limit. The candidate still uses the public Ascend override.
    bench.set_gems(flag_gems.arctan2_)
    bench.run()
