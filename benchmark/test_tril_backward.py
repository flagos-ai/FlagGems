import pytest
import torch

import flag_gems

from . import base, consts

# Square sizes spanning launch-bound (small) through bandwidth-bound (large)
# tensors; the mask cost scales with the diagonal, so square tiles keep the
# kept/scattered ratio uniform across sizes.
SHAPES = [(32, 32), (1024, 1024), (4096, 4096), (8192, 8192)]


def case_fn(shape, dtype):
    del dtype
    yield base.BenchmarkCasePlan(shape={"input": list(shape)}, builder_args=(shape,))


def build_inputs_fn(plan, dtype, device):
    (shape,) = plan.builder_args
    x = torch.randn(shape, dtype=dtype, device=device)
    grad = torch.randn(shape, dtype=dtype, device=device)
    return grad, x, 0


def torch_op(grad, x, diagonal):
    return torch.tril(grad, diagonal)


class TrilBackwardBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES
        self.shape_desc = "input shape"


@pytest.mark.tril_backward
def test_tril_backward():
    bench = TrilBackwardBenchmark(
        case_fn=case_fn,
        build_inputs_fn=build_inputs_fn,
        op_name="tril_backward",
        torch_op=torch_op,
        gems_op=flag_gems.tril_backward,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
