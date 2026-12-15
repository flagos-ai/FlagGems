import math

import pytest
import torch

import flag_gems

from . import base

# ``linalg_matrix_exp_backward`` is the Frechet derivative of the matrix
# exponential: ATen exposes no standalone backward operator, so the timed chain
# is the autograd of the forward operator on batches of square matrices.
_SQUARE_SHAPES = [
    (16, 16),
    (32, 32),
    (64, 64),
    (4, 32, 32),
    (16, 64, 64),
]

# The matrix exponential reference supports float32/64, but not float16/bfloat16.
MATRIX_EXP_BACKWARD_DTYPES = [torch.float32] + (
    [torch.float64] if flag_gems.runtime.device.support_fp64 else []
)


class MatrixExpBackwardBenchmark(base.Benchmark):
    """Square-matrix shapes for the backward of ``linalg_matrix_exp``.

    ``set_shapes`` is overridden directly because the shared ``core_shapes.yaml``
    entry would otherwise inject generic 1-D shapes into a matrix operator.
    """

    DEFAULT_SHAPES = _SQUARE_SHAPES

    def set_shapes(self, shape_file_path=None):
        self.shapes = _SQUARE_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            n = shape[-1]
            inp = torch.randn(shape, dtype=dtype, device=self.device) / math.sqrt(n)
            yield (inp,)


@pytest.mark.linalg_matrix_exp_backward
def test_linalg_matrix_exp_backward():
    """Autograd latency of the matrix exponential backward.

    ATen exposes no ``linalg_matrix_exp_backward`` operator to intercept, so
    the candidate is ``flag_gems.linalg_matrix_exp``, whose
    ``torch.autograd.Function`` backward launches the Triton kernels. The
    baseline is the native ``torch.linalg.matrix_exp`` autograd formula on the
    same inputs; with ``is_backward=True`` the harness times the reused-graph
    ``torch.autograd.grad`` call, including autograd overhead.
    """
    bench = MatrixExpBackwardBenchmark(
        op_name="linalg_matrix_exp_backward",
        torch_op=torch.linalg.matrix_exp,
        gems_op=flag_gems.linalg_matrix_exp,
        dtypes=MATRIX_EXP_BACKWARD_DTYPES,
        is_backward=True,
    )
    bench.run()
