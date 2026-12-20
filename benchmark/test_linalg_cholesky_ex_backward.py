import pytest
import torch

import flag_gems

from . import base

# The forward keeps one whole matrix register-resident and supports N <= 64.
# These orders cover the common sizes and a batch; the largest fp32 orders are
# left out because the op's own forward contract bounds N at 64.
BACKWARD_SHAPES = [
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (2, 16, 16),
]


# Native CUDA linear algebra supports float32/float64, not float16/bfloat16.
DTYPES = [torch.float32, torch.float64]


def _spd(shape, dtype):
    """Symmetric positive-definite matrices with a modest condition number."""
    torch.manual_seed(0)
    n = shape[-1]
    raw = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    eye = torch.eye(n, dtype=dtype, device=flag_gems.device)
    return raw @ raw.transpose(-1, -2) + n * eye


def _torch_forward(a, upper=False):
    return torch.linalg.cholesky_ex(a, upper=upper)[0]


class CholeskyExBackwardBenchmark(base.Benchmark):
    """Candidates built from the forward, timed through ``autograd.grad``."""

    def set_shapes(self, shape_file_path=None):
        self.shapes = BACKWARD_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield (_spd(shape, dtype),)

    def _benchmark_callable(self, op, *args, **kwargs):
        # ``flag_gems.linalg_cholesky_ex`` is the multi-output forward
        # ``(L, info)``; only the factor is differentiable, so the backward
        # graph is built from the first element.  ``torch_op`` already returns
        # the factor alone, but accepting both keeps this uniform.
        if not self.is_backward:
            return super()._benchmark_callable(op, *args, **kwargs)
        out = op(*args, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        dout = torch.randn_like(out)
        xs = list(filter(lambda x: torch.is_tensor(x) and x.requires_grad, args))
        fn = lambda: torch.autograd.grad(
            (out,), xs, grad_outputs=(dout,), retain_graph=True
        )
        return fn, xs


@pytest.mark.linalg_cholesky_ex_backward
def test_linalg_cholesky_ex_backward():
    # enflame GCU has no native FP64 arithmetic.
    dtypes = [
        dtype
        for dtype in DTYPES
        if not (flag_gems.vendor_name == "enflame" and dtype == torch.float64)
    ]
    bench = CholeskyExBackwardBenchmark(
        op_name="linalg_cholesky_ex_backward",
        torch_op=_torch_forward,
        gems_op=flag_gems.linalg_cholesky_ex,
        dtypes=dtypes,
        is_backward=True,
    )
    bench.run()
