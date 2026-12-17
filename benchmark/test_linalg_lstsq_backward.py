import pytest
import torch

import flag_gems

from . import base, consts

pytestmark = pytest.mark.filterwarnings(
    "ignore:Warning only once for all operators.*:UserWarning"
)


# Native CUDA lstsq supports float32/float64 only; filter the shared dtype list.
_DTYPES = [dtype for dtype in consts.FLOAT_DTYPES if dtype == torch.float32]
if flag_gems.runtime.device.support_fp64:
    _DTYPES.append(torch.float64)


class LstsqBackwardBenchmark(base.Benchmark):
    """Times the gels backward: forward runs once, autograd.grad is timed."""

    DEFAULT_SHAPE_DESC = "(*B), M, N  (M>=N tall, or M<N wide)"
    DEFAULT_DTYPES = _DTYPES
    # Tall, wide, square and batched systems cover the native QR routes.
    DEFAULT_SHAPES = [
        (256, 32),
        (1024, 16),
        (4096, 8),
        (64, 1024),
        (256, 256),
        (16, 64, 8),
    ]

    def set_more_shapes(self):
        return []

    def set_shapes(self, *args, **kwargs):
        self.shapes = self.DEFAULT_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            A = torch.randn(shape, dtype=dtype, device=self.device)
            b = torch.randn(shape[:-1], dtype=dtype, device=self.device)
            yield A, b, {"driver": "gels"}

    def _benchmark_callable(self, op, *args, **kwargs):
        # Both solution and residuals are differentiable. Build both graphs
        # once, and time their combined VJP with identical output coverage.
        outputs = tuple(value for value in op(*args, **kwargs) if value.requires_grad)
        gradients = tuple(torch.randn_like(value) for value in outputs)
        inputs = [
            value for value in args if torch.is_tensor(value) and value.requires_grad
        ]
        fn = lambda: torch.autograd.grad(outputs, inputs, gradients, retain_graph=True)
        return fn, inputs


@pytest.mark.linalg_lstsq_backward
def test_linalg_lstsq_backward():
    bench = LstsqBackwardBenchmark(
        op_name="linalg_lstsq_backward",
        torch_op=torch.linalg.lstsq,
        gems_op=flag_gems.linalg_lstsq,
        dtypes=_DTYPES,
        is_backward=True,
    )
    bench.run()
