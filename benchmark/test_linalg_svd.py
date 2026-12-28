import pytest
import torch

from . import base

pytestmark = pytest.mark.filterwarnings(
    "ignore:Warning only once for all operators.*:UserWarning"
)

# Keep the shared FP32 Core cases within the CUDA full-matrix size limit.
LINALG_SVD_SHAPES = [(8, 8), (16, 16), (32, 32), (64, 64)]


class LinalgSvdBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "(*B), M, N"

    def set_shapes(self, shape_file_path=None):
        self.shapes = LINALG_SVD_SHAPES

    def get_case_iter(self, dtype):
        for ordinal, shape in enumerate(self.shapes):
            plan = base.BenchmarkCasePlan(
                shape={"A": shape},
                params={"full_matrices": True},
                builder_args=(shape,),
            )
            yield self._case_from_plan(dtype, ordinal, plan)

    def build_inputs(self, case):
        (shape,) = case.builder_args[0].builder_args
        return torch.randn(shape, dtype=case.dtype, device=self.device), case.params


@pytest.mark.linalg_svd
def test_linalg_svd():
    bench = LinalgSvdBenchmark(
        op_name="linalg_svd",
        torch_op=torch.linalg.svd,
        # The Triton SVD kernels support float32 matrices.
        dtypes=[torch.float32],
    )
    bench.run()


# ---------------------------------------------------------------------------
# aten::_linalg_svd
#
# The operator id stays `_linalg_svd`, so the benchmark reports under that name
# (as the merged `_aminmax` benchmark does); the marker is `underscore_linalg_svd`
# since pytest will not build one from a leading underscore. Kept in this file
# because it shares the public full-matrix plans above.
# ---------------------------------------------------------------------------


class LinalgSvdPrivateBenchmark(LinalgSvdBenchmark):
    pass


@pytest.mark.underscore_linalg_svd
def test__linalg_svd():
    bench = LinalgSvdPrivateBenchmark(
        op_name="_linalg_svd",
        torch_op=torch.ops.aten._linalg_svd.default,
        # The Triton SVD kernels support float32 matrices.
        dtypes=[torch.float32],
    )
    bench.run()
