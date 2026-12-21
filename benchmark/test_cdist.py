import pytest
import torch

import flag_gems

from . import base

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"
if IS_KUNLUNXIN:
    # Deliberately bind the generic implementation: on Kunlunxin
    # flag_gems._cdist_forward resolves to the vendor override, which is the
    # candidate under test, not a device baseline.
    # fmt: off
    from flag_gems.ops.cdist import _cdist_forward as _device_cdist_forward  # isort: skip  # noqa: flag_gems_dispatch
    # fmt: on

    def _cdist_mm_baseline(x1, x2):
        x1_norm = (x1 * x1).sum(-1, keepdim=True)
        x2_norm = (x2 * x2).sum(-1, keepdim=True)
        dist = (
            x1_norm
            + x2_norm.transpose(-2, -1)
            - 2.0 * torch.matmul(x1, x2.transpose(-2, -1))
        )
        return dist.clamp_min_(0.0).sqrt_()

    def _cdist_device_baseline(
        x1, x2, p=2.0, compute_mode="use_mm_for_euclid_dist_if_necessary"
    ):
        if p == 2.0:
            if compute_mode in ("use_mm_for_euclid_dist", 1):
                return _cdist_mm_baseline(x1, x2)
            if compute_mode in ("use_mm_for_euclid_dist_if_necessary", 0, None):
                if x1.shape[-2] >= 16 or x2.shape[-2] >= 16:
                    return _cdist_mm_baseline(x1, x2)
        return _device_cdist_forward(x1, x2, p, compute_mode)


# Shapes for cdist benchmark: (P, M), (R, M) -> (P, R)
# torch.cdist doesn't support float16 on CUDA
CDIST_SHAPES = [
    ((4, 8), (6, 8)),
    ((8, 16), (8, 16)),
    ((16, 32), (16, 32)),
    ((32, 64), (32, 64)),
    ((64, 128), (64, 128)),
]


class CdistBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = CDIST_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape1, shape2 in self.shapes:
            x1 = torch.randn(*shape1, dtype=cur_dtype, device=self.device)
            x2 = torch.randn(*shape2, dtype=cur_dtype, device=self.device)
            yield x1, x2, 2.0

    def get_tflops(self, op, *args, **kwargs):
        x1, x2, _ = args
        # FLOPs = 2 * P * R * M (for L2 distance computation)
        return 2 * x1.shape[-2] * x2.shape[-2] * x1.shape[-1]


@pytest.mark.cdist
def test_cdist():
    if IS_KUNLUNXIN:
        bench = CdistBenchmark(
            op_name="cdist",
            torch_op=_cdist_device_baseline,
            gems_op=flag_gems.cdist,
            dtypes=[torch.float32],
        )
    else:
        bench = CdistBenchmark(
            op_name="cdist",
            torch_op=torch.cdist,
            # torch.cdist doesn't support float16 on CUDA; only float32 is numerically stable
            dtypes=[torch.float32],
        )
    bench.run()
