import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

# Shapes for cdist test: (P, M), (R, M) -> (P, R)
# Note: torch.cdist doesn't support float16 on CUDA
CDIST_SHAPES = [
    ((4, 8), (6, 8)),
    ((8, 16), (8, 16)),
    ((16, 32), (16, 32)),
    ((32, 64), (32, 64)),
    ((1, 8), (1, 8)),
    ((2, 3, 8), (2, 4, 8)),  # batch dimension
    ((5, 3, 4), (3, 5, 2, 4)),  # unequal batch dims broadcast (5,) vs (3,5) -> (3,5)
]


@pytest.mark.cdist
@pytest.mark.parametrize("shapes", CDIST_SHAPES)
# torch.cdist doesn't support float16 on CUDA; only float32 is numerically stable
@pytest.mark.parametrize("dtype", [torch.float32])
def test_cdist(shapes, dtype):
    shape1, shape2 = shapes
    x1 = torch.randn(*shape1, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(*shape2, dtype=dtype, device=flag_gems.device)

    if IS_KUNLUNXIN:
        ref_x1 = x1.cpu()
        ref_x2 = x2.cpu()
    else:
        ref_x1 = utils.to_reference(x1)
        ref_x2 = utils.to_reference(x2)

    ref_out = torch.cdist(ref_x1, ref_x2, p=2.0)
    res_out = flag_gems.cdist(x1, x2, p=2.0)

    # cdist L2 computation accumulates error over feature dimension (M up to 128);
    # atol=0.01 is sufficient for float32 comparison
    utils.gems_assert_close(res_out, ref_out, dtype, atol=0.01)


@pytest.mark.cdist
@pytest.mark.parametrize(
    "shapes,compute_mode",
    [
        (
            ((2, 26, 8), (2, 4, 8)),
            "use_mm_for_euclid_dist_if_necessary",
        ),
        (
            ((2, 4, 8), (2, 26, 8)),
            "use_mm_for_euclid_dist_if_necessary",
        ),
        (
            ((2, 25, 8), (2, 4, 8)),
            "use_mm_for_euclid_dist",
        ),
        (
            ((2, 1, 26, 8), (1, 3, 4, 8)),
            "use_mm_for_euclid_dist",
        ),
        (
            ((26, 1025), (2, 3, 4, 1025)),
            "use_mm_for_euclid_dist",
        ),
    ],
)
def test_cdist_batched_mm(shapes, compute_mode):
    shape1, shape2 = shapes

    x1 = torch.randn(shape1, dtype=torch.float32, device=flag_gems.device)
    x2 = torch.randn(shape2, dtype=torch.float32, device=flag_gems.device)

    ref_x1 = utils.to_reference(x1)
    ref_x2 = utils.to_reference(x2)

    ref_out = torch.cdist(ref_x1, ref_x2, p=2.0, compute_mode=compute_mode)

    res_out = flag_gems._euclidean_dist(x1, x2)

    utils.gems_assert_close(res_out.cpu(), ref_out.cpu(), torch.float32, atol=1e-2)
