import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    P_LIST = [2]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    P_LIST = [0, 1, 1.5, 2, 3, 0.5]

# torch.dist accepts any real p plus inf / -inf:
# inf -> max|x - y|, -inf -> min|x - y|, 0 -> count of non-zero differences,
# general p -> (sum |x - y| ** p) ** (1 / p).
P_LIST_ALL = P_LIST + [float("inf"), float("-inf")]


def composed_dist(x, y, p=2.0):
    # torch-native dist via basic torch ops (sub+abs+pow+sum).
    diff = torch.abs(x - y)
    if p == float("inf"):
        return torch.amax(diff)
    elif p == float("-inf"):
        return torch.amin(diff)
    elif p == 0:
        return torch.sum(diff != 0, dtype=torch.float32).to(x.dtype)
    else:
        return torch.pow(torch.sum(torch.pow(diff, p)), 1.0 / p).to(x.dtype)


# torch_npu's native dist only supports p in {0, 1, 2} -- other norms return
# inaccurate results on NPU. When the reference runs on NPU (not CPU), use
# the composed version for any p outside {0, 1, 2}.
_ASCEND_SUPPORTED_P = (0.0, 1.0, 2.0)


# kunlunxin eager's native dist is inaccurate for p in {0, +inf, -inf}
# (returns inf for p=0 and a constant 1.0 for +/-inf instead of the count /
# max|diff| / min|diff|), so fall back to the composed reference there.
_KUNLUNXIN_UNSUPPORTED_P = (0.0, float("inf"), float("-inf"))


def _ref_dist(x, y, p=2.0):
    if not cfg.TO_CPU:
        if flag_gems.vendor_name == "ascend" and p not in _ASCEND_SUPPORTED_P:
            return composed_dist(x, y, p=p)
        if flag_gems.vendor_name == "kunlunxin" and p in _KUNLUNXIN_UNSUPPORTED_P:
            return composed_dist(x, y, p=p)
    return torch.dist(x, y, p)


SHAPES = [
    (1,),  # tiny, single-kernel path with BLOCK_SIZE = 1
    (16,),
    (64,),
    (512,),
    (1024,),  # single-kernel path
    (4096,),
    (32, 1024),  # two-stage reduction path (numel > 16384)
    (65537,),
    (128, 4096),
    (1, 1000000),  # large two-stage reduction
]


@pytest.mark.dist
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("p", P_LIST_ALL)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_dist_accuracy(shape, p, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype == torch.float32
        and (shape, p)
        in (
            ((1, 1000000), 1),
            ((32, 1024), 1.5),
            ((1, 1000000), 1.5),
            ((128, 4096), 2),
            ((1, 1000000), 2),
            ((128, 4096), 3),
            ((1, 1000000), 3),
            ((4096,), 0.5),
            ((32, 1024), 0.5),
            ((128, 4096), 0.5),
            ((1, 1000000), 0.5),
        )
    ):
        pytest.skip(
            "enflame has no native FP64, so to_reference keeps float32 and the "
            "device ATen torch.dist reference drifts past rtol; the FlagGems "
            "kernel matches the FP64 reference"
        )
    torch.manual_seed(0)
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    y = torch.randn(shape, device=flag_gems.device, dtype=dtype)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = _ref_dist(ref_x, ref_y, p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, dtype)


# (input_shape, other_shape) pairs exercising broadcasting: torch.dist
# broadcasts the two operands against each other before reducing.
BROADCAST_SHAPES = [
    ((4,), (1,)),
    ((3, 4), (4,)),
    ((3, 4), (1, 4)),
    ((2, 3, 4), (3, 4)),
]


@pytest.mark.dist
@pytest.mark.parametrize("input_shape, other_shape", BROADCAST_SHAPES)
@pytest.mark.parametrize("p", P_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_dist_broadcast(input_shape, other_shape, p, dtype):
    torch.manual_seed(0)
    x = torch.randn(input_shape, device=flag_gems.device, dtype=dtype)
    y = torch.randn(other_shape, device=flag_gems.device, dtype=dtype)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = _ref_dist(ref_x, ref_y, p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, dtype)


# Non-contiguous inputs (e.g. produced by transpose / slicing) must be
# handled by making them contiguous internally, not read with wrong strides.
@pytest.mark.dist
@pytest.mark.parametrize("p", P_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_dist_non_contiguous(p, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype == torch.float32
        and p == 0.5
    ):
        pytest.skip(
            "enflame has no native FP64, so to_reference keeps float32 and the "
            "device ATen torch.dist reference drifts past rtol; the FlagGems "
            "kernel matches the FP64 reference"
        )
    torch.manual_seed(0)
    x = torch.randn((64, 128), device=flag_gems.device, dtype=dtype).t()
    y = torch.randn((64, 128), device=flag_gems.device, dtype=dtype).t()
    assert not x.is_contiguous() and not y.is_contiguous()

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = _ref_dist(ref_x, ref_y, p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, dtype)


# Negative p: torch.dist computes (sum |x - y| ** p) ** (1 / p) for any real
# p, including negative values (vector_norm semantics).
@pytest.mark.dist
@pytest.mark.parametrize("p", [-1, -0.5])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_dist_negative_p(p, dtype):
    torch.manual_seed(0)
    x = torch.randn((32, 1024), device=flag_gems.device, dtype=dtype)
    y = torch.randn((32, 1024), device=flag_gems.device, dtype=dtype)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = _ref_dist(ref_x, ref_y, p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, dtype)


# Negative general p on zero differences: every term is inf, the sum is inf,
# and inf ** (1 / p) with negative exponent must reduce to 0 (not 0 * inf NaN).
@pytest.mark.dist
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend-specific negative-p non-finite final power regression",
)
@pytest.mark.parametrize("p", [-0.3, -2.0])
def test_dist_negative_p_zero_inputs(p):
    x = torch.zeros(8, device=flag_gems.device, dtype=torch.float32)
    y = torch.zeros_like(x)

    ref_out = torch.dist(x.cpu().double(), y.cpu().double(), p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, torch.float32)


# float64 accuracy: fp64 inputs must be accumulated in fp64, not silently
# downcast to fp32. Covers the fast paths (p = 2 / 1 / inf / -inf) and a
# general p, on both the single-kernel and the two-stage reduction paths.
@pytest.mark.dist
@pytest.mark.parametrize("shape", [(64, 257), (128, 4096)])
@pytest.mark.parametrize("p", [2, 1, 1.5, float("inf"), float("-inf")])
def test_dist_fp64(shape, p):
    if not utils.fp64_is_supported:
        pytest.skip("fp64 not supported on this device")
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    y = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = _ref_dist(ref_x, ref_y, p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, torch.float64)


# Fractional p is not exactly representable in float32, and the final 1/p
# power amplifies its rounding by ln(total): for large reductions the exponent
# has to reach the kernel at double precision, or e.g. p=0.3 drifts past the
# float32 tolerance. The reference is computed on CPU in float64 so the check
# does not depend on the device's fp64 support.
@pytest.mark.dist
@pytest.mark.parametrize(
    "shape, p", [((65537,), 0.3), ((1, 1000000), 0.3), ((65537,), 0.15)]
)
def test_dist_fractional_p(shape, p):
    torch.manual_seed(0)
    x = torch.randn(shape, device=flag_gems.device, dtype=torch.float32)
    y = torch.randn(shape, device=flag_gems.device, dtype=torch.float32)

    ref_out = torch.dist(x.cpu().double(), y.cpu().double(), p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, torch.float32)


@pytest.mark.dist
def test_dist_fp64_fractional_p():
    if not utils.fp64_is_supported:
        pytest.skip("fp64 not supported on this device")
    torch.manual_seed(0)
    x = torch.randn((1000,), device=flag_gems.device, dtype=torch.float64)
    y = torch.randn((1000,), device=flag_gems.device, dtype=torch.float64)
    p = 1.0 / 3.0

    ref_out = torch.dist(x.cpu().double(), y.cpu().double(), p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, torch.float64)


# Large-magnitude p=1.5 in the single-launch path: a float32 final power with
# fp32-rounded 1/p drifts past the float32 tolerance there.
@pytest.mark.dist
def test_dist_large_magnitude_p1p5():
    x = torch.full((16384,), 2e15, device=flag_gems.device, dtype=torch.float32)
    y = torch.zeros_like(x)

    ref_out = torch.dist(x.cpu().double(), y.cpu().double(), 1.5)

    out = flag_gems.dist(x, y, 1.5)

    utils.gems_assert_close(out, ref_out, torch.float32)


# Subnormal |x - y| must survive the algebraic p = 0.5 / -0.5 terms (some
# backends lower tl.sqrt to a denormal-flushing instruction), and the p = -0.5
# final power must not overflow when total ** 2 does. atol is 0 because the
# repo helper's atol is far larger than these subnormal results.
@pytest.mark.dist
@pytest.mark.parametrize(
    "val, p",
    [
        (1e-38, 0.5),
        (1e-38, -0.5),
        (4e-38, -0.5),
    ],
)
def test_dist_subnormal(val, p):
    x = torch.full((4,), val, device=flag_gems.device, dtype=torch.float32)
    y = torch.zeros_like(x)

    ref_out = torch.dist(x.cpu().double(), y.cpu().double(), p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(
        out,
        ref_out,
        torch.float32,
        atol=0.0,
    )


# Empty tensors: torch.dist returns 0 for finite non-negative p and raises
# for inf / -inf / negative p (no identity element over an empty reduction).
@pytest.mark.dist
@pytest.mark.parametrize("p", [0, 1, 2, 1.5])
def test_dist_empty(p):
    x = torch.empty(0, device=flag_gems.device)
    y = torch.empty(0, device=flag_gems.device)

    ref_x = utils.to_reference(x)
    ref_y = utils.to_reference(y)
    ref_out = _ref_dist(ref_x, ref_y, p)

    out = flag_gems.dist(x, y, p)

    utils.gems_assert_close(out, ref_out, x.dtype)


@pytest.mark.dist
@pytest.mark.parametrize("p", [float("inf"), float("-inf"), -1])
def test_dist_empty_raises(p):
    x = torch.empty(0, device=flag_gems.device)
    y = torch.empty(0, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.dist(x, y, p)
