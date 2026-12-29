# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import _SKIP_FP64

# The aten reference for ``_histogramdd_from_bin_tensors`` has no native CUDA
# implementation in this PyTorch build, so the reference histogram is always
# computed on CPU (the inputs are moved to CPU, the reference is run, and
# ``gems_assert_close`` moves the GEMS result back to CPU for comparison).
HISTDD_SHAPES = (
    [(100, 1), (1000, 2), (2000, 2), (2000, 3)]
    if not utils.QUICK_MODE
    else [(100, 2), (1000, 2)]
)
HISTDD_NUM_BINS = [4, 7, 11] if not utils.QUICK_MODE else [7]
# Weighted histograms only validate float32: low-precision weight accumulation
# in the aten reference diverges from FlagGems' wider accumulator.
HISTDD_WEIGHT_DTYPES = [torch.float32] if utils.QUICK_MODE else utils.FLOAT_DTYPES


def _make_input(shape, dtype, device):
    """Random N-dimensional points (shape[-1] is the dimensionality)."""
    return torch.randn(shape, dtype=dtype, device=device)


def _ref_histogramdd(inp, bins, *, weight=None, density=False):
    """Run the aten reference on CPU (no native CUDA impl is available)."""
    inp_cpu = inp.detach().to("cpu")
    bins_cpu = tuple(b.detach().to("cpu") for b in bins)
    weight_cpu = weight.detach().to("cpu") if weight is not None else None
    return torch._histogramdd_from_bin_tensors(
        inp_cpu, bins_cpu, weight=weight_cpu, density=density
    )


def _assert_weighted_close(res, ref, dtype, num_points):
    """Compare a weighted histogram against the aten reference.

    Each bin is a reduction over the points that fall into it.  The aten
    reference accumulates low-precision (float16/bfloat16) weights directly in
    that dtype, so its per-bin sums carry an accumulation bias of up to
    roughly ``num_points * eps(dtype)`` that a wider (float32) accumulator --
    which FlagGems uses for fidelity -- does not reproduce.  Scale the
    absolute tolerance by the number of points to absorb this irreducible
    difference while keeping the relative tolerance tight for large bins.
    """
    reduce_dim = num_points
    if dtype == torch.float32:
        atol = 1e-4
    else:
        # The difference tracks the magnitude of each bin sum rather than the
        # point count: measured over 200 trials per configuration, the largest
        # bin is off by <= 0.2% (float16) and <= 2% (bfloat16) across point
        # counts from 64 to 1000, i.e. roughly 2 * eps(dtype) either way. A flat
        # atol is too tight for the biggest bins (a float16 bin summing to ~53
        # is off by 0.09), so scale it by the reference's largest magnitude.
        largest = ref.abs().max().item() if ref.numel() else 0.0
        atol = max(1e-3, 4.0 * torch.finfo(dtype).eps * max(largest, 1.0))
    utils.gems_assert_close(res.to("cpu"), ref, dtype, reduce_dim=reduce_dim, atol=atol)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("shape", HISTDD_SHAPES)
@pytest.mark.parametrize("num_bins", HISTDD_NUM_BINS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_histogramdd_from_bin_tensors(shape, num_bins, dtype):
    """Basic multi-dimensional histogram (no weights)."""
    D = shape[-1]
    inp = _make_input(shape, dtype, flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, num_bins, dtype=dtype, device=flag_gems.device)
        for _ in range(D)
    )

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    utils.gems_assert_close(res_out.to("cpu"), ref_out, dtype)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("shape", HISTDD_SHAPES)
@pytest.mark.parametrize("num_bins", HISTDD_NUM_BINS)
@pytest.mark.parametrize("dtype", HISTDD_WEIGHT_DTYPES)
def test_histogramdd_from_bin_tensors_weighted(shape, num_bins, dtype):
    """Histogram with per-point weights (weight dtype matches input dtype)."""
    D = shape[-1]
    inp = _make_input(shape, dtype, flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, num_bins, dtype=dtype, device=flag_gems.device)
        for _ in range(D)
    )
    weight = torch.rand(shape[:-1], dtype=dtype, device=flag_gems.device)

    ref_out = _ref_histogramdd(inp, bins, weight=weight)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins, weight=weight)

    _assert_weighted_close(res_out, ref_out, dtype, inp.numel() // D)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("shape", HISTDD_SHAPES)
@pytest.mark.parametrize("num_bins", HISTDD_NUM_BINS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_histogramdd_from_bin_tensors_density(shape, num_bins, dtype):
    """Density-normalised histogram (counts / total / bin volume)."""
    D = shape[-1]
    inp = _make_input(shape, dtype, flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, num_bins, dtype=dtype, device=flag_gems.device)
        for _ in range(D)
    )

    ref_out = _ref_histogramdd(inp, bins, density=True)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins, density=True)

    utils.gems_assert_close(res_out.to("cpu"), ref_out, dtype)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("shape", HISTDD_SHAPES)
@pytest.mark.parametrize("num_bins", HISTDD_NUM_BINS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_histogramdd_from_bin_tensors_density_weighted(shape, num_bins, dtype):
    """Density-normalised histogram with weights."""
    D = shape[-1]
    inp = _make_input(shape, dtype, flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, num_bins, dtype=dtype, device=flag_gems.device)
        for _ in range(D)
    )
    weight = torch.rand(shape[:-1], dtype=dtype, device=flag_gems.device)

    ref_out = _ref_histogramdd(inp, bins, weight=weight, density=True)
    res_out = flag_gems._histogramdd_from_bin_tensors(
        inp, bins, weight=weight, density=True
    )

    _assert_weighted_close(res_out, ref_out, dtype, inp.numel() // D)


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors_non_uniform_bins():
    """Non-uniform, per-dimension bin edges (different counts per dim)."""
    inp = torch.randn(2000, 2, dtype=torch.float32, device=flag_gems.device)
    bins = (
        torch.tensor([-3.0, -1.0, 0.0, 2.0, 3.0], device=flag_gems.device),
        torch.tensor([-2.0, 0.0, 1.0, 2.0], device=flag_gems.device),
    )

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    utils.gems_assert_close(res_out.to("cpu"), ref_out, torch.float32)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("num_edges", [1025, 2001, 5001])
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_histogramdd_from_bin_tensors_many_bins(num_edges, dtype):
    """A dimension with many bins must compile and count correctly.

    The per-dimension comparison is a (points x edges) broadcast, and a Triton
    tensor may hold at most 2**20 elements, so a dimension with >= ~1024 bins
    exceeds that limit and the kernel fails to compile. The edge axis is walked
    in slabs instead; this covers the boundary and a few larger sizes.
    """
    inp = torch.rand(400, 1, dtype=dtype, device=flag_gems.device)
    bins = (torch.linspace(0.0, 1.0, num_edges, dtype=dtype, device=flag_gems.device),)

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    # Exact integer counts: the comparison is against the CPU reference, which
    # assigns bins with the same edges.
    assert torch.equal(res_out.to("cpu").double(), ref_out.double())


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors_many_bins_multidim():
    """The per-dimension slab loop composes with other dimensions."""
    inp = torch.rand(300, 2, dtype=torch.float32, device=flag_gems.device)
    bins = (
        torch.linspace(0.0, 1.0, 1501, device=flag_gems.device),
        torch.linspace(0.0, 1.0, 8, device=flag_gems.device),
    )

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    assert torch.equal(res_out.to("cpu"), ref_out)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_histogramdd_from_bin_tensors_many_bins_density_weighted(dtype):
    """The slab loop must not change the weighted/density reductions."""
    inp = torch.rand(400, 1, dtype=dtype, device=flag_gems.device)
    bins = (torch.linspace(0.0, 1.0, 2001, dtype=dtype, device=flag_gems.device),)
    weight = torch.rand(400, dtype=dtype, device=flag_gems.device)

    ref_out = _ref_histogramdd(inp, bins, weight=weight, density=True)
    res_out = flag_gems._histogramdd_from_bin_tensors(
        inp, bins, weight=weight, density=True
    )

    utils.gems_assert_close(
        res_out.to("cpu"),
        ref_out,
        dtype,
        atol=1e-10 if dtype == torch.float64 else 1e-4,
    )


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors_higher_dim_input():
    """Input with more than 2 dims is flattened to (M, D) points."""
    inp = torch.randn(4, 5, 2, dtype=torch.float32, device=flag_gems.device)
    bins = (
        torch.linspace(-3.0, 3.0, 7, device=flag_gems.device),
        torch.linspace(-3.0, 3.0, 7, device=flag_gems.device),
    )
    weight = torch.rand(4, 5, dtype=torch.float32, device=flag_gems.device)

    ref_out = _ref_histogramdd(inp, bins, weight=weight)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins, weight=weight)

    utils.gems_assert_close(res_out.to("cpu"), ref_out, torch.float32)


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors_outliers():
    """Points outside the bin range are dropped from the histogram."""
    inp = torch.tensor(
        [[-10.0, 0.0], [0.0, 0.0], [10.0, 0.0], [0.0, -10.0], [0.0, 10.0]],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    bins = (
        torch.linspace(-3.0, 3.0, 7, device=flag_gems.device),
        torch.linspace(-3.0, 3.0, 7, device=flag_gems.device),
    )

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    utils.gems_assert_close(res_out.to("cpu"), ref_out, torch.float32)


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors_boundary_edges():
    """Points exactly on internal/external edges follow left-inclusive rule."""
    edges = torch.tensor([0.0, 1.0, 2.0, 3.0], device=flag_gems.device)
    inp = torch.tensor(
        [[0.0], [0.999], [1.0], [1.001], [2.0], [2.999], [3.0], [3.001], [-0.5]],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    bins = (edges,)

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    # Counts are exact integers, so require bit-equality.
    utils.gems_assert_equal(res_out.to("cpu"), ref_out)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("D", [1, 2, 3, 4, 5])
def test_histogramdd_from_bin_tensors_dims(D):
    """Smoke test across the supported dimensionalities (1..5)."""
    inp = torch.randn(500, D, dtype=torch.float32, device=flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, 5, device=flag_gems.device) for _ in range(D)
    )

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors(inp, bins)

    utils.gems_assert_close(res_out.to("cpu"), ref_out, torch.float32)


# ---------------------------------------------------------------------------
# Out variant: aten::_histogramdd_from_bin_tensors.out
# ---------------------------------------------------------------------------


@pytest.mark.histogramdd_from_bin_tensors_out
@pytest.mark.parametrize("shape", HISTDD_SHAPES)
@pytest.mark.parametrize("num_bins", HISTDD_NUM_BINS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_histogramdd_from_bin_tensors_out(shape, num_bins, dtype):
    """Out variant: result is written into the provided ``out`` tensor."""
    D = shape[-1]
    inp = _make_input(shape, dtype, flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, num_bins, dtype=dtype, device=flag_gems.device)
        for _ in range(D)
    )
    num_bins_per_dim = num_bins - 1
    out_shape = (num_bins_per_dim,) * D
    out = torch.zeros(out_shape, dtype=dtype, device=flag_gems.device)

    ref_out = _ref_histogramdd(inp, bins)
    res_out = flag_gems._histogramdd_from_bin_tensors_out(inp, bins, out=out)

    # The .out variant writes into and returns the provided out buffer; the
    # returned tensor shares storage with ``out`` (reshape may return a view).
    assert res_out.data_ptr() == out.data_ptr()
    utils.gems_assert_close(res_out.to("cpu"), ref_out, dtype)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize("shape", HISTDD_SHAPES)
@pytest.mark.parametrize("num_bins", HISTDD_NUM_BINS)
@pytest.mark.parametrize("dtype", HISTDD_WEIGHT_DTYPES)
def test_histogramdd_from_bin_tensors_out_weighted(shape, num_bins, dtype):
    """Out variant with weights.

    Grouped under the base mark since the strict per-function mark check keys
    the expected mark off the trailing test-name token (``_weighted``), which is
    not a registered variant id.
    """
    D = shape[-1]
    inp = _make_input(shape, dtype, flag_gems.device)
    bins = tuple(
        torch.linspace(-3.0, 3.0, num_bins, dtype=dtype, device=flag_gems.device)
        for _ in range(D)
    )
    weight = torch.rand(shape[:-1], dtype=dtype, device=flag_gems.device)
    num_bins_per_dim = num_bins - 1
    out_shape = (num_bins_per_dim,) * D
    out = torch.zeros(out_shape, dtype=dtype, device=flag_gems.device)

    ref_out = _ref_histogramdd(inp, bins, weight=weight)
    res_out = flag_gems._histogramdd_from_bin_tensors_out(
        inp, bins, weight=weight, out=out
    )

    # The .out variant writes into and returns the provided out buffer; the
    # returned tensor shares storage with ``out`` (reshape may return a view).
    assert res_out.data_ptr() == out.data_ptr()
    _assert_weighted_close(res_out, ref_out, dtype, inp.numel() // D)


# ---------------------------------------------------------------------------
# Precision, density edge cases and the full out= contract
# ---------------------------------------------------------------------------


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float64, marks=_SKIP_FP64), torch.float32]
)
def test_histogramdd_from_bin_tensors_bin_edge_precision(dtype):
    """Points exactly on a bin edge, and one ulp either side of it.

    Bin placement compares each coordinate against the edges exactly, so
    narrowing an fp64 coordinate or edge to fp32 moves points across edges. With
    the edges of linspace(0, 1, 11) narrowed, the reference counts
    [3,3,3,3,3,3,3,3,3,4] become [5,3,3,3,1,5,0,6,0,5].
    """
    edges = torch.linspace(0.0, 1.0, 11, dtype=dtype)
    probes = []
    for v in edges.tolist():
        t = torch.tensor(v, dtype=dtype)
        probes += [
            v,
            torch.nextafter(t, torch.tensor(-1.0, dtype=dtype)).item(),
            torch.nextafter(t, torch.tensor(2.0, dtype=dtype)).item(),
        ]
    inp = torch.tensor(probes, dtype=dtype, device=flag_gems.device).reshape(-1, 1)
    bins = (edges.to(flag_gems.device),)

    ref = _ref_histogramdd(inp, bins)
    res = flag_gems._histogramdd_from_bin_tensors(inp, bins)
    # Counts are integers; this must agree exactly, not approximately.
    utils.gems_assert_equal(res.to("cpu"), ref)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float64, marks=_SKIP_FP64), torch.float32]
)
def test_histogramdd_from_bin_tensors_density_zero_total(dtype):
    """density normalisation is applied even when the total weight is zero.

    ATen divides through unconditionally, so an empty or fully out-of-range input
    yields NaN rather than the unnormalised counts.
    """
    bins = tuple(
        torch.tensor([0.0, 0.5, 1.0], dtype=dtype, device=flag_gems.device)
        for _ in range(2)
    )

    # Every point outside the bin range -> total weight 0.
    inp = torch.tensor([[5.0, 5.0], [6.0, 6.0]], dtype=dtype, device=flag_gems.device)
    ref = _ref_histogramdd(inp, bins, density=True)
    res = flag_gems._histogramdd_from_bin_tensors(inp, bins, density=True)
    assert torch.isnan(ref).all(), "reference should produce NaN here"
    utils.gems_assert_close(res.to("cpu"), ref, dtype, equal_nan=True)

    # Empty input -> same reasoning.
    empty = torch.zeros(0, 2, dtype=dtype, device=flag_gems.device)
    ref_e = _ref_histogramdd(empty, bins, density=True)
    res_e = flag_gems._histogramdd_from_bin_tensors(empty, bins, density=True)
    utils.gems_assert_close(res_e.to("cpu"), ref_e, dtype, equal_nan=True)


@pytest.mark.histogramdd_from_bin_tensors
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float64, marks=_SKIP_FP64), torch.float32]
)
def test_histogramdd_from_bin_tensors_density_signed_weights(dtype):
    """Cancelling and net-negative weights keep ATen's infinities and signs."""
    bins = tuple(
        torch.tensor([0.0, 0.5, 1.0], dtype=dtype, device=flag_gems.device)
        for _ in range(2)
    )
    inp = torch.tensor(
        [[0.25, 0.25], [0.75, 0.75]], dtype=dtype, device=flag_gems.device
    )

    # Weights cancel to a zero total -> infinities, with per-bin signs kept.
    w_cancel = torch.tensor([1.0, -1.0], dtype=dtype, device=flag_gems.device)
    ref = _ref_histogramdd(inp, bins, weight=w_cancel, density=True)
    res = flag_gems._histogramdd_from_bin_tensors(
        inp, bins, weight=w_cancel, density=True
    )
    assert torch.isinf(ref).any(), "reference should produce infinities here"
    utils.gems_assert_close(res.to("cpu"), ref, dtype, equal_nan=True)

    # Net-negative total: normalisation still applies (skipping it when
    # total <= 0 would leave the raw counts instead).
    w_neg = torch.tensor([-1.0, -3.0], dtype=dtype, device=flag_gems.device)
    ref_n = _ref_histogramdd(inp, bins, weight=w_neg, density=True)
    res_n = flag_gems._histogramdd_from_bin_tensors(
        inp, bins, weight=w_neg, density=True
    )
    utils.gems_assert_close(res_n.to("cpu"), ref_n, dtype, equal_nan=True)


@pytest.mark.histogramdd_from_bin_tensors
def test_histogramdd_from_bin_tensors_weight_dtype_mismatch():
    """A weight dtype differing from the input is rejected, as ATen rejects it."""
    dev = flag_gems.device
    inp = torch.randn(32, 2, dtype=torch.float32, device=dev)
    bins = tuple(
        torch.linspace(-2.0, 2.0, 5, dtype=torch.float32, device=dev) for _ in range(2)
    )
    weight = torch.rand(32, dtype=torch.float16, device=dev)
    with pytest.raises(RuntimeError, match="same dtype"):
        flag_gems._histogramdd_from_bin_tensors(inp, bins, weight=weight)


@pytest.mark.histogramdd_from_bin_tensors_out
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_histogramdd_from_bin_tensors_out_resize(dtype):
    """A mis-shaped out is resized in place and the caller's object returned."""
    dev = flag_gems.device
    inp = torch.randn(256, 2, dtype=dtype, device=dev)
    bins = tuple(
        torch.linspace(-2.0, 2.0, 4, dtype=dtype, device=dev) for _ in range(2)
    )
    ref = _ref_histogramdd(inp, bins)

    for start_shape in [(0,), (5, 7)]:
        out = torch.empty(start_shape, dtype=dtype, device=dev)
        res = flag_gems._histogramdd_from_bin_tensors_out(inp, bins, out=out)
        assert res is out, "the out tensor itself must be returned"
        assert tuple(out.shape) == (3, 3)
        utils.gems_assert_close(out.to("cpu"), ref, dtype)


@pytest.mark.histogramdd_from_bin_tensors_out
def test_histogramdd_from_bin_tensors_out_dtype_mismatch():
    """A dtype mismatch raises instead of being silently accepted."""
    dev = flag_gems.device
    inp = torch.randn(64, 2, dtype=torch.float32, device=dev)
    bins = tuple(
        torch.linspace(-2.0, 2.0, 4, dtype=torch.float32, device=dev) for _ in range(2)
    )
    out = torch.empty((3, 3), dtype=torch.float16, device=dev)
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems._histogramdd_from_bin_tensors_out(inp, bins, out=out)


@pytest.mark.histogramdd_from_bin_tensors_out
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_histogramdd_from_bin_tensors_out_non_contiguous(dtype):
    """A non-contiguous out of the right shape is accepted, as in ATen."""
    dev = flag_gems.device
    inp = torch.randn(256, 2, dtype=dtype, device=dev)
    bins = tuple(
        torch.linspace(-2.0, 2.0, 4, dtype=dtype, device=dev) for _ in range(2)
    )
    ref = _ref_histogramdd(inp, bins)

    base = torch.empty((3, 6), dtype=dtype, device=dev)
    out = base[:, ::2]
    assert not out.is_contiguous()
    res = flag_gems._histogramdd_from_bin_tensors_out(inp, bins, out=out)
    assert res is out
    utils.gems_assert_close(out.to("cpu"), ref, dtype)
