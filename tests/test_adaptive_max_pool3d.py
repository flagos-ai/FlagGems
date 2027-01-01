import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = [] + utils.FLOAT_DTYPES

# NOTE: on the Ascend and Hygon backends, if the -- ref CPU testing time is greater than 30 minutes,
# limit the data testing for these two backends to F32
if flag_gems.vendor_name in ("ascend", "hygon"):
    FLOAT_DTYPES = [torch.float32]


def _compatible(shape, out_size):
    """Return True if output_size is element-wise <= input spatial dims."""
    return all(o <= i for o, i in zip(out_size, shape[2:]))


# NOTE: this shape matrix is trimmed to fit a 30-minute CI budget.
# Triton JIT compilation is keyed on the `tl.constexpr` values, and almost every
# constexpr in the adaptive_max_pool3d kernels is derived from the input shape --
# so wall time is dominated by the number of *distinct shapes*, not test count.
# Entries commented out below are the most compile-expensive shapes whose
# (dispatch path, boundary condition) coverage is already provided by a cheaper
# shape that remains in the list. All 20 kernels of the ascend backend are still
# exercised. Re-enable entries individually when working on that dispatch path.
ALL_CONFIGS = [
    # --- Path A: Identity ---
    ((2, 256, 2, 14, 14), (2, 14, 14), "Path A: exact identity"),
    ((2, 128, 8, 16, 16), (8, 16, 16), "Path A: power-of-2 identity"),
    ((2, 256, 4, 7, 7), (4, 7, 7), "Path A: odd spatial identity"),
    ((4, 64, 8, 32, 32), (8, 32, 32), "Path A: large identity"),
    # --- Path B: out_d=1 fast path ---
    #     ((1, 8, 64, 256, 256), (1, 7, 7), "Path B: extreme H/W reduction"),
    ((1, 256, 64, 112, 112), (1, 112, 112), "Path B: T=64→1, spatial preserved"),
    # B → global pool (1,1,1)
    #     ((1, 4096, 64, 64, 64), (1, 1, 1), "B→C: reduced spatial=4096"),
    ((1, 4, 8, 24, 32), (1, 1, 1), "B→D: reduced spatial=768"),
    # Video model classifier head (B→E: reduced spatial<64)
    ((1, 1024, 8, 7, 7), (1, 1, 1), "B→E: I3D Mixed_5c"),
    # B → large window downstream
    #     ((8, 64, 16, 112, 112), (1, 7, 7), "B: aggressive spatial reduction"),
    ((2, 256, 16, 112, 112), (1, 56, 56), "B: large HW after reduction"),
    # --- Path C: Global torch.max (direct: in_d=1, spatial >= 4096) ---
    ((1, 256, 1, 64, 64), (1, 1, 1), "Path C: spatial=4096 boundary"),
    ((1, 64, 1, 256, 256), (1, 1, 1), "Path C: spatial=65536"),
    # --- Path D: Global block_reduce (direct: in_d=1, 64 ≤ spatial < 4096) ---
    ((2, 512, 1, 8, 8), (1, 1, 1), "Path D: spatial=64 boundary"),
    ((1, 64, 1, 28, 28), (1, 1, 1), "Path D: spatial=784"),
    # --- Path E: Global→1D (direct: in_d=1, spatial < 64) ---
    ((2, 512, 1, 7, 7), (1, 1, 1), "Path E: R3D-18 head, sp=49"),
    ((1, 1024, 1, 4, 4), (1, 1, 1), "Path E: sp=16"),
    # --- Temporal compression (D reduced, H/W preserved) → mostly Path G ---
    ((1, 768, 160, 32, 32), (8, 32, 32), "PLLaVA T=160→8"),
    ((2, 1024, 32, 48, 48), (16, 48, 48), "VideoLLaMA T=32→16"),
    # --- Full 3D compression (all dims reduced) ---
    # Path F: Large window kernel
    ((1, 16, 64, 128, 128), (4, 8, 8), "Path F: win=4913, total=4096"),
    #     ((1, 3, 16, 224, 224), (8, 7, 7), "Path F: video input"),
    # Path G: 1D kernel (large total, moderate window ≤ 2048)
    #     ((1, 1280, 48, 36, 50), (8, 8, 8), "Qwen2.5-VL, win=336→G"),
    ((2, 512, 64, 64, 64), (4, 8, 8), "medical 3D, win=1377→G"),
    # Path H: 2D fast (win > 2048)
    ((1, 8, 64, 256, 256), (64, 7, 7), "T keep, extreme H/W→H"),
    # Path I: 2D regular
    #     ((2, 64, 64, 256, 256), (2, 32, 32), "win=2673>2048, out_h=32→I"),
    # --- Spatial compression (D preserved, H/W reduced) → mostly Path G ---
    ((2, 128, 4, 28, 28), (4, 14, 14), "D keep, H/W 28→14→G"),
    #     ((1, 3, 32, 224, 224), (16, 56, 56), "video pyramid→G"),
    # --- 1D kernel specific shapes ---
    ((1, 2, 4, 4, 4), (2, 2, 2), "total=16→G (very small)"),
    ((4, 32, 16, 32, 32), (8, 16, 16), "total=262144, win=27→G"),
    # --- 2D kernel via prefer_2d ---
    #     ((16, 4, 4, 4, 4), (2, 2, 2), "total=512, N*C=64→prefer_2d→H"),
    #     ((2, 1, 4, 4, 4), (2, 2, 2), "!prefer_2d→G (boundary)"),
    # --- Edge cases: unit dims, non-divisible, stress ---
    ((2, 256, 16, 1, 14), (8, 1, 14), "H=1"),
    ((2, 256, 16, 14, 1), (8, 14, 1), "W=1"),
    #     ((1, 64, 37, 59, 43), (7, 13, 19), "all prime in/out"),
    ((1, 3, 5, 13, 17), (2, 5, 7), "small odd dims"),
    # --- Stress tests ---
    ((128, 768, 4, 4, 4), (1, 1, 1), "huge batch→B"),
    ((1, 8192, 2, 2, 2), (1, 1, 1), "extreme C=8192→B"),
    #     ((1, 1, 128, 256, 256), (8, 8, 8), "C=1, large spatial"),
    # --- Known model configs (video transformers) ---
    ((1, 768, 96, 14, 14), (1, 1, 1), "TimeSformer 96f→B"),
    #     ((2, 256, 2, 14, 14), (1, 7, 7), "R3D-18 layer3"),
    ((1, 832, 16, 14, 14), (4, 7, 7), "I3D Mixed_4f"),
    #     ((1, 256, 16, 16, 16), (4, 4, 4), "3D U-Net bottleneck"),
    # --- win_size boundary shapes (near 2048) ---
    ((2, 64, 16, 64, 64), (2, 8, 8), "win=729≤2048→G (below)"),
    #     ((2, 8, 64, 96, 96), (2, 4, 4), "win=20625>2048→H (above)"),
    # --- Cubic output_size (int → (D,D,D)) ---
    ((1, 128, 32, 64, 64), (8, 8, 8), "cubic output"),
    #     ((1, 512, 64, 128, 128), (2, 2, 2), "cubic output, large win"),
    # --- Aligned shapes (multiples of 8 for tensor-core) ---
    ((2, 64, 16, 64, 64), (8, 16, 16), "aligned to 8"),
    ((1, 256, 32, 128, 128), (8, 16, 16), "aligned, large"),
    # --- PLLaVA / InternVideo / Qwen additional variants ---
    #     ((2, 1280, 64, 42, 72), (8, 14, 14), "Qwen2.5-VL scaled"),
    ((4, 1536, 96, 32, 32), (16, 16, 16), "VideoLLaMA large"),
    ((1, 32, 4, 128, 128), (2, 32, 32), "shallow, wide"),
    #     ((2, 64, 64, 256, 256), (2, 32, 32), "uniform win=8x8, large"),
    ((1, 8, 64, 256, 256), (64, 7, 7), "in_d==out_d, large 2D pool"),
    ((1, 4, 32, 8, 8), (1, 4, 4), "out_d=1, in_d=32>16"),
    #     ((2, 3, 20, 6, 6), (1, 3, 3), "out_d=1, in_d=20>16"),
    ((1, 4, 37, 16, 16), (2, 8, 8), "non-uniform D"),
    ((2, 8, 17, 24, 24), (3, 12, 12), "non-uniform D, pow2 H/W"),
    ((4, 32, 16, 32, 32), (8, 16, 16), "Path G 1D kernel"),
    #     ((1, 3, 32, 224, 224), (16, 56, 56), "video pyramid (pool2d-first)"),
]

# Deduplicate (just in case)
_seen = set()
UNIQUE_CONFIGS = []
for shape, out_size, desc in ALL_CONFIGS:
    key = (shape, out_size)
    if key not in _seen:
        _seen.add(key)
        UNIQUE_CONFIGS.append((shape, out_size, desc))
ALL_CONFIGS = UNIQUE_CONFIGS

# ============================================================================
# Parametrized tests using curated (shape, output_size) pairs
# ============================================================================


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", ALL_CONFIGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_forward(shape, output_size, desc, dtype):
    """Forward correctness with return_indices=True — all curated configs."""
    gather_bytes = (
        shape[0]
        * shape[1]
        * output_size[0]
        * output_size[1]
        * output_size[2]
        * torch.empty((), dtype=dtype).element_size()
    )
    if flag_gems.vendor_name == "enflame" and gather_bytes > (16 << 20):
        pytest.skip(
            "enflame/GCU400 backend capability: index-gather result exceeds the "
            "16 MiB safe D2H copy limit; assert_close host fallback aborts the "
            "process on large page-boundary copies"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out, ref_indices = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )
    res_out, res_indices = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )

    # Output values must match
    utils.gems_assert_close(res_out, ref_out, dtype)

    # Index consistency: values at indices must match output values.
    # enflame/GCU400 capability gap: torch_gcu abort()s inside aten::index when
    # the index list contains broadcast index tensors and int64 mode is enabled
    # (TOPSATEN_STATUS_BAD_PARAM), which kills the whole process.  The gather
    # below uses two broadcast aranges built by this test, so it cannot run on
    # that backend; the value comparison above has already executed.
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame/GCU400 backend capability: torch_gcu aten::index aborts on "
            "broadcast index tensors under int64 mode; output value comparison "
            "already checked"
        )
    gems_vals = inp.flatten(2)[
        torch.arange(inp.size(0), device=inp.device)[:, None, None, None, None],
        torch.arange(inp.size(1), device=inp.device)[None, :, None, None, None],
        res_indices,
    ]
    ref_vals = ref_inp.flatten(2)[
        torch.arange(ref_inp.size(0), device=ref_inp.device)[:, None, None, None, None],
        torch.arange(ref_inp.size(1), device=ref_inp.device)[None, :, None, None, None],
        ref_indices,
    ]
    # Index consistency: the value at each returned index must equal the
    # pooled output value.  gems_assert_close() wants its second argument on
    # the reference device (checked under --ref cpu), hence to_reference() for
    # the device-side pair; the reference-side pair is already there and only
    # needs the fp64 upcast cast back to the test dtype.
    utils.gems_assert_close(
        utils.to_reference(gems_vals), utils.to_reference(res_out), dtype
    )
    utils.gems_assert_close(ref_vals.to(dtype), ref_out, dtype)


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", ALL_CONFIGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_forward_no_indices(
    shape, output_size, desc, dtype
):
    """Forward correctness with return_indices=False — all curated configs."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=False
    )
    res_out = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=False
    )

    assert isinstance(
        res_out, torch.Tensor
    ), f"Expected Tensor for return_indices=False, got {type(res_out)}. {desc}"
    utils.gems_assert_close(res_out, ref_out, dtype)


# ============================================================================
# Integer output_size (scalar → broadcast to cubic (D,D,D))
# ============================================================================

INT_OUTPUT_SIZE_CONFIGS = [
    ((1, 16, 8, 8, 8), 4, "int output: cubic 4"),
    ((2, 128, 32, 64, 64), 8, "int output: cubic 8"),
    ((1, 256, 16, 28, 28), 2, "int output: cubic 2"),
    ((2, 64, 6, 16, 32), 4, "int output: cubic 4, asymmetric input"),
    ((1, 8, 64, 256, 256), 7, "int output: cubic 7, extreme reduction"),
    ((1, 1, 5, 9, 11), 1, "int output: cubic 1 (global pool)"),
    ((2, 512, 1, 7, 7), 1, "int output: cubic 1, in_d=1"),
]


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", INT_OUTPUT_SIZE_CONFIGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_int_output_size(shape, output_size, desc, dtype):
    """Forward correctness with integer output_size → broadcast to (D,D,D)."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    # With return_indices=True
    ref_out, ref_indices = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )
    res_out, res_indices = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )

    # Verify cubic output shape
    expected_out_size = (output_size, output_size, output_size)
    assert res_out.shape[2:] == torch.Size(
        expected_out_size
    ), f"Expected output shape {expected_out_size}, got {res_out.shape[2:]}. {desc}"

    utils.gems_assert_close(res_out, ref_out, dtype)

    # With return_indices=False
    ref_out = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=False
    )
    res_out = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=False
    )
    assert isinstance(
        res_out, torch.Tensor
    ), f"Expected Tensor for int output_size with return_indices=False. {desc}"
    utils.gems_assert_close(res_out, ref_out, dtype)


# ============================================================================
# Special value tests: NaN, ties (equal max), all-negative, all-zero
# ============================================================================

# Use a subset of shapes that exercise each dispatch path
SPECIAL_VALUE_SHAPES = [
    ((2, 512, 1, 7, 7), (1, 1, 1), "Path E: global 1D"),
    ((1, 8, 64, 256, 256), (1, 7, 7), "Path B: out_d=1"),
    ((1, 16, 64, 128, 128), (4, 8, 8), "Path F: large window"),
    ((4, 128, 32, 64, 64), (8, 64, 64), "Path G: 1D kernel"),
    ((16, 4, 4, 4, 4), (2, 2, 2), "Path H: 2D fast"),
    ((2, 64, 64, 256, 256), (2, 32, 32), "Path I: 2D regular"),
    ((2, 256, 2, 14, 14), (2, 14, 14), "Path A: identity"),
]


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", SPECIAL_VALUE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_nan(shape, output_size, desc, dtype):
    """NaN propagation: output must be NaN where input window contains NaN."""
    torch.manual_seed(42)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # Inject NaN at a known position
    nan_pos = (0, 0, min(shape[2] - 1, 1), min(shape[3] - 1, 1), min(shape[4] - 1, 1))
    inp[nan_pos] = float("nan")

    ref_inp = utils.to_reference(inp, True)
    res_out, _ = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )
    ref_out, _ = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )

    res_nan = torch.isnan(res_out)
    ref_nan = torch.isnan(ref_out)
    utils.gems_assert_equal(res_nan, ref_nan)
    # Where not NaN, values must match
    utils.gems_assert_close(res_out[~res_nan], ref_out[~ref_nan], dtype)


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", SPECIAL_VALUE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_ties(shape, output_size, desc, dtype):
    """Tie-breaking: when multiple elements share the max, indices may differ
    but the value must be correct."""
    torch.manual_seed(42)
    # All-equal input — every window is a tie
    inp = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    res_out, res_indices = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )
    ref_out, _ = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )

    # All output values must be 1.0
    utils.gems_assert_close(res_out, ref_out, dtype)

    # Indices must be within valid range
    spatial_total = shape[2] * shape[3] * shape[4]
    assert (res_indices >= 0).all(), f"Negative indices in {desc}"
    assert (res_indices < spatial_total).all(), f"Out-of-range indices in {desc}"


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", SPECIAL_VALUE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_all_negative(shape, output_size, desc, dtype):
    """All-negative values: max pooling should correctly find the largest
    (least negative) value."""
    torch.manual_seed(42)
    # Values in [-100, -1]
    inp = -torch.rand(shape, dtype=dtype, device=flag_gems.device) * 100 - 1
    ref_inp = utils.to_reference(inp, True)
    res_out, _ = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )
    ref_out, _ = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    # All output values must be negative
    assert (res_out < 0).all(), f"Expected all negative output for {desc}"


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", SPECIAL_VALUE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_mixed_sign(shape, output_size, desc, dtype):
    """Mixed positive/negative values: max pooling must pick the true max."""
    torch.manual_seed(42)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10
    ref_inp = utils.to_reference(inp, True)
    res_out, res_indices = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )
    ref_out, ref_indices = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )

    utils.gems_assert_close(res_out, ref_out, dtype)

    # Verify index consistency.
    # enflame/GCU400 capability gap: see test_accuracy_adaptive_max_pool3d_forward
    # -- torch_gcu aten::index aborts on broadcast index tensors under int64 mode.
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame/GCU400 backend capability: torch_gcu aten::index aborts on "
            "broadcast index tensors under int64 mode; output value comparison "
            "already checked"
        )
    gems_vals = inp.flatten(2)[
        torch.arange(inp.size(0), device=inp.device)[:, None, None, None, None],
        torch.arange(inp.size(1), device=inp.device)[None, :, None, None, None],
        res_indices,
    ]
    utils.gems_assert_close(
        utils.to_reference(gems_vals), utils.to_reference(res_out), dtype
    )


# ============================================================================
# Empty / zero-dim tensor handling
# ============================================================================

EMPTY_CONFIGS = [
    # output spatial dim = 0
    ((2, 64, 4, 8, 8), (0, 4, 4), "D_out=0"),
    ((2, 64, 4, 8, 8), (4, 0, 8), "H_out=0"),
    ((2, 64, 4, 8, 8), (4, 4, 0), "W_out=0"),
    # input spatial dim = 0 (edge — may not occur in practice but tests robustness)
]


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", EMPTY_CONFIGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.xfail(
    condition=(flag_gems.device == "npu"),
    reason="NPU Ascend operator aclnnAdaptiveMaxPool3d does not support output_size with dimension 0",
    strict=False,
)
def test_accuracy_adaptive_max_pool3d_empty_output(shape, output_size, desc, dtype):
    """Empty output tensor handling (zero in output_size)."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    # return_indices=True
    res_out, res_indices = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )
    ref_out, ref_indices = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )
    assert res_out.numel() == 0, f"Expected empty output for {desc}"
    assert res_indices.numel() == 0, f"Expected empty indices for {desc}"
    assert res_out.shape == ref_out.shape, f"Shape mismatch for {desc}"

    # return_indices=False
    res_out = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=False
    )
    ref_out = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=False
    )
    assert res_out.numel() == 0, f"Expected empty output for {desc}"
    assert isinstance(res_out, torch.Tensor), "Expected Tensor"


# ============================================================================
# Deterministic edge-case: all-zero input
# ============================================================================


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size, desc", SPECIAL_VALUE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_all_zero(shape, output_size, desc, dtype):
    """All-zero input: output must be zero, indices valid."""
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    res_out, res_indices = flag_gems.adaptive_max_pool3d(
        inp, output_size=output_size, return_indices=True
    )
    ref_out, _ = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, output_size=output_size, return_indices=True
    )

    utils.gems_assert_close(res_out, ref_out, dtype)

    spatial_total = shape[2] * shape[3] * shape[4]
    assert (res_indices >= 0).all(), f"Negative indices in {desc}"
    assert (res_indices < spatial_total).all(), f"Out-of-range indices in {desc}"


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize(
    "shape, target_idx",
    [
        ((1, 2, 1, 4, 8), 17),
        ((1, 2, 2, 32, 32), 1041),
    ],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_global_extremes(shape, target_idx, dtype):
    """Regression for #13144: global (1,1,1) pool must preserve -FLT_MAX argmax
    and return -inf for all-(-inf) slices instead of a finite sentinel."""
    n, c, d, h, w = shape
    spatial = d * h * w
    fmin = torch.finfo(dtype).min
    flat = torch.full(
        (n * c, spatial), float("-inf"), dtype=dtype, device=flag_gems.device
    )
    flat[0, target_idx] = fmin
    inp = flat.view(shape)
    ref_inp = utils.to_reference(inp, True)

    ref_out, ref_idx = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, (1, 1, 1), return_indices=True
    )
    res_out, res_idx = flag_gems.adaptive_max_pool3d(
        inp, (1, 1, 1), return_indices=True
    )
    assert torch.equal(res_out.cpu(), ref_out.cpu())
    assert torch.equal(res_idx.cpu(), ref_idx.cpu())

    res_val_only = flag_gems.adaptive_max_pool3d(inp, (1, 1, 1), return_indices=False)
    assert torch.equal(res_val_only.cpu(), ref_out.cpu())


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape", [(1, 3, 1, 4, 8), (1, 3, 2, 32, 32)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_global_nan(shape, dtype):
    """Regression for #13144: a NaN in a slice of a global (1,1,1) pool has to come out as
    NaN, with and without indices, whichever tile it lies in."""
    n, c, d, h, w = shape
    spatial = d * h * w
    flat = torch.randn((n * c, spatial), dtype=dtype, device=flag_gems.device)
    # Slice 0: two NaN. Slice 1: a NaN and, in the last tile, a value above every other.
    flat[0, 3] = float("nan")
    flat[0, spatial - 5] = float("nan")
    flat[1, 2] = float("nan")
    flat[1, spatial - 5] = 10.0
    inp = flat.view(shape)
    ref_inp = utils.to_reference(inp, True)

    ref_out, _ = torch.nn.functional.adaptive_max_pool3d(
        ref_inp, (1, 1, 1), return_indices=True
    )
    res_out, res_idx = flag_gems.adaptive_max_pool3d(
        inp, (1, 1, 1), return_indices=True
    )
    res_val_only = flag_gems.adaptive_max_pool3d(inp, (1, 1, 1), return_indices=False)

    ref_nan = torch.isnan(ref_out).flatten().cpu()
    assert ref_nan.tolist() == [True, True, False]
    assert torch.equal(torch.isnan(res_out).cpu().flatten(), ref_nan)
    assert torch.equal(torch.isnan(res_val_only).cpu().flatten(), ref_nan)
    assert torch.equal(res_out[0, 2].cpu(), ref_out[0, 2].cpu())
    assert torch.equal(res_val_only[0, 2].cpu(), ref_out[0, 2].cpu())
    # The index of a slice that holds a NaN has to point at one of its NaN.
    picked = flat.gather(1, res_idx.view(n * c, 1)).flatten()
    assert torch.equal(torch.isnan(picked).cpu(), ref_nan)


# The lowest finite value is an ordinary input on every kernel the global pool and the
# decomposed paths use.  The shapes come from ALL_CONFIGS, so they add no compilation.
LOWEST_VALUE_CONFIGS = [
    ((2, 512, 1, 7, 7), (1, 1, 1)),
    ((1, 4, 8, 24, 32), (1, 1, 1)),
    ((1, 256, 1, 64, 64), (1, 1, 1)),
    ((1, 2, 4, 4, 4), (2, 2, 2)),
    ((1, 3, 5, 13, 17), (2, 5, 7)),
    ((1, 4, 32, 8, 8), (1, 4, 4)),
    ((1, 4, 37, 16, 16), (2, 8, 8)),
    ((2, 8, 17, 24, 24), (3, 12, 12)),
]


@pytest.mark.adaptive_max_pool3d
@pytest.mark.parametrize("shape, output_size", LOWEST_VALUE_CONFIGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_adaptive_max_pool3d_lowest_values(shape, output_size, dtype):
    """Regression for #13144: a window of -inf pools to -inf on every kernel, with and
    without indices, and the lowest finite value wins over -inf wherever it sits.  The
    global pool has one window per output, so there the index is exact as well."""
    lowest = torch.finfo(dtype).min
    cases = [
        torch.full(shape, float("-inf"), dtype=dtype, device=flag_gems.device),
        torch.full(shape, lowest, dtype=dtype, device=flag_gems.device),
    ]
    spikes = cases[0].clone()
    flat = spikes.view(-1)
    flat[torch.arange(0, flat.numel(), 97, device=flat.device)] = lowest
    cases.append(spikes)
    for inp in cases:
        ref_inp = utils.to_reference(inp, True)
        ref_out, ref_idx = torch.nn.functional.adaptive_max_pool3d(
            ref_inp, output_size, return_indices=True
        )
        res_out, res_idx = flag_gems.adaptive_max_pool3d(
            inp, output_size, return_indices=True
        )
        res_val_only = flag_gems.adaptive_max_pool3d(
            inp, output_size, return_indices=False
        )

        assert torch.equal(res_out.cpu(), ref_out.cpu())
        assert torch.equal(res_val_only.cpu(), ref_out.cpu())
        if output_size == (1, 1, 1):
            assert torch.equal(res_idx.cpu(), ref_idx.cpu())
