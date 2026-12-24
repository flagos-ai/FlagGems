import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

pytestmark = utils._SKIP_COMPLEX


@pytest.mark.chalf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chalf_real(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    # Compare via view_as_real (complex32 -> float16 pairs). Leave ref_out on the
    # reference device so gems_assert_close's TO_CPU handling stays consistent.
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
# Small representative shapes covering 1D/2D/3D + a large 2D case for the complex path.
@pytest.mark.parametrize("shape", [(256,), (32, 64), (2, 3, 4), (1024, 1024)])
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_chalf_complex(shape, dtype):
    if dtype == torch.complex32 and flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: torch.Tensor.to(complex32) aborts the process on this "
            "backend, so a complex32 input cannot be constructed"
        )

    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    res_inp = torch.complex(real, imag).to(dtype)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_chalf_real_low_precision(shape, dtype):
    # Native chalf accepts int8/uint8/fp8 real inputs and always yields
    # complex32, so the reference path here is the native one.
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            res_inp = torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            res_inp = torch.randint(
                -100, 100, shape, dtype=dtype, device=flag_gems.device
            )
    else:
        res_inp = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-2, 2)
            .to(dtype)
        )
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, memory_format, extremes.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
CHALF_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_chalf_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device (None = dtype edge)."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.chalf
@pytest.mark.parametrize("rng", CHALF_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chalf_real_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    res_inp = _make_chalf_input(shape, dtype, lo, hi)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@pytest.mark.parametrize("rng", CHALF_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_chalf_real_low_precision_value_ranges(shape, rng, dtype):
    # int8/uint8/fp8 real inputs over the value-range grid; native reference.
    if dtype in utils.BYTE_DTYPES:
        info = torch.iinfo(dtype)
        lo = int(info.min) if rng[1] is None else int(rng[1] * info.max)
        hi = int(info.max) if rng[2] is None else int(rng[2] * info.max)
        lo, hi = max(lo, int(info.min)), min(hi, int(info.max))
        if lo >= hi:
            lo, hi = int(info.min), int(info.max)
        res_inp = (
            torch.randint(lo, hi + 1, shape, dtype=torch.int32, device="cpu")
            .to(dtype)
            .to(flag_gems.device)
        )
    else:
        info = torch.finfo(dtype)
        lo = -1.0 if rng[1] is None else rng[1]
        hi = info.max if rng[2] is None else rng[2]
        hi = min(hi, 4.0)  # keep the fp32->fp8 cast lossless
        if lo >= hi:
            lo, hi = -1.0, 1.0
        res_inp = (
            torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            .uniform_(lo, hi)
            .to(dtype)
        )
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@pytest.mark.parametrize("rng", CHALF_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", [(256,), (32, 64), (2, 3, 4), (1024, 1024)])
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_chalf_complex_value_ranges(shape, rng, dtype):
    # Complex inputs whose real and imaginary parts each span a value range;
    # casting both slots down to float16 must stay bit-exact.
    if dtype == torch.complex32 and flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: torch.Tensor.to(complex32) aborts the process on this "
            "backend, so a complex32 input cannot be constructed"
        )

    _, lo, hi = rng
    real = _make_chalf_input(shape, torch.float32, lo, hi)
    imag = _make_chalf_input(shape, torch.float32, lo, hi)
    res_inp = torch.complex(real, imag).to(dtype)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chalf_real_dtype_extremes(dtype):
    """The dtype's own min/max/tiny values must survive the cast to complex32."""
    info = torch.finfo(dtype)
    values = [info.min, info.max, info.tiny, -info.tiny, info.smallest_normal]
    res_inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


CHALF_MEMORY_FORMAT_SHAPES = [(8, 4, 32, 32), (2, 8, 16, 16)]


@pytest.mark.chalf
@pytest.mark.parametrize(
    "memory_format", [torch.contiguous_format, torch.channels_last]
)
@pytest.mark.parametrize("shape", CHALF_MEMORY_FORMAT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chalf_real_memory_format(shape, memory_format, dtype):
    """The kernel must read strided/channels-last input correctly."""
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).contiguous(
        memory_format=memory_format
    )
    ref_inp = utils.to_reference(res_inp)

    ref_out = ref_inp.chalf()
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )
