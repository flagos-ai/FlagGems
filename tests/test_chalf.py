import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    not utils.complex_is_supported and flag_gems.vendor_name != "ascend",
    reason="Complex tensors are not supported on this backend",
)


_CHALF_COMPLEX_DTYPES = (
    utils.COMPLEX_DTYPES
    if utils.COMPLEX_DTYPES
    else ([torch.complex64] if utils.QUICK_MODE else [torch.complex32, torch.complex64])
)


def _chalf_reference(inp: torch.Tensor) -> torch.Tensor:
    if flag_gems.vendor_name == "ascend":
        return inp.cpu().chalf()
    return utils.to_reference(inp).chalf()


def _make_complex_input(real: torch.Tensor, imag: torch.Tensor, dtype: torch.dtype):
    if dtype == torch.complex32 and flag_gems.vendor_name == "ascend":
        return torch.complex(real.cpu(), imag.cpu()).to(dtype).to(flag_gems.device)
    return torch.complex(real, imag).to(dtype)


@pytest.mark.chalf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_chalf_real(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = _chalf_reference(res_inp)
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
@pytest.mark.parametrize("dtype", _CHALF_COMPLEX_DTYPES)
def test_chalf_complex(shape, dtype):
    if dtype == torch.complex32 and flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: torch.Tensor.to(complex32) aborts the process on this "
            "backend, so a complex32 input cannot be constructed"
        )

    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    res_inp = _make_complex_input(real, imag, dtype)

    ref_out = _chalf_reference(res_inp)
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

    ref_out = _chalf_reference(res_inp)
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

    ref_out = _chalf_reference(res_inp)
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

    ref_out = _chalf_reference(res_inp)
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
@pytest.mark.parametrize("dtype", _CHALF_COMPLEX_DTYPES)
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
    res_inp = _make_complex_input(real, imag, dtype)

    ref_out = _chalf_reference(res_inp)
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

    ref_out = _chalf_reference(res_inp)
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
    base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if memory_format == torch.channels_last and flag_gems.vendor_name == "ascend":
        res_inp = base.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        cpu_inp = base.cpu().contiguous(memory_format=memory_format)
        ref_out = cpu_inp.chalf()
    else:
        res_inp = base.contiguous(memory_format=memory_format)
        cpu_inp = res_inp.cpu()
        ref_out = _chalf_reference(res_inp)

    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )

    if flag_gems.vendor_name == "ascend":
        assert res_out.stride() == ref_out.stride()
        for req_mf in (
            torch.preserve_format,
            torch.contiguous_format,
            torch.channels_last,
        ):
            ref_mf = cpu_inp.chalf(memory_format=req_mf)
            res_mf = flag_gems.chalf(res_inp, memory_format=req_mf)
            assert res_mf.stride() == ref_mf.stride()
            utils.gems_assert_close(
                torch.view_as_real(res_mf),
                torch.view_as_real(ref_mf),
                torch.float16,
            )


_ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Extended chalf coverage verified for Ascend backend",
)


@pytest.mark.chalf
@_ASCEND_ONLY
@pytest.mark.parametrize("shape", [(17,), (32, 64), (3, 5, 7)])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64, torch.bool])
def test_chalf_int_and_bool(shape, dtype):
    if dtype == torch.bool:
        cpu_inp = torch.randint(0, 2, shape, dtype=torch.int8).to(torch.bool)
    elif dtype == torch.int16:
        cpu_inp = torch.randint(-32768, 32768, shape, dtype=torch.int32).to(torch.int16)
    else:
        cpu_inp = torch.randint(-70000, 70000, shape, dtype=dtype)
    res_inp = cpu_inp.to(flag_gems.device)

    ref_out = _chalf_reference(res_inp)
    res_out = flag_gems.chalf(res_inp)

    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@_ASCEND_ONLY
def test_chalf_int16_exhaustive():
    cpu_inp = torch.arange(-32768, 32768, dtype=torch.int16)
    res_inp = cpu_inp.to(flag_gems.device)
    ref_out = _chalf_reference(res_inp)
    res_out = flag_gems.chalf(res_inp)
    assert res_out.dtype == torch.complex32
    utils.gems_assert_equal(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
    )


@pytest.mark.chalf
@_ASCEND_ONLY
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_chalf_fp64_and_complex128(dtype):
    if not utils.fp64_is_supported and flag_gems.vendor_name != "ascend":
        pytest.skip("FP64 is not supported on this backend")
    shape = (33, 65)
    if dtype == torch.complex128:
        cpu_inp = torch.complex(
            torch.randn(shape, dtype=torch.float64),
            torch.randn(shape, dtype=torch.float64),
        )
    else:
        cpu_inp = torch.randn(shape, dtype=torch.float64) * 100.0
    res_inp = cpu_inp.to(flag_gems.device)
    ref_out = _chalf_reference(res_inp)
    res_out = flag_gems.chalf(res_inp)
    assert res_out.dtype == torch.complex32
    utils.gems_assert_close(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        torch.float16,
    )


@pytest.mark.chalf
@_ASCEND_ONLY
@pytest.mark.parametrize("fp8_name", ["float8_e4m3fn", "float8_e5m2"])
def test_chalf_fp8_exhaustive(fp8_name):
    dtype = getattr(torch, fp8_name, None)
    if dtype is None:
        pytest.skip(f"{fp8_name} not available in this torch build")
    if flag_gems.vendor_name != "ascend" and dtype not in utils.FP8_DTYPES:
        pytest.skip(f"{fp8_name} is not enabled on this backend")
    cpu_inp = torch.arange(256, dtype=torch.uint8).view(dtype)
    res_inp = cpu_inp.to(flag_gems.device)
    ref_out = _chalf_reference(res_inp)
    res_out = flag_gems.chalf(res_inp)
    assert res_out.dtype == torch.complex32
    utils.gems_assert_equal(
        torch.view_as_real(res_out),
        torch.view_as_real(ref_out),
        equal_nan=True,
    )


@pytest.mark.chalf
@_ASCEND_ONLY
def test_chalf_edge_layouts_and_log(caplog):
    cases = [
        torch.tensor(1.5, dtype=torch.float32, device=flag_gems.device),
        torch.empty((0,), dtype=torch.float16, device=flag_gems.device),
        torch.empty((2, 0, 3), dtype=torch.bfloat16, device=flag_gems.device),
        torch.randn((16, 20), dtype=torch.float32, device=flag_gems.device)[::2, ::3],
        torch.randn((1, 17), dtype=torch.float16, device=flag_gems.device).expand(
            5, 17
        ),
        torch.randn((4, 8, 6), dtype=torch.float32, device=flag_gems.device).transpose(
            0, 2
        ),
    ]
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.chalf)):
        for res_inp in cases:
            ref_out = _chalf_reference(res_inp)
            res_out = flag_gems.chalf(res_inp)
            assert res_out.dtype == torch.complex32
            assert res_out.shape == ref_out.shape
            if res_out.numel() > 0:
                utils.gems_assert_close(
                    torch.view_as_real(res_out),
                    torch.view_as_real(ref_out),
                    torch.float16,
                )
    assert f"{utils.gems_log_prefix(flag_gems.chalf)} CHALF" in caplog.text

    c64 = torch.complex(
        torch.randn((19,), dtype=torch.float32, device=flag_gems.device),
        torch.randn((19,), dtype=torch.float32, device=flag_gems.device),
    ).conj()
    res_c64 = flag_gems.chalf(c64)
    ref_c64 = _chalf_reference(c64)
    utils.gems_assert_close(
        torch.view_as_real(res_c64),
        torch.view_as_real(ref_c64),
        torch.float16,
    )

    if flag_gems.vendor_name == "ascend":
        c32_cpu = torch.complex(
            torch.randn((19,), dtype=torch.float32),
            torch.randn((19,), dtype=torch.float32),
        ).to(torch.complex32)
        c32_conj = c32_cpu.to(flag_gems.device).conj()
        res_c32 = flag_gems.chalf(c32_conj)
        ref_c32 = c32_cpu.conj().resolve_conj()
        utils.gems_assert_equal(
            torch.view_as_real(res_c32),
            torch.view_as_real(ref_c32),
            equal_nan=True,
        )
