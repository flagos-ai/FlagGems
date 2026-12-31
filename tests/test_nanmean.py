import logging
from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg
from .accuracy_utils import _SKIP_FP64

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [0]
    KEEPDIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, 1]
    KEEPDIM = [True, False]


@contextmanager
def _xfail_ascend_nanmean_ub_overflow(shape):
    if flag_gems.vendor_name != "ascend" or shape not in ((4096, 256), (200, 40999, 3)):
        yield
        return

    from triton.compiler import errors

    mlir_error = getattr(errors, "MLIRCompilationError", None)
    if mlir_error is None:
        yield
        return

    try:
        yield
    except mlir_error as exc:
        if type(exc) is mlir_error and any(
            '/flag_gems/ops/nanmean.py"' in line
            and "error: ub overflow, requires " in line
            for line in str(exc).splitlines()
        ):
            # https://github.com/flagos-ai/FlagGems/actions/runs/52506717965/job/162442645168
            pytest.xfail(f"Ascend nanmean reduction exceeds UB capacity for {shape}")
        raise


def _nan_input(shape, dtype, device, nan_ratio=0.3):
    x = torch.randn(shape, dtype=dtype, device=device) * 10
    mask = torch.rand(shape, device=device) < nan_ratio
    x[mask] = float("nan")
    return x


@pytest.mark.nanmean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nanmean(shape, dtype):
    inp = _nan_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    if (
        flag_gems.vendor_name == "mthreads"
        and ref_inp.device.type != "cpu"
        and dtype == torch.float16
        and shape == (200, 40999, 3)
    ):
        # At this size native MUSA FP16 overflows or rounds the sum/count
        # before division. Keep the original FP16 input and output.
        ref_out = torch.nanmean(ref_inp, dtype=torch.float32).to(dtype)
    else:
        ref_out = torch.nanmean(ref_inp)
    res_out = flag_gems.nanmean(inp)

    utils.gems_assert_close(
        res_out, ref_out, dtype, equal_nan=True, reduce_dim=inp.numel()
    )


@pytest.mark.nanmean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nanmean_dim(shape, dim, keepdim, dtype):
    inp = _nan_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.nanmean(ref_inp, dim=dim, keepdim=keepdim)
    with _xfail_ascend_nanmean_ub_overflow(shape):
        res_out = flag_gems.nanmean(inp, dim=dim, keepdim=keepdim)

    if isinstance(dim, int):
        dim = [dim]
    dim = [d % inp.ndim for d in dim]
    _dim = 1
    for d in dim:
        _dim *= shape[d]
    if dim == []:
        _dim = inp.numel()
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, reduce_dim=_dim)


@pytest.mark.nanmean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dim", [[0, 1]])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nanmean_multi_dim(shape, dim, keepdim, dtype):
    inp = _nan_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.nanmean(ref_inp, dim=dim, keepdim=keepdim)
    with _xfail_ascend_nanmean_ub_overflow(shape):
        res_out = flag_gems.nanmean(inp, dim=dim, keepdim=keepdim)

    _dim = 1
    for d in dim:
        _dim *= shape[d]
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, reduce_dim=_dim)


@pytest.mark.nanmean_out
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_nanmean_dim_out(shape, dim, keepdim, dtype):
    inp = _nan_input(shape, dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_shape = torch.nanmean(ref_inp, dim=dim, keepdim=keepdim).shape
    ref_result = torch.empty(ref_shape, dtype=dtype, device=ref_inp.device)
    torch.nanmean(ref_inp, dim=dim, keepdim=keepdim, out=ref_result)

    res_result = torch.empty(ref_shape, dtype=dtype, device=flag_gems.device)
    with _xfail_ascend_nanmean_ub_overflow(shape):
        returned = flag_gems.nanmean_out(inp, dim=dim, keepdim=keepdim, out=res_result)

    if isinstance(dim, int):
        dim = [dim]
    dim = [d % inp.ndim for d in dim]
    _dim = 1
    for d in dim:
        _dim *= shape[d]
    if dim == []:
        _dim = inp.numel()
    utils.gems_assert_close(
        res_result, ref_result, dtype, equal_nan=True, reduce_dim=_dim
    )
    assert returned is res_result


@pytest.mark.nanmean
def test_nanmean_edge():
    device = flag_gems.device

    # all NaN in a row -> result is NaN
    x = torch.full((5, 5), float("nan"), device=device)
    # torch_gcu segfaults inside aten::nanmean as soon as a reduction window is
    # entirely NaN, so the reference for that check is evaluated on the host for
    # enflame and stays on the device for every other vendor.
    res = flag_gems.nanmean(x, dim=1)
    if flag_gems.vendor_name == "enflame":
        torch.testing.assert_close(
            res.cpu(), torch.nanmean(x.cpu(), dim=1), equal_nan=True
        )
    else:
        ref_out = torch.nanmean(x, dim=1)
        torch.testing.assert_close(res, ref_out, equal_nan=True)

    # no NaN present -> equals mean
    x = torch.randn((4, 8), device=device)
    ref_inp = utils.to_reference(x, True)
    ref_out = torch.nanmean(ref_inp)
    res = flag_gems.nanmean(x)
    utils.gems_assert_close(res, ref_out, torch.float32, reduce_dim=x.numel())


@pytest.mark.nanmean
def test_nanmean_empty_and_dtype():
    if flag_gems.vendor_name == "ascend" and not utils.TO_CPU:
        pytest.skip("Ascend native nanmean does not support FP64 output")
    if flag_gems.vendor_name == "kunlunxin":
        # XPU reports support_fp64=False and silently downgrades a float64
        # device tensor to float32, so the requested FP64 output dtype cannot
        # be produced on the device (a CPU reference still is float64, so
        # this fails under --ref cpu as well).
        pytest.skip("Kunlunxin XPU does not support FP64 output")
    inp = torch.empty((2, 0, 3), device=flag_gems.device)
    result = flag_gems.nanmean(inp, dim=1, keepdim=True, dtype=torch.float64)
    assert result.device == inp.device
    use_cpu_reference = flag_gems.vendor_name == "mthreads"
    ref_inp = inp.cpu() if use_cpu_reference else utils.to_reference(inp)
    reference = torch.nanmean(ref_inp, dim=1, keepdim=True, dtype=torch.float64)
    assert result.dtype == reference.dtype == torch.float64
    assert result.shape == reference.shape
    torch.testing.assert_close(
        result.cpu() if use_cpu_reference else result.cpu(),
        reference.cpu(),
        equal_nan=True,
    )


@pytest.mark.nanmean
@pytest.mark.parametrize(
    "shape,dim,keepdim",
    [
        ((0, 3), 1, False),
        ((2, 0, 3), 0, False),
        ((2, 0, 3), (0, 2), True),
    ],
)
def test_nanmean_zero_sized_free_dimensions(shape, dim, keepdim):
    inp = torch.empty(shape, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    reference = torch.nanmean(ref_inp, dim=dim, keepdim=keepdim)
    result = flag_gems.nanmean(inp, dim=dim, keepdim=keepdim)

    assert result.shape == reference.shape
    utils.gems_assert_equal(result, reference, equal_nan=True)


@pytest.mark.nanmean
@pytest.mark.parametrize(
    "dtype", [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
)
@pytest.mark.skipif(
    utils.TO_CPU or flag_gems.vendor_name in ("ascend", "enflame"),
    reason="CPU/Ascend/Enflame native nanmean does not support complex output dtypes",
)
def test_nanmean_real_input_complex_output(dtype):
    if dtype == torch.complex128 and not utils.fp64_is_supported:
        pytest.skip("FP64 is not supported")
    inp = _nan_input((7, 11), torch.float32, flag_gems.device)
    use_cpu_reference = flag_gems.vendor_name in ("kunlunxin", "mthreads")
    if use_cpu_reference:
        real = inp.cpu()
        sum_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        total = torch.nansum(real, dim=1, dtype=sum_dtype).to(dtype)
        reference = total / (~real.isnan()).sum(dim=1)
    else:
        reference = torch.nanmean(inp.clone(), dim=1, dtype=dtype)

    result = flag_gems.nanmean(inp, dim=1, dtype=dtype)

    assert result.dtype == dtype
    if use_cpu_reference:
        assert result.device == inp.device
        result = result.cpu()
    torch.testing.assert_close(result, reference, equal_nan=True)


@pytest.mark.nanmean
@pytest.mark.parametrize(
    "input_dtype,output_dtype",
    [
        (torch.float64, torch.float32),
        (torch.float64, torch.float16),
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_nanmean_dtype_downcast(input_dtype, output_dtype):
    if input_dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("FP64 is not supported")
    inp = _nan_input((129, 257), input_dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)
    reference = torch.nanmean(ref_inp, dim=1, dtype=output_dtype)

    result = flag_gems.nanmean(inp, dim=1, dtype=output_dtype)

    assert result.dtype == output_dtype
    utils.gems_assert_close(
        result, reference, output_dtype, equal_nan=True, reduce_dim=257
    )


@pytest.mark.nanmean
def test_nanmean_invalid_dims():
    inp = torch.randn((2, 3), device=flag_gems.device)
    with pytest.raises(RuntimeError, match="appears multiple times"):
        flag_gems.nanmean(inp, dim=(0, -2))
    with pytest.raises((IndexError, RuntimeError), match="Dimension out of range"):
        flag_gems.nanmean(inp, dim=2)


@pytest.mark.nanmean_out
def test_nanmean_out_resizes_and_returns_out():
    inp = _nan_input((4, 8), torch.float32, flag_gems.device)
    # XPU eager keeps fp32 terms for an fp16 out. Use the CPU out= overload
    # to check the generic kernel's per-term rounding and the actual resize.
    ref_inp = (
        inp.cpu() if flag_gems.vendor_name == "kunlunxin" else utils.to_reference(inp)
    )
    out = torch.empty((0,), dtype=torch.float16, device=flag_gems.device)
    ref_out = torch.empty((0,), dtype=torch.float16, device=ref_inp.device)
    reference = torch.nanmean(ref_inp, dim=1, out=ref_out)
    returned = flag_gems.nanmean_out(inp, dim=1, out=out)
    assert returned is out
    assert reference is ref_out
    assert out.shape == ref_out.shape == (4,)
    utils.gems_assert_close(out, reference, torch.float16, equal_nan=True, reduce_dim=8)


@pytest.mark.nanmean_out
@pytest.mark.parametrize(
    "input_dtype,output_dtype",
    [
        (torch.float64, torch.float32),
        (torch.float64, torch.float16),
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_nanmean_out_dtype_downcast(input_dtype, output_dtype):
    if input_dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("FP64 is not supported")
    inp = _nan_input((65, 129), input_dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp)
    out_storage = torch.empty((65, 2), dtype=output_dtype, device=flag_gems.device)
    out = out_storage[:, 0]
    ref_storage = torch.empty((65, 2), dtype=output_dtype, device=ref_inp.device)
    ref_out = ref_storage[:, 0]
    reference = torch.nanmean(ref_inp, dim=1, out=ref_out)

    result = flag_gems.nanmean_out(inp, dim=1, out=out)

    assert result is out
    assert reference is ref_out
    assert result.dtype == output_dtype
    assert result.stride() == ref_out.stride()
    utils.gems_assert_close(
        result, reference, output_dtype, equal_nan=True, reduce_dim=129
    )


@pytest.mark.nanmean_out
def test_nanmean_out_rejects_explicit_dtype_mismatch():
    inp = torch.randn((4, 8), device=flag_gems.device)
    out = torch.empty((4,), dtype=torch.float16, device=flag_gems.device)
    if flag_gems.vendor_name != "kunlunxin":
        # The XPU eager op accepts the mismatched dtype/out pair instead of
        # raising, so only the gems wrapper is checked there.
        with pytest.raises(RuntimeError):
            torch.nanmean(inp, dim=1, dtype=torch.float32, out=out)
    with pytest.raises(RuntimeError):
        flag_gems.nanmean_out(inp, dim=1, dtype=torch.float32, out=out)


@pytest.mark.nanmean_out
def test_nanmean_out_rejects_device_mismatch():
    inp = torch.randn((4, 8), device=flag_gems.device)
    out = torch.empty((4,), device="cpu")
    with pytest.raises(RuntimeError):
        torch.nanmean(inp, dim=1, out=out)
    with pytest.raises(RuntimeError):
        flag_gems.nanmean_out(inp, dim=1, out=out)


@pytest.mark.nanmean
@pytest.mark.skipif(
    utils.TO_CPU or flag_gems.vendor_name in ("ascend", "enflame"),
    reason="CPU/Ascend/Enflame native nanmean does not support complex inputs",
)
def test_nanmean_complex_input():
    inp = torch.tensor(
        [complex(float("nan"), 1), complex(2, float("nan")), 3 + 4j],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    result = flag_gems.nanmean(inp)
    if flag_gems.vendor_name in ("kunlunxin", "mthreads"):
        # Neither backend's eager op has a complex kernel, and only 3+4j has no
        # NaN component in this fixture.
        reference = torch.tensor(3 + 4j, dtype=inp.dtype, device="cpu")
        assert result.device == inp.device
        result = result.cpu()
    else:
        reference = torch.nanmean(inp)
    torch.testing.assert_close(result, reference, equal_nan=True)


@pytest.mark.nanmean
def test_nanmean_complex_and_autograd():
    grad_inp = torch.tensor(
        [1.0, float("nan"), 3.0], device=flag_gems.device, requires_grad=True
    )
    result = flag_gems.nanmean(grad_inp)
    result.backward()
    torch.testing.assert_close(
        grad_inp.grad, torch.tensor([0.5, 0.0, 0.5], device=flag_gems.device)
    )


@pytest.mark.nanmean
@pytest.mark.parametrize("keepdim", [False, True])
def test_nanmean_backward_all_nan_slice(keepdim):
    inp = torch.tensor(
        [[float("nan"), float("nan")], [1.0, float("nan")]],
        device=flag_gems.device,
        requires_grad=True,
    )
    reference_input = utils.to_reference(inp.detach(), True).requires_grad_(True)
    result = flag_gems.nanmean(inp, dim=1, keepdim=keepdim)
    reference = torch.nanmean(reference_input, dim=1, keepdim=keepdim)
    result.backward(torch.ones_like(result))
    reference.backward(torch.ones_like(reference))
    utils.gems_assert_close(inp.grad, reference_input.grad, inp.dtype, equal_nan=True)


@pytest.mark.nanmean_out
def test_nanmean_out_rejects_autograd():
    inp = torch.randn(3, 4, device=flag_gems.device, requires_grad=True)
    reference_input = utils.to_reference(inp.detach(), True).requires_grad_(True)
    with pytest.raises(RuntimeError):
        torch.nanmean(
            reference_input, dim=1, out=torch.empty(3, device=reference_input.device)
        )
    with pytest.raises(RuntimeError):
        flag_gems.nanmean_out(inp, dim=1, out=torch.empty(3, device=inp.device))


@pytest.mark.nanmean
@pytest.mark.skipif(
    cfg.TO_CPU or flag_gems.vendor_name == "ascend",
    reason="CPU/Ascend native nanmean does not support complex inputs",
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_nanmean_complex_input_real_dtype(dtype):
    inp = torch.tensor(
        [2 + complex(0, float("nan")), 3 + 4j, complex(float("nan"), 1)],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    use_cpu_reference = flag_gems.vendor_name in ("kunlunxin", "mthreads")
    if use_cpu_reference:
        # ATen counts non-NaN complex samples, independently of the sum dtype.
        source = inp.cpu()
        reference = torch.nansum(source.real, dtype=dtype) / (~source.isnan()).sum()
    else:
        reference = torch.nanmean(utils.to_reference(inp), dtype=dtype)
    result = flag_gems.nanmean(inp, dtype=dtype)
    if use_cpu_reference:
        assert result.device == inp.device
        result = result.cpu()
    utils.gems_assert_close(result, reference, dtype, equal_nan=True)


@pytest.mark.nanmean
@pytest.mark.parametrize("keepdim", [False, True])
def test_nanmean_backward_dim(keepdim):
    inp = _nan_input((5, 7), torch.float32, flag_gems.device).requires_grad_(True)
    ref_inp = utils.to_reference(inp.detach(), True).requires_grad_(True)
    reference = torch.nanmean(ref_inp, dim=1, keepdim=keepdim)
    result = flag_gems.nanmean(inp, dim=1, keepdim=keepdim)
    grad = torch.randn_like(result)

    result.backward(grad)
    reference.backward(utils.to_reference(grad))

    utils.gems_assert_close(result, reference, torch.float32, equal_nan=True)
    # A randomly all-NaN slice has undefined (NaN) gradients on both sides.
    utils.gems_assert_close(inp.grad, ref_inp.grad, torch.float32, equal_nan=True)


if flag_gems.vendor_name == "kunlunxin":

    @pytest.mark.nanmean
    @pytest.mark.nanmean_out
    @pytest.mark.parametrize("dim", [(), []])
    @pytest.mark.parametrize("keepdim", [False, True])
    def test_nanmean_complex_empty_dims(dim, keepdim):
        source = torch.tensor(
            [[complex(float("nan"), 1), 3 + 4j], [complex(2, float("nan")), 5 + 8j]],
            dtype=torch.complex64,
            device="cpu",
        )
        valid = ~source.isnan()
        reference = source[valid].mean()
        if keepdim:
            reference = reference.reshape(1, 1)
        inp = source.to(flag_gems.device)
        result = flag_gems.nanmean(inp, dim=dim, keepdim=keepdim)
        out = torch.empty(0, dtype=inp.dtype, device=inp.device)
        returned = flag_gems.nanmean_out(inp, dim=dim, keepdim=keepdim, out=out)
        assert returned is out
        assert result.shape == out.shape == reference.shape
        torch.testing.assert_close(result.cpu(), reference)
        torch.testing.assert_close(out.cpu(), reference)

    @pytest.mark.nanmean
    @pytest.mark.nanmean_out
    def test_nanmean_dispatch(tmp_path):
        inp = torch.tensor([[1.0, float("nan"), 3.0]], device=flag_gems.device)
        out = torch.empty(1, device=inp.device)
        log_path = tmp_path / "nanmean-dispatch.log"
        library = torch.library.Library("aten", "IMPL")
        previous_registrar = flag_gems.current_work_registrar
        logger = logging.getLogger("flag_gems")
        previous_level = logger.level
        try:
            flag_gems.only_enable(
                lib=library,
                include=["nanmean", "nanmean_out"],
                registrar=flag_gems.GeneralOpRegistrar,
                record=True,
                path=log_path,
            )
            result = torch.nanmean(inp, dim=1)
            returned = torch.nanmean(inp, dim=1, out=out)
        finally:
            if hasattr(library, "_destroy"):
                library._destroy()
            flag_gems.current_work_registrar = previous_registrar
            flag_gems.teardown_flaggems_logging()
            logger.setLevel(previous_level)
        assert returned is out
        torch.testing.assert_close(result, out)
        log = log_path.read_text()
        assert "flag_gems.ops.nanmean.nanmean: GEMS_KUNLUNXIN NANMEAN" in log
        assert "flag_gems.ops.nanmean.nanmean_out: GEMS_KUNLUNXIN NANMEAN_OUT" in log
