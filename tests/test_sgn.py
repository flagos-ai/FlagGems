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

import warnings

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

REAL_DTYPES = (
    utils.ALL_FLOAT_DTYPES + utils.BYTE_DTYPES + utils.ALL_INT_DTYPES + utils.BOOL_TYPES
)
COMPLEX_SHAPES = [(17,), (7, 11), (3, 5, 7)]
COMPLEX_DTYPES = list(utils.COMPLEX_DTYPES)
if flag_gems.vendor_name == "ascend":
    COMPLEX_DTYPES.extend(
        dtype
        for dtype in (torch.complex32, torch.complex64)
        if dtype not in COMPLEX_DTYPES
    )
SGN_CASES = [
    (dtype, shape) for dtype in REAL_DTYPES for shape in utils.POINTWISE_SHAPES
] + [(dtype, shape) for dtype in COMPLEX_DTYPES for shape in COMPLEX_SHAPES]


def _make_input(shape, dtype):
    if flag_gems.vendor_name == "ascend" and dtype.is_complex:
        # NPU normal_ rejects complex storage. Round before transfer.
        return torch.randn(shape, dtype=torch.complex128).to(dtype).to(flag_gems.device)
    if dtype == torch.bool:
        return torch.randint(
            0, 2, shape, dtype=torch.int32, device=flag_gems.device
        ).bool()
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            return torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
        return torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    if dtype in utils.ALL_INT_DTYPES:
        return torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    if dtype == torch.complex32:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="ComplexHalf support is experimental.*",
                category=UserWarning,
            )
            return utils.randn(shape, dtype=dtype, device=flag_gems.device)
    return utils.randn(shape, dtype=dtype, device=flag_gems.device)


_DEVICE_REF_UNSUPPORTED = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.complex32,
    torch.complex64,
)


def _to_reference(inp):
    if flag_gems.vendor_name == "ascend":
        # Use high precision for complex references. aclnnSign rejects small integers.
        if inp.is_complex():
            components = utils.to_reference(torch.view_as_real(inp).cpu())
            return torch.view_as_complex(components).to(torch.complex128)
        if inp.dtype in _DEVICE_REF_UNSUPPORTED:
            return utils.to_reference(inp.cpu())
    if flag_gems.vendor_name == "kunlunxin" and inp.dtype in _DEVICE_REF_UNSUPPORTED:
        return utils.to_reference(inp.cpu(), upcast=inp.is_complex())
    return utils.to_reference(inp, upcast=inp.is_complex())


def _assert_sgn_equal(result, reference, dtype):
    if flag_gems.vendor_name == "kunlunxin" and reference.device.type == "cpu":
        result = result.cpu()
    if dtype.is_complex:
        utils.gems_assert_close(result, reference, dtype, equal_nan=True)
    else:
        utils.gems_assert_equal(result, reference, equal_nan=True)


def _assert_matches_torch(inp, out=None):
    ref_inp = _to_reference(inp)
    if out is None:
        ref_out = torch.sgn(ref_inp)
        result = flag_gems.sgn(inp)
    else:
        ref_out = torch.empty_like(ref_inp)
        torch.sgn(ref_inp, out=ref_out)
        result = flag_gems.sgn_out(inp, out=out)
        assert result is out

    _assert_sgn_equal(result, ref_out, inp.dtype)


@pytest.mark.sgn
@pytest.mark.parametrize("dtype,shape", SGN_CASES)
def test_sgn(dtype, shape):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, dtype)
    _assert_matches_torch(inp)


@pytest.mark.sgn_out
@pytest.mark.parametrize("dtype,shape", SGN_CASES)
def test_sgn_out(dtype, shape):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, dtype)
    out = torch.empty_like(inp)
    _assert_matches_torch(inp, out)


@pytest.mark.sgn_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sgn_(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side Tensor.sgn_ reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sgn_()
    res_out = flag_gems.sgn_(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sgn_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_sgn__low_precision(shape, dtype):
    # Native sgn_ is implemented for int8/uint8; sgn of an integer is the
    # same as its sign. uint8 inputs stay non-negative.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side Tensor.sgn_ reference aborts on int8/uint8; "
            "the FlagGems kernel is correct under the CPU reference"
        )
    if dtype == torch.uint8:
        inp = torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _to_reference(inp.clone())

    ref_out = ref_inp.sgn_()
    res_out = flag_gems.sgn_(inp)
    utils.gems_assert_equal(res_out, ref_out)
    assert res_out is inp


def _fp8_inputs(shape, dtype):
    samples = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).clamp(
        -3, 3
    )
    if flag_gems.vendor_name == "ascend":
        # 910B supports FP8 storage, but its Copy cannot cast FP32 to FP8.
        # Quantize the same samples on CPU, and transfer the exact bytes.
        quantized = samples.cpu().to(dtype)
        encoded = quantized.view(torch.uint8)
        inp = encoded.to(samples.device).view(dtype)
        utils.gems_assert_equal(inp.view(torch.uint8).cpu(), encoded)
        return inp, utils.to_reference(quantized.float())
    inp = samples.to(dtype)
    return inp, utils.to_reference(inp.float())


def _assert_fp8(result, ref):
    if flag_gems.vendor_name == "ascend":
        actual = result.view(torch.uint8).cpu()
        utils.gems_assert_equal(actual, ref.view(torch.uint8))
        result = actual.view(result.dtype)
    utils.gems_assert_equal(result.float(), ref.float())


@pytest.mark.sgn_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn__fp8(shape, dtype):
    # Native CUDA sgn_ is not implemented for fp8 (sign_cuda rejects it);
    # FlagGems keeps the in-place fp8 path working, so the reference runs
    # through float32 and quantizes to the self dtype.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side Tensor.sgn_ reference returns wrong values "
            "on the float32 relay; the FlagGems kernel is correct under the CPU "
            "reference"
        )
    inp, ref = _fp8_inputs(shape, dtype)
    ref_inp = ref.clone()
    ref_out = ref_inp.sgn_().to(dtype)

    res_out = flag_gems.sgn_(inp)

    assert res_out.dtype == dtype
    assert res_out is inp
    _assert_fp8(res_out, ref_out)


@pytest.mark.sgn
def test_sgn_special_values():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = torch.tensor(
        [float("-inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _assert_matches_torch(inp)


@pytest.mark.sgn
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn_fp8(shape, dtype):
    # Native CUDA sgn is not implemented for fp8 (sign_cuda rejects it);
    # FlagGems computes the sign in float32 and stores back to fp8, so the
    # reference runs through float32 and quantizes to the fp8 dtype.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference returns wrong values on "
            "the float32 relay; the FlagGems kernel is correct under the CPU "
            "reference"
        )
    inp, ref = _fp8_inputs(shape, dtype)
    ref_out = torch.sgn(ref).to(dtype)
    res_out = flag_gems.sgn(inp)

    assert res_out.dtype == dtype
    _assert_fp8(res_out, ref_out)


@pytest.mark.sgn_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn_out_fp8(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference returns wrong values on "
            "the float32 relay; the FlagGems kernel is correct under the CPU "
            "reference"
        )
    inp, ref = _fp8_inputs(shape, dtype)
    out = torch.empty_like(inp)
    ref_out = torch.sgn(ref).to(dtype)
    flag_gems.sgn_out(inp, out=out)

    assert out.dtype == dtype
    _assert_fp8(out, ref_out)


@pytest.mark.sgn
def test_sgn_complex_extreme_values():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = torch.tensor(
        [0j, 3 + 4j, -5 + 12j, 1e20 + 1e20j, 1e-20 - 1e-20j],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    _assert_matches_torch(inp)


@pytest.mark.sgn
def test_sgn_complex_nonfinite_values():
    inp = torch.tensor(
        [
            complex(float("nan"), 1.0),
            complex(float("inf"), 1.0),
            complex(1.0, float("inf")),
            complex(float("nan"), float("nan")),
        ],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    res_out = flag_gems.sgn(inp)

    if flag_gems.vendor_name == "kunlunxin":
        # Kunlunxin has no device-side reference for complex64, so the
        # reference comes from the host; its kernel matches host torch.sgn
        # on non-finite inputs.
        ref_out = torch.sgn(_to_reference(inp))
        res_real = torch.view_as_real(res_out.to(ref_out.device))
        ref_real = torch.view_as_real(ref_out).to(dtype=res_real.dtype)
        utils.gems_assert_equal(torch.isnan(res_real), torch.isnan(ref_real))
        utils.gems_assert_equal(res_real, ref_real, equal_nan=True)
    else:
        # CPU and accelerator torch disagree on non-finite complex division
        # semantics, e.g. (inf + 1j) -> (nan, 0). Pin the expected values to
        # the accelerator semantics the kernel implements.
        expected = torch.tensor(
            [
                complex(float("nan"), float("nan")),
                complex(float("nan"), 0.0),
                complex(0.0, float("nan")),
                complex(float("nan"), float("nan")),
            ],
            dtype=torch.complex64,
        )
        res_real = torch.view_as_real(res_out.cpu())
        expected_real = torch.view_as_real(expected)
        utils.gems_assert_equal(torch.isnan(res_real), torch.isnan(expected_real))
        utils.gems_assert_equal(res_real, expected_real, equal_nan=True)


@pytest.mark.sgn
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sgn_noncontiguous(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((7, 11), dtype).transpose(0, 1)
    _assert_matches_torch(inp)


@pytest.mark.sgn_out
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sgn_out_noncontiguous(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((11, 7), dtype)
    out = torch.empty((7, 11), dtype=dtype, device=flag_gems.device).transpose(0, 1)
    _assert_matches_torch(inp, out)


@pytest.mark.sgn_out
@pytest.mark.parametrize("shape", [(), (3, 0), (4099,), (4097, 4097)])
def test_sgn_out_extents(shape, caplog):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, torch.float32)
    out = torch.full_like(inp, 3)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sgn_out)):
        _assert_matches_torch(inp, out)
    assert f"{utils.gems_log_prefix(flag_gems.sgn_out)} SGN_OUT" in caplog.text


@pytest.mark.sgn_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sgn_out_alias(dtype):
    tiny = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    values = [-float("inf"), -1, -tiny, -0.0, 0.0, tiny, 1, float("inf"), float("nan")]
    host = torch.tensor(values, dtype=dtype).repeat(37)
    inp = host.to(flag_gems.device)
    expected = torch.sgn(host)
    version = inp._version
    assert flag_gems.sgn_out(inp, out=inp) is inp
    if flag_gems.vendor_name == "ascend":
        assert inp._version == version + 1
    utils.gems_assert_equal(inp, expected)
    utils.gems_assert_equal(torch.signbit(inp.cpu()), torch.signbit(expected))


@pytest.mark.sgn_out
@pytest.mark.parametrize("layout", ["padded", "strided", "transposed"])
@pytest.mark.parametrize("rows,cols", [(63, 67), (129, 251), (135, 257)])
def test_sgn_out_storage(layout, rows, cols):
    source = torch.randn(rows, cols * 3 + 2)
    step = 3 if layout == "strided" else 1
    inp = source.to(flag_gems.device)[:, 1 : 1 + step * cols : step]
    shape = (cols, rows) if layout == "transposed" else (rows, cols)
    step_out = 2 if layout == "strided" else 1
    backing = torch.full((shape[0] + 2, step_out * shape[1] + 9), 7.0)
    expected = backing.clone()
    storage = backing.to(flag_gems.device)

    def view(buf):
        part = buf[1:-1, 2 : 2 + step_out * shape[1] : step_out]
        return part.t() if layout == "transposed" else part

    out = view(storage)
    stride = out.stride()
    torch.sgn(source[:, 1 : 1 + step * cols : step], out=view(expected))
    assert flag_gems.sgn_out(inp, out=out) is out
    assert out.stride() == stride
    utils.gems_assert_equal(storage, expected)


@pytest.mark.sgn_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "rows,cols", [(31, 37), (33, 33), (63, 67), (65, 63), (65, 73), (63, 2049)]
)
def test_sgn_out_packed_transpose(dtype, rows, cols):
    # A masked store on the final short tile must not touch the next row.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((rows, cols), dtype)
    ref = torch.sgn(_to_reference(inp))
    storage = torch.full((cols + 2, rows), 7, dtype=dtype, device=inp.device)
    out = storage[1:-1].t()
    assert flag_gems.sgn_out(inp, out=out) is out
    utils.gems_assert_equal(out, ref)
    for guard in (storage[0], storage[-1]):
        utils.gems_assert_equal(guard, torch.full_like(utils.to_reference(guard), 7))


@pytest.mark.sgn_out
@pytest.mark.parametrize("expanded", [True, False])
def test_sgn_out_overlap(expanded):
    def operands(buf):
        return buf[:-1], buf[:1].expand_as(buf[:-1]) if expanded else buf[1:]

    host = torch.arange(18, dtype=torch.float32)
    ref, dest = operands(host)
    with pytest.raises(RuntimeError, match="memory location"):
        torch.sgn(ref, out=dest)
    inp, out = operands(host.to(flag_gems.device))
    with pytest.raises(RuntimeError, match="memory location"):
        flag_gems.sgn_out(inp, out=out)


@pytest.mark.sgn_out
@pytest.mark.parametrize("offset", [0, 1, 33])
def test_sgn_out_resize_shared_storage(offset):
    host = torch.arange(66, dtype=torch.float32) - 16
    storage = host.to(flag_gems.device)
    out = storage[offset:offset]
    # The resized destination may cover unread input. Use a snapshot for
    # the reference instead of racing overlapping reads and writes.
    expected = host.clone()
    torch.sgn(host[:33], out=expected[offset : offset + 33])
    version = out._version
    assert flag_gems.sgn_out(storage[:33], out=out) is out
    assert out.shape == (33,) and out.storage_offset() == offset
    assert out._version == version + 1
    utils.gems_assert_equal(storage, expected)


@pytest.mark.sgn_out
@pytest.mark.parametrize("shape", [(1,), (4, 8)])
def test_sgn_out_rejects_overlap_before_resize(shape):
    host = torch.arange(33, dtype=torch.float32)
    for storage in (host, host.to(flag_gems.device)):
        out = storage[1:2] if shape == (1,) else storage[1:].view(shape)
        version = out._version
        op = torch.sgn if storage.device.type == "cpu" else flag_gems.sgn_out
        with pytest.raises(RuntimeError, match="memory location"):
            op(storage[:-1], out=out)
        assert out.shape == shape and out._version == version
        utils.gems_assert_equal(storage, host)


@pytest.mark.sgn_out
@pytest.mark.parametrize("length", [0, 1, 32])
@pytest.mark.parametrize("shared", [False, True])
def test_sgn_out_expanded_before_resize(length, shared):
    reference = torch.arange(34, dtype=torch.float32)
    for device in ("cpu", flag_gems.device):
        source = reference.clone().to(device)
        target = source if shared else source.clone()
        out = target[1:2].expand(2)
        version = out._version
        op = torch.sgn if device == "cpu" else flag_gems.sgn_out
        with pytest.raises(RuntimeError, match="memory location"):
            op(source[:length], out=out)
        assert out.shape == (2,) and out.stride() == (0,)
        assert out.storage_offset() == 1 and out._version == version
        utils.gems_assert_equal(source, reference)
        utils.gems_assert_equal(target, reference)


@pytest.mark.sgn_out
def test_sgn_out_resizes_empty_tensor():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((3, 5), torch.float32)
    out = torch.empty(0, dtype=inp.dtype, device=flag_gems.device)

    _assert_matches_torch(inp, out)
    assert out.shape == inp.shape


@pytest.mark.sgn_out
def test_sgn_out_rejects_mismatched_dtype():
    inp = _make_input((3, 5), torch.float32)
    out = torch.empty_like(inp, dtype=torch.int32)

    with pytest.raises(RuntimeError):
        torch.sgn(utils.to_reference(inp), out=utils.to_reference(out))
    with pytest.raises(RuntimeError):
        flag_gems.sgn_out(inp, out=out)


@pytest.mark.sgn
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sgn_empty(dtype):
    inp = torch.empty((0, 3), dtype=dtype, device=flag_gems.device)
    _assert_matches_torch(inp)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sgn_backward_real(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.sgn(ref_inp)
    res_out = flag_gems.sgn(res_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.sgn_backward(inp, grad, flag_gems.sgn(inp))

    atol = 1e-3 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)
    utils.gems_assert_close(direct_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("shape", COMPLEX_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_sgn_backward_complex(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, dtype)
    grad = _make_input(shape, dtype)
    ref_inp = _to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.sgn(ref_inp)
    res_out = flag_gems.sgn(res_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.sgn_backward(inp, grad, flag_gems.sgn(inp))

    atol = 1e-2 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)
    utils.gems_assert_close(direct_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "nvidia"),
    reason="Complex-half unit recomputation on Ascend and NVIDIA",
)
def test_sgn_backward_complex_half_cancellation():
    # A radial gradient should vanish. Rounding the unit vector to complex
    # half before squaring it leaves a residual amplified by 1 / abs(x).
    dtype = torch.complex32
    values = torch.tensor([1 + 1j, 1 - 1j, -1 + 1j, 0j], dtype=torch.complex64)
    inp = (values / 64).to(dtype).to(flag_gems.device).requires_grad_()
    grad = torch.tensor([1 + 1j, 1 - 1j, -1 + 1.001j, 1j], dtype=dtype).to(inp.device)
    ref = _to_reference(inp.detach()).requires_grad_()
    (expected,) = torch.autograd.grad(torch.sgn(ref), ref, _to_reference(grad))

    result = flag_gems.sgn(inp)
    (actual,) = torch.autograd.grad(result, inp, grad)
    direct = flag_gems.sgn_backward(inp.detach(), grad, result.detach())
    utils.gems_assert_close(actual, expected, dtype, atol=1e-3)
    utils.gems_assert_close(direct, expected, dtype, atol=1e-3)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + COMPLEX_DTYPES)
def test_sgn_backward_registered_dispatch(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = _make_input((7, 11), dtype).requires_grad_()
    grad = _make_input((7, 11), dtype)
    ref_inp = _to_reference(inp.detach()).requires_grad_()
    ref_out = torch.sgn(ref_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _to_reference(grad))

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["sgn"])
        out = torch.sgn(inp)
        assert "SgnAutogradFunction" in type(out.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(out, inp, grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    atol = 1e-2 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + COMPLEX_DTYPES)
def test_sgn_backward_noncontiguous(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = _make_input((5, 7), dtype).t()
    grad = _make_input((5, 7), dtype).t()
    ref_inp = _to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.sgn(ref_inp)
    res_out = flag_gems.sgn(res_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)

    atol = 1e-2 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn
@pytest.mark.sgn_backward
def test_sgn_large_complex_gradient():
    # A single tile per program used to exceed the Ascend launch limit.
    # Repeat a short reference so the high-precision graph stays small.
    repeats = (1 << 22) + 1 if flag_gems.vendor_name == "ascend" else 8193
    dtype = torch.complex64
    values = torch.tensor([0j, 3 + 4j, -5 + 12j, 1 - 1j], dtype=dtype)
    grad = torch.tensor([1j, -2 + 1j, 2 - 3j, 4j], dtype=dtype)
    ref = utils.to_reference(values).to(torch.complex128).requires_grad_()
    unit = torch.sgn(ref)
    (expected,) = torch.autograd.grad(unit, ref, grad.to(ref.dtype))

    x = values.repeat(repeats).to(flag_gems.device).requires_grad_()
    version = x._version
    y = flag_gems.sgn(x)
    assert y.data_ptr() != x.data_ptr() and y._version == 0
    (dx,) = torch.autograd.grad(y, x, grad.repeat(repeats).to(x.device))
    assert x._version == version
    utils.gems_assert_close(y.detach().cpu(), unit.detach().repeat(repeats), dtype)
    utils.gems_assert_close(dx.cpu(), expected.repeat(repeats), dtype)


@pytest.mark.sgn_backward
def test_sgn_backward_zero_complex():
    inp = torch.zeros((17,), dtype=torch.complex64, device=flag_gems.device)
    grad = _make_input((17,), torch.complex64)
    result = flag_gems.sgn(inp)
    res_grad = flag_gems.sgn_backward(inp, grad, result)
    expected = torch.zeros_like(utils.to_reference(inp).cpu())
    utils.gems_assert_equal(res_grad, expected)


@pytest.mark.sgn_backward
def test_sgn_backward_single_kernel(tmp_path):
    from torch.profiler import ProfilerActivity, profile

    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU profiler reports topsModuleLaunchKernelEx with zero "
            "device_time_total and no per-kernel rows, so the launch count "
            "cannot be observed"
        )

    inp = _make_input((64, 96), torch.complex64).requires_grad_()
    grad = _make_input((64, 96), torch.complex64)
    out = flag_gems.sgn(inp)

    if flag_gems.vendor_name == "ascend":
        import os
        import sqlite3
        import subprocess
        import sysconfig
        from contextlib import closing
        from pathlib import Path

        from torch_npu import profiler

        # Capture one step without running torch_npu's timeline parsers.
        torch.npu.synchronize()
        with profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(
                str(tmp_path), analyse_flag=False
            ),
            experimental_config=profiler._ExperimentalConfig(
                export_type=profiler.ExportType.Db
            ),
        ) as prof:
            prof.step()  # End warmup before the only backward call.
            torch.autograd.grad(out, inp, grad)
            torch.npu.synchronize()
            prof.step()

        # Export the CANN device database directly. A failed host timeline
        # analysis can otherwise prevent the merged PyTorch DB from appearing.
        captures = list(tmp_path.rglob("PROF_*"))
        assert len(captures) == 1, captures
        capture = captures[0]
        # CANN 9.1.1 links msprof_analysis against the unversioned SQLite
        # name, which runtime-only images omit. Scope the alias to this export.
        env = os.environ.copy()
        multiarch = sysconfig.get_config_var("MULTIARCH") or ""
        for libdir in (Path("/usr/lib") / multiarch, Path("/usr/lib64")):
            runtime = libdir / "libsqlite3.so.0"
            if runtime.is_file() and not (libdir / "libsqlite3.so").exists():
                (tmp_path / "libsqlite3.so").symlink_to(runtime)
                search = env.get("LD_LIBRARY_PATH")
                env["LD_LIBRARY_PATH"] = (
                    f"{search}{os.pathsep}{tmp_path}" if search else str(tmp_path)
                )
                break
        subprocess.run(
            ["msprof", "--export=on", "--type=db", f"--output={capture}"],
            check=True,
            env=env,
        )
        databases = list(capture.glob("msprof_*.db"))
        assert len(databases) == 1, databases
        # Keep every TASK row, including copies without compute metadata.
        with closing(
            sqlite3.connect(databases[0].as_uri() + "?mode=ro", uri=True)
        ) as db:
            tasks = db.execute("""
                SELECT kind.value, name.value, t.endNs - t.startNs
                FROM TASK AS t
                LEFT JOIN STRING_IDS AS kind ON kind.id = t.taskType
                LEFT JOIN COMPUTE_TASK_INFO AS c ON c.globalTaskId = t.globalTaskId
                LEFT JOIN STRING_IDS AS name ON name.id = c.name
                """).fetchall()
        assert len(tasks) == 1, tasks
        kind, name, duration_ns = tasks[0]
        assert kind == "KERNEL_AIVEC", tasks
        assert name and "sgn_backward" in name.lower(), tasks
        assert duration_ns > 0, tasks
        return

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    kernels = [item for item in launches if "sgn_backward" in item[0].lower()]
    assert len(kernels) == 1 and kernels[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.sgn_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="NPU in-place registration"
)
@pytest.mark.parametrize("kind", ["leaf", "leaf_view", "expanded", "nonleaf", "empty"])
def test_sgn_inplace_autograd(kind):
    leaf = torch.randn(13, device=flag_gems.device, requires_grad=True)
    saved = leaf.detach().clone()
    if kind == "leaf":
        x = leaf
    elif kind == "leaf_view":
        x = leaf[1:]
    elif kind == "expanded":
        x = leaf.detach()[:1].expand(7)
    elif kind == "empty":
        x = leaf.detach()[:0]
    else:
        x = leaf * 2
    version = x._version
    if kind in ("leaf", "leaf_view", "expanded"):
        with pytest.raises(RuntimeError, match="leaf|memory location"):
            flag_gems.sgn_(x)
        assert x._version == version
        utils.gems_assert_equal(leaf.detach(), utils.to_reference(saved))
    else:
        ref = utils.to_reference(x.detach().clone()).sgn_()
        assert flag_gems.sgn_(x) is x and x._version == version + 1
        utils.gems_assert_equal(x.detach(), ref)
        if kind == "nonleaf":
            (dx,) = torch.autograd.grad(x, leaf, torch.ones_like(x))
            utils.gems_assert_equal(dx, torch.zeros_like(utils.to_reference(saved)))


@pytest.mark.sgn
@pytest.mark.sgn_
@pytest.mark.sgn_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="NPU complex view dispatch"
)
@pytest.mark.parametrize("dtype", [torch.complex32, torch.complex64])
@pytest.mark.parametrize(
    "negative,conjugate", [(True, False), (False, True), (True, True)]
)
def test_sgn_registered_complex_views(dtype, negative, conjugate):
    host = torch.tensor([[0j, 3 + 4j, -5 + 12j], [1j, 1, 1 - 1j]], dtype=dtype)
    x = host.to(flag_gems.device).T
    ref = host.to(torch.complex128).T
    if negative:
        x, ref = torch._neg_view(x), -ref
    if conjugate:
        x, ref = x.conj(), ref.conj()
    expected = torch.sgn(ref)
    raw = torch.empty_like(x)
    out = torch._neg_view(raw.conj())
    before, initial = x._version, out._version
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["sgn", "sgn_out", "sgn_"])
        result = torch.sgn(x)
        assert result._version == 0 and result.data_ptr() != x.data_ptr()
        assert torch.sgn(x, out=out) is out
        assert x._version == before and out._version == initial + 1
        assert x.sgn_() is x and x._version == before + 1
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous

    # Unwrap view bits and transfer real components. NPU Copy does not
    # accept strided complex-half sources.
    def physical(t):
        return torch.view_as_complex(torch.view_as_real(t).contiguous().cpu())

    atol = 1e-3 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(physical(result), expected, dtype, atol=atol)
    utils.gems_assert_close(physical(raw), -expected.conj(), dtype, atol=atol)
    if negative:
        x, expected = torch._neg_view(x), -expected
    if conjugate:
        x, expected = x.conj(), expected.conj()
    utils.gems_assert_close(physical(x), expected.resolve_conj(), dtype, atol=atol)


@pytest.mark.sgn
@pytest.mark.sgn_
@pytest.mark.sgn_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="NPU FP8 storage")
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn_fp8_encodings(dtype):
    values = torch.arange(256, dtype=torch.uint8)
    ref = torch.sgn(values.view(dtype).float()).to(dtype)
    storage = torch.full((256, 3), 17, dtype=torch.uint8)
    storage[:, 1] = values
    raw = storage.to(flag_gems.device)
    x = raw[:, 1].view(dtype)
    output = torch.full_like(raw, 17)
    out = output[:, 1].view(dtype)
    version = x._version
    dest_version = out._version
    _assert_fp8(flag_gems.sgn(x), ref)
    assert flag_gems.sgn_out(x, out=out) is out
    assert out._version == dest_version + 1 and x._version == version
    utils.gems_assert_equal(raw.cpu(), storage)
    assert flag_gems.sgn_(x) is x and x._version == version + 1
    storage[:, 1] = ref.view(torch.uint8)
    utils.gems_assert_equal(output.cpu(), storage)
    utils.gems_assert_equal(raw.cpu(), storage)
