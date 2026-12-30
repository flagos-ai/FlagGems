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
from . import conftest as cfg

# The XPU (xpu) device reference does not implement sign for integer dtypes
# ("kint8 is unsupported in xdnn_pytorch_wrapper"), so the on-device torch
# reference raises for them. The integer in-place/out-of-place semantics are
# covered by the --ref=cpu run (see test-op.sh TEST_CASES_CPU); the device run
# records them as SKIP (reference-side limitation, not a kernel defect).
_INT_REF_UNSUPPORTED = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


def _skip_if_device_ref_int(dtype):
    if (
        flag_gems.vendor_name != "ascend"
        and not cfg.TO_CPU
        and dtype in _INT_REF_UNSUPPORTED
    ):
        pytest.skip(
            f"XPU device reference does not implement sign for {dtype}; "
            "run with --ref=cpu"
        )


REAL_DTYPES = (
    utils.ALL_FLOAT_DTYPES
    + utils.FP8_DTYPES
    + [torch.int8, torch.uint8]
    + utils.ALL_INT_DTYPES
    + utils.BOOL_TYPES
)
SIGN_CASES = [
    (dtype, shape) for dtype in REAL_DTYPES for shape in utils.POINTWISE_SHAPES
]


def _make_input(shape, dtype):
    if dtype == torch.bool:
        return torch.randint(
            0, 2, shape, dtype=torch.int32, device=flag_gems.device
        ).bool()
    if dtype in utils.FP8_DTYPES:
        # Values are drawn in float32 and clamped to the fp8-representable
        # range so every element keeps its sign through the cast.
        return (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-3, 3)
            .to(dtype)
        )
    if dtype == torch.uint8:
        return torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
    if dtype in utils.ALL_INT_DTYPES or dtype == torch.int8:
        return torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _to_reference(inp):
    # aclnnSign on 910B rejects narrow integers. Keep the candidate on
    # Ascend and exercise all of these inputs against CPU ATen.
    if flag_gems.vendor_name == "ascend" and inp.dtype in (
        torch.int8,
        torch.uint8,
        torch.int16,
    ):
        return inp.cpu()
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and inp.dtype == torch.bool
    ):
        pytest.skip(
            "Enflame native sign does not support Bool (topsatenSign NOT_SUPPORT)"
        )
    return utils.to_reference(inp, False)


def _sign_storage_overlaps(left, right):
    if left.device != right.device:
        return False
    left_storage = left.untyped_storage()
    right_storage = right.untyped_storage()
    if left_storage._cdata == right_storage._cdata:
        return True
    left_bytes = left_storage.nbytes()
    right_bytes = right_storage.nbytes()
    if left_bytes == 0 or right_bytes == 0:
        return False
    left_start = left_storage.data_ptr()
    right_start = right_storage.data_ptr()
    return (
        left_start < right_start + right_bytes and right_start < left_start + left_bytes
    )


def _sign_snapshot(tensor):
    metadata = (
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tensor.stride(),
        tensor.storage_offset(),
        tensor.untyped_storage()._cdata,
        tensor.data_ptr(),
        tensor.requires_grad,
        tensor.is_conj(),
        tensor.is_neg(),
        tensor.untyped_storage().nbytes(),
    )
    logical = torch.empty(0, dtype=tensor.dtype, device="cpu").set_(
        tensor.untyped_storage().cpu(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tensor.stride(),
    )
    return metadata, logical.contiguous().reshape(-1).view(torch.uint8).clone()


def _sign_assert_unchanged(tensor, snapshot, *, values=True):
    metadata, payload = _sign_snapshot(tensor)
    assert metadata == snapshot[0]
    if values:
        utils.gems_assert_equal(payload, snapshot[1])


def _call_sign_checked(operator, inp, *, out=None):
    assert operator in {"sign", "sign_", "sign_out"}
    original = _sign_snapshot(inp)
    original_out = _sign_snapshot(out) if out is not None else None
    aliases_out = out is not None and original_out[0][5] == original[0][5]
    try:
        if operator == "sign":
            result = flag_gems.sign(inp)
        elif operator == "sign_":
            result = flag_gems.sign_(inp)
        else:
            result = flag_gems.sign_out(inp, out=out)
    except BaseException:
        _sign_assert_unchanged(inp, original)
        if out is not None:
            _sign_assert_unchanged(out, original_out)
        raise
    _sign_assert_unchanged(
        inp, original, values=operator != "sign_" and not aliases_out
    )
    assert isinstance(result, torch.Tensor)
    assert result.device == original[0][0] and result.dtype == original[0][1]
    assert tuple(result.shape) == original[0][2]
    if operator == "sign_":
        assert result is inp
    elif out is None:
        assert result is not inp
        assert not _sign_storage_overlaps(
            result, inp
        ), "candidate output aliases input storage"
    else:
        assert result is out
        metadata, _ = _sign_snapshot(out)
        if original_out[0][2] == original[0][2]:
            assert metadata == original_out[0]
        else:
            assert metadata[:2] == original_out[0][:2]
            assert metadata[4] == original_out[0][4]
            assert metadata[7:-1] == original_out[0][7:-1]
    return result


def _assert_matches_torch(inp, out=None):
    _skip_if_device_ref_int(inp.dtype)
    ref_inp = _to_reference(inp)
    if inp.dtype in utils.FP8_DTYPES:
        # Native CUDA sign is not implemented for fp8 (sign_cuda rejects it);
        # FlagGems computes the sign in float32 and stores back to fp8, so the
        # reference runs through float32 and quantizes to the fp8 dtype.
        fp8_inp = inp
        if out is None:
            ref_out = torch.sign(ref_inp.float()).to(fp8_inp.dtype)
            result = _call_sign_checked("sign", fp8_inp)
        else:
            ref_out = torch.sign(ref_inp.float()).to(fp8_inp.dtype)
            result = _call_sign_checked("sign_out", fp8_inp, out=out)
            assert result is out
        utils.gems_assert_equal(result.float(), ref_out.float())
        return
    if out is None:
        ref_out = torch.sign(ref_inp)
        result = _call_sign_checked("sign", inp)
    else:
        ref_out = torch.empty_like(ref_inp)
        torch.sign(ref_inp, out=ref_out)
        result = _call_sign_checked("sign_out", inp, out=out)
        assert result is out

    # torch.sign(nan) returns 0.0, not nan
    utils.gems_assert_equal(result, ref_out, equal_nan=False)


def _assert_inplace_matches_torch(inp):
    if flag_gems.vendor_name != "ascend":
        _skip_if_device_ref_int(inp.dtype)
    # Only narrow integers lack an Ascend Sign reference.
    if flag_gems.vendor_name == "ascend" and inp.dtype in (
        torch.int8,
        torch.uint8,
        torch.int16,
    ):
        ref_inp = inp.cpu()
    else:
        ref_inp = _to_reference(inp.clone())
    if inp.dtype in utils.FP8_DTYPES:
        # Native CUDA sign_ is not implemented for fp8; the reference runs
        # through float32 and quantizes to the self dtype.
        ref_out = ref_inp.float().sign_().to(inp.dtype)
        result = _call_sign_checked("sign_", inp)
        assert result is inp
        utils.gems_assert_equal(result.float(), ref_out.float())
        utils.gems_assert_equal(inp.float(), ref_out.float())
        return
    ref_out = ref_inp.sign_()
    # Call the FlagGems implementation directly rather than through the
    # global dispatch override (forbidden for KernelGen tests).
    result = _call_sign_checked("sign_", inp)
    assert result is inp
    # torch.sign(nan) returns 0.0, not nan
    utils.gems_assert_equal(result, ref_out, equal_nan=False)
    # the input tensor itself must have been mutated in place
    utils.gems_assert_equal(inp, ref_out, equal_nan=False)


@pytest.mark.sign
@pytest.mark.parametrize("dtype,shape", SIGN_CASES)
def test_sign(dtype, shape):
    inp = _make_input(shape, dtype)
    _assert_matches_torch(inp)


@pytest.mark.sign_out
@pytest.mark.parametrize("dtype,shape", SIGN_CASES)
def test_sign_out(dtype, shape, caplog):
    inp = _make_input(shape, dtype)
    out = torch.empty_like(inp)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sign_out)):
        _assert_matches_torch(inp, out)
    assert f"{utils.gems_log_prefix(flag_gems.sign_out)} SIGN_OUT" in caplog.text


@pytest.mark.sign_
@pytest.mark.parametrize("dtype,shape", SIGN_CASES)
def test_sign_(dtype, shape, caplog):
    inp = _make_input(shape, dtype)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sign_)):
        _assert_inplace_matches_torch(inp)
    assert f"{utils.gems_log_prefix(flag_gems.sign_)} SIGN_" in caplog.text


@pytest.mark.sign_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sign__noncontiguous(dtype):
    inp = _make_input((7, 11), dtype).transpose(0, 1)
    _assert_inplace_matches_torch(inp)


@pytest.mark.sign_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "layout",
    [
        "offset",
        "gapped",
        "matrix_tail",
        "row_full",
        "row_tail",
        "step2",
        "step3",
        "channels_last",
        "negative",
        "overlap",
    ],
)
def test_sign__preserves_view_storage(dtype, layout, caplog):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend view and storage regression")

    def make_view(base):
        if layout == "offset":
            return base[1:-1]
        if layout == "matrix_tail":
            return base[: 43 * 745].view(43, 745)[:, 1::2]
        if layout == "gapped":
            return base[: 263 * 82].view(263, 82)[1::2, 1::3].t()
        if layout in ("row_full", "row_tail"):
            cols = 256 if layout == "row_full" else 257
            return base[: 65 * 416].view(65, 416)[1:, :cols]
        if layout == "step2":
            return base[1::2]
        if layout == "step3":
            return base[1::3]
        if layout == "channels_last":
            return base[: 3 * 11 * 17 * 7].view(3, 11, 17, 7).permute(0, 3, 1, 2)
        if layout == "negative":
            return torch._neg_view(base[5::3])
        return base.as_strided((61, 35), (1, 2), storage_offset=3)

    ref_base = torch.linspace(-3, 3, 32771, dtype=torch.float32).to(dtype)
    ref_base[:6] = torch.tensor([0.0, -0.0, float("nan"), -4.0, -0.0, float("nan")])
    base = ref_base.to(flag_gems.device)
    inp = make_view(base)
    make_view(ref_base).sign_()
    metadata = (inp.data_ptr(), inp.stride(), inp.storage_offset(), inp.is_neg())
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sign_)):
        assert flag_gems.sign_(inp) is inp
    assert f"{utils.gems_log_prefix(flag_gems.sign_)} SIGN_" in caplog.text
    assert metadata == (
        inp.data_ptr(),
        inp.stride(),
        inp.storage_offset(),
        inp.is_neg(),
    )
    utils.gems_assert_equal(base.cpu().view(torch.uint8), ref_base.view(torch.uint8))


@pytest.mark.sign_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sign__all_16bit_values(dtype):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend 16-bit lowering regression")
    host = torch.arange(2**16, dtype=torch.int32).to(torch.int16).view(dtype)
    x = host.to(flag_gems.device)
    host.sign_()
    assert flag_gems.sign_(x) is x
    utils.gems_assert_equal(x.cpu().view(torch.int16), host.view(torch.int16))


@pytest.mark.sign_
@pytest.mark.parametrize(
    "length", [1023, 1024, 1025, 2047, 2048, 2049, 4097, 347875, 430080]
)
def test_sign__fp32_wave_storage(length):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend short wave and partial writeback")
    ref = torch.randn(length + 17, dtype=torch.float32)
    values = torch.tensor(
        [-0.0, 0.0, -(2.0**-149), 2.0**-149, -float("inf"), float("inf"), float("nan")],
        dtype=torch.float32,
    )
    ref[: values.numel()] = values
    ref[length - values.numel() : length] = values.flip(0)
    base = ref.to(flag_gems.device)
    x = base[:length]
    version = x._version
    ref[:length].sign_()
    assert _call_sign_checked("sign_", x) is x
    assert x._version == version + 1
    utils.gems_assert_equal(base.cpu().view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.sign_
@pytest.mark.parametrize("step", [8, 9, 13, 16, 17])
def test_sign__sparse_matrix_window(step):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend matrix gather and scatter boundaries")
    ref = torch.randn((49, step * 257 + 3), dtype=torch.float32)
    ref[:, 1] = -0.0
    ref[:, 1 + 256 * step] = float("nan")
    base = ref.to(flag_gems.device)
    x = base[:, 1:-2:step]
    ref[:, 1:-2:step].sign_()
    version = base._version
    assert _call_sign_checked("sign_", x) is x
    assert base._version == version + 1
    utils.gems_assert_equal(base.cpu().view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.sign_
@pytest.mark.parametrize("length", [4096, 4097])
def test_sign__small_bf16_encodings(length):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend short-launch BF16 encoding regression")
    bits = torch.arange(2**16, dtype=torch.int32).to(torch.int16)
    for chunk in bits.split(length):
        expected = chunk.clone().view(torch.bfloat16)
        x = expected.to(flag_gems.device)
        expected.sign_()
        assert flag_gems.sign_(x) is x
        utils.gems_assert_equal(x.cpu().view(torch.int16), expected.view(torch.int16))


@pytest.mark.sign_
@pytest.mark.parametrize("view", [False, True])
def test_sign__leaf_rejected_before_write(view):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend direct in-place API")
    base = torch.tensor([-3.0, 2.0, 5.0], device=flag_gems.device, requires_grad=True)
    x = base[1:] if view else base
    version = base._version
    with pytest.raises(RuntimeError, match="leaf"):
        _call_sign_checked("sign_", x)
    assert base._version == version


@pytest.mark.sign_
@pytest.mark.parametrize(
    "kind, reason",
    [
        ("split", "multiple views"),
        ("chunk", "multiple views"),
        ("nested", "multiple views"),
        ("no_grad", "no_grad mode"),
        ("inference", "inference mode"),
        ("custom", "custom Function"),
    ],
)
def test_sign__protected_view(kind, reason):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend direct in-place API")

    class Identity(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return grad

    def make_view(base):
        if kind == "split":
            return base.split(3)[0]
        if kind == "chunk":
            return base.chunk(2)[1]
        if kind == "nested":
            return base.chunk(2)[1][1:]
        if kind == "custom":
            return Identity.apply(base)
        with torch.no_grad() if kind == "no_grad" else torch.inference_mode():
            return base[1:]

    values = torch.tensor([-7.0, 2.0, 3.0, -4.0, 5.0, 6.0])
    for device, call in (
        ("cpu", torch.Tensor.sign_),
        (flag_gems.device, flag_gems.sign_),
    ):
        base = values.to(device).clone().requires_grad_().clone()
        view = make_view(base)
        version = base._version
        with pytest.raises(RuntimeError, match=reason):
            call(view)
        assert base._version == view._version == version
        utils.gems_assert_equal(base.detach().cpu(), values.detach())


@pytest.mark.sign_
def test_sign__nonleaf_view_gradient():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend direct in-place API")
    leaf = torch.tensor(
        [-3.0, 2.0, 4.0, -5.0], device=flag_gems.device, requires_grad=True
    )
    base = leaf.clone()
    view = base[1:3]
    version = base._version
    assert flag_gems.sign_(view) is view
    assert base._version == version + 1
    base.sum().backward()
    utils.gems_assert_equal(base.detach().cpu(), torch.tensor([-3.0, 1.0, 1.0, -5.0]))
    utils.gems_assert_equal(leaf.grad.cpu(), torch.tensor([1.0, 0.0, 0.0, 1.0]))


@pytest.mark.sign_
def test_sign__direct_autograd():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend direct in-place API")
    leaf = torch.tensor([-3.0, 2.0, 0.0], device=flag_gems.device, requires_grad=True)
    x = leaf.clone()
    version = x._version
    assert flag_gems.sign_(x) is x
    assert x._version == version + 1
    x.sum().backward()
    utils.gems_assert_equal(leaf.grad.cpu(), torch.zeros_like(leaf, device="cpu"))
    with torch.no_grad():
        version = leaf._version
        assert flag_gems.sign_(leaf) is leaf
        assert leaf._version == version + 1


@pytest.mark.sign_
def test_sign__dual_view():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend forward AD")
    fw = torch.autograd.forward_ad
    with fw.dual_level():
        base = torch.tensor([-4.0, 0.0, 2.0, -7.0], device=flag_gems.device)
        tangent = torch.ones_like(base)
        dual = fw.make_dual(base, tangent)[1::2]
        assert flag_gems.sign_(dual) is dual
        primal, derivative = fw.unpack_dual(dual)
        utils.gems_assert_equal(primal.cpu(), torch.tensor([0.0, -1.0]))
        utils.gems_assert_equal(
            derivative.cpu(), torch.zeros_like(primal, device="cpu")
        )
        utils.gems_assert_equal(tangent.cpu(), torch.tensor([1.0, 0.0, 1.0, 0.0]))


@pytest.mark.sign_
@pytest.mark.parametrize("kind", ["empty", "expanded", "complex", "double", "bool"])
def test_sign__direct_boundaries(kind):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend direct in-place API")
    if kind == "complex":
        x = torch.tensor([1 + 2j], device=flag_gems.device)
        with pytest.raises(NotImplementedError):
            _call_sign_checked("sign_", x)
        return
    if kind == "expanded":
        x = torch.ones(1, device=flag_gems.device).expand(5)
        with pytest.raises(RuntimeError, match="single memory location"):
            _call_sign_checked("sign_", x)
        return
    ref = torch.tensor(
        [-0.0, -1e-319, float("nan"), 1e-319, float("inf")], dtype=torch.float64
    )
    if kind == "empty":
        ref = ref[:0]
    elif kind == "bool":
        ref = ref.bool()
    x = ref.to(flag_gems.device)
    version = x._version
    ref.sign_()
    assert _call_sign_checked("sign_", x) is x
    assert x._version == version + 1
    utils.gems_assert_equal(x.cpu().view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.sign_
def test_sign__inference_guard():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend direct in-place API")
    with torch.inference_mode():
        x = torch.tensor([-5.0, 0.0, 6.0], device=flag_gems.device)
    with pytest.raises(RuntimeError, match="inference tensor"):
        _call_sign_checked("sign_", x)
    with torch.inference_mode():
        assert flag_gems.sign_(x) is x
    utils.gems_assert_equal(x.cpu(), torch.tensor([-1.0, 0.0, 1.0]))


@pytest.mark.sign_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sign__persistent_offset(dtype):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend persistent loop and masked prefix")
    ref = torch.randn(2**21 + 23, dtype=dtype)
    ref[1:5] = torch.tensor([-0.0, float("nan"), -float("inf"), float("inf")])
    base = ref.to(flag_gems.device)
    x = base[1:-3]
    ref[1:-3].sign_()
    assert _call_sign_checked("sign_", x) is x
    utils.gems_assert_equal(base.cpu().view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.sign_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sign__aligned_pipeline_tail(dtype):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend aligned tail regression")
    size = (2**21 // dtype.itemsize) + 13
    ref = torch.randn(size + 11, dtype=dtype)
    ref[size - 4 : size] = torch.tensor(
        [-0.0, float("nan"), -float("inf"), float("inf")]
    )
    base = ref.to(flag_gems.device)
    x = base[:size]
    ref[:size].sign_()
    assert _call_sign_checked("sign_", x) is x
    utils.gems_assert_equal(base.cpu().view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.sign
def test_sign_special_values():
    """Test special values: -inf, -0, 0, +inf, nan"""
    inp = torch.tensor(
        [float("-inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _assert_matches_torch(inp)


@pytest.mark.sign
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sign_noncontiguous(dtype):
    inp = _make_input((7, 11), dtype).transpose(0, 1)
    _assert_matches_torch(inp)


@pytest.mark.sign_out
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_sign_out_noncontiguous(dtype):
    inp = _make_input((11, 7), dtype)
    out = torch.empty((7, 11), dtype=dtype, device=flag_gems.device).transpose(0, 1)
    _assert_matches_torch(inp, out)


@pytest.mark.sign_out
def test_sign_out_resizes_empty_tensor():
    inp = _make_input((3, 5), torch.float32)
    out = torch.empty(0, dtype=inp.dtype, device=flag_gems.device)

    _assert_matches_torch(inp, out)
    assert out.shape == inp.shape


@pytest.mark.sign_out
def test_sign_out_rejects_mismatched_dtype():
    inp = _make_input((3, 5), torch.float32)
    out = torch.empty_like(inp, dtype=torch.int32)

    reference_error = (
        (RuntimeError, ValueError)
        if flag_gems.vendor_name == "kunlunxin" and not utils.TO_CPU
        else RuntimeError
    )
    with pytest.raises(reference_error):
        torch.sign(utils.to_reference(inp), out=utils.to_reference(out))
    with pytest.raises(RuntimeError):
        _call_sign_checked("sign_out", inp, out=out)


@pytest.mark.sign
def test_sign_empty():
    inp = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    _assert_matches_torch(inp)


@pytest.mark.sign
def test_sign_rejects_complex():
    """Complex dtypes should raise NotImplementedError"""
    inp = torch.tensor([1 + 1j, 2 + 2j], dtype=torch.complex64, device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        _call_sign_checked("sign", inp)


@pytest.mark.sign_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sign_out_special_values(dtype):
    subnormal = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    cpu = torch.tensor(
        [
            -float("nan"),
            -float("inf"),
            -1.0,
            -subnormal,
            -0.0,
            0.0,
            subnormal,
            1.0,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
        device="cpu",
    )
    inp = cpu.to(flag_gems.device)
    out = torch.empty_like(inp)
    result = _call_sign_checked("sign_out", inp, out=out)
    expected = torch.sign(cpu)
    utils.gems_assert_equal(result, expected, equal_nan=False)
    utils.gems_assert_equal(torch.signbit(result.cpu()), torch.signbit(expected))


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks Ascend wide integer lowering"
)
def test_sign_out_ascend_int64_extremes():
    cpu = torch.tensor(
        [-(2**63), -(2**32), -1, 0, 1, 2**32, 2**63 - 1],
        dtype=torch.int64,
    )
    inp = cpu.to(flag_gems.device)
    out = torch.empty_like(inp)
    result = _call_sign_checked("sign_out", inp, out=out)
    utils.gems_assert_equal(result, torch.sign(cpu), equal_nan=False)


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks Ascend dynamic shape coverage"
)
def test_sign_out_ascend_dynamic_shapes(caplog):
    shapes = [(), (0, 5), (1023,), (1024,), (1025,), (7, 19), (2, 5, 13, 7)]
    assert "_ascend.ops.sign_out" in flag_gems.sign_out.__module__
    for shape in shapes:
        inp = _make_input(shape, torch.float32)
        expected = torch.sign(inp.cpu())
        out = torch.empty_like(inp)
        caplog.clear()
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sign_out)):
            _call_sign_checked("sign_out", inp, out=out)
        assert f"{utils.gems_log_prefix(flag_gems.sign_out)} SIGN_OUT" in caplog.text
        utils.gems_assert_equal(out, expected, equal_nan=False)


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks the Ascend strided write path"
)
def test_sign_out_ascend_strides_and_alias():
    cpu = torch.arange(-41, 42, dtype=torch.int32).reshape(1, 83).expand(37, 83)
    inp = cpu[:1].to(flag_gems.device).expand_as(cpu)
    backing = torch.full((83, 74), -13, dtype=inp.dtype, device=inp.device)
    out = backing[:, ::2].t()
    result = _call_sign_checked("sign_out", inp, out=out)
    expected = torch.sign(cpu)
    utils.gems_assert_equal(result, expected, equal_nan=False)
    utils.gems_assert_equal(
        backing[:, 1::2].cpu(), torch.full((83, 37), -13, dtype=cpu.dtype)
    )

    src = torch.arange(-1535, 1536, dtype=cpu.dtype).reshape(83, 37)
    alias_backing = torch.empty_like(backing, device="cpu")
    alias_backing[:, ::2].copy_(src)
    alias_backing[:, 1::2].fill_(-13)
    alias_backing = alias_backing.to(inp.device)
    aliased = alias_backing[:, ::2].t()
    same_view = aliased.view_as(aliased)
    result = _call_sign_checked("sign_out", aliased, out=same_view)
    utils.gems_assert_equal(result, torch.sign(src.t()), equal_nan=False)
    utils.gems_assert_equal(
        alias_backing[:, 1::2],
        torch.full((83, 37), -13, dtype=cpu.dtype),
        equal_nan=False,
    )


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks dense Ascend alias dispatch"
)
@pytest.mark.parametrize("transpose", [False, True])
def test_sign_out_ascend_dense_alias(transpose):
    cpu = torch.arange(-2048, 2048, dtype=torch.int32).reshape(8, 512)
    inp = cpu.to(flag_gems.device)
    if transpose:
        cpu, inp = cpu.t(), inp.t()
    result = _call_sign_checked("sign_out", inp, out=inp)
    utils.gems_assert_equal(result, torch.sign(cpu), equal_nan=False)


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks overlap validation in Ascend"
)
def test_sign_out_ascend_rejects_partial_overlap():
    inp = _make_input((129,), torch.float32)
    ref = inp.cpu()
    with pytest.raises(RuntimeError, match="a single memory location"):
        torch.sign(ref[:-1], out=ref[1:])
    with pytest.raises(RuntimeError, match="a single memory location"):
        _call_sign_checked("sign_out", inp[:-1], out=inp[1:])


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks Ascend narrow strided loads"
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.int16, torch.int8, torch.uint8, torch.bool],
)
def test_sign_out_ascend_narrow_strides(dtype):
    data = torch.arange(-128, 129, dtype=torch.int32).repeat(37, 1).to(dtype)
    source = torch.zeros((37, 514), dtype=dtype)
    source[:, ::2] = data
    inp = source.to(flag_gems.device)[:, ::2]
    sentinel = 1 if dtype == torch.bool else 9
    store = torch.full(source.shape, sentinel, dtype=dtype, device=inp.device)
    out = store[:, 1::2]
    result = _call_sign_checked("sign_out", inp, out=out)
    utils.gems_assert_equal(result, torch.sign(data), equal_nan=False)
    utils.gems_assert_equal(
        store[:, ::2], torch.full(data.shape, sentinel, dtype=dtype), equal_nan=False
    )


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks tiled Ascend layout paths"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["transpose_in", "transpose_out", "broadcast"])
def test_sign_out_ascend_2d_tiles(dtype, layout):
    rows, cols = 65, 273
    cpu = torch.randn((rows, cols), dtype=dtype)
    if layout == "transpose_in":
        inp = cpu.t().contiguous().to(flag_gems.device).t()
    elif layout == "broadcast":
        cpu = cpu[:1].expand_as(cpu)
        inp = cpu[:1].to(flag_gems.device).expand_as(cpu)
    else:
        inp = cpu.to(flag_gems.device)
    out = (
        torch.empty((cols, rows), dtype=dtype, device=inp.device).t()
        if layout == "transpose_out"
        else torch.empty(cpu.shape, dtype=dtype, device=inp.device)
    )
    result = _call_sign_checked("sign_out", inp, out=out)
    utils.gems_assert_equal(result, torch.sign(cpu), equal_nan=False)


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="checks Ascend lazy negative views"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("alias", [False, True])
def test_sign_out_ascend_negative_view_signed_zero(dtype, alias):
    cpu = torch.tensor([-float("nan"), -3.0, -0.0, 0.0, 7.0, float("inf")], dtype=dtype)
    inp = cpu.to(flag_gems.device)._neg_view()
    out = inp if alias else torch.empty_like(inp)._neg_view()
    assert out.is_neg()
    result = _call_sign_checked("sign_out", inp, out=out)
    ref = torch.sign(-cpu)
    utils.gems_assert_equal(result, ref, equal_nan=False)
    utils.gems_assert_equal(
        torch.signbit(result._neg_view().cpu()), torch.signbit(-ref)
    )


@pytest.mark.sign_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend strided tiles")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "rows, cols, step_in, step_out, pad",
    [
        (47, 113, 3, 5, 1),
        (65, 257, 2, 2, 0),
        (32, 513, 1, 3, 5),
        (9, 127, 7, 1, 3),
        (3, 1, 2, 3, 0),
    ],
)
def test_sign_out_ascend_sliced_storage(dtype, rows, cols, step_in, step_out, pad):
    """Check both storage offsets, trailing padding and every gap in out."""
    cpu = torch.randn((rows, cols * step_in + pad), dtype=dtype)
    src = cpu.to(flag_gems.device)
    inp = src[:, step_in - 1 : cols * step_in : step_in]
    expected = torch.full((rows, cols * step_out + pad), -7, dtype=dtype)
    storage = expected.to(flag_gems.device)
    sl = slice(step_out - 1, cols * step_out, step_out)
    out = storage[:, sl]
    torch.sign(cpu[:, step_in - 1 : cols * step_in : step_in], out=expected[:, sl])
    _call_sign_checked("sign_out", inp, out=out)
    utils.gems_assert_equal(storage, expected)
    utils.gems_assert_equal(src, cpu)


@pytest.mark.sign_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend output validation"
)
def test_sign_out_ascend_rejects_expanded_output():
    """An expanded destination must fail before any write."""
    inp = _make_input((7, 9), torch.float32)
    out = torch.zeros_like(inp[:1]).expand_as(inp)
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.sign(inp.cpu(), out=out[:1].cpu().expand_as(inp))
    with pytest.raises(RuntimeError, match="single memory location"):
        _call_sign_checked("sign_out", inp, out=out)


@pytest.mark.sign_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend output resize")
@pytest.mark.parametrize("n", [5, 32, 33])
@pytest.mark.parametrize("view", ["short", "same_start", "reshape", "expanded"])
def test_sign_out_ascend_rejects_overlap_before_resize(n, view):
    def output(buf):
        if view == "short":
            return buf[1:2]
        if view == "same_start":
            return buf[:1]
        if view == "expanded":
            return buf[1:2].expand(2)
        rows = 4 if n % 4 == 0 else 1
        return buf[1 : n + 1].view(rows, -1)

    cpu = torch.arange(n + 2, dtype=torch.float32) - 14
    buf = cpu.to(flag_gems.device)
    out = output(buf)
    version = out._version
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.sign(cpu[:n], out=output(cpu))
    with pytest.raises(RuntimeError, match="single memory location"):
        _call_sign_checked("sign_out", buf[:n], out=out)
    assert out._version == version
    utils.gems_assert_equal(buf, cpu, equal_nan=False)


@pytest.mark.sign_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend output resize")
@pytest.mark.parametrize("n", [5, 32, 33])
@pytest.mark.parametrize(
    "src, dst, size",
    [
        (0, 1, 0),  # Empty view grows into the input.
        (0, 0, 0),  # Same address after resize.
        (2, 0, 1),  # A disjoint nonempty view grows into the input.
        (0, -1, 1),  # Same storage, still disjoint after resize.
    ],
)
def test_sign_out_ascend_resize_shared_storage(n, src, dst, size):
    if dst == -1:
        dst = n + 1
    cpu = torch.arange(2 * n + 2, dtype=torch.float32) - 14
    buf = cpu.to(flag_gems.device)
    inp = buf[src : src + n]
    out = buf[dst : dst + size]
    expected = cpu.clone()
    # Keep the reference independent of writes to the overlapping storage.
    expected[dst : dst + n] = torch.sign(cpu[src : src + n].clone())
    result = _call_sign_checked("sign_out", inp, out=out)
    assert result.data_ptr() == buf[dst:].data_ptr()
    utils.gems_assert_equal(result, expected[dst : dst + n], equal_nan=False)
    utils.gems_assert_equal(buf, expected, equal_nan=False)
