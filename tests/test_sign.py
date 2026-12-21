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
    if not cfg.TO_CPU and dtype in _INT_REF_UNSUPPORTED:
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
        assert torch.equal(payload, snapshot[1])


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
    _skip_if_device_ref_int(inp.dtype)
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
def test_sign_out(dtype, shape):
    inp = _make_input(shape, dtype)
    out = torch.empty_like(inp)
    _assert_matches_torch(inp, out)


@pytest.mark.sign_
@pytest.mark.parametrize("dtype,shape", SIGN_CASES)
def test_sign_(dtype, shape):
    inp = _make_input(shape, dtype)
    _assert_inplace_matches_torch(inp)


@pytest.mark.sign_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sign__noncontiguous(dtype):
    inp = _make_input((7, 11), dtype).transpose(0, 1)
    _assert_inplace_matches_torch(inp)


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
