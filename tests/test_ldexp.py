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
from .accuracy_utils import _SKIP_FP64

# Kunlunxin silently materialises a float64/complex128 device tensor as
# float32/complex64 (``support_fp64 == False``), so the fp64 cases below can
# never construct their own reference.  Gate them on that backend only; other
# vendors keep their previous behaviour.
_skip_if_kunlunxin_no_fp64 = pytest.mark.skipif(
    flag_gems.vendor_name in ("kunlunxin", "enflame")
    and not flag_gems.runtime.device.support_fp64,
    reason="Kunlunxin and Enflame does not support FP64",
)

# Kunlunxin's eager ldexp is the implementation this backend override
# replaces: it loses the sign of zero, flushes subnormal scales, overflows
# extreme integral exponents, and its real->complex / fp16 ``out=`` overloads
# are missing or write garbage.  Iluvatar's device ldexp is also inaccurate
# for negative/subnormal exponents (4.0 * 2**-3 comes back 1 ULP low) and
# saturates 1.0 * 2**128 to FLT_MAX, and its fp64 device tensors read as zero,
# so compute the reference on CPU there too (the same path ``--ref cpu``
# takes); other vendors keep their on-device reference.
_cpu_reference = flag_gems.vendor_name in ("kunlunxin", "enflame", "iluvatar")


def _to_reference(inp, upcast=False):
    if not _cpu_reference:
        return utils.to_reference(inp, upcast)
    ref_inp = inp.cpu()
    if upcast:
        # CPU always has fp64; mirror ``--ref cpu`` and keep the reference
        # exact even though the device under test cannot represent it.
        ref_inp = ref_inp.to(
            torch.complex128 if ref_inp.is_complex() else torch.float64
        )
    return ref_inp


@pytest.mark.ldexp
@pytest.mark.parametrize(
    "dtype,exponent",
    [
        (torch.float32, 128),
        pytest.param(torch.float64, 1024, marks=_skip_if_kunlunxin_no_fp64),
    ],
)
def test_ldexp_integral_exponent_boundaries(dtype, exponent):
    if not utils.fp64_is_supported and dtype in (torch.float64, torch.complex128):
        pytest.skip("enflame/GCU does not support FP64/FP4/COMPLEX128")
    inp = torch.tensor(
        [2.0 ** (-exponent + 2), 2.0 ** (-exponent + 1), 0.0, float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(
        [exponent, exponent, exponent, -exponent], dtype=torch.int64, device=inp.device
    )
    reference = utils.to_reference(
        torch.tensor([4.0, 2.0, 0.0, float("inf")], dtype=dtype, device=inp.device)
    )
    result = flag_gems.ldexp(inp, other)
    utils.gems_assert_equal(result, reference, equal_nan=True)


@pytest.mark.ldexp
@pytest.mark.parametrize("cpu_operand", ["self", "other"])
@pytest.mark.parametrize("exponent_dtype", [torch.int64, torch.float32])
def test_ldexp_cpu_scalar_operand(cpu_operand, exponent_dtype):
    inp = torch.randn(17, device=flag_gems.device)
    other = torch.randint(-3, 4, (17,), device=inp.device).to(exponent_dtype)
    if cpu_operand == "self":
        inp = torch.tensor(1.5)
    else:
        other = torch.tensor(3, dtype=exponent_dtype)
    try:
        torch.ldexp(inp, other)
    except RuntimeError:
        with pytest.raises(RuntimeError):
            flag_gems.ldexp(inp, other)
        return
    reference = torch.ldexp(_to_reference(inp), _to_reference(other))
    result = flag_gems.ldexp(inp, other)
    utils.gems_assert_close(result, reference, result.dtype)


@pytest.mark.ldexp_out
@pytest.mark.parametrize(
    "dtype", [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
)
def test_ldexp_real_operands_complex_out(dtype):
    inp = torch.randn(17, device=flag_gems.device)
    other = torch.randint(-3, 4, (17,), device=inp.device)
    reference_input = _to_reference(inp)
    reference_other = _to_reference(other)
    if cfg.TO_CPU or _cpu_reference:
        # PyTorch 2.11 CPU integer-exponent out kernels assert internally when
        # casting a real result to complex; validate the values via functional
        # ldexp plus the output cast.  Kunlunxin's native real->complex out
        # kernel writes garbage instead of zeroing the imaginary part, so its
        # reference takes the same path.
        reference = torch.ldexp(reference_input, reference_other).to(dtype)
    else:
        reference = torch.empty(17, dtype=dtype, device=reference_input.device)
        torch.ldexp(reference_input, reference_other, out=reference)
    out = torch.empty(17, dtype=dtype, device=inp.device)
    result = flag_gems.ldexp_out(inp, other, out=out)
    assert result is out
    # Ascend's isclose rejects complex64. Check both components exactly.
    utils.gems_assert_equal(torch.view_as_real(result), torch.view_as_real(reference))


@pytest.mark.ldexp
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="complex64 tensor creation via randn_like aborts on this device",
)
@pytest.mark.parametrize(
    "conj_input,conj_other", [(True, False), (False, True), (True, True)]
)
def test_ldexp_lazy_conjugation(conj_input, conj_other):
    inp = utils.randn(17, dtype=torch.complex64, device=flag_gems.device)
    other = utils.randn_like(inp)
    if conj_input:
        inp = inp.conj()
    if conj_other:
        other = other.conj()
    if flag_gems.vendor_name == "ascend":
        # Keep complex tolerances by comparing on the CPU reference device.
        reference = torch.ldexp(inp.cpu(), other.cpu())
    else:
        reference = torch.ldexp(_to_reference(inp), _to_reference(other))
    result = flag_gems.ldexp(inp, other)
    assert result.device == inp.device
    utils.gems_assert_close(result, reference, inp.dtype)


@pytest.mark.ldexp
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_ldexp(shape, dtype):
    self = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randint(-8, 9, shape, device=flag_gems.device, dtype=torch.int32)

    ref_self = _to_reference(self, True)
    ref_other = _to_reference(other)
    ref_out = torch.ops.aten.ldexp.Tensor(ref_self, ref_other)

    res_out = flag_gems.ldexp(self, other)

    utils.gems_assert_close(res_out, ref_out, dtype)


def _promotion_reference(inp, exponent):
    if flag_gems.vendor_name == "iluvatar" and exponent.dtype in (
        torch.float64,
        torch.complex128,
    ):
        return torch.ops.aten.ldexp.Tensor(inp.cpu(), exponent.cpu())
    return torch.ops.aten.ldexp.Tensor(_to_reference(inp), _to_reference(exponent))


@pytest.mark.ldexp
@pytest.mark.parametrize(
    "self_dtype,other_dtype,expected_dtype",
    [
        (torch.bool, torch.int32, torch.float32),
        (torch.int32, torch.int64, torch.float32),
        (torch.float16, torch.int64, torch.float16),
        (torch.bfloat16, torch.int32, torch.bfloat16),
        (torch.float16, torch.float32, torch.float32),
        pytest.param(
            torch.float32,
            torch.float64,
            torch.float64,
            marks=_skip_if_kunlunxin_no_fp64,
        ),
    ],
)
def test_ldexp_dtype_promotion(self_dtype, other_dtype, expected_dtype):
    if not utils.fp64_is_supported and any(
        _dt in (torch.float64, torch.complex128)
        for _dt in (self_dtype, other_dtype, expected_dtype)
    ):
        pytest.skip("enflame/GCU does not support FP64/FP4/COMPLEX128")
    shape = (37, 53)
    if self_dtype == torch.bool:
        self = torch.randint(0, 2, shape, device=flag_gems.device).bool()
    elif self_dtype.is_floating_point:
        self = torch.randn(shape, dtype=self_dtype, device=flag_gems.device)
    else:
        self = torch.randint(-8, 9, shape, dtype=self_dtype, device=flag_gems.device)
    if other_dtype.is_floating_point:
        other = torch.randn(shape, dtype=other_dtype, device=flag_gems.device) * 3
    else:
        other = torch.randint(-8, 9, shape, dtype=other_dtype, device=flag_gems.device)

    ref_out = _promotion_reference(self, other)

    res_out = flag_gems.ldexp(self, other)

    assert ref_out.dtype == expected_dtype
    assert res_out.dtype == ref_out.dtype
    assert res_out.device == self.device
    compared = res_out.cpu() if ref_out.device.type == "cpu" else res_out
    utils.gems_assert_close(compared, ref_out, expected_dtype)


@pytest.mark.ldexp
@pytest.mark.parametrize(
    "self_dtype,other_dtype,expected_dtype",
    [
        (torch.complex64, torch.complex128, torch.complex64),
        (torch.float32, torch.float64, torch.float32),
        (torch.float16, torch.float32, torch.float16),
    ],
)
def test_ldexp_zero_dim_promotion(self_dtype, other_dtype, expected_dtype):
    if not utils.fp64_is_supported and any(
        _dt in (torch.float64, torch.complex128)
        for _dt in (self_dtype, other_dtype, expected_dtype)
    ):
        pytest.skip("enflame/GCU does not support FP64/FP4/COMPLEX128")
    if self_dtype.is_complex and flag_gems.vendor_name in ("ascend", "tsingmicro"):
        pytest.skip("The backend does not support complex tensors")
    self = utils.randn((17,), dtype=self_dtype, device=flag_gems.device)
    other = utils.randn((), dtype=other_dtype, device=flag_gems.device)

    ref_out = _promotion_reference(self, other)
    res_out = flag_gems.ldexp(self, other)

    assert ref_out.dtype == expected_dtype
    assert res_out.dtype == ref_out.dtype
    assert res_out.device == self.device
    compared = res_out.cpu() if ref_out.device.type == "cpu" else res_out
    utils.gems_assert_close(compared, ref_out, expected_dtype)


@pytest.mark.ldexp
def test_ldexp_broadcast_noncontiguous_and_empty():
    self = torch.randn((19, 7), device=flag_gems.device).T
    other = torch.randint(-8, 9, (19,), device=flag_gems.device, dtype=torch.int64)

    ref_self = _to_reference(self, True)
    ref_other = _to_reference(other)
    ref_out = torch.ops.aten.ldexp.Tensor(ref_self, ref_other)
    res_out = flag_gems.ldexp(self, other)
    utils.gems_assert_close(res_out, ref_out, torch.float32)

    empty = torch.empty((0, 7), device=flag_gems.device)
    empty_other = torch.empty((1, 7), dtype=torch.int32, device=flag_gems.device)
    empty_out = flag_gems.ldexp(empty, empty_other)
    assert empty_out.shape == (0, 7)
    assert empty_out.numel() == 0


@pytest.mark.ldexp
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ldexp_special_values(dtype):
    self = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"), float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(
        [float("inf"), -float("inf"), 128.0, -128.0, 0.5, 0.0, 2.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    if flag_gems.vendor_name == "iluvatar" and dtype == torch.float32:
        # The device exp2 path stays finite at the FP32 overflow boundary.
        ref_out = torch.ops.aten.ldexp.Tensor(
            self.cpu().double(), other.cpu().double()
        ).to(dtype)
    else:
        ref_self = _to_reference(self, True)
        ref_other = _to_reference(other, True)
        ref_out = torch.ops.aten.ldexp.Tensor(ref_self, ref_other)

    res_out = flag_gems.ldexp(self, other)
    assert res_out.device == self.device
    compared = res_out.cpu() if ref_out.device.type == "cpu" else res_out
    utils.gems_assert_close(compared, ref_out, dtype, equal_nan=True)
    res_cpu = res_out.cpu()
    ref_cpu = ref_out.cpu()
    valid = ~(torch.isnan(res_cpu) | torch.isnan(ref_cpu))
    utils.gems_assert_equal(
        torch.signbit(res_cpu)[valid],
        torch.signbit(ref_cpu)[valid],
    )


@pytest.mark.ldexp
@pytest.mark.skipif(
    flag_gems.vendor_name in ("ascend", "tsingmicro"),
    reason="The backend does not support complex tensors",
)
def test_ldexp_complex():
    self = utils.randn((19, 7), dtype=torch.complex64, device=flag_gems.device)
    other = utils.randn((7,), dtype=torch.complex64, device=flag_gems.device)
    ref_self = _to_reference(self, True)
    ref_other = _to_reference(other, True)
    ref_out = torch.ops.aten.ldexp.Tensor(ref_self, ref_other)

    res_out = flag_gems.ldexp(self, other)

    utils.gems_assert_close(res_out, ref_out, torch.complex64)


@pytest.mark.ldexp_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ldexp_out_alias_resize_and_stride(dtype):
    self = torch.randn((11, 37), dtype=dtype, device=flag_gems.device)
    other = torch.randint(-8, 9, (37,), device=flag_gems.device, dtype=torch.int32)

    ref_self = _to_reference(self)
    ref_other = _to_reference(other)
    ref_storage = torch.empty((37, 11), dtype=dtype, device=ref_self.device)
    ref_out_buf = ref_storage.T
    ref_out = torch.ops.aten.ldexp.out(ref_self, ref_other, out=ref_out_buf)

    storage = torch.empty((37, 11), dtype=dtype, device=flag_gems.device)
    res_out_buf = storage.T
    res_out = flag_gems.ldexp_out(self, other, out=res_out_buf)

    assert ref_out is ref_out_buf
    assert res_out is res_out_buf
    assert res_out.dtype == ref_out.dtype
    assert res_out.stride() == (1, 11)
    utils.gems_assert_close(res_out, ref_out, dtype)

    ref_empty_out = torch.empty((0,), dtype=dtype, device=ref_self.device)
    ref_resized = torch.ops.aten.ldexp.out(ref_self, ref_other, out=ref_empty_out)
    empty_out = torch.empty((0,), dtype=dtype, device=flag_gems.device)
    resized = flag_gems.ldexp_out(self, other, out=empty_out)
    assert ref_resized is ref_empty_out
    assert resized is empty_out
    assert resized.shape == ref_resized.shape
    utils.gems_assert_close(resized, ref_resized, dtype)


@pytest.mark.ldexp_out
@pytest.mark.parametrize(
    "out_dtype",
    [torch.float16, torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)],
)
def test_ldexp_out_dtype_casting(out_dtype):
    if cfg.TO_CPU and out_dtype != torch.float32:
        pytest.skip("ATen CPU ldexp.out does not support dynamic output dtype casting")
    self = torch.randn((17,), dtype=torch.float32, device=flag_gems.device)
    other = torch.randint(-4, 5, (17,), dtype=torch.int32, device=flag_gems.device)
    ref_self = _to_reference(self)
    ref_other = _to_reference(other)
    if _cpu_reference:
        # Kunlunxin's native out kernel raises for a dtype-casting output, so
        # validate the cast through the functional overload instead.
        ref_out = torch.ldexp(ref_self, ref_other).to(out_dtype)
    else:
        ref_out_buf = torch.empty((17,), dtype=out_dtype, device=ref_self.device)
        ref_out = torch.ops.aten.ldexp.out(ref_self, ref_other, out=ref_out_buf)
        assert ref_out is ref_out_buf
    out = torch.empty((17,), dtype=out_dtype, device=flag_gems.device)

    result = flag_gems.ldexp_out(self, other, out=out)

    assert result is out
    assert result.dtype == ref_out.dtype
    utils.gems_assert_close(result, ref_out, out_dtype)


@pytest.mark.ldexp_out
def test_ldexp_out_aliasing():
    self = torch.randn((17,), device=flag_gems.device)
    other = torch.randint(-4, 5, (17,), dtype=torch.int32, device=flag_gems.device)
    ref_self = _to_reference(self)
    ref_other = _to_reference(other)

    ref_result = torch.ops.aten.ldexp.out(ref_self, ref_other, out=ref_self)
    result = flag_gems.ldexp_out(self, other, out=self)

    assert ref_result is ref_self
    assert result is self
    utils.gems_assert_close(result, ref_result, torch.float32)


@pytest.mark.ldexp_out
def test_ldexp_out_rejects_partial_overlap():
    ref_storage = torch.randn((18,))
    ref_self = ref_storage[:-1]
    ref_out = ref_storage[1:]
    ref_other = torch.ones((17,), dtype=torch.int32)
    with pytest.raises(RuntimeError):
        torch.ops.aten.ldexp.out(ref_self, ref_other, out=ref_out)

    storage = torch.randn((18,), device=flag_gems.device)
    self = storage[:-1]
    out = storage[1:]
    other = torch.ones((17,), dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.ldexp_out(self, other, out=out)


@pytest.mark.ldexp_out
def test_ldexp_out_rejects_device_mismatch():
    self = torch.randn((17,), device=flag_gems.device)
    other = torch.ones((17,), dtype=torch.int32, device=flag_gems.device)
    wrong_device = "meta" if self.device.type == "cpu" else "cpu"
    out = torch.empty((17,), device=wrong_device)
    ref_self = _to_reference(self)
    ref_other = _to_reference(other)
    ref_out = torch.empty((17,), device="meta")
    with pytest.raises(RuntimeError):
        torch.ops.aten.ldexp.out(ref_self, ref_other, out=ref_out)
    with pytest.raises(RuntimeError):
        flag_gems.ldexp_out(self, other, out=out)


@pytest.mark.ldexp_out
def test_ldexp_out_rejects_invalid_dtype():
    self = torch.randn((17,), device=flag_gems.device)
    other = torch.randint(-4, 5, (17,), device=flag_gems.device)
    out = torch.empty((17,), dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.ldexp_out(self, other, out=out)


_LDEXP_BACKWARD_DTYPES = [torch.float32] + (
    [torch.float64] if utils.fp64_is_supported else []
)


@pytest.mark.ldexp_backward
@pytest.mark.parametrize("dtype", _LDEXP_BACKWARD_DTYPES)
def test_ldexp_backward_int_exponent(dtype):
    self = torch.randn(1024, dtype=dtype, device=flag_gems.device)
    other = torch.randint(0, 4, (1024,), device=flag_gems.device)
    self.requires_grad_(True)

    res_out = flag_gems.ldexp(self, other)
    out_grad = torch.randn_like(res_out)
    (res_dself,) = torch.autograd.grad(res_out, self, out_grad)

    ref_self = _to_reference(self, False).double().requires_grad_(True)
    ref_other = _to_reference(other, False)
    ref_out = torch.ldexp(ref_self, ref_other)
    (ref_dself,) = torch.autograd.grad(
        ref_out, ref_self, _to_reference(out_grad, True).double()
    )
    utils.gems_assert_close(res_dself, ref_dself, dtype)

    res_d, res_o = flag_gems.ldexp_backward(out_grad, self.detach(), other)
    utils.gems_assert_close(res_d, ref_dself, dtype)
    assert res_o is None


@pytest.mark.ldexp_backward
@pytest.mark.parametrize("dtype", _LDEXP_BACKWARD_DTYPES)
def test_ldexp_backward_float_exponent(dtype):
    self = torch.randn(1024, dtype=dtype, device=flag_gems.device)
    other = torch.randn(1024, dtype=dtype, device=flag_gems.device)
    self.requires_grad_(True)
    other.requires_grad_(True)

    res_out = flag_gems.ldexp(self, other)
    out_grad = torch.randn_like(res_out)
    res_dself, res_dother = torch.autograd.grad(res_out, (self, other), out_grad)

    ref_self = _to_reference(self, False).double().requires_grad_(True)
    ref_other = _to_reference(other, False).double().requires_grad_(True)
    ref_out = torch.ldexp(ref_self, ref_other)
    ref_dself, ref_dother = torch.autograd.grad(
        ref_out,
        (ref_self, ref_other),
        _to_reference(out_grad, True).double(),
    )
    utils.gems_assert_close(res_dself, ref_dself, dtype)
    utils.gems_assert_close(res_dother, ref_dother, dtype)

    res_d, res_o = flag_gems.ldexp_backward(out_grad, self.detach(), other.detach())
    utils.gems_assert_close(res_d, ref_dself, dtype)
    utils.gems_assert_close(res_o, ref_dother, dtype)


@pytest.mark.parametrize(
    "op_name",
    [
        pytest.param("igamma", marks=pytest.mark.igamma),
        pytest.param("igammac", marks=pytest.mark.igammac),
        pytest.param("im2col", marks=pytest.mark.im2col),
        pytest.param("index_add", marks=pytest.mark.index_add),
        pytest.param("kthvalue", marks=pytest.mark.kthvalue),
        pytest.param("ldexp.Tensor", marks=pytest.mark.ldexp),
        pytest.param("lgamma", marks=pytest.mark.lgamma),
        pytest.param("rad2deg", marks=pytest.mark.rad2deg),
    ],
)
def test_autograd_fallthrough_dispatch_registration(op_name):
    _, kernel, _, dispatch_keys = next(
        item for item in flag_gems._FULL_CONFIG if item[0] == op_name
    )
    with torch.library._scoped_library("aten", "IMPL") as lib:
        op_registrar = flag_gems.GeneralOpRegistrar((), lib=lib)
        op_registrar.register_impl(op_name, kernel, dispatch_keys)
        assert dispatch_keys == (
            (f"Autograd{op_registrar.reg_key}", torch.library.fallthrough_kernel),
        )
