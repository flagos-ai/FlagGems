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

import contextlib

import pytest
import torch

import flag_gems
from flag_gems.testing.reference import get_candidate

from . import accuracy_utils as utils


@pytest.mark.negative
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.negative(ref_inp)
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_negative_low_precision(shape, dtype):
    # Native negative is implemented for int8/uint8; uint8 negation wraps
    # around modulo 256, which the kernel reproduces through the same
    # two's-complement semantics.
    if flag_gems.vendor_name == "enflame" and dtype == torch.uint8 and not utils.TO_CPU:
        pytest.skip(
            "enflame device aten::negative does not support uint8 "
            "(TOPSATEN_STATUS_NOT_SUPPORT abort); the FlagGems kernel passes "
            "with the CPU reference"
        )
    if dtype == torch.uint8:
        inp = torch.randint(0, 200, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.negative(ref_inp)
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_negative_fp8(shape, dtype):
    # Native CUDA negative is not implemented for fp8; FlagGems supports it
    # (negation in float32 with an fp8 store), so the reference runs through
    # float32 and is quantized back to the fp8 result dtype.
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_out = torch.negative(utils.to_reference(inp.float())).to(dtype)
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)


# complex32 is left out: the reference of it has no kernel on every backend.
COMPLEX_DTYPES = [
    pytest.param(torch.complex64, marks=utils._SKIP_COMPLEX),
    pytest.param(torch.complex128, marks=[utils._SKIP_COMPLEX, utils._SKIP_FP64]),
]
# A complex view can carry a lazy conjugate bit, a lazy negative bit or both.
LAZY_BITS = ["conj", "neg", "conj_neg"]
# The negative of Ascend, Cambricon, Enflame GCU400, Evas and Kunlunxin is a vendor
# kernel that reads the storage of its input.
_GENERIC_NEGATIVE = flag_gems.negative.__module__ == "flag_gems.ops.negative"
_GENERIC_ONLY = pytest.mark.skipif(
    not _GENERIC_NEGATIVE, reason="the negative of this backend is a vendor kernel"
)


def _complex_input(shape, dtype):
    """A complex tensor on the device, and a CPU tensor with the same values."""
    reference = torch.randn(shape, dtype=dtype, device="cpu")
    return reference.to(flag_gems.device), reference.clone()


def _lazy_view(base, bits):
    """A view of ``base`` that stands for its conjugate, its negation or both."""
    view = base.conj() if "conj" in bits else base
    return torch._neg_view(view) if "neg" in bits else view


@contextlib.contextmanager
def _registered(names):
    """Register the FlagGems operators ``names`` for ATen inside the block."""
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=names)
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


@pytest.mark.negative
@_GENERIC_ONLY
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_negative_complex(shape, dtype):
    # Triton has no complex type: the tensor is negated through its real and
    # imaginary parts.
    inp, ref_inp = _complex_input(shape, dtype)

    ref_out = torch.negative(ref_inp)
    res_out = get_candidate("negative", reference=torch.negative)(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_negative_complex_transposed(dtype):
    base, ref_base = _complex_input((47, 31), dtype)

    ref_out = torch.negative(ref_base.t())
    res_out = get_candidate("negative", reference=torch.negative)(base.t())

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_negative_complex_keeps_the_sign_of_a_zero(dtype):
    # Both parts are negated each, a zero with its sign: the sign bit of each part is
    # flipped. That is the result of ATen on the device; on the CPU its vectorized part
    # computes 0 - x and gives +0.0 for a zero of either sign.
    real = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.0, 2.0])
    imag = torch.tensor([0.0, -0.0, 0.0, 0.0, -3.0, -0.0])
    inp = torch.complex(real, imag).to(dtype).to(flag_gems.device)

    res_out = torch.view_as_real(
        get_candidate("negative", reference=torch.negative)(inp).cpu()
    )

    bits = torch.int32 if dtype == torch.complex64 else torch.int64
    sign_bit = -(2 ** (bits.itemsize * 8 - 1))
    assert torch.equal(
        res_out.view(bits), torch.view_as_real(inp.cpu()).view(bits) ^ sign_bit
    )


@pytest.mark.negative
@_GENERIC_ONLY
@pytest.mark.parametrize("bits", LAZY_BITS)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_negative_complex_lazy_view(dtype, bits):
    """A view with a lazy bit is negated for the values it stands for."""
    base, ref_base = _complex_input((16, 7), dtype)

    view = _lazy_view(base, bits)
    ref_out = torch.negative(_lazy_view(ref_base, bits))
    res_out = get_candidate("negative", reference=torch.negative)(view)

    assert not res_out.is_conj() and not res_out.is_neg()
    utils.gems_assert_equal(res_out, ref_out)
    assert (view.is_conj(), view.is_neg()) == ("conj" in bits, "neg" in bits)


@pytest.mark.negative
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative_negative_view(dtype):
    # torch._neg_view sets a bit on an alias: the storage keeps the values without the
    # sign. Negating it again gives the stored values in a tensor without the bit.
    inp = torch.randn((16, 7), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.negative(torch._neg_view(ref_inp))
    res_out = get_candidate("negative", reference=torch.negative)(torch._neg_view(inp))

    assert not res_out.is_neg()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_negative_complex_registered(dtype):
    """Through the registered operator: ``torch.negative`` and ``Tensor.negative`` take it."""
    reference = torch.randn((16, 7), dtype=dtype)
    inp = reference.to(flag_gems.device)

    with _registered(["negative"]):
        res_out = torch.negative(inp)
        method_out = inp.negative()

    utils.gems_assert_equal(res_out, torch.negative(reference))
    utils.gems_assert_equal(method_out, res_out.cpu())
