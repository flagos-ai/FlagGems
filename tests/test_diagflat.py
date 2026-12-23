# Copyright 2026, The FlagOS Contributors.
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

# ``diagflat`` flattens its input first, so only the element count matters for
# the kernel; the ranks here just confirm the C-order flatten. Sizes straddle
# the two internal crossovers: the fused tile path (m * m <= 2 ** 21) and the
# separate fill + scatter path above it.
DIAGFLAT_SHAPES = [
    (),
    (0,),
    (1,),
    (64,),
    (1024,),
    (4096,),
    (32, 32),
    (16, 16, 16),
]

# 0 exercises the main diagonal, +/-3 the short off-diagonals, and +/-1024 an
# offset large enough to dominate the output extent (m = n + |offset|).
DIAGFLAT_OFFSETS = [0, 3, -3, 1024, -1024]


def _make_input(shape, dtype):
    if dtype in utils.FLOAT_DTYPES:
        return torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    return torch.randint(0, 0x7FFF, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )


def _assert_diagflat_equal(res_out, ref_inp, offset):
    # kunlunxin native diagflat leaves the output of an empty input
    # uninitialized: there is nothing to scatter and the device kernel does not
    # zero-fill, so the on-device reference is dirty memory.  The zero-fill
    # contract is only defined by the CPU reference, so compare against it.
    if flag_gems.vendor_name == "kunlunxin" and ref_inp.numel() == 0:
        utils.gems_assert_equal(res_out.cpu(), torch.diagflat(ref_inp.cpu(), offset))
        return
    utils.gems_assert_equal(res_out, torch.diagflat(ref_inp, offset))


def _reference_operand(t):
    if flag_gems.vendor_name == "kunlunxin":
        # XPU aten diagflat (aten::diag) has no autograd kernel, so the whole
        # reference graph, gradients included, has to run on CPU.
        return t.cpu()
    return utils.to_reference(t, False)


def _reference_leaf(t, clone=False):
    src = t.detach().clone() if clone else t.detach()
    return _reference_operand(src).requires_grad_()


def _assert_grad_equal(inp, ref_inp):
    grad = inp.grad.cpu() if flag_gems.vendor_name == "kunlunxin" else inp.grad
    utils.gems_assert_equal(grad, ref_inp.grad)


@pytest.mark.diagflat
@pytest.mark.parametrize("shape", DIAGFLAT_SHAPES)
@pytest.mark.parametrize("offset", DIAGFLAT_OFFSETS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_diagflat(shape, offset, dtype):
    inp = _make_input(shape, dtype)

    ref_inp = utils.to_reference(inp)
    res_out = flag_gems.diagflat(inp, offset)

    # diagflat only moves elements and writes exact zeros, so the result must
    # match bit for bit rather than within a tolerance.
    _assert_diagflat_equal(res_out, ref_inp, offset)


@pytest.mark.diagflat
@pytest.mark.parametrize("shape", DIAGFLAT_SHAPES)
@pytest.mark.parametrize("offset", [0, 3, -3])
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BOOL_TYPES)
def test_diagflat_int_bool(shape, offset, dtype):
    inp = _make_input(shape, dtype)

    ref_inp = utils.to_reference(inp)
    res_out = flag_gems.diagflat(inp, offset)

    _assert_diagflat_equal(res_out, ref_inp, offset)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 2, -2])
def test_diagflat_element_order(offset):
    # A strictly increasing int32 ramp: any transposition of the diagonal or a
    # wrong flatten order changes the result, which randn inputs could mask.
    inp = torch.arange(1, 25, dtype=torch.int32, device=flag_gems.device).reshape(
        2, 3, 4
    )

    ref_inp = utils.to_reference(inp)
    ref_out = torch.diagflat(ref_inp, offset)
    res_out = flag_gems.diagflat(inp, offset)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 3, -3])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_diagflat_non_contiguous(offset, dtype):
    # The kernel reads the flattened input through its element stride, so a
    # zero-copy strided view must give the same answer as a contiguous copy.
    base = torch.randn((48,), dtype=dtype, device=flag_gems.device)
    inp = base[::2]
    assert not inp.is_contiguous()

    ref_inp = utils.to_reference(inp)
    ref_out = torch.diagflat(ref_inp, offset)
    res_out = flag_gems.diagflat(inp, offset)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 3, -3])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_diagflat_transposed(offset, dtype):
    # A transposed 2-D view flattens in a different memory order than its
    # storage, which checks the reshape rather than the stride arithmetic.
    inp = torch.randn((8, 12), dtype=dtype, device=flag_gems.device).T
    assert not inp.is_contiguous()

    ref_inp = utils.to_reference(inp)
    ref_out = torch.diagflat(ref_inp, offset)
    res_out = flag_gems.diagflat(inp, offset)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.diagflat
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_diagflat_nan_inf(dtype):
    inp = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 1.5],
        dtype=dtype,
        device=flag_gems.device,
    )

    ref_inp = utils.to_reference(inp)
    ref_out = torch.diagflat(ref_inp, 1)
    res_out = flag_gems.diagflat(inp, 1)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.diagflat
def test_diagflat_default_offset():
    inp = torch.randn((128,), device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.diagflat(ref_inp)
    res_out = flag_gems.diagflat(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 3, -3])
def test_diagflat_backward(offset):
    inp = torch.randn((64,), device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_leaf(inp)

    m = 64 + abs(offset)
    weight = torch.arange(m * m, device=flag_gems.device, dtype=torch.float32).reshape(
        m, m
    )
    ref_weight = _reference_operand(weight)

    (torch.diagflat(ref_inp, offset) * ref_weight).sum().backward()
    (flag_gems.diagflat(inp, offset) * weight).sum().backward()

    _assert_grad_equal(inp, ref_inp)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 2, -2])
def test_diagflat_backward_sum(offset):
    # torch.sum's backward hands the custom Function a stride-0 expanded grad,
    # which the gather kernel must materialise instead of flat-addressing.
    inp = torch.randn((32,), device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_leaf(inp, clone=True)

    torch.diagflat(ref_inp, offset).sum().backward()
    flag_gems.diagflat(inp, offset).sum().backward()

    _assert_grad_equal(inp, ref_inp)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 3, -3])
def test_diagflat_backward_non_contiguous_grad(offset):
    # Multiplying by a transposed weight makes the incoming grad_out a
    # non-contiguous view, which the flat-addressed gather must materialise.
    inp = torch.randn((16,), device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_leaf(inp, clone=True)

    m = 16 + abs(offset)
    weight = torch.randn((m, m), device=flag_gems.device)
    ref_weight = _reference_operand(weight)
    assert not weight.T.is_contiguous()

    (torch.diagflat(ref_inp, offset) * ref_weight.T).sum().backward()
    (flag_gems.diagflat(inp, offset) * weight.T).sum().backward()

    _assert_grad_equal(inp, ref_inp)


@pytest.mark.diagflat
@pytest.mark.skipif(not utils.complex_is_supported, reason="complex unsupported")
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU aten sum aborts on complex64 (op_aten_sum: data type combination not support)",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="XPU aten sum does not implement complex64 (xdnn_pytorch: kcomplex64 is unsupported)",
)
@pytest.mark.parametrize("offset", [0, 2])
def test_diagflat_backward_complex_sum(offset):
    # A stride-0 complex grad used to fail the complex-to-real view in backward.
    inp = torch.randn(
        (8,), dtype=torch.complex64, device=flag_gems.device, requires_grad=True
    )
    ref_inp = utils.to_reference(inp.detach().clone(), False).requires_grad_()

    grad = torch.ones((), dtype=torch.complex64, device=ref_inp.device)
    torch.diagflat(ref_inp, offset).sum().backward(grad)
    flag_gems.diagflat(inp, offset).sum().backward(grad)

    utils.gems_assert_equal(inp.grad, ref_inp.grad)


@pytest.mark.diagflat
@pytest.mark.parametrize("offset", [0, 3])
def test_diagflat_large_output_is_deterministic(offset):
    # Above the fused-tile crossover a single kernel both zeroes a span and
    # writes the diagonal cells inside it. The two stores come from different
    # lanes of the same block, so without a barrier a few diagonal cells are
    # nondeterministically left at zero. One pass hits only a handful of the
    # 16 M cells, hence the repeats.
    inp = torch.randn((4096,), device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.diagflat(ref_inp, offset)

    for _ in range(8):
        utils.gems_assert_equal(flag_gems.diagflat(inp, offset), ref_out)


@pytest.mark.diagflat
def test_diagflat_rejects_non_int_offset():
    inp = torch.randn((8,), device=flag_gems.device)

    with pytest.raises(TypeError):
        flag_gems.diagflat(inp, 1.5)
