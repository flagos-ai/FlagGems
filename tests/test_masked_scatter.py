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

import random
import time
from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    THRESHOLD_SHAPE = [(0.3, utils.REDUCTION_SHAPES[0])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    THRESHOLD_SHAPE = list(zip([0.3, 0.5, 0.7], utils.REDUCTION_SHAPES))

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.masked_scatter
@pytest.mark.parametrize("threshold, shape", THRESHOLD_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_masked_scatter(shape, dtype, threshold):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    numel = mask.sum().item()
    src = torch.randn((numel,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_src = utils.to_reference(src)
    ref_out = torch.masked_scatter(ref_inp, ref_mask, ref_src)
    res_out = flag_gems.masked_scatter(inp, mask, src)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("threshold, shape", THRESHOLD_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_masked_scatter_(shape, dtype, threshold):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    numel = mask.sum().item()
    src = torch.randn((numel,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_src = utils.to_reference(src)
    ref_inp.masked_scatter_(ref_mask, ref_src)
    flag_gems.masked_scatter_(inp, mask, src)

    utils.gems_assert_equal(inp, ref_inp)


# Zero-element inputs have nothing to scatter and must return without building a
# kernel: ``triton.next_power_of_2(0)`` is 0, so the single-pass block size used
# to become ``tl.arange(0, 0)``, which fails to compile. The mask is all-False
# and the source empty; ``((0, 8), (1, 8))`` also covers mask broadcasting.
EMPTY_CASES = [
    ((0,), (0,)),
    ((0, 8), (0, 8)),
    ((2, 0, 8), (2, 0, 8)),
    ((0, 8), (1, 8)),
]


@pytest.mark.masked_scatter
@pytest.mark.parametrize("shape, mask_shape", EMPTY_CASES)
def test_accuracy_masked_scatter_empty(shape, mask_shape):
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    mask = torch.zeros(mask_shape, dtype=torch.bool, device=flag_gems.device)
    src = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    ref_out = torch.masked_scatter(
        utils.to_reference(inp), utils.to_reference(mask), utils.to_reference(src)
    )
    res_out = flag_gems.masked_scatter(inp, mask, src)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.shape == inp.shape


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("shape, mask_shape", EMPTY_CASES)
def test_accuracy_masked_scatter_empty_(shape, mask_shape):
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    mask = torch.zeros(mask_shape, dtype=torch.bool, device=flag_gems.device)
    src = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_src = utils.to_reference(src)
    ref_inp.masked_scatter_(ref_mask, ref_src)
    flag_gems.masked_scatter_(inp, mask, src)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.masked_scatter
def test_masked_scatter_broadcasts_input():
    inp = torch.tensor([[1.0, 2.0, 3.0]])
    mask = torch.tensor([[True, False, True], [False, True, False]])
    src = torch.tensor([7.0, 8.0, 9.0])
    expected = inp.masked_scatter(mask, src)
    actual = flag_gems.masked_scatter(
        inp.to(flag_gems.device), mask.to(flag_gems.device), src.to(flag_gems.device)
    )
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("n", [3, 4103])
def test_masked_scatter_strided_inplace(n):
    initial = torch.arange(2 * n, dtype=torch.float32)
    mask = torch.arange(n) % 2 == 0
    source = torch.arange(n, dtype=torch.float32)
    expected = initial.clone()
    expected[::2].masked_scatter_(mask, source)
    base = initial.to(flag_gems.device)
    view = base[::2]
    result = flag_gems.masked_scatter_(
        view, mask.to(flag_gems.device), source.to(flag_gems.device)
    )
    assert result is view
    utils.gems_assert_equal(base.cpu(), expected)


@pytest.mark.masked_scatter
@pytest.mark.parametrize("size", [1, 4095, 4096, 4097, 4103])
@pytest.mark.parametrize("all_false", [False, True])
def test_masked_scatter_boolean_tail_public(size, all_false):
    inp = torch.arange(size, dtype=torch.float32)
    mask = (
        torch.zeros(size, dtype=torch.bool)
        if all_false
        else torch.arange(size) % 3 == 0
    )
    source = torch.arange(size, dtype=torch.float32) + 100
    expected = torch.ops.aten.masked_scatter.default(inp, mask, source)
    with _registered_dispatch("masked_scatter"):
        assert "masked_scatter" in flag_gems.current_work_registrar.get_all_keys()
        actual = torch.ops.aten.masked_scatter.default(
            inp.to(flag_gems.device),
            mask.to(flag_gems.device),
            source.to(flag_gems.device),
        )
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.masked_scatter_
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "kunlunxin"),
    reason="Host validation before bounded masked scatter",
)
@pytest.mark.parametrize("size", [17, 4097])
def test_masked_scatter_checked_source(size):
    base = torch.arange(size, dtype=torch.float32)
    mask = torch.arange(size) % 3 == 1
    source = -torch.arange(1, int(mask.sum()) + 1, dtype=base.dtype)
    dst = base.to(flag_gems.device)
    selected = mask.to(dst.device)
    values = source.to(dst.device)

    with pytest.raises(RuntimeError, match="too few elements"):
        flag_gems.masked_scatter_(dst, selected, values[:-1])
    utils.gems_assert_equal(dst.cpu(), base)
    flag_gems.masked_scatter_(dst, torch.zeros_like(mask).to(dst.device), values[:0])
    utils.gems_assert_equal(dst.cpu(), base)
    flag_gems.masked_scatter_(dst, selected, values)
    utils.gems_assert_equal(dst.cpu(), base.masked_scatter(mask, source))


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "neg_input, neg_source", [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("length", [3, 7])
def test_masked_scatter_negative_views(dtype, neg_input, neg_source, length):
    data = torch.arange(1, 8, dtype=dtype)
    values = torch.arange(length, dtype=dtype)
    mask = torch.arange(7) % 3 == 0
    expected = torch.masked_scatter(
        -data if neg_input else data, mask, -values if neg_source else values
    )
    bits = -expected if neg_input else expected
    device_mask = mask.to(flag_gems.device)
    storage = values.to(flag_gems.device)
    src = torch._neg_view(storage) if neg_source else storage

    def check(functional, inplace):
        base = data.to(flag_gems.device, copy=True)
        x = torch._neg_view(base) if neg_input else base
        out = functional(x, device_mask, src)
        utils.gems_assert_equal(base.cpu(), data)
        result = inplace(x, device_mask, src)
        assert result is x and result.is_neg() == neg_input
        for actual, ref in [(out, expected), (result, expected), (base, bits)]:
            if flag_gems.vendor_name == "kunlunxin" and actual.is_neg():
                # XPU to CPU can drop the lazy sign without applying it. Read
                # the physical storage and apply the bit independently on CPU.
                host = -torch._neg_view(actual).cpu()
            else:
                host = actual.cpu().resolve_neg()
            utils.gems_assert_equal(host, ref)
            utils.gems_assert_equal(torch.signbit(host), torch.signbit(ref))
        utils.gems_assert_equal(storage.cpu(), values)

    check(flag_gems.masked_scatter, flag_gems.masked_scatter_)
    with _registered_dispatch("masked_scatter", "masked_scatter_"):
        check(torch.masked_scatter, torch.Tensor.masked_scatter_)


_ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend-specific non-contiguous masked_scatter_ regression (Issue #11885)",
)


@pytest.mark.masked_scatter_
@_ASCEND_ONLY
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("n", [7, 1025])
@pytest.mark.parametrize(
    "neg_input, neg_source", [(True, False), (False, True), (True, True)]
)
def test_masked_scatter_strided_negative_views(dtype, n, neg_input, neg_source):
    original = (torch.arange(2 * n) % 17 + 1).to(dtype)
    mask = torch.arange(n) % 3 == 0
    values = torch.arange(int(mask.sum()), dtype=dtype)
    values[1] = -0.0
    expected = original.clone()
    ref = expected[1::2]
    if neg_input:
        ref = torch._neg_view(ref)
    ref.masked_scatter_(mask, -values if neg_source else values)

    base = original.to(flag_gems.device)
    view = base[1::2]
    src = values.to(flag_gems.device)
    if neg_input:
        view = torch._neg_view(view)
    if neg_source:
        src = torch._neg_view(src)
    result = flag_gems.masked_scatter_(view, mask.to(flag_gems.device), src)
    assert result is view and result.is_neg() == neg_input
    actual = base.cpu()
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
def test_masked_scatter_preserves_cpu_negative_dispatch():
    data = torch.tensor([3.0, -5.0, 7.0])
    mask = torch.tensor([False, True, True])
    source = torch.tensor([0.0, 4.0])
    expected = torch.masked_scatter(-data, mask, -source)
    with _registered_dispatch("masked_scatter", "masked_scatter_"):
        base = data.clone()
        view = torch._neg_view(base)
        values = torch._neg_view(source)
        out = torch.masked_scatter(view, mask, values)
        utils.gems_assert_equal(out, expected)
        utils.gems_assert_equal(base, data)
        assert view.masked_scatter_(mask, values) is view
        assert view.is_neg()
        utils.gems_assert_equal(base, -expected)
        utils.gems_assert_equal(torch.signbit(base), torch.signbit(-expected))
