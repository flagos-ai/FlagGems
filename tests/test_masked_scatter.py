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


@pytest.mark.masked_scatter
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
def test_evas_masked_scatter_capture_bounds(monkeypatch):
    x = torch.zeros(4, device=flag_gems.device)
    mask = torch.tensor([True, False, True, False], device=x.device)
    source = torch.tensor([7.0], device=x.device)
    with pytest.raises(RuntimeError, match="Number of elements of source"):
        flag_gems.masked_scatter(x, mask, source)
    # During capture a host count would synchronize. Excess lanes are masked.
    monkeypatch.setattr(torch.lpu, "is_current_stream_capturing", lambda: True)
    actual = flag_gems.masked_scatter(x, mask, source)
    utils.gems_assert_equal(actual, torch.tensor([7.0, 0.0, 0.0, 0.0]))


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


@pytest.mark.masked_scatter
def test_masked_scatter_broadcasts_input():
    inp = torch.tensor([[1.0, 2.0, 3.0]])
    mask = torch.tensor([[True, False, True], [False, True, False]])
    src = torch.tensor([7.0, 8.0, 9.0])
    expected = inp.masked_scatter(mask, src)
    actual = flag_gems.masked_scatter(
        inp.to(flag_gems.device), mask.to(flag_gems.device), src.to(flag_gems.device)
    )
    utils.gems_assert_close(actual, expected, expected.dtype, atol=1e-5)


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
    utils.gems_assert_close(base, expected, expected.dtype, atol=1e-5)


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
    utils.gems_assert_close(actual, expected, expected.dtype, atol=1e-5)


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


# --- Ascend non-contiguous in-place destination regression (Issue #11885) ---
_ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend-specific non-contiguous masked_scatter_ regression (Issue #11885)",
)


@pytest.mark.masked_scatter_
@_ASCEND_ONLY
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_masked_scatter_non_contiguous_(dtype):
    # Issue #11885 minimal repro: sliced strided view base[:, ::2]
    base = torch.zeros((2, 4), dtype=dtype, device=flag_gems.device)
    ref_base = utils.to_reference(base.clone())
    mask = torch.tensor([[True, False], [False, True]], device=flag_gems.device)
    src = torch.tensor([1.0, 2.0], dtype=dtype, device=flag_gems.device)

    view = base[:, ::2]
    assert not view.is_contiguous()
    ref_base[:, ::2].masked_scatter_(utils.to_reference(mask), utils.to_reference(src))
    flag_gems.masked_scatter_(view, mask, src)
    utils.gems_assert_equal(base, ref_base)

    # Sliced strided view with non-zero storage_offset: base[:, 1::2]
    base_off = torch.zeros((2, 4), dtype=dtype, device=flag_gems.device)
    ref_base_off = utils.to_reference(base_off.clone())
    ref_base_off[:, 1::2].masked_scatter_(
        utils.to_reference(mask), utils.to_reference(src)
    )
    flag_gems.masked_scatter_(base_off[:, 1::2], mask, src)
    utils.gems_assert_equal(base_off, ref_base_off)

    # Transposed view with N > 4096 multi-block path.
    large_base = torch.randn((128, 64), dtype=dtype, device=flag_gems.device)
    ref_large_base = utils.to_reference(large_base.clone())
    large_view = large_base.t()
    assert not large_view.is_contiguous()
    large_mask = (
        torch.randn((64, 128), dtype=torch.float32, device=flag_gems.device) < 0.4
    )
    large_src = torch.randn(
        (int(large_mask.sum().item()),), dtype=dtype, device=flag_gems.device
    )

    ref_large_base.t().masked_scatter_(
        utils.to_reference(large_mask), utils.to_reference(large_src)
    )
    flag_gems.masked_scatter_(large_view, large_mask, large_src)
    utils.gems_assert_equal(large_base, ref_large_base)


@pytest.mark.masked_scatter_
@_ASCEND_ONLY
def test_accuracy_masked_scatter_non_contiguous_empty_():
    base = torch.zeros((0, 4), dtype=torch.float32, device=flag_gems.device)
    ref_base = utils.to_reference(base.clone())
    mask = torch.zeros((0, 2), dtype=torch.bool, device=flag_gems.device)
    src = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    ref_base[:, ::2].masked_scatter_(utils.to_reference(mask), utils.to_reference(src))
    flag_gems.masked_scatter_(base[:, ::2], mask, src)
    utils.gems_assert_equal(base, ref_base)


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
@pytest.mark.parametrize("n", [3, 1025, 4097, 4160, 51201, 65536])
@pytest.mark.parametrize("tight", [False, True])
def test_masked_scatter_first_tile_and_tail(n, tight):
    # An all-true storage suffix is outside the logical mask. Counting the
    # suffix or using tile zero's own count as its carry changes the result.
    host = torch.arange(n, dtype=torch.float32)
    backing = torch.ones(n + 2048, dtype=torch.bool)
    backing[:n] = torch.arange(n) % 7 < 4
    length = int(backing[:n].sum()) if tight else n
    src = -torch.arange(1, length + 1, dtype=host.dtype)
    expected = torch.masked_scatter(host, backing[:n], src)
    mask = backing.to(flag_gems.device)[:n]
    inp = host.to(flag_gems.device)
    source = src.to(flag_gems.device)
    result = flag_gems.masked_scatter(inp, mask, source)
    utils.gems_assert_equal(result.cpu(), expected)
    utils.gems_assert_equal(inp.cpu(), host)
    assert flag_gems.masked_scatter_(inp, mask, source) is inp
    utils.gems_assert_equal(inp.cpu(), expected)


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


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.parametrize(
    "left, right", [(False, False), (False, True), (True, False), (True, True)]
)
def test_masked_scatter_exact_source_pair(left, right):
    # Cover every leading prefix, including a genuinely empty source.
    data = torch.tensor([[-0.0, 2.0]], dtype=torch.float16)
    mask = torch.tensor([[left, right]], dtype=torch.bool)
    source = torch.arange(1, 1 + int(left) + int(right), dtype=data.dtype)
    expected = torch.masked_scatter(data, mask, source)
    inp = data.to(flag_gems.device, copy=True)
    select = mask.to(flag_gems.device)
    values = source.to(flag_gems.device)

    out = flag_gems.masked_scatter(inp, select, values)
    utils.gems_assert_equal(out.cpu(), expected)
    utils.gems_assert_equal(inp.cpu(), data)
    assert flag_gems.masked_scatter_(inp, select, values) is inp
    utils.gems_assert_equal(inp.cpu(), expected)
    for actual in (out, inp):
        utils.gems_assert_equal(torch.signbit(actual.cpu()), torch.signbit(expected))


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA checked eager")
@pytest.mark.parametrize("n", [4096, 4097])
def test_masked_scatter_musa_short_source_preserves_destination(n):
    capture = getattr(torch.musa, "is_current_stream_capturing", None)
    if capture is None or capture() is not False:
        pytest.skip("MUSA eager host validation requires a known noncapturing stream")
    host = torch.arange(n, dtype=torch.float32)
    inp = host.to(flag_gems.device)
    mask = torch.ones(n, device=inp.device, dtype=torch.bool)
    source = torch.zeros(n - 1, device=inp.device)
    with _registered_dispatch("masked_scatter", "masked_scatter_"):
        with pytest.raises(RuntimeError, match="source has too few elements"):
            torch.masked_scatter(inp, mask, source)
        with pytest.raises(RuntimeError, match="source has too few elements"):
            inp.masked_scatter_(mask, source)
    utils.gems_assert_equal(inp.cpu(), host)


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.parametrize(
    "inp_shape, mask_shape, density, tight",
    [
        ((64, 256), (64, 1), 0.5, False),
        ((64, 256), (64, 1), 0.5, True),
        ((128, 129), (128, 1), 0.3, True),
        ((2, 32, 512), (2, 32, 1), 0.5, False),
        ((2, 32, 512), (32, 1), 0.5, True),
        ((4, 8, 16, 16), (4, 8, 1, 1), 0.5, False),
        ((32, 2048), (32, 1), 0.0, True),
        ((32, 2048), (32, 1), 1.0, True),
        ((1, 2048), (1, 1), 1.0, True),
        ((20000, 32), (20000, 1), 0.4, False),
        ((20000, 32), (20000, 1), 0.4, True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_masked_scatter_trailing_broadcast_rows(
    inp_shape, mask_shape, density, tight, dtype
):
    gen = torch.Generator().manual_seed(42)
    ref_inp = torch.randn(inp_shape, dtype=dtype, generator=gen)
    if density == 0.0:
        ref_mask = torch.zeros(mask_shape, dtype=torch.bool)
    elif density == 1.0:
        ref_mask = torch.ones(mask_shape, dtype=torch.bool)
    else:
        ref_mask = torch.rand(mask_shape, generator=gen) < density
    broadcast_mask = ref_mask.expand(inp_shape)
    true_elems = int(broadcast_mask.sum().item())
    src_elems = true_elems if tight else ref_inp.numel()
    ref_src = torch.randn((src_elems,), dtype=dtype, generator=gen)

    expected = torch.masked_scatter(ref_inp, ref_mask, ref_src)
    inp = ref_inp.to(flag_gems.device)
    mask = ref_mask.to(flag_gems.device)
    src = ref_src.to(flag_gems.device)

    out = flag_gems.masked_scatter(inp, mask, src)
    utils.gems_assert_equal(out.cpu(), expected)
    utils.gems_assert_equal(inp.cpu(), ref_inp)

    assert flag_gems.masked_scatter_(inp, mask, src) is inp
    utils.gems_assert_equal(inp.cpu(), expected)


@pytest.mark.masked_scatter
def test_masked_scatter_trailing_broadcast_input_broadcast():
    ref_inp = torch.randn((1, 128), dtype=torch.bfloat16)
    ref_mask = torch.tensor([[True], [False], [True], [True]], dtype=torch.bool)
    ref_src = torch.randn((3 * 128 + 7,), dtype=torch.bfloat16)
    expected = torch.masked_scatter(ref_inp, ref_mask, ref_src)
    actual = flag_gems.masked_scatter(
        ref_inp.to(flag_gems.device),
        ref_mask.to(flag_gems.device),
        ref_src.to(flag_gems.device),
    )
    utils.gems_assert_equal(actual.cpu(), expected)
