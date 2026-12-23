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
