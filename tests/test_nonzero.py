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

import math
import random
import time

import pytest
import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.ops.nonzero import nonzero as generic_nonzero
from flag_gems.utils import triton_lang_extension as ext

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    NONZERO_SHAPES = [(2, 32)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    NONZERO_SHAPES = utils.REDUCTION_SHAPES + [(2637,)]

random.seed(time.time() // 100)


@pytest.mark.nonzero
@pytest.mark.parametrize("shape", NONZERO_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES + [torch.bool])
def test_nonzero(shape, dtype):
    cpu_reference = flag_gems.vendor_name == "enflame" and not utils.int64_is_supported
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.int, device=flag_gems.device).to(
            dtype
        )
    elif dtype in utils.INT_DTYPES:
        if cpu_reference:
            # GCU300 cannot cast a default Long randint to Short on device.
            # Generate the same integer distribution in the tested dtype.
            inp = torch.randint(-3, 3, shape, dtype=dtype, device="cpu").to(
                flag_gems.device
            )
            assert inp.dtype == dtype
            assert inp.device.type == torch.device(flag_gems.device).type
        else:
            inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # GCU300 native int64 Eq does not support the strided coordinates.
    # Compare the same input with CPU ATen, without changing the tested call.
    ref_inp = inp.cpu() if cpu_reference else utils.to_reference(inp, False)
    ref_out = torch.nonzero(ref_inp)

    res_out = flag_gems.nonzero(inp)
    if cpu_reference:
        assert res_out.device == inp.device and res_out.dtype == torch.int64
        assert res_out.shape == ref_out.shape and res_out.stride() == ref_out.stride()

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.nonzero
@pytest.mark.parametrize(
    "kind", ["empty", "zero_scalar", "scalar", "strided", "nan", "complex"]
)
def test_nonzero_exact_storage_and_tuple_axes(kind):
    cpu = {
        "empty": torch.empty(0, 3),
        "zero_scalar": torch.tensor(0),
        "scalar": torch.tensor(2),
        "strided": torch.tensor([[0, 2], [128, 0]]).T,
        "nan": torch.tensor([float("nan"), 0.0, 2.0, -0.0]),
        "complex": torch.tensor([2j, 0j, 1 + 0j]),
    }[kind]
    inp = cpu.to(flag_gems.device)
    actual = flag_gems.nonzero(inp)
    utils.gems_assert_equal(actual, torch.nonzero(cpu))
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
    assert actual.stride() == (1, actual.shape[0])
    values = flag_gems.nonzero(inp, as_tuple=True)
    expected = torch.nonzero(cpu, as_tuple=True)
    assert len(values) == len(expected)
    for value, coord in zip(values, expected):
        utils.gems_assert_equal(value, coord)
        assert value.stride() == (1,)


@pytest.mark.nonzero
@pytest.mark.parametrize("shape", [(3, 7), (0, 7)])
def test_nonzero_uses_aten_output_strides(shape):
    x = torch.arange(math.prod(shape), dtype=torch.int64).reshape(shape)
    expected = torch.nonzero(x)
    actual = flag_gems.nonzero(x.to(flag_gems.device))
    assert actual.stride() == expected.stride()
    utils.gems_assert_equal(actual, expected)


@pytest.mark.nonzero
@pytest.mark.parametrize("n", [1, 511, 512, 513, 1025, 2047, 2048, 2049, 4097])
@pytest.mark.parametrize("step", [1, 3])
def test_nonzero_dynamic_tile_boundaries(n, step):
    # Keep the allocation offset nonzero, including for contiguous views.
    data = torch.arange(2 * n + 1, dtype=torch.int32) % step
    x = data[1:].view(2, n)
    inp = data.to(flag_gems.device)[1:].view(2, n)
    expected = torch.nonzero(x)
    actual = flag_gems.nonzero(inp)
    utils.gems_assert_equal(actual, expected)
    assert actual.stride() == (1, expected.shape[0])
    assert (
        actual.untyped_storage().nbytes() == expected.numel() * expected.element_size()
    )
    axes = flag_gems.nonzero_numpy(inp)
    assert len(axes) == 2
    for axis, ref in zip(axes, expected.unbind(1)):
        utils.gems_assert_equal(axis, ref)


@pytest.mark.nonzero
@pytest.mark.parametrize("negative", [False, True])
def test_nonzero_conjugate_view(negative):
    # The sign and conjugate bits do not affect membership. Build actual
    # views on the device so a host transfer cannot materialize the flags.
    host = torch.tensor(
        [[0j, 0.25j, 0j], [0.125 + 0j, 0j, complex(float("nan"), 0)]],
        dtype=torch.complex64,
    )
    inp = host.to(flag_gems.device).T.conj()
    if negative:
        inp = inp._neg_view()
    assert inp.is_conj() and inp.is_neg() == negative
    for as_tuple in (False, True):
        actual = flag_gems.nonzero(inp, as_tuple=as_tuple)
        expected = torch.nonzero(host.T, as_tuple=as_tuple)
        if as_tuple:
            assert len(actual) == len(expected)
            for axis, ref in zip(actual, expected):
                utils.gems_assert_equal(axis.cpu(), ref)
        else:
            assert actual.stride() == expected.stride()
            utils.gems_assert_equal(actual.cpu(), expected)
    assert inp.is_conj() and inp.is_neg() == negative


@pytest.mark.nonzero
@pytest.mark.nonzero_numpy
@pytest.mark.parametrize("shape", [(513, 1024), (69, 8192), (351, 1536)])
def test_nonzero_matrix_all_and_one_missing(shape):
    rows, width = shape
    data = torch.ones(rows, width, dtype=torch.int32)
    for missing in (False, True):
        if missing:
            data[rows // 2, -1] = 0
        ref = torch.nonzero(data)
        inp = data.to(flag_gems.device)
        result = flag_gems.nonzero(inp)
        axes = flag_gems.nonzero_numpy(inp)
        assert result.shape == ref.shape and result.stride() == ref.stride()
        assert result.untyped_storage().nbytes() == ref.numel() * ref.element_size()
        utils.gems_assert_equal(result.cpu(), ref)
        assert len(axes) == 2
        for axis, expected in zip(axes, ref.unbind(1)):
            assert axis.is_contiguous() and axis.dtype == torch.int64
            utils.gems_assert_equal(axis.cpu(), expected)


@pytest.mark.nonzero
@pytest.mark.nonzero_numpy
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame" or utils.int64_is_supported,
    reason="GCU300 complex strided predicate contract",
)
@pytest.mark.parametrize("layout", ["transpose", "strided", "offset", "expanded"])
@pytest.mark.parametrize("negative", [False, True])
def test_nonzero_complex_strided_predicate(layout, negative):
    # Construct the actual view on-device; sign and conjugate metadata do not
    # affect membership, even for non-finite components and fractional values.
    host = torch.tensor(
        [
            [0j, complex(-0.0, 0.0), 0.125j, 0j],
            [0.25 + 0j, complex(float("nan"), 0.0), 0j, 0.25j],
            [complex(0.0, float("inf")), 0j, -0.5 + 0j, 0j],
        ],
        dtype=torch.complex64,
    )

    def transform(x):
        if layout == "transpose":
            return x.T
        if layout == "strided":
            return x[:, ::2]
        if layout == "offset":
            return x[1:, 1:]
        return x[:1].expand(5, -1)

    storage = host.to(flag_gems.device)
    before = torch.view_as_real(storage).cpu().view(torch.int32)
    inp = transform(storage).conj()
    if negative:
        inp = inp._neg_view()
    assert inp.is_conj() and inp.is_neg() == negative
    assert not inp.is_contiguous()
    gold = torch.nonzero(transform(host))
    out = flag_gems.nonzero(inp)
    assert out.device == inp.device and out.stride() == gold.stride()
    assert out.untyped_storage().nbytes() == gold.numel() * gold.element_size()
    utils.gems_assert_equal(out.cpu(), gold)
    for axes in (flag_gems.nonzero(inp, as_tuple=True), flag_gems.nonzero_numpy(inp)):
        assert len(axes) == gold.shape[1]
        for axis, ref in zip(axes, gold.unbind(1)):
            assert axis.device == inp.device and axis.dtype == torch.int64
            utils.gems_assert_equal(axis.cpu(), ref)
    utils.gems_assert_equal(torch.view_as_real(storage).cpu().view(torch.int32), before)
    assert inp.is_conj() and inp.is_neg() == negative


@pytest.mark.nonzero
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA compact provider")
@pytest.mark.parametrize("shape", [(17,), (2, 2049), (3, 5, 19), (2, 3, 7, 11)])
@pytest.mark.parametrize("kind", ["empty_selection", "mixed", "dense"])
def test_nonzero_musa_compact_provider(shape, kind):
    n = math.prod(shape)
    cpu = torch.arange(n + 1, dtype=torch.float32)[1:].reshape(shape)
    if kind == "empty_selection":
        cpu.zero_()
    elif kind == "mixed":
        cpu[(cpu % 5) == 0] = 0
    backing = torch.empty(n + 1, dtype=cpu.dtype, device=flag_gems.device)
    inp = backing[1:].view(shape)
    inp.copy_(cpu.to(inp.device))
    assert inp.is_contiguous() and inp.storage_offset() == 1
    for x in (inp, inp._neg_view()):
        expected = torch.nonzero(cpu)
        result = flag_gems.nonzero(x)
        assert result.device == inp.device and result.dtype == torch.int64
        assert result.shape == expected.shape and result.stride() == expected.stride()
        assert (
            result.untyped_storage().nbytes() == result.numel() * result.element_size()
        )
        utils.gems_assert_equal(result.cpu(), expected)
        axes = flag_gems.nonzero(x, as_tuple=True)
        for axis, ref in zip(axes, expected.unbind(1)):
            assert axis.stride() == (1,)
            utils.gems_assert_equal(axis.cpu(), ref)


@triton.jit
def _nonzero_column_offsets(out, count):
    for col in tl.static_range(4):
        tl.store(out + col, ext.column_offset(count, col))


@pytest.mark.nonzero
@pytest.mark.nonzero_numpy
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "mthreads", "metax"),
    reason="64-bit coordinate writers",
)
@pytest.mark.parametrize("count", [715827882, 715827883, 805306368, 2**31 - 1])
def test_nonzero_wide_column_offsets(count):
    # Exercise the production index expression at the int32 boundary
    # without allocating a 24 GiB result or dereferencing a wrapped address.
    offsets = torch.empty(4, dtype=torch.int64, device=flag_gems.device)
    _nonzero_column_offsets[(1,)](offsets, count)
    expected = torch.arange(4, dtype=torch.int64) * count
    utils.gems_assert_equal(offsets.cpu(), expected)


@pytest.mark.nonzero
@pytest.mark.parametrize("shape", [(0,), (3, 0), (2, 0, 3)])
@pytest.mark.parametrize("as_tuple", [False, True])
def test_nonzero_empty(shape, as_tuple):
    inp = torch.empty(shape, dtype=torch.bool, device=flag_gems.device)
    ref = torch.nonzero(utils.to_reference(inp), as_tuple=as_tuple)
    out = generic_nonzero(inp, as_tuple=as_tuple)

    if as_tuple:
        assert isinstance(out, tuple)
        assert len(out) == len(ref)
        for actual, expected in zip(out, ref):
            assert actual.device == inp.device
            utils.gems_assert_equal(actual, expected)
    else:
        assert out.device == inp.device
        utils.gems_assert_equal(out, ref)
