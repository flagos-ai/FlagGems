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

if cfg.QUICK_MODE:
    ZERO_SHAPES = [(2, 3)]
else:
    ZERO_SHAPES = [(2, 3), (128, 256), (512, 512)]


@pytest.mark.zero
@pytest.mark.parametrize("shape", ZERO_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_zero(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    act_x = x.clone()

    ref_out = torch.ops.aten.zero(ref_x)
    act_out = flag_gems.zero(act_x)

    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.zero
@pytest.mark.parametrize("shape", ZERO_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_zero_small_int(shape, dtype):
    # ATen zero is a fill-0 kernel for every dtype including int8/uint8;
    # the output keeps the input dtype.
    x = torch.randint(-128, 128, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_x = utils.to_reference(x)
    act_x = x.clone()

    ref_out = torch.ops.aten.zero(ref_x)
    act_out = flag_gems.zero(act_x)

    assert act_out.dtype == dtype
    utils.gems_assert_equal(act_out, ref_out)


@pytest.mark.zero
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("shape", [(32, 17)])
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_zero_float8(shape, dtype):
    # ATen zero is a fill-0 for float8 as well; all-zero byte patterns are
    # exact, so compare at the byte level.
    x = torch.ones(32, 17, dtype=dtype, device=flag_gems.device)
    act_x = x.clone()

    ref_out = torch.ops.aten.zero(utils.to_reference(x))
    act_out = flag_gems.zero(act_x)

    assert act_out.dtype == dtype
    utils.gems_assert_equal(act_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.zero_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.BOOL_TYPES + utils.ALL_INT_DTYPES + utils.ALL_FLOAT_DTYPES
)
def test_zero_(shape, dtype):
    out = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    ref_out = utils.to_reference(out)
    ref_out.zero_()

    flag_gems.zero_(out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.zero_out
@pytest.mark.parametrize("shape", ZERO_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_zero_out(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    act_x = x.clone()

    ref_out = torch.ops.aten.zero.out(ref_x, out=ref_x)
    act_out = flag_gems.zero_out(act_x, out=act_x)

    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.zero_
@pytest.mark.parametrize(
    "dtype", utils.BOOL_TYPES + utils.ALL_INT_DTYPES + utils.ALL_FLOAT_DTYPES
)
@pytest.mark.parametrize("view", ["cols", "step", "column"])
def test_zero__non_contiguous_view(dtype, view):
    """`zero_` must write only inside a non-contiguous view (Issue #7115).

    `zeros_kernel` walks flat offsets over `numel` from the view's data pointer,
    so a strided view used to be zeroed outside its own memory while part of the
    view was left untouched.
    """
    act = torch.ones((4, 8), dtype=dtype, device=flag_gems.device)
    ref = utils.to_reference(act.clone())

    if view == "cols":
        act_view, ref_view = act[:, 3:], ref[:, 3:]
    elif view == "step":
        act_view, ref_view = act[:, ::2], ref[:, ::2]
    else:
        act_view, ref_view = act[:, 5], ref[:, 5]
    assert not act_view.is_contiguous()

    ref_view.zero_()
    flag_gems.zero_(act_view)

    utils.gems_assert_equal(act, ref)


@pytest.mark.zero
@pytest.mark.parametrize("strided", [False, True])
def test_zero_is_functional(strided):
    base = torch.arange(12, device=flag_gems.device)
    inp = base[::2] if strided else base
    before = base.cpu().clone()
    result = flag_gems.zero(inp)
    assert result.data_ptr() != inp.data_ptr()
    utils.gems_assert_equal(base, before)
    utils.gems_assert_equal(result, torch.ops.aten.zero(inp.cpu()))


@pytest.mark.zero_out
def test_zero_out_resizes_and_preserves_strided_storage():
    inp = torch.ones(4, device=flag_gems.device)
    empty = torch.empty(0, device=flag_gems.device)
    assert flag_gems.zero_out(inp, out=empty) is empty
    assert empty.shape == inp.shape
    storage = torch.full((8,), 17.0, device=flag_gems.device)
    out = storage[::2]
    assert flag_gems.zero_out(inp, out=out) is out
    utils.gems_assert_equal(
        storage, torch.tensor([0.0, 17.0, 0.0, 17.0, 0.0, 17.0, 0.0, 17.0])
    )


@pytest.mark.zero_
def test_zero__int64_column_slice():
    """`zero_` must accept a strided column slice with a storage offset (#10771).

    The MetaX override used to assert contiguity for every input, rejecting a
    valid `(3, 1)` view with stride `(8, 1)` and storage offset 3.
    """
    source = torch.arange(1, 25, dtype=torch.int64, device=flag_gems.device).reshape(
        3, 8
    )
    actual = source.clone()
    ref = utils.to_reference(source)
    view = actual[:, 3:4]
    assert view.shape == (3, 1)
    assert view.stride() == (8, 1) and view.storage_offset() == 3

    ref[:, 3:4].zero_()
    flag_gems.zero_(view)

    utils.gems_assert_equal(actual, ref)


@pytest.mark.zero_
def test_zero__float32_multi_column_slice():
    """`zero_` must clear a multi-column float32 slice and keep neighbors (#10771).

    Reporters also hit the MetaX contiguity check on a `(4, 8)` tail view with
    stride `(16, 1)` and storage offset 8 sliced from a `(4, 16)` float32 buffer.
    """
    source = torch.ones((4, 16), dtype=torch.float32, device=flag_gems.device)
    actual = source.clone()
    ref = utils.to_reference(source)
    view = actual[:, 8:]
    assert view.shape == (4, 8)
    assert view.stride() == (16, 1) and view.storage_offset() == 8

    ref[:, 8:].zero_()
    flag_gems.zero_(view)

    utils.gems_assert_equal(actual, ref)
    assert (actual[:, :8] == 1).all()


@pytest.mark.zero_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_zero_complex(shape, dtype):
    out = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    ref_out = utils.to_reference(out)
    ref_out.zero_()

    flag_gems.zero_(out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.zero_
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
@pytest.mark.parametrize("view", ["cols", "step", "column", "conjugate"])
def test_zero__complex_strided_view(dtype, view):
    # A strided view takes the fill kernel, which has no complex dtype: the two
    # real parts of the storage are filled through the strides.
    act = torch.full((4, 8), 2 + 3j, dtype=dtype, device=flag_gems.device)
    ref = utils.to_reference(act.clone())

    if view == "cols":
        act_view, ref_view = act[:, 3:], ref[:, 3:]
    elif view == "step":
        act_view, ref_view = act[:, ::2], ref[:, ::2]
    elif view == "column":
        act_view, ref_view = act[:, 5], ref[:, 5]
    else:
        act_view, ref_view = act.conj()[::2], ref.conj()[::2]
    assert not act_view.is_contiguous()

    ref_view.zero_()
    flag_gems.zero_(act_view)

    utils.gems_assert_equal(act, ref)


@pytest.mark.zero_
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("kind", ["singleton", "conj"])
def test_zero__complex_dense_layouts(kind):
    # A contiguous singleton none of whose strides is 1, and the conjugate view of a tensor.
    if kind == "singleton":
        out = torch.empty_strided(
            (1,), (2,), dtype=torch.complex64, device=flag_gems.device
        )
        out.fill_(2 + 3j)
        ref_out = utils.to_reference(out)
    else:
        base = torch.full(
            (4, 6), 2 + 3j, dtype=torch.complex64, device=flag_gems.device
        )
        out = base.conj()
        ref_out = utils.to_reference(out.clone())
    ref_out.zero_()

    assert flag_gems.zero_(out) is out

    utils.gems_assert_equal(out, ref_out)
    if kind == "conj":
        utils.gems_assert_equal(base, ref_out)
