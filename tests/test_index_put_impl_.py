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

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise", reason="Issues #3836: To Fix (Runtime Or LLVM)"
)


if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    ATTN_HEADS = [2]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    ATTN_HEADS = [2, 4, 8, 16, 32]

INDEX_PUT_SHAPE_ACC_FALSE = (
    ((2**28,), ((2**16,),), (2**16,), False),
    ((32, 32), ((8,), (8,)), (8,), False),
    ((32, 32), ((8,), (2, 8)), (8,), False),
    ((32, 32), ((2, 8),), (32,), False),
    ((512, 512, 512), ((128,), (128,), (128,)), (128,), False),
    ((512, 512, 512), ((2, 128), (128,), (128,)), (128,), False),
    ((512, 512, 512), ((2, 128),), (512,), False),
    (
        (64, 64, 64),
        (
            (2, 8),
            (2, 8),
        ),
        (2, 8, 64),
        False,
    ),
    ((100,), ((100,),), (100,), True),
    ((32, 32), ((32, 32),), (32, 32), True),
    ((16, 16, 4), ((16, 16, 4),), (16, 16, 4), True),
)

INDEX_PUT_SHAPE_ACC_TRUE = (
    ((2**28,), ((2**16,),), (2**16,), False),
    ((32, 32), ((8,), (8,)), (8,), False),
    ((512, 512, 512), ((128,), (128,), (128,)), (128,), False),
    ((64, 64, 64), ((2, 8), (2, 8), (2, 8)), (2, 8), False),
    ((32, 32), ((32, 32),), (32 * 32,), True),
)


# Make sure every thread has same seed.
random.seed(time.time() // 100)


def gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool):
    """
    Generate indices for torch.index_put.
    This function supports multi-dimensional integer index shapes (e.g., (2, 8))
    when is_bool is False, and generates a single boolean mask tensor when
    is_bool is True. This is unlike gen_indices which is designed for
    torch.ops.aten.index that requires broadcastable indices.
    """
    indices = []

    if is_bool:
        mask_shape = indices_shape[0]

        mask = torch.randint(
            0, 2, size=mask_shape, dtype=torch.bool, device=flag_gems.device
        )
        return [mask]

    else:
        for i, shape in enumerate(indices_shape):
            # np.random.choice can accept tuple as size parameter
            index = np.random.choice(
                np.arange(input_shape[i]), size=shape, replace=accumulate
            )
            indices.append(torch.tensor(index, device=flag_gems.device))
        return indices


# Tests for _index_put_impl_
@pytest.mark.index_put_impl_
@pytest.mark.parametrize(
    "input_shape, indices_shape, values_shape, is_bool", INDEX_PUT_SHAPE_ACC_FALSE
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test__index_put_impl__acc_false(
    input_shape, indices_shape, values_shape, is_bool, dtype
):
    accumulate = False
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
    )

    indices = gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool)

    if is_bool:
        K = indices[0].sum().item()
        values = torch.randn(
            (K,), dtype=dtype, device=flag_gems.device, requires_grad=False
        )
    else:
        values = torch.randn(
            values_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
        )

    ref_inp = utils.to_reference(inp).clone()
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values)
    torch._index_put_impl_(ref_inp, ref_indices, ref_values, accumulate, unsafe=False)
    flag_gems._index_put_impl_(inp, indices, values, accumulate, unsafe=False)

    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize(
    "input_shape, indices_shape, values_shape, is_bool", INDEX_PUT_SHAPE_ACC_TRUE
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test__index_put_impl__acc_true(
    input_shape, indices_shape, values_shape, is_bool, dtype
):
    utils.init_seed(0)

    accumulate = True
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
    )

    indices = gen_indices_for_index_put(input_shape, indices_shape, accumulate, is_bool)

    if is_bool:
        K = indices[0].sum().item()
        values = torch.randn(
            (K,), dtype=dtype, device=flag_gems.device, requires_grad=False
        )
    else:
        values = torch.randn(
            values_shape, dtype=dtype, device=flag_gems.device, requires_grad=False
        )

    ref_inp = utils.to_reference(inp, upcast=True).clone()
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values, upcast=True)
    torch._index_put_impl_(ref_inp, ref_indices, ref_values, accumulate, unsafe=False)
    flag_gems._index_put_impl_(inp, indices, values, accumulate, unsafe=False)

    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("unsafe", [True, False])
def test__index_put_impl__unsafe_param(dtype, unsafe):
    """Both unsafe values preserve the defined overwrite of distinct rows."""
    inp = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    # ATen leaves non-accumulating duplicate-index writes undefined. Include
    # both row zero and the final row, with eight distinct legal coordinates.
    indices = [
        torch.tensor([0, 31, 3, 17, 2, 8, 11, 5], device=inp.device, dtype=torch.int64)
    ]
    values = torch.randn((8, 64), dtype=dtype, device=inp.device)

    ref_inp = inp.cpu().clone()
    ref_indices = [index.cpu() for index in indices]
    ref_values = values.cpu()
    torch._index_put_impl_(
        ref_inp, ref_indices, ref_values, accumulate=False, unsafe=unsafe
    )
    result = flag_gems._index_put_impl_(
        inp, indices, values, accumulate=False, unsafe=unsafe
    )
    assert result is inp
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize("unsafe", [True, False])
def test__index_put_impl__unsafe_duplicate_accumulate(unsafe):
    # Repeated indices are meaningful in accumulate mode. Use dyadic values
    # so the reference is exact regardless of the permitted summation order.
    inp = (torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) % 13) / 8
    values = ((torch.arange(8 * 64, dtype=torch.float32).reshape(8, 64) % 7) - 3) / 16
    index = torch.tensor([0, 31, 3, 0, 2, 8, 31, 5], dtype=torch.int64)
    expected = inp.clone()
    torch._index_put_impl_(expected, [index], values, accumulate=True, unsafe=unsafe)

    actual = inp.to(flag_gems.device)
    result = flag_gems._index_put_impl_(
        actual,
        [index.to(flag_gems.device)],
        values.to(flag_gems.device),
        accumulate=True,
        unsafe=unsafe,
    )
    assert result is actual
    utils.gems_assert_equal(actual, expected)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize("dtype", [torch.float32])
def test__index_put_impl__error_all_none(dtype):
    """Test error handling: all None indices for _index_put_impl_"""

    inp = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    indices = [None, None]
    values = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)

    with pytest.raises(ValueError):
        flag_gems._index_put_impl_(inp, indices, values, accumulate=False, unsafe=False)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("accumulate", [False, True])
def test__index_put_impl__mixed_none_indices(dtype, accumulate):
    """Regression test for #10762: mixed None (full-slice) and tensor indices."""
    if flag_gems.vendor_name == "enflame" and accumulate and not cfg.TO_CPU:
        pytest.skip(
            "enflame device aten _index_put_impl_ drops writes for accumulate "
            "with mixed None indices; the device-side reference is invalid "
            "(the kernel matches the CPU reference)"
        )
    device = flag_gems.device

    # 2D leading None: x[:, ids] = scalar / 1D / 2D
    ids = torch.tensor([1, 4], dtype=torch.int64, device=device)
    for values in (
        torch.tensor(0.0, dtype=dtype, device=device),
        torch.tensor([2.0, -3.0], dtype=dtype, device=device),
        torch.randn((3, 2), dtype=dtype, device=device),
    ):
        inp = torch.full((3, 5), 1.25, dtype=dtype, device=device)
        ref_inp = utils.to_reference(inp, upcast=accumulate).clone()
        ref_ids = utils.to_reference(ids)
        ref_values = utils.to_reference(values, upcast=accumulate)
        torch.ops.aten._index_put_impl_.default(
            ref_inp, [None, ref_ids], ref_values, accumulate, False
        )
        flag_gems._index_put_impl_(
            inp, [None, ids], values, accumulate=accumulate, unsafe=False
        )
        utils.gems_assert_close(inp, ref_inp, dtype)

    # 3D interior tensor index: x[:, ids, :] = scalar (Mamba state clearing pattern)
    inp_3d = torch.randn((4, 6, 8), dtype=dtype, device=device)
    val_0 = torch.tensor(0.0, dtype=dtype, device=device)
    if flag_gems.vendor_name == "ascend":
        # Native Ascend _index_put_impl_ can interpret the interior index
        # [None, ids, None] along the trailing axis instead. Use the intended
        # axis explicitly on an independent CPU copy; ids are unique here.
        ref_3d = inp_3d.cpu().clone()
        if accumulate:
            ref_3d = ref_3d.to(torch.float64)
        cpu_ids = ids.cpu()
        cpu_value = val_0.cpu().to(ref_3d.dtype)
        if accumulate:
            ref_3d[:, cpu_ids, :] += cpu_value
        else:
            ref_3d[:, cpu_ids, :] = cpu_value
    else:
        ref_3d = utils.to_reference(inp_3d, upcast=accumulate).clone()
        torch.ops.aten._index_put_impl_.default(
            ref_3d,
            [None, utils.to_reference(ids), None],
            utils.to_reference(val_0, upcast=accumulate),
            accumulate,
            False,
        )
    flag_gems._index_put_impl_(
        inp_3d, [None, ids, None], val_0, accumulate=accumulate, unsafe=False
    )
    utils.gems_assert_close(inp_3d, ref_3d, dtype)

    # 3D non-contiguous tensor indices: x[i0, :, i2] = scalar
    i0 = torch.tensor([0, 2], dtype=torch.int64, device=device)
    inp_nc = torch.randn((4, 6, 5), dtype=dtype, device=device)
    ref_nc = utils.to_reference(inp_nc, upcast=accumulate).clone()
    torch.ops.aten._index_put_impl_.default(
        ref_nc,
        [utils.to_reference(i0), None, utils.to_reference(ids)],
        utils.to_reference(val_0, upcast=accumulate),
        accumulate,
        False,
    )
    flag_gems._index_put_impl_(
        inp_nc, [i0, None, ids], val_0, accumulate=accumulate, unsafe=False
    )
    utils.gems_assert_close(inp_nc, ref_nc, dtype)

    # 2D mixed None + bool mask: x[:, mask] = scalar
    mask = torch.tensor(
        [False, True, False, False, True], dtype=torch.bool, device=device
    )
    inp_m = torch.randn((3, 5), dtype=dtype, device=device)
    ref_m = utils.to_reference(inp_m, upcast=accumulate).clone()
    torch.ops.aten._index_put_impl_.default(
        ref_m,
        [None, utils.to_reference(mask)],
        utils.to_reference(val_0, upcast=accumulate),
        accumulate,
        False,
    )
    flag_gems._index_put_impl_(
        inp_m, [None, mask], val_0, accumulate=accumulate, unsafe=False
    )
    utils.gems_assert_close(inp_m, ref_m, dtype)

    # 2D mixed None + bool mask with 2-D values: x[:, mask] = positions, as in
    # ``position_ids[..., i, mask] = llm_positions`` (Issue #7206).
    positions = torch.randn((3, int(mask.sum().item())), dtype=dtype, device=device)
    inp_m2 = torch.randn((3, 5), dtype=dtype, device=device)
    ref_m2 = utils.to_reference(inp_m2, upcast=accumulate).clone()
    torch.ops.aten._index_put_impl_.default(
        ref_m2,
        [None, utils.to_reference(mask)],
        utils.to_reference(positions, upcast=accumulate),
        accumulate,
        False,
    )
    flag_gems._index_put_impl_(
        inp_m2, [None, mask], positions, accumulate=accumulate, unsafe=False
    )
    utils.gems_assert_close(inp_m2, ref_m2, dtype)


# #7205: empty selections must not launch a zero-sized grid, and negative
# indices must wrap instead of being masked out. Both defects are in the
# generated kernel shared with index_put_/index_put.
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("case", ["bool_mask", "bool_mask_1d", "int_index"])
def test__index_put_impl__empty_selection_noop(case):
    device = flag_gems.device
    if case == "bool_mask":
        inp = torch.ones((1, 1024), dtype=torch.float32, device=device)
        indices = [torch.zeros((1, 1024), dtype=torch.bool, device=device)]
        values = torch.tensor(0.0, dtype=torch.float32, device=device)
    elif case == "bool_mask_1d":
        inp = torch.ones((1024,), dtype=torch.float32, device=device)
        indices = [torch.zeros((1024,), dtype=torch.bool, device=device)]
        values = torch.tensor(0.0, dtype=torch.float32, device=device)
    else:
        inp = torch.ones((8, 4), dtype=torch.float32, device=device)
        indices = [torch.empty((0,), dtype=torch.int64, device=device)]
        values = torch.empty((0, 4), dtype=torch.float32, device=device)

    ref_inp = utils.to_reference(inp).clone()
    ref_indices = [utils.to_reference(index) for index in indices]
    ref_values = utils.to_reference(values)
    torch._index_put_impl_(ref_inp, ref_indices, ref_values, False, unsafe=False)

    flag_gems._index_put_impl_(inp, indices, values, False, unsafe=False)
    utils.gems_assert_close(inp, ref_inp, torch.float32)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize("input_shape", [(8, 4), (8,)])
def test__index_put_impl__negative_index_wraps(input_shape):
    device = flag_gems.device
    inp = torch.zeros(input_shape, dtype=torch.float32, device=device)
    index = torch.tensor([-1, -3, 0], dtype=torch.int64, device=device)
    values = torch.ones((3,) + input_shape[1:], dtype=torch.float32, device=device)

    ref_inp = utils.to_reference(inp).clone()
    torch._index_put_impl_(
        ref_inp, [utils.to_reference(index)], utils.to_reference(values), False, False
    )

    flag_gems._index_put_impl_(inp, [index], values, False, unsafe=False)
    utils.gems_assert_close(inp, ref_inp, torch.float32)


@pytest.mark.index_put_impl_
@pytest.mark.parametrize(
    "dtype", [torch.float16] + ([torch.bfloat16] if utils.bf16_is_supported else [])
)
def test__index_put_impl__half_accumulate_duplicates(dtype):
    device = flag_gems.device
    utils.init_seed(0)
    inp = torch.zeros((64, 128), dtype=dtype, device=device)
    index = torch.randint(0, 64, (4096,), device=device)
    values = torch.randn((4096, 128), dtype=dtype, device=device)

    ref_inp = utils.to_reference(inp, upcast=True).clone()
    ref_index = utils.to_reference(index)
    ref_values = utils.to_reference(values, upcast=True)
    torch._index_put_impl_(ref_inp, [ref_index], ref_values, True, unsafe=False)

    flag_gems._index_put_impl_(inp, [index], values, True, unsafe=False)
    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.index_put_impl_
@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin ordered strided overwrite"
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_kunlun_nonleading_broadcast_overwrite(dtype):
    inp = torch.full((3, 5), 1.25, dtype=dtype)
    index = torch.tensor([1, -1], dtype=torch.int64)
    values = torch.tensor([2.0, -3.0], dtype=dtype)
    expected = torch.ops.aten.index_put.default(inp, [None, index], values, False)
    device = flag_gems.device
    device_index = [None, index.to(device)]
    device_values = values.to(device)

    actual = inp.to(device).clone()
    result = flag_gems.index_put(actual, device_index, device_values, False)
    utils.gems_assert_equal(result, expected)
    utils.gems_assert_equal(actual, inp)
    for op in (flag_gems.index_put_, flag_gems._index_put_impl_):
        actual = inp.to(device).clone()
        result = op(actual, device_index, device_values, False)
        assert result is actual
        utils.gems_assert_equal(actual, expected)


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
def test_index_put_cpu_scalar_mask_cast():
    mask = torch.tensor([True, False, True])
    source = torch.zeros(3, 2)
    value = torch.tensor(2, dtype=torch.int64, device="cpu")
    expected = torch.index_put(source, [mask], value)
    ids = [mask.to(flag_gems.device)]
    for op in (flag_gems.index_put, flag_gems.index_put_, flag_gems._index_put_impl_):
        x = source.to(flag_gems.device).clone()
        result = op(x, ids, value, False)
        utils.gems_assert_equal(result.cpu(), expected)
        full_mask = ids[0][:, None].expand_as(x).contiguous()
        updated = op(torch.zeros_like(x), [full_mask, None], value.view(1))
        utils.gems_assert_equal(updated.cpu(), expected)
        before = x.cpu().clone()
        with pytest.raises(RuntimeError):
            op(x, ids, value, True)
        with pytest.raises(RuntimeError, match="boolean masks"):
            op(x, [ids[0].byte()], value.float(), False)
        if x.device.type != "cpu":
            with pytest.raises(RuntimeError):
                op(x, [torch.tensor([0], device=x.device)], value.float().view(1))
        utils.gems_assert_equal(x.cpu(), before)
        small = torch.zeros_like(x, dtype=torch.int8)
        with pytest.raises(RuntimeError):
            op(small, ids, torch.tensor(260, device="cpu"), False)
        utils.gems_assert_equal(small.cpu(), torch.zeros_like(source, dtype=torch.int8))


@pytest.mark.index_put
@pytest.mark.index_put_
@pytest.mark.index_put_impl_
def test_index_put_scalar_integer_row():
    source = torch.zeros(3, 64)
    index = torch.tensor(-1)
    values = torch.arange(64.0)
    expected = torch.index_put(source, [index], values)
    for op in (flag_gems.index_put, flag_gems.index_put_, flag_gems._index_put_impl_):
        x = source.to(flag_gems.device).clone()
        result = op(x, [index.to(x.device)], values.to(x.device))
        assert (result is x) == (op is not flag_gems.index_put)
        utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.index_put_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend complete-tile validation"
)
@pytest.mark.parametrize(
    "case", ["alias", "expanded", "shape", "wide", "negative", "point"]
)
def test_ascend_index_put_invalid_update_preserves_destination(case):
    # A full tile must not bypass validation. In particular, narrowing the
    # index to int32 before checking it would turn 2**32 + 1 into row 1.
    source = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16)
    if case == "point":
        source = torch.zeros(3, 2)
    for op in (flag_gems.index_put_, flag_gems._index_put_impl_):
        storage = source.to(flag_gems.device).clone()
        x = storage[:1].expand_as(storage) if case == "expanded" else storage
        rows = torch.arange(32).flip(0)
        indices = [rows]
        values = torch.ones(32, 16, device=x.device)
        error = RuntimeError
        if case == "alias":
            values = x[:32]
        elif case == "shape":
            values = values.view(2, 16, 16)
        elif case == "point":
            indices = [torch.tensor([0]), torch.tensor([2])]
            values = torch.tensor([13.0], device=x.device)
            error = IndexError
        elif case in ("wide", "negative"):
            rows[-1] = 2**32 + 1 if case == "wide" else -65
            error = IndexError
        with pytest.raises(error):
            op(x, [i.to(x.device) for i in indices], values, case == "point")
        utils.gems_assert_equal(storage.cpu(), source)
