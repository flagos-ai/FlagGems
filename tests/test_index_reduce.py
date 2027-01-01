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

REDUCE_MODES = ["prod", "mean", "amax", "amin"]
INDEX_DTYPES = [torch.int64, torch.int32]

if cfg.QUICK_MODE:
    DTYPE_LIST = [torch.float32]
    CASES = [((4, 5), 1)]
else:
    DTYPE_LIST = utils.ALL_FLOAT_DTYPES
    CASES = [
        ((8,), 0),
        ((4, 7), 1),
        ((5, 3, 4), 0),
        ((3, 5, 2), -2),
    ]


def _make_values(shape, dtype):
    if dtype in (torch.float16, torch.bfloat16):
        values = torch.empty(shape, dtype=dtype, device=flag_gems.device)
        return values.uniform_(0.5, 1.5)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _make_index(index_len, out_len, index_dtype):
    base = torch.arange(index_len, dtype=index_dtype, device=flag_gems.device)
    return (base * 3 + 1) % out_len


@pytest.mark.index_reduce_
@pytest.mark.parametrize(("shape", "dim"), CASES)
@pytest.mark.parametrize("dtype", DTYPE_LIST)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_(shape, dim, dtype, index_dtype, reduce, include_self):
    inp = _make_values(shape, dtype)
    dim = dim % inp.ndim
    source_shape = list(shape)
    source_shape[dim] = max(1, shape[dim] + 2)
    source = _make_values(source_shape, dtype)
    index = _make_index(source_shape[dim], shape[dim], index_dtype)

    ref_inp = utils.to_reference(inp.clone(), upcast=True)
    ref_source = utils.to_reference(source, upcast=True)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_inp.index_reduce_(dim, ref_index, ref_source, reduce, include_self=include_self)

    res = flag_gems.index_reduce_(
        inp, dim, index, source, reduce, include_self=include_self
    )

    assert res is inp
    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=source_shape[dim])


@pytest.mark.index_reduce_
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_index_reduce_noncontiguous(reduce):
    dtype = torch.float32
    inp = torch.randn((6, 4), dtype=dtype, device=flag_gems.device).t()
    source = torch.randn((8, 4), dtype=dtype, device=flag_gems.device).t()
    index = torch.tensor([0, 2, 1, 0, 3, 1, 2, 0], device=flag_gems.device)
    dim = 1

    ref_inp = utils.to_reference(inp.clone(), upcast=True)
    ref_source = utils.to_reference(source, upcast=True)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_inp.index_reduce_(dim, ref_index, ref_source, reduce, include_self=False)

    flag_gems.index_reduce_(inp, dim, index, source, reduce, include_self=False)

    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=source.size(dim))


@pytest.mark.index_reduce_
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_duplicate_index_short_source(reduce, include_self):
    dtype = torch.float32
    inp = torch.randn((4, 6), dtype=dtype, device=flag_gems.device)
    source = torch.randn((4, 4), dtype=dtype, device=flag_gems.device)
    index = torch.tensor([0, 2, 2, 4], dtype=torch.int64, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone(), upcast=True)
    ref_source = utils.to_reference(source, upcast=True)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_inp.index_reduce_(1, ref_index, ref_source, reduce, include_self=include_self)

    flag_gems.index_reduce_(inp, 1, index, source, reduce, include_self=include_self)
    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=source.size(1))


@pytest.mark.index_reduce_
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar linked-list index_reduce_ NaN regression",
)
@pytest.mark.parametrize("reduce", ["amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_iluvatar_nan(reduce, include_self):
    dtype = torch.float32
    device = flag_gems.device
    inp = torch.tensor(
        [[0.0, 0.0], [torch.nan, 5.0], [7.0, 8.0]], dtype=dtype, device=device
    )
    index = torch.tensor([0, 0, 1], dtype=torch.int64, device=device)
    # The first two columns see NaN in opposite orders for either list order.
    source = torch.tensor(
        [[torch.nan, 2.0], [2.0, torch.nan], [3.0, 4.0]], dtype=dtype, device=device
    )

    # CoreX 4.4 native amin can drop NaNs at repeated indices.
    ref_inp = utils.to_reference(inp.clone()).cpu()
    ref_index = utils.to_reference(index).cpu()
    ref_source = utils.to_reference(source).cpu()
    ref_inp.index_reduce_(0, ref_index, ref_source, reduce, include_self=include_self)

    res = flag_gems.index_reduce_(
        inp, 0, index, source, reduce, include_self=include_self
    )

    assert res is inp
    utils.gems_assert_close(inp, ref_inp, dtype=dtype, equal_nan=True)


@pytest.mark.index_reduce_
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_unique_index(reduce, include_self):
    dtype = torch.float32
    inp = torch.randn((4, 6), dtype=dtype, device=flag_gems.device)
    source = torch.randn((4, 4), dtype=dtype, device=flag_gems.device)
    index = torch.tensor([0, 2, 4, 5], dtype=torch.int64, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone(), upcast=True)
    ref_source = utils.to_reference(source, upcast=True)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_inp.index_reduce_(1, ref_index, ref_source, reduce, include_self=include_self)

    flag_gems.index_reduce_(inp, 1, index, source, reduce, include_self=include_self)

    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=source.size(1))


@pytest.mark.index_reduce_
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_empty_index(include_self):
    dtype = torch.float32
    inp = torch.randn((3, 4), dtype=dtype, device=flag_gems.device)
    source = torch.empty((3, 0), dtype=dtype, device=flag_gems.device)
    index = torch.empty((0,), dtype=torch.int64, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone(), upcast=True)
    ref_source = utils.to_reference(source, upcast=True)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_inp.index_reduce_(1, ref_index, ref_source, "mean", include_self=include_self)

    flag_gems.index_reduce_(inp, 1, index, source, "mean", include_self=include_self)

    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=1)


@pytest.mark.index_reduce
@pytest.mark.parametrize(("shape", "dim"), CASES)
@pytest.mark.parametrize("dtype", DTYPE_LIST)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce(shape, dim, dtype, index_dtype, reduce, include_self):
    inp = _make_values(shape, dtype)
    dim = dim % inp.ndim
    source_shape = list(shape)
    source_shape[dim] = max(1, shape[dim] + 2)
    source = _make_values(source_shape, dtype)
    index = _make_index(source_shape[dim], shape[dim], index_dtype)

    snapshot = inp.clone()
    ref_inp = utils.to_reference(inp, upcast=True)
    ref_source = utils.to_reference(source, upcast=True)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_out = ref_inp.index_reduce(
        dim, ref_index, ref_source, reduce, include_self=include_self
    )

    res_out = flag_gems.index_reduce(
        inp, dim, index, source, reduce, include_self=include_self
    )

    assert res_out is not inp
    assert res_out.device == inp.device
    assert res_out.shape == inp.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out, ref_out, dtype=dtype, reduce_dim=source_shape[dim])
    utils.gems_assert_equal(inp.cpu(), snapshot.cpu())


@pytest.mark.index_reduce
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_index_reduce_noncontiguous_out_of_place(reduce):
    dtype = torch.float32
    inp = torch.randn((6, 4), dtype=dtype, device=flag_gems.device).t()
    source = torch.randn((8, 4), dtype=dtype, device=flag_gems.device).t()
    index = torch.tensor([0, 2, 1, 0, 3, 1, 2, 0], device=flag_gems.device)

    snapshot = inp.clone()
    ref_inp = utils.to_reference(inp)
    ref_out = torch.index_reduce(
        ref_inp,
        1,
        utils.to_reference(index),
        utils.to_reference(source),
        reduce,
        include_self=False,
    )
    result = flag_gems.index_reduce(inp, 1, index, source, reduce, include_self=False)

    assert result.is_contiguous()
    assert result is not inp
    assert result.device == inp.device
    assert result.shape == inp.shape
    assert result.dtype == dtype
    utils.gems_assert_close(result, ref_out, dtype=dtype, reduce_dim=source.size(1))
    utils.gems_assert_equal(inp.cpu(), snapshot.cpu())


@pytest.mark.index_reduce_out
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_out(reduce, include_self):
    dtype = torch.float32
    inp = _make_values((4, 6), dtype)
    source = _make_values((4, 8), dtype)
    index = _make_index(8, 6, torch.int64)
    out = torch.empty((0,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index).to(torch.int64)
    ref_source = utils.to_reference(source)
    ref_out = torch.empty_like(ref_inp)
    torch.index_reduce(
        ref_inp,
        1,
        ref_index,
        ref_source,
        reduce,
        include_self=include_self,
        out=ref_out,
    )
    result = flag_gems.index_reduce_out(
        inp,
        1,
        index,
        source,
        reduce,
        include_self=include_self,
        out=out,
    )

    assert result is out
    assert out.shape == inp.shape
    utils.gems_assert_close(out, ref_out, dtype=dtype, reduce_dim=source.size(1))


@pytest.mark.index_reduce_out
def test_index_reduce_out_aliases_input():
    dtype = torch.float32
    inp = _make_values((4, 6), dtype)
    source = _make_values((4, 4), dtype)
    index = _make_index(4, 6, torch.int64)

    ref_inp = utils.to_reference(inp.clone())
    torch.index_reduce(
        ref_inp,
        1,
        utils.to_reference(index),
        utils.to_reference(source),
        "mean",
        out=ref_inp,
    )
    result = flag_gems.index_reduce_out(inp, 1, index, source, "mean", out=inp)

    assert result is inp
    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=source.size(1))


@pytest.mark.index_reduce
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_empty_index_out_of_place(include_self):
    dtype = torch.float32
    inp = _make_values((3, 4), dtype)
    source = torch.empty((3, 0), dtype=dtype, device=flag_gems.device)
    index = torch.empty((0,), dtype=torch.int64, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.index_reduce(
        ref_inp,
        1,
        utils.to_reference(index),
        utils.to_reference(source),
        "mean",
        include_self=include_self,
    )
    result = flag_gems.index_reduce(
        inp, 1, index, source, "mean", include_self=include_self
    )

    assert result is not inp
    utils.gems_assert_close(result, ref_out, dtype=dtype)
    utils.gems_assert_close(inp, ref_inp, dtype=dtype)


@pytest.mark.index_reduce
def test_index_reduce_invalid_reduce():
    inp = torch.ones((2, 3), device=flag_gems.device)
    source = torch.ones((2, 1), device=flag_gems.device)
    index = torch.zeros((1,), dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(AssertionError, match="Unsupported reduce"):
        flag_gems.index_reduce(inp, 1, index, source, "sum")


INDEX_REDUCE_BACKWARD_CASES = [
    ((8,), 0),
    ((4, 7), 1),
    ((5, 3, 4), 0),
    ((3, 5, 2), -2),
]


@pytest.mark.index_reduce_backward
@pytest.mark.parametrize("shape, dim", INDEX_REDUCE_BACKWARD_CASES)
@pytest.mark.parametrize("dtype", DTYPE_LIST)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
@pytest.mark.parametrize("include_self", [True, False])
def test_index_reduce_backward(shape, dim, dtype, index_dtype, reduce, include_self):
    inp = _make_values(shape, dtype).requires_grad_(True)
    dim = dim % inp.ndim
    source_shape = list(shape)
    source_shape[dim] = 4
    source = _make_values(source_shape, dtype).requires_grad_(True)
    index = _make_index(4, shape[dim], index_dtype)

    if flag_gems.vendor_name == "kunlunxin":
        # Native XPU backward can hang on some shapes, and an on-device
        # reference graph would stay linked to the KLX inputs. Use independent
        # CPU leaves; CPU supports fp64, matching utils.to_reference(upcast=True)
        # in --ref cpu mode.
        ref_dtype = torch.float64
        ref_inp = inp.detach().cpu().to(ref_dtype).requires_grad_(True)
        ref_source = source.detach().cpu().to(ref_dtype).requires_grad_(True)
        ref_index = index.detach().cpu().to(torch.int64)
    else:
        ref_inp = utils.to_reference(inp, upcast=True)
        ref_source = utils.to_reference(source, upcast=True)
        ref_index = utils.to_reference(index).to(torch.int64)

    res_out = flag_gems.index_reduce(
        inp, dim, index, source, reduce, include_self=include_self
    )
    ref_out = ref_inp.index_reduce(
        dim, ref_index, ref_source, reduce, include_self=include_self
    )

    out_grad = torch.randn_like(res_out)
    if flag_gems.vendor_name == "kunlunxin":
        ref_out_grad = out_grad.detach().cpu().to(ref_dtype)
    else:
        ref_out_grad = utils.to_reference(out_grad, True)

    res_grads = torch.autograd.grad(res_out, (inp, source), out_grad, allow_unused=True)
    ref_grads = torch.autograd.grad(
        ref_out, (ref_inp, ref_source), ref_out_grad, allow_unused=True
    )
    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype)

    res_dinp, res_dsrc = flag_gems.index_reduce_backward(
        out_grad, res_out, inp, source, dim, index, reduce, include_self
    )
    utils.gems_assert_close(res_dinp.to(dtype), ref_grads[0], dtype)
    utils.gems_assert_close(res_dsrc.to(dtype), ref_grads[1], dtype)


@pytest.mark.index_reduce_backward
def test_index_reduce_prod_source_only_grad():
    # The first product rounds in fp16. The other two have one and two zeros.
    dtype = torch.float16
    device = flag_gems.device
    inp = torch.tensor([0.515625, 2.0, 4.0], dtype=dtype, device=device)
    index = torch.tensor([0, 1, 1, 2, 2], device=device)
    source = torch.tensor(
        [0.984375, 0.0, 3.0, 0.0, 0.0], dtype=dtype, device=device, requires_grad=True
    )
    grad = torch.tensor([0.5078125, 1.0, 1.0], dtype=dtype, device=device)

    out = flag_gems.index_reduce(inp, -1, index, source, "prod")
    (grad_source,) = torch.autograd.grad(out, source, grad)

    # Each derivative excludes its own factor, even when that factor is zero.
    expected = torch.tensor(
        [0.515625 * 0.5078125, 6.0, 0.0, 0.0, 0.0], dtype=dtype, device=device
    )
    utils.gems_assert_close(grad_source, utils.to_reference(expected), dtype)


@pytest.mark.index_reduce
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin validation regression"
)
@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize("invalid_index", [-1, 3, 2**32])
def test_index_reduce_out_of_bounds(invalid_index, include_self):
    inp = torch.ones((2, 3), device=flag_gems.device)
    source = torch.ones((2, 1), device=flag_gems.device)
    index = torch.tensor([invalid_index], dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(IndexError, match="index out of range"):
        flag_gems.index_reduce(inp, 1, index, source, "prod", include_self=include_self)


@pytest.mark.index_reduce
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin validation regression"
)
@pytest.mark.parametrize(
    "source_shape,index_shape", [((2, 2), (1,)), ((3, 1), (1,)), ((2, 1), (1, 1))]
)
def test_index_reduce_invalid_shapes(source_shape, index_shape):
    inp = torch.ones((2, 3), device=flag_gems.device)
    source = torch.ones(source_shape, device=flag_gems.device)
    index = torch.zeros(index_shape, dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.index_reduce(inp, 1, index, source, "prod")


@pytest.mark.index_reduce_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin out dispatch regression"
)
@pytest.mark.parametrize("reduce", REDUCE_MODES)
def test_index_reduce_out_strided_buffer(reduce):
    inp = _make_values((4, 6), torch.float32)
    source = _make_values((4, 3), torch.float32)
    index = _make_index(3, 6, torch.int64)
    out = torch.empty((6, 4), device=flag_gems.device).t()
    strides = out.stride()
    reference = torch.index_reduce(inp.cpu(), 1, index.cpu(), source.cpu(), reduce)
    result = flag_gems.index_reduce_out(inp, 1, index, source, reduce, out=out)
    assert result is out
    assert result.stride() == strides
    utils.gems_assert_close(
        result.cpu(), reference, dtype=torch.float32, reduce_dim=source.size(1)
    )


@pytest.mark.index_reduce_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin out dispatch regression"
)
def test_index_reduce_out_rejects_dtype():
    inp = torch.ones((2, 3), device=flag_gems.device)
    source = torch.ones((2, 1), device=flag_gems.device)
    index = torch.zeros((1,), dtype=torch.int64, device=flag_gems.device)
    out = torch.empty((2, 3), dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems.index_reduce_out(inp, 1, index, source, "prod", out=out)
