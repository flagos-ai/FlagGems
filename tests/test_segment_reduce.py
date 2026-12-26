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

FLOAT_DTYPES = [torch.float32] if cfg.QUICK_MODE else utils.ALL_FLOAT_DTYPES
REDUCTIONS = ("sum", "mean", "max", "min", "prod")
INITIALS = (None, 0.5)
LENGTH_CASES = utils.SEGMENT_REDUCE_LENGTH_CASES
OFFSET_CASES = utils.SEGMENT_REDUCE_OFFSET_CASES


def _make_data(shape, dtype, requires_grad=False):
    values = torch.arange(1, 1 + torch.Size(shape).numel(), device=flag_gems.device)
    values = values.reshape(shape).to(torch.float32)
    values = (values.remainder(17) - 8) / 5
    values = values + 0.25
    return values.to(dtype).requires_grad_(requires_grad)


def _make_lengths_kwargs(axis, lengths):
    lengths = torch.tensor(lengths, dtype=torch.int64, device=flag_gems.device)
    return {"lengths": lengths, "axis": axis}


def _make_offsets_kwargs(axis, offsets):
    offsets = torch.tensor(offsets, dtype=torch.int64, device=flag_gems.device)
    return {"offsets": offsets, "axis": axis}


def _to_reference_kwargs(kwargs):
    ref_kwargs = dict(kwargs)
    if "lengths" in ref_kwargs:
        ref_kwargs["lengths"] = utils.to_reference(ref_kwargs["lengths"])
    if "offsets" in ref_kwargs:
        ref_kwargs["offsets"] = utils.to_reference(ref_kwargs["offsets"])
    return ref_kwargs


def _assert_segment_reduce(shape, kwargs, reduce, dtype, initial):
    data = _make_data(shape, dtype)
    ref_data = utils.to_reference(data)
    ref_kwargs = _to_reference_kwargs(kwargs)

    ref_out = torch.segment_reduce(ref_data, reduce, **ref_kwargs, initial=initial)
    res_out = flag_gems.segment_reduce(data, reduce, **kwargs, initial=initial)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


def _assert_segment_reduce_out(shape, kwargs, reduce, dtype):
    data = _make_data(shape, dtype)
    ref_data = utils.to_reference(data)
    ref_kwargs = _to_reference_kwargs(kwargs)

    ref_expected = torch.segment_reduce(ref_data, reduce, **ref_kwargs)
    ref_out = torch.empty_like(ref_expected)
    out = torch.empty(tuple(ref_expected.shape), dtype=dtype, device=flag_gems.device)

    ref_result = torch.ops.aten.segment_reduce.out(
        ref_data,
        reduce,
        **ref_kwargs,
        out=ref_out,
    )
    res_result = flag_gems.segment_reduce_out(
        data,
        reduce,
        **kwargs,
        out=out,
    )

    assert res_result.data_ptr() == out.data_ptr()
    utils.gems_assert_close(res_result, ref_result, dtype, equal_nan=True)


def _assert_segment_reduce_backward_out(shape, kwargs, reduce, dtype):
    data = _make_data(shape, dtype)
    ref_data = utils.to_reference(data)
    ref_kwargs = _to_reference_kwargs(kwargs)

    ref_output = torch.segment_reduce(ref_data, reduce, **ref_kwargs)
    output = flag_gems.segment_reduce(data, reduce, **kwargs)

    grad = _make_data(tuple(output.shape), dtype)
    ref_grad = utils.to_reference(grad)
    ref_out = torch.empty_like(ref_data)
    out = torch.empty_like(data)

    ref_result = torch.ops.aten._segment_reduce_backward.out(
        ref_grad,
        ref_output,
        ref_data,
        reduce,
        **ref_kwargs,
        out=ref_out,
    )
    res_result = flag_gems._segment_reduce_backward_out(
        grad,
        output,
        data,
        reduce,
        **kwargs,
        out=out,
    )

    assert res_result.data_ptr() == out.data_ptr()
    utils.gems_assert_close(res_result, ref_result, dtype, equal_nan=True)


@pytest.mark.segment_reduce
@pytest.mark.parametrize("shape, axis, lengths", LENGTH_CASES)
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("initial", INITIALS)
def test_segment_reduce_lengths(shape, axis, lengths, reduce, dtype, initial):
    _assert_segment_reduce(
        shape,
        _make_lengths_kwargs(axis, lengths),
        reduce,
        dtype,
        initial,
    )


@pytest.mark.segment_reduce
@pytest.mark.parametrize("shape, axis, offsets", OFFSET_CASES)
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("initial", INITIALS)
def test_segment_reduce_offsets(shape, axis, offsets, reduce, dtype, initial):
    _assert_segment_reduce(
        shape,
        _make_offsets_kwargs(axis, offsets),
        reduce,
        dtype,
        initial,
    )


@pytest.mark.segment_reduce_backward
@pytest.mark.parametrize("shape, axis, lengths", LENGTH_CASES)
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("initial", INITIALS)
def test_segment_reduce_backward_lengths(shape, axis, lengths, reduce, dtype, initial):
    data = _make_data(shape, dtype, requires_grad=True)
    kwargs = _make_lengths_kwargs(axis, lengths)
    ref_data = utils.to_reference(data.detach()).requires_grad_()
    ref_kwargs = _to_reference_kwargs(kwargs)

    ref_out = torch.segment_reduce(ref_data, reduce, **ref_kwargs, initial=initial)
    res_out = flag_gems.segment_reduce(data, reduce, **kwargs, initial=initial)

    grad = _make_data(tuple(res_out.shape), dtype)
    ref_grad = utils.to_reference(grad)
    (ref_grad_input,) = torch.autograd.grad(ref_out, ref_data, ref_grad)
    res_grad_input = flag_gems._segment_reduce_backward(
        grad,
        res_out,
        data,
        reduce,
        **kwargs,
        initial=initial,
    )

    utils.gems_assert_close(res_grad_input, ref_grad_input, dtype, equal_nan=True)


@pytest.mark.segment_reduce_out
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_segment_reduce_lengths_out(reduce, dtype):
    shape, axis, lengths = utils.SEGMENT_REDUCE_LENGTH_OUT_CASE
    _assert_segment_reduce_out(
        shape,
        _make_lengths_kwargs(axis, lengths),
        reduce,
        dtype,
    )


@pytest.mark.segment_reduce_out
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_segment_reduce_offsets_out(reduce, dtype):
    shape, axis, offsets = utils.SEGMENT_REDUCE_OFFSET_OUT_CASE
    _assert_segment_reduce_out(
        shape,
        _make_offsets_kwargs(axis, offsets),
        reduce,
        dtype,
    )


@pytest.mark.segment_reduce_backward_out
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_segment_reduce_backward_lengths_out(reduce, dtype):
    shape, axis, lengths = utils.SEGMENT_REDUCE_LENGTH_OUT_CASE
    _assert_segment_reduce_backward_out(
        shape,
        _make_lengths_kwargs(axis, lengths),
        reduce,
        dtype,
    )


@pytest.mark.segment_reduce_backward_out
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_segment_reduce_backward_offsets_out(reduce, dtype):
    shape, axis, offsets = utils.SEGMENT_REDUCE_OFFSET_OUT_CASE
    _assert_segment_reduce_backward_out(
        shape,
        _make_offsets_kwargs(axis, offsets),
        reduce,
        dtype,
    )


@pytest.mark.segment_reduce_backward
@pytest.mark.parametrize("shape, axis, offsets", OFFSET_CASES)
@pytest.mark.parametrize("reduce", REDUCTIONS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_segment_reduce_backward_offsets(shape, axis, offsets, reduce, dtype):
    data = _make_data(shape, dtype)
    kwargs = _make_offsets_kwargs(axis, offsets)
    ref_data = utils.to_reference(data)
    ref_kwargs = _to_reference_kwargs(kwargs)

    output = flag_gems.segment_reduce(data, reduce, **kwargs)
    ref_output = torch.segment_reduce(ref_data, reduce, **ref_kwargs)
    grad = _make_data(tuple(output.shape), dtype)
    ref_grad = utils.to_reference(grad)

    ref_grad_input = torch.ops.aten._segment_reduce_backward(
        ref_grad,
        ref_output,
        ref_data,
        reduce,
        **ref_kwargs,
    )
    res_grad_input = flag_gems._segment_reduce_backward(
        grad,
        output,
        data,
        reduce,
        **kwargs,
    )

    utils.gems_assert_close(res_grad_input, ref_grad_input, dtype, equal_nan=True)


@pytest.mark.segment_reduce
def test_segment_reduce_indices_unsupported():
    data = torch.arange(4, dtype=torch.float32, device=flag_gems.device)
    indices = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="indices based reduction is not supported"):
        flag_gems.segment_reduce(data, "sum", indices=indices)


@pytest.mark.segment_reduce
def test_segment_reduce_unit_lengths_storage_reuse():
    data = _make_data((8,), torch.float32)
    ref_data = utils.to_reference(data.clone())
    storage = torch.empty(
        (8,), dtype=torch.int64, device=flag_gems.device
    ).untyped_storage()

    # Deterministic storage/version collision: cached True -> new non-unit tensor.
    lengths_unit = torch.empty(0, dtype=torch.int64, device=flag_gems.device).set_(
        storage
    )
    lengths_unit.fill_(1)
    cached_ptr = lengths_unit.data_ptr()
    cached_version = lengths_unit._version
    out_unit = flag_gems.segment_reduce(data, "sum", lengths=lengths_unit)
    ref_unit = torch.segment_reduce(
        ref_data, "sum", lengths=utils.to_reference(lengths_unit)
    )
    utils.gems_assert_close(out_unit, ref_unit, torch.float32, equal_nan=True)
    del out_unit, lengths_unit

    lengths_non_unit = torch.empty(0, dtype=torch.int64, device=flag_gems.device).set_(
        storage
    )
    lengths_non_unit.copy_(
        torch.tensor(
            [2, 2, 1, 1, 1, 1, 0, 0], dtype=torch.int64, device=flag_gems.device
        )
    )
    assert lengths_non_unit.data_ptr() == cached_ptr
    assert lengths_non_unit._version == cached_version
    out_non_unit = flag_gems.segment_reduce(data, "sum", lengths=lengths_non_unit)
    ref_non_unit = torch.segment_reduce(
        ref_data, "sum", lengths=utils.to_reference(lengths_non_unit)
    )
    utils.gems_assert_close(out_non_unit, ref_non_unit, torch.float32, equal_nan=True)

    # In-place mutation of the same live tensor must also invalidate the cache.
    lengths_non_unit.fill_(1)
    out_mutated = flag_gems.segment_reduce(data, "sum", lengths=lengths_non_unit)
    ref_mutated = torch.segment_reduce(
        ref_data, "sum", lengths=utils.to_reference(lengths_non_unit)
    )
    utils.gems_assert_close(out_mutated, ref_mutated, torch.float32, equal_nan=True)
    del out_non_unit, out_mutated, lengths_non_unit

    # Deterministic collision in the opposite direction: cached False -> unit tensor.
    lengths_false = torch.empty(0, dtype=torch.int64, device=flag_gems.device).set_(
        storage
    )
    lengths_false.copy_(
        torch.tensor(
            [2, 2, 1, 1, 1, 1, 0, 0], dtype=torch.int64, device=flag_gems.device
        )
    )
    out_false = flag_gems.segment_reduce(data, "sum", lengths=lengths_false)
    ref_false = torch.segment_reduce(
        ref_data, "sum", lengths=utils.to_reference(lengths_false)
    )
    utils.gems_assert_close(out_false, ref_false, torch.float32, equal_nan=True)
    del out_false, lengths_false

    lengths_unit_again = torch.empty(
        0, dtype=torch.int64, device=flag_gems.device
    ).set_(storage)
    lengths_unit_again.fill_(1)
    assert lengths_unit_again.data_ptr() == cached_ptr
    assert lengths_unit_again._version == cached_version
    out_unit_again = flag_gems.segment_reduce(data, "sum", lengths=lengths_unit_again)
    ref_unit_again = torch.segment_reduce(
        ref_data, "sum", lengths=utils.to_reference(lengths_unit_again)
    )
    utils.gems_assert_close(
        out_unit_again, ref_unit_again, torch.float32, equal_nan=True
    )


@pytest.mark.segment_reduce
def test_segment_reduce_uniform_lengths_storage_reuse():
    large_data = _make_data((4096, 256), torch.float32)
    ref_large = utils.to_reference(large_data.clone())
    storage = torch.empty(
        (64,), dtype=torch.int64, device=flag_gems.device
    ).untyped_storage()

    lengths_uniform = torch.empty(0, dtype=torch.int64, device=flag_gems.device).set_(
        storage
    )
    lengths_uniform.fill_(64)
    cached_ptr = lengths_uniform.data_ptr()
    cached_version = lengths_uniform._version
    out_uniform = flag_gems.segment_reduce(large_data, "sum", lengths=lengths_uniform)
    ref_uniform = torch.segment_reduce(
        ref_large, "sum", lengths=utils.to_reference(lengths_uniform)
    )
    utils.gems_assert_close(out_uniform, ref_uniform, torch.float32, equal_nan=True)
    del out_uniform, lengths_uniform

    lengths_mixed = torch.empty(0, dtype=torch.int64, device=flag_gems.device).set_(
        storage
    )
    lengths_mixed.copy_(
        torch.tensor([32, 96] + [64] * 62, dtype=torch.int64, device=flag_gems.device)
    )
    assert lengths_mixed.data_ptr() == cached_ptr
    assert lengths_mixed._version == cached_version
    out_mixed = flag_gems.segment_reduce(large_data, "sum", lengths=lengths_mixed)
    ref_mixed = torch.segment_reduce(
        ref_large, "sum", lengths=utils.to_reference(lengths_mixed)
    )
    utils.gems_assert_close(out_mixed, ref_mixed, torch.float32, equal_nan=True)


@pytest.mark.segment_reduce_backward
def test_segment_reduce_backward_uniform_lengths_storage_reuse():
    with torch.no_grad():
        data = _make_data((4096, 256), torch.float32)
        ref_data = utils.to_reference(data.clone())
        storage = torch.empty(
            (64,), dtype=torch.int64, device=flag_gems.device
        ).untyped_storage()

        lengths_uniform = torch.empty(
            0, dtype=torch.int64, device=flag_gems.device
        ).set_(storage)
        lengths_uniform.fill_(64)
        cached_ptr = lengths_uniform.data_ptr()
        cached_version = lengths_uniform._version
        out_uniform = flag_gems.segment_reduce(data, "sum", lengths=lengths_uniform)
        del out_uniform, lengths_uniform

        lengths_mixed = torch.empty(0, dtype=torch.int64, device=flag_gems.device).set_(
            storage
        )
        lengths_mixed.copy_(
            torch.tensor(
                [32, 96] + [64] * 62, dtype=torch.int64, device=flag_gems.device
            )
        )
        assert lengths_mixed.data_ptr() == cached_ptr
        assert lengths_mixed._version == cached_version

        ref_lengths_mixed = utils.to_reference(lengths_mixed)
        ref_out = torch.segment_reduce(ref_data, "sum", lengths=ref_lengths_mixed)
        fwd_out = ref_out.to(device=flag_gems.device, dtype=torch.float32)
        grad = (
            torch.arange(1, 65, dtype=torch.float32, device=flag_gems.device)
            .unsqueeze(1)
            .expand(64, 256)
            .contiguous()
        )
        ref_grad = utils.to_reference(grad.clone())
        ref_grad_input = torch.ops.aten._segment_reduce_backward(
            ref_grad, ref_out, ref_data, "sum", lengths=ref_lengths_mixed
        )
        res_grad_input = flag_gems._segment_reduce_backward(
            grad, fwd_out, data, "sum", lengths=lengths_mixed
        )
        utils.gems_assert_close(
            res_grad_input, ref_grad_input, torch.float32, equal_nan=True
        )
