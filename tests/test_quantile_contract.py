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

pytestmark = pytest.mark.quantile
INTERPOLATIONS = ("linear", "lower", "higher", "nearest", "midpoint")


@pytest.mark.parametrize("m", [1, 17, 1025])
@pytest.mark.parametrize("q_count", [0, 1, 17, 33])
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_quantile_vector_coverage(m, q_count, interpolation):
    source = torch.arange(3 * m, dtype=torch.float32).reshape(3, m).flip(-1)
    q = torch.linspace(0, 1, q_count, dtype=source.dtype)
    reference = torch.quantile(source, q, dim=-1, interpolation=interpolation)
    result = flag_gems.quantile(
        source.to(flag_gems.device),
        q.to(flag_gems.device),
        dim=-1,
        interpolation=interpolation,
    )
    assert result.shape == reference.shape
    utils.gems_assert_close(
        result, reference, reference.dtype, equal_nan=True, atol=1e-5
    )


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("with_nan", [False, True])
def test_quantile_infinities(interpolation, with_nan):
    # Selected infinities intentionally follow ATen lerp's NaN behavior;
    # unselected infinities must not contaminate lower/higher/nearest gathers.
    source = torch.tensor([-float("inf"), 1.0, float("inf")])
    if with_nan:
        source[1] = float("nan")
    q = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    reference = torch.quantile(source, q, interpolation=interpolation)
    result = flag_gems.quantile(
        source.to(flag_gems.device),
        q.to(flag_gems.device),
        interpolation=interpolation,
    )
    utils.gems_assert_equal(result, reference, equal_nan=True)


def test_quantile_fp64_value_and_rank():
    if not utils.fp64_is_supported:
        pytest.skip("Device does not support float64")
    source = torch.arange(33, dtype=torch.float64) + 2**40
    # Casting q to fp32 changes ceil(q * 32) from 17 to 16.
    q = torch.tensor([0.500000000001], dtype=torch.float64)
    reference = torch.quantile(source, q, interpolation="higher")
    result = flag_gems.quantile(
        source.to(flag_gems.device),
        q.to(flag_gems.device),
        interpolation="higher",
    )
    utils.gems_assert_equal(result, reference)


@pytest.mark.parametrize("dim", [None, 0, 1, -1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("scalar_q", [False, True])
def test_quantile_strides_and_shape(dim, keepdim, scalar_q):
    source = torch.arange(7 * 5 * 3, dtype=torch.float32).reshape(7, 5, 3)
    # Construct the view after transfer, so the device kernel sees its strides.
    x = source.to(flag_gems.device).transpose(0, 2)[:, ::2, :]
    source = source.transpose(0, 2)[:, ::2, :]
    q_source = torch.tensor(0.5) if scalar_q else torch.tensor([0.25, 0.875, 0.75])
    q = q_source.to(flag_gems.device)
    if not scalar_q:
        q_source = q_source[::2]
        q = q[::2]
    reference = torch.quantile(source, q_source, dim=dim, keepdim=keepdim)
    result = flag_gems.quantile(x, q, dim=dim, keepdim=keepdim)
    assert result.shape == reference.shape
    utils.gems_assert_close(result, reference, reference.dtype, atol=1e-5)


@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("q", [0.5, torch.tensor(0.5), torch.tensor([0.5])])
def test_quantile_scalar_input(dim, q):
    source = torch.tensor(3.0)
    reference = torch.quantile(source, q, dim=dim, keepdim=True)
    q_device = q.to(flag_gems.device) if isinstance(q, torch.Tensor) else q
    result = flag_gems.quantile(
        source.to(flag_gems.device), q_device, dim=dim, keepdim=True
    )
    assert result.shape == reference.shape
    utils.gems_assert_close(result.cpu(), reference, reference.dtype, atol=1e-5)


def test_quantile_out_identity_resize_and_strides():
    source = torch.arange(51, dtype=torch.float32).reshape(3, 17)
    q_source = torch.tensor([0.25, 0.75])
    reference = torch.quantile(source, q_source, dim=-1)
    x, q = source.to(flag_gems.device), q_source.to(flag_gems.device)
    empty_out = torch.empty(0, device=flag_gems.device)
    returned = flag_gems.quantile(x, q, dim=-1, out=empty_out)
    assert returned is empty_out
    utils.gems_assert_close(empty_out, reference, reference.dtype, atol=1e-5)

    backing = torch.full((2, 6), -999.0, device=flag_gems.device)
    out = backing[:, ::2]
    out_layout = (out.data_ptr(), out.storage_offset(), out.stride())
    returned = flag_gems.quantile(x, q, dim=-1, out=out)
    assert returned is out
    assert (out.data_ptr(), out.storage_offset(), out.stride()) == out_layout
    utils.gems_assert_close(backing[:, ::2], reference, reference.dtype, atol=1e-5)
    utils.gems_assert_equal(backing[:, 1::2], torch.full((2, 3), -999.0))


@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "mthreads"),
    reason="covers the quantile registration with the PT2 Autograd override",
)
@pytest.mark.parametrize("scalar_out", [False, True])
def test_quantile_native_out_under_registration(scalar_out, monkeypatch):
    original = flag_gems.quantile
    hits = []

    def observed(*args, **kwargs):
        hits.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "quantile", observed)

    first = torch.arange(51, dtype=torch.float32).reshape(3, 17)
    inputs = (first, first.square().remainder(97) - 13)
    tensor_qs = (torch.tensor([0.125, 0.625]), torch.tensor([0.25, 0.75]))
    out_qs = (0.125, 0.75) if scalar_out else tensor_qs
    references = [
        torch.quantile(source, q, dim=-1) for source, q in zip(inputs, out_qs)
    ]
    non_out_ref = torch.quantile(first, tensor_qs[0], dim=-1)
    assert not torch.equal(*references)

    x = first.to(flag_gems.device, copy=True)
    q = tensor_qs[0].to(flag_gems.device, copy=True)
    shape = references[0].shape
    backing = torch.full((*shape[:-1], 2 * shape[-1]), -999.0, device=flag_gems.device)
    out = backing[..., 1::2]
    layout = (out.data_ptr(), out.storage_offset(), out.stride())

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["quantile"])
        keys = flag_gems.all_registered_keys()
        if hasattr(torch.ops.aten.quantile, "scalar"):
            assert "quantile.scalar" in keys
        assert "quantile" in keys
        assert "quantile.out" not in keys and "quantile.scalar_out" not in keys
        result = torch.quantile(x, q, dim=-1)
        assert len(hits) == 1
        utils.gems_assert_close(result, non_out_ref, non_out_ref.dtype, atol=1e-5)

        for i, (source, expected) in enumerate(zip(inputs, references)):
            x.copy_(source)
            q.copy_(tensor_qs[i])
            returned = torch.quantile(
                x, out_qs[i] if scalar_out else q, dim=-1, out=out
            )
            assert returned is out
            assert (out.data_ptr(), out.storage_offset(), out.stride()) == layout
            assert len(hits) == 1  # Native out does not call the registered op.
            utils.gems_assert_close(out, expected, expected.dtype, atol=1e-5)
            gaps = backing[..., ::2]
            utils.gems_assert_equal(gaps, torch.full_like(gaps.cpu(), -999.0))
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.parametrize("q", [-0.1, 1.1, float("nan")])
def test_quantile_invalid_python_q(q):
    with pytest.raises(RuntimeError):
        flag_gems.quantile(torch.arange(17.0, device=flag_gems.device), q)


@pytest.mark.parametrize("bad_case", ["input_dtype", "q_dtype", "q_rank", "out_dtype"])
def test_quantile_type_validation(bad_case):
    x = torch.arange(17.0, device=flag_gems.device)
    q = torch.tensor([0.5], device=flag_gems.device)
    kwargs = {}
    if bad_case == "input_dtype":
        x = x.to(torch.int32)
    elif bad_case == "q_dtype":
        q = q.to(torch.int32)
    elif bad_case == "q_rank":
        q = q.reshape(1, 1)
    else:
        kwargs["out"] = torch.empty(1, dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.quantile(x, q, **kwargs)


@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("q_count", [0, 1])
def test_quantile_small_vector_keepdim_out(dim, q_count):
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    q = torch.full((q_count,), 0.5, dtype=source.dtype)
    reference = torch.quantile(source, q, dim=dim, keepdim=True)
    out = torch.empty(0, dtype=source.dtype, device=flag_gems.device)

    result = flag_gems.quantile(
        source.to(flag_gems.device),
        q.to(flag_gems.device),
        dim=dim,
        keepdim=True,
        out=out,
    )

    assert result is out
    assert out.shape == reference.shape
    utils.gems_assert_equal(out, reference)
