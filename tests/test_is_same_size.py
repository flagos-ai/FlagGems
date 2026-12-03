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

# 1D / 2D / 3D shape pairs. Each entry pairs a shape with itself (same size) and
# with a differently shaped tensor (not the same size), so both branches of the
# boolean result are covered at every rank.
SAME_SIZE_SHAPE_PAIRS = [
    ((8,), (8,)),
    ((8,), (16,)),
    ((4, 8), (4, 8)),
    ((4, 8), (8, 4)),
    ((2, 3, 4), (2, 3, 4)),
    ((2, 3, 4), (2, 4, 3)),
    # Differing ranks must also compare as not the same size.
    ((4, 8), (4, 8, 1)),
]


@pytest.mark.is_same_size
@pytest.mark.parametrize("shape_a,shape_b", SAME_SIZE_SHAPE_PAIRS)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES + utils.BOOL_TYPES
)
def test_is_same_size(shape_a, shape_b, dtype, caplog):
    if dtype in utils.FLOAT_DTYPES:
        inp_a = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
        inp_b = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)
    else:
        inp_a = torch.ones(shape_a, dtype=dtype, device=flag_gems.device)
        inp_b = torch.ones(shape_b, dtype=dtype, device=flag_gems.device)
    ref_a = utils.to_reference(inp_a)
    ref_b = utils.to_reference(inp_b)

    ref_out = torch.ops.aten.is_same_size(ref_a, ref_b)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.is_same_size)):
        res_out = flag_gems.is_same_size(inp_a, inp_b)

    assert (
        f"{utils.gems_log_prefix(flag_gems.is_same_size)} IS_SAME_SIZE" in caplog.text
    )
    assert res_out == ref_out, f"Expected {ref_out}, got {res_out}"
    assert res_out == (shape_a == shape_b)


@pytest.mark.is_same_size
def test_is_same_size_non_contiguous(caplog):
    # is_same_size compares logical shapes, so a transposed view of a square
    # tensor is still the same size as the original despite different strides.
    inp = torch.randn(4, 4, device=flag_gems.device)
    inp_t = inp.t()
    ref_inp = utils.to_reference(inp)
    ref_inp_t = ref_inp.t()

    ref_out = torch.ops.aten.is_same_size(ref_inp, ref_inp_t)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.is_same_size)):
        res_out = flag_gems.is_same_size(inp, inp_t)

    assert (
        f"{utils.gems_log_prefix(flag_gems.is_same_size)} IS_SAME_SIZE" in caplog.text
    )
    assert res_out == ref_out
    assert res_out is True


@pytest.mark.is_same_size
def test_is_same_size_scalar_tensor(caplog):
    # Zero-dimensional tensors have an empty shape and must compare equal to
    # each other but not to a one-element 1D tensor.
    inp_a = torch.tensor(1.0, device=flag_gems.device)
    inp_b = torch.tensor(2.0, device=flag_gems.device)
    inp_c = torch.tensor([1.0], device=flag_gems.device)
    ref_a = utils.to_reference(inp_a)
    ref_b = utils.to_reference(inp_b)
    ref_c = utils.to_reference(inp_c)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.is_same_size)):
        res_same = flag_gems.is_same_size(inp_a, inp_b)
        res_diff = flag_gems.is_same_size(inp_a, inp_c)

    assert (
        f"{utils.gems_log_prefix(flag_gems.is_same_size)} IS_SAME_SIZE" in caplog.text
    )
    assert res_same == torch.ops.aten.is_same_size(ref_a, ref_b)
    assert res_diff == torch.ops.aten.is_same_size(ref_a, ref_c)
    assert res_same is True
    assert res_diff is False


@pytest.mark.is_same_size
def test_is_same_size_needs_no_device_work(monkeypatch):
    left = torch.empty((2, 3))
    right = torch.empty((2, 3))

    def forbidden(*args, **kwargs):
        raise AssertionError("shape comparison must not allocate or launch")

    monkeypatch.setattr(torch, "tensor", forbidden)
    monkeypatch.setattr(torch, "empty", forbidden)
    assert flag_gems.is_same_size(left, right)
    assert not flag_gems.is_same_size(left, right.t())


def _is_same_size_handlers():
    from flag_gems.runtime.is_same_size_compile import _get_dynamo_handlers

    handlers = _get_dynamo_handlers()
    if handlers is None:
        pytest.skip("Torch does not expose the Dynamo handler registry")
    return handlers


@pytest.mark.is_same_size
def test_explicit_is_same_size_fullgraph():
    from flag_gems.runtime.is_same_size_compile import _scope_is_same_size_rule

    aten = torch.ops.aten.is_same_size.default
    handlers = _is_same_size_handlers()
    if aten in handlers:
        pytest.skip("Torch already provides an explicit is_same_size trace rule")
    original = set(handlers)

    def compare(left, right):
        same = torch.ops.aten.is_same_size.default(self=left, other=right)
        return left + 1 if same else left - 1, same

    try:
        with _scope_is_same_size_rule(True):
            assert set(handlers) - original == {aten}
            compiled = torch.compile(compare, backend="eager", fullgraph=True)
            left = torch.ones(2, 3)
            for shape, expected in (((2, 3), True), ((2, 4), False)):
                output, same = compiled(left, torch.empty(shape))
                assert same is expected
                torch.testing.assert_close(output, left + 1 if expected else left - 1)
        assert set(handlers) == original
    finally:
        torch._dynamo.reset()


@pytest.mark.is_same_size
def test_is_same_size_nested_scopes(monkeypatch):
    from flag_gems.runtime.is_same_size_compile import _scope_is_same_size_rule

    aten = torch.ops.aten.is_same_size.default
    handlers = _is_same_size_handlers()
    monkeypatch.delitem(handlers, aten, raising=False)

    with _scope_is_same_size_rule(True):
        installed = handlers[aten]
        with _scope_is_same_size_rule(True):
            assert handlers[aten] is installed
        with (
            pytest.raises(ValueError, match="scope exit"),
            _scope_is_same_size_rule(False),
        ):
            assert aten not in handlers
            raise ValueError("scope exit")
        assert handlers[aten] is installed
    assert aten not in handlers


@pytest.mark.is_same_size
def test_is_same_size_preserves_existing_handler(monkeypatch):
    from flag_gems.runtime.is_same_size_compile import _scope_is_same_size_rule

    aten = torch.ops.aten.is_same_size.default
    handlers = _is_same_size_handlers()
    existing = handlers.get(aten, object())
    monkeypatch.setitem(handlers, aten, existing)

    with _scope_is_same_size_rule(True):
        assert handlers[aten] is existing
        with _scope_is_same_size_rule(False):
            assert handlers[aten] is existing
    assert handlers[aten] is existing
