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


@pytest.mark.resolve_conj
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.cfloat])
def test_resolve_conj(shape, dtype):
    # A transfer can materialize a lazy view before it reaches the resolver.
    x = torch.randn(size=shape, dtype=dtype, device="cpu")
    y = x.to(flag_gems.device).conj()
    assert y.is_conj()
    z = flag_gems.resolve_conj(y)
    assert not z.is_conj()
    utils.gems_assert_equal(z.cpu(), torch.resolve_conj(x.conj()))


_generic_resolver = pytest.mark.skipif(
    flag_gems.resolve_conj.__module__ != "flag_gems.ops.resolve_conj",
    reason="Generic resolve_conj only",
)


@pytest.mark.resolve_conj
@_generic_resolver
@utils._SKIP_COMPLEX
@pytest.mark.parametrize(
    "view",
    [
        pytest.param(lambda z: z[1, 1], id="scalar"),
        pytest.param(lambda z: z.T, id="transpose"),
        pytest.param(lambda z: z[:, 1::2], id="slice"),
        pytest.param(lambda z: z[:1].expand(3, -1), id="expand"),
        pytest.param(lambda z: z[:0], id="empty"),
    ],
)
@pytest.mark.parametrize("negative", [False, True])
def test_resolve_conj_registered(view, negative, caplog):
    # Construct x before registration: the registered _conj is not a bit toggle.
    source = torch.tensor([[1 + 2j, -3j, 4, 3j], [-5j, 6 - 7j, -8, 9]])
    base = source.to(flag_gems.device)
    x = view(base).conj()
    if negative:
        x = torch._neg_view(x)
    expected = torch.resolve_conj(x)
    assert x.is_conj() and x.is_neg() == negative

    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["resolve_conj", "_conj"])
        logger = utils.gems_log_logger(flag_gems.resolve_conj)
        with caplog.at_level("DEBUG", logger=logger):
            result = torch.resolve_conj(x)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous
    prefix = utils.gems_log_prefix(flag_gems.resolve_conj)
    assert f"{prefix} RESOLVE_CONJ" in caplog.messages
    assert x.is_conj() and x.is_neg() == negative
    assert not result.is_conj() and not result.is_neg()
    assert not torch._C._is_alias_of(result, x)
    assert result.stride() == expected.stride()
    utils.gems_assert_equal(
        torch.view_as_real(result).cpu().view(torch.int32),
        torch.view_as_real(expected).cpu().view(torch.int32),
    )
    utils.gems_assert_equal(base.cpu(), source)


@pytest.mark.resolve_conj
@_generic_resolver
@utils._SKIP_COMPLEX
def test_resolve_conj_identity_and_backward():
    x = torch.tensor([1 + 2j, 3 - 4j], device=flag_gems.device, requires_grad=True)
    assert flag_gems.resolve_conj(x) is x
    negative = torch._neg_view(x)
    assert flag_gems.resolve_conj(negative) is negative
    grad = torch.tensor([5 - 6j, 7 + 8j], device=flag_gems.device)
    result = flag_gems.resolve_conj(x.conj())
    (actual,) = torch.autograd.grad(result, x, grad)
    utils.gems_assert_equal(actual.cpu(), grad.conj().cpu())


@pytest.mark.resolve_conj
@_generic_resolver
@pytest.mark.parametrize("negative", [False, True])
def test_resolve_conj_strided_view(negative):
    # Use a CPU reference even on Ascend: its native complex ops are limited.
    # Leave a partial tile after the nonzero offset and gaps in both axes.
    words = torch.arange(9 * 519 * 2, dtype=torch.float32).reshape(9, 519, 2)
    reference = torch.view_as_complex(words)
    source = reference.to(flag_gems.device)

    def view(t):
        v = t[1::2, 1::2].T.conj()
        return torch._neg_view(v) if negative else v

    x = view(source)
    expected = torch.resolve_conj(view(reference))
    result = flag_gems.resolve_conj(x)
    assert x.is_conj() and x.is_neg() == negative
    assert not result.is_conj() and not result.is_neg()
    assert not torch._C._is_alias_of(result, x)
    assert result.device == x.device and result.stride() == expected.stride()
    utils.gems_assert_equal(
        torch.view_as_real(result.cpu()).view(torch.int32),
        torch.view_as_real(expected).view(torch.int32),
    )
    utils.gems_assert_equal(source.cpu(), reference)
