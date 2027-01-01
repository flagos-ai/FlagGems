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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

random.seed(time.time() // 100)


@pytest.mark.resolve_neg
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.cfloat])
def test_accuracy_resolve_neg(shape, dtype):
    # TOPSOP normal cannot construct a complex sample on GCU300.
    if flag_gems.vendor_name in ("ascend", "enflame"):
        x = torch.randn(size=shape, dtype=dtype).to(device=flag_gems.device)
    else:
        x = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)

    y = x.conj()
    z = y.imag
    assert z.is_neg()

    out = flag_gems.resolve_neg(z)
    assert not out.is_neg()


@pytest.mark.resolve_neg
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32])
@pytest.mark.parametrize("layout", ["dense", "offset", "transpose", "expand", "empty"])
def test_resolve_neg_integer(layout, dtype):
    info = torch.iinfo(dtype)
    values = [info.min, info.max, 0, 1, 2, 3]
    modulus = info.max - info.min + 1
    expected = [(-v - info.min) % modulus + info.min for v in values]
    physical = torch.tensor(values, dtype=dtype).reshape(2, 3)
    ref = torch.tensor(expected, dtype=dtype).reshape_as(physical)
    utils.gems_assert_equal(torch.neg(physical), ref)

    def view(t):
        if layout == "offset":
            return t[:, 1:]
        if layout == "transpose":
            return t.T
        if layout == "expand":
            return t[:1].expand(3, -1)
        if layout == "empty":
            return t[:, :0]
        return t

    storage = physical.to(flag_gems.device, copy=True)
    raw = view(storage)
    assert flag_gems.resolve_neg(raw) is raw
    inp = raw._neg_view()
    assert inp.is_neg()
    out = flag_gems.resolve_neg(inp)
    assert inp.is_neg() and not out.is_neg()
    assert out.dtype == dtype and out.device == inp.device and out.shape == raw.shape
    utils.gems_assert_equal(out.cpu(), view(ref))
    utils.gems_assert_equal(storage.cpu(), physical)


@pytest.mark.resolve_neg
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend"
    and (
        flag_gems.resolve_neg.__module__ != "flag_gems.ops.resolve_neg"
        or not utils.complex_is_supported
    ),
    reason="Generic or Ascend-delegated complex resolver only",
)
@pytest.mark.parametrize("conjugate", [False, True])
def test_resolve_neg_complex_view(conjugate):
    reference = torch.tensor([[1 + 2j, 3 - 4j, 5], [-6j, 7 - 8j, 9]])
    source = reference.to(flag_gems.device)

    def view(t):
        v = t[:, ::2]
        return v.conj() if conjugate else v

    x = view(source)
    assert flag_gems.resolve_neg(x) is x
    negative = torch._neg_view(x)
    expected = torch.resolve_neg(torch._neg_view(view(reference)))
    result = flag_gems.resolve_neg(negative)
    assert negative.is_neg() and negative.is_conj() == conjugate
    assert not result.is_neg() and not result.is_conj()
    assert not torch._C._is_alias_of(result, negative)
    assert result.device == x.device and result.stride() == expected.stride()
    utils.gems_assert_equal(
        torch.view_as_real(result.cpu()).view(torch.int32),
        torch.view_as_real(expected).view(torch.int32),
    )
    utils.gems_assert_equal(source.cpu(), reference)
