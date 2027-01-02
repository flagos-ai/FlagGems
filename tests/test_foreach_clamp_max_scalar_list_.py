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


import logging
import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _aten_ref(tensor):
    """Build an ATen reference, falling back to CPU where torch_npu native diverges."""
    ref = utils.to_reference(tensor.clone())
    return ref.cpu() if flag_gems.vendor_name == "ascend" else ref


def _assert_zero_signs(actual, ref, orig, scalar):
    """Verify zero sign bits everywhere except opposite-sign zero ties.

    IEEE 754 minNum / PyTorch ATen leaves the sign of min(+0.0, -0.0) and
    min(-0.0, +0.0) implementation-defined (CPU scalar, AArch64 NEON, CUDA,
    and AscendC disagree on mixed-zero ties), whereas same-sign zeros and
    positive values clamped to +/-0.0 have a unique sign across all backends.
    """
    actual_cpu = actual.cpu()
    ref_cpu = ref.cpu()
    orig_cpu = orig.cpu()
    zeros = ref_cpu == 0
    if scalar == 0.0:
        s_neg = math.copysign(1.0, scalar) < 0.0
        mixed_zero_tie = (orig_cpu == 0) & (torch.signbit(orig_cpu) != s_neg)
        zeros = zeros & ~mixed_zero_tie
    if zeros.any():
        utils.gems_assert_equal(
            torch.signbit(actual_cpu)[zeros], torch.signbit(ref_cpu)[zeros]
        )


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_independent_views(dtype):
    """Check writeback, untouched gaps and argument order on every backend."""
    x = torch.arange(77, dtype=dtype, device=flag_gems.device).reshape(7, 11)
    bases = [x.clone() for _ in range(6)]
    refs = [utils.to_reference(t.clone()) for t in bases]
    ptrs = [t.data_ptr() for t in bases]

    def views(xs):
        a, b, c, d, e, f = xs
        return [a.t(), b[:, 1::3], c[:, 1::3], d[1:, 2:5], e[:0], f[0, 0]]

    bounds = [61, 41, 13, 17, 1, -1]
    aten = torch.ops.aten._foreach_clamp_max_.ScalarList
    assert aten(views(refs), bounds) is None
    assert flag_gems._foreach_clamp_max__ScalarList(views(bases), bounds) is None
    for actual, ref, ptr in zip(bases, refs, ptrs):
        assert actual.data_ptr() == ptr
        utils.gems_assert_equal(actual, ref)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_views(dtype, caplog):
    """Compare the entire backing storage, including holes and shared writes."""
    op = flag_gems._foreach_clamp_max__ScalarList
    if flag_gems.vendor_name == "ascend":
        assert op is flag_gems.foreach_clamp_max_scalar_list_
        assert "_ascend.ops." in op.__module__

    def views(x):
        return [x.t(), x[:, 1::3], x[:, 1::3], x[1:, 2:5], x[:0], x[0, 0]]

    x = torch.arange(77, dtype=dtype, device=flag_gems.device).reshape(7, 11)
    ptr = x.data_ptr()
    ref = utils.to_reference(x.clone())
    scalars = [61, 41, 13, 17, 1, -1]
    assert torch.ops.aten._foreach_clamp_max_.ScalarList(views(ref), scalars) is None
    with caplog.at_level(logging.DEBUG, logger=utils.gems_log_logger(op)):
        assert op(views(x), scalars) is None
    if flag_gems.vendor_name == "ascend":
        assert (
            f"{utils.gems_log_prefix(op)} FOREACH_CLAMP_MAX_SCALAR_LIST_" in caplog.text
        )
    assert x.data_ptr() == ptr
    utils.gems_assert_equal(x, ref)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_special(dtype):
    """Check NaNs on either side and the sign bit of both zero operands."""
    values = [-float("inf"), -2.0, -0.0, 0.0, 2.0, float("inf"), float("nan")]
    scalars = [0.0, -0.0, float("nan"), float("inf"), -float("inf")]
    tensors = [
        torch.tensor(values, device=flag_gems.device, dtype=dtype) for _ in scalars
    ]
    origs = [t.cpu().clone() for t in tensors]
    refs = [utils.to_reference(t.clone()) for t in tensors]
    assert torch.ops.aten._foreach_clamp_max_.ScalarList(refs, scalars) is None
    assert flag_gems._foreach_clamp_max__ScalarList(tensors, scalars) is None
    for x, ref, orig, s in zip(tensors, refs, origs, scalars):
        utils.gems_assert_equal(x, ref, equal_nan=True)
        _assert_zero_signs(x, ref, orig, s)


@pytest.mark.foreach_clamp_max_scalar_list_
def test_foreach_clamp_max_scalar_list_rejected():
    # torch_npu native does not reject float/NaN scalars on int tensors or
    # internal-overlap expanded views, so compare against CPU ATen on Ascend.
    x = torch.ones(5, device=flag_gems.device, dtype=torch.int32)
    for tensors, scalars in [
        ([x], []),
        ([x], [0.5]),
        ([x], [float("nan")]),
        ([x.expand(2, 5)], [0]),
    ]:
        with pytest.raises(RuntimeError):
            torch.ops.aten._foreach_clamp_max_.ScalarList(
                [_aten_ref(x).expand(t.shape) for t in tensors],
                scalars,
            )
        with pytest.raises(RuntimeError):
            flag_gems._foreach_clamp_max__ScalarList(tensors, scalars)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_zero_tails(dtype):
    """Cover vectorized minima and the scalar remainder in the same call."""
    values = [0.0, -0.0, 1.0, -1.0] * 9 + [0.0, -0.0, 2.0]
    scalars = [-0.0, 0.0]
    tensors = [
        torch.tensor(values, dtype=dtype, device=flag_gems.device) for _ in scalars
    ]
    origs = [t.cpu().clone() for t in tensors]
    refs = [utils.to_reference(t.clone()) for t in tensors]
    assert torch.ops.aten._foreach_clamp_max_.ScalarList(refs, scalars) is None
    assert flag_gems._foreach_clamp_max__ScalarList(tensors, scalars) is None
    for x, ref, orig, s in zip(tensors, refs, origs, scalars):
        utils.gems_assert_equal(x, ref)
        _assert_zero_signs(x, ref, orig, s)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_interleaved_rows(dtype):
    # Two rows occupy the odd and even lanes of the same address interval.
    x = torch.full((200,), 4.0, dtype=dtype, device=flag_gems.device)
    ref = utils.to_reference(x.clone())

    def view(t):
        return t.as_strided((2, 2, 20), (50, 51, 2))

    assert torch.ops.aten._foreach_clamp_max_.ScalarList([view(ref)], [1.0]) is None
    assert flag_gems._foreach_clamp_max__ScalarList([view(x)], [1.0]) is None
    utils.gems_assert_equal(x, ref)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_batched_views(dtype):
    # Independent equal layouts can share work, but the bounds remain per-view.
    tensors = [
        torch.full((23, 83), float(i), dtype=dtype, device=flag_gems.device)
        for i in range(7)
    ]
    origs = [x.cpu().clone() for x in tensors]
    refs = [utils.to_reference(x.clone()) for x in tensors]
    scalars = [-0.0, 0.0, -0.0, 0.0, 0.5, 0.5, 0.5]

    def views(xs):
        return [x[:, 1::3] for x in xs]

    assert torch.ops.aten._foreach_clamp_max_.ScalarList(views(refs), scalars) is None
    assert flag_gems._foreach_clamp_max__ScalarList(views(tensors), scalars) is None
    for x, ref, orig, s in zip(tensors, refs, origs, scalars):
        utils.gems_assert_equal(x, ref)
        _assert_zero_signs(x, ref, orig, s)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_foreach_clamp_max_scalar_list_long_view(dtype):
    # An offset dense view has both an incomplete tile and a residual span.
    base = torch.randn(4099 * 4097 + 2, device=flag_gems.device, dtype=dtype)
    ref = utils.to_reference(base.clone())
    x = base[1:-1]
    ptr = x.data_ptr()
    for cap in (0.75, -0.25):
        assert torch.ops.aten._foreach_clamp_max_.ScalarList([ref[1:-1]], [cap]) is None
        assert flag_gems._foreach_clamp_max__ScalarList([x], [cap]) is None
        assert x.data_ptr() == ptr
        utils.gems_assert_equal(base, ref)


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("kind", ["negative", "leaf", "split", "no_grad", "leaf_view"])
def test_foreach_clamp_max_scalar_list_preflight(kind):
    # These are dispatch-time errors. No earlier member may be written.
    def check(op, x):
        y = x.clone().requires_grad_()
        if kind == "negative":
            view = torch._neg_view(x[::2])
        elif kind == "split":
            view = (y * 2).split(2)[0]
        elif kind == "no_grad":
            with torch.no_grad():
                view = y[::2]
        elif kind == "leaf_view":
            view = y[1:]
        else:
            view = y
        items = [x, view]
        versions = [t._version for t in items]
        before = [utils.to_reference(t.detach().clone()) for t in items]
        with pytest.raises(RuntimeError):
            op(items, [-1.0, -0.0])
        assert versions == [t._version for t in items]
        for t, ref in zip(items, before):
            utils.gems_assert_equal(t.detach(), ref)

    x = torch.arange(8, dtype=torch.float32, device=flag_gems.device)
    check(
        torch.ops.aten._foreach_clamp_max_.ScalarList,
        utils.to_reference(x.clone()),
    )
    check(flag_gems._foreach_clamp_max__ScalarList, x)


@pytest.mark.foreach_clamp_max_scalar_list_
def test_foreach_clamp_max_scalar_list_partial_update():
    # A scalar conversion error occurs during sequential ATen execution.
    # torch_npu native silently casts 0.5 to int32 instead of raising.
    x = torch.arange(8, device=flag_gems.device, dtype=torch.float32)
    y = torch.ones(3, device=x.device, dtype=torch.int32)
    items = [x, x[1::2], y, x]
    refs = [_aten_ref(t) for t in (x, y)]
    versions = (x._version, y._version)
    bounds = [4.0, 2.0, 0.5, -1.0]
    with pytest.raises(RuntimeError):
        torch.ops.aten._foreach_clamp_max_.ScalarList(
            [refs[0], refs[0][1::2], refs[1], refs[0]], bounds
        )
    with pytest.raises(RuntimeError):
        flag_gems._foreach_clamp_max__ScalarList(items, bounds)
    for actual, ref, version in zip((x, y), refs, versions):
        utils.gems_assert_equal(actual, ref)
        assert actual._version - version == ref._version


@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.parametrize("repeat", [False, True])
def test_foreach_clamp_max_scalar_list_grad(repeat):
    def run(op, x):
        x.requires_grad_()
        y = x * 2
        version = y._version
        items = [y, y] if repeat else [y[::2]]
        bounds = [2.0, 5.0] if repeat else [4.0]
        assert op(items, bounds) is None
        assert y._version == version + len(items)
        y.sum().backward()
        return y.detach(), x.grad

    x = torch.arange(10, dtype=torch.float32, device=flag_gems.device)
    # torch_npu native races on repeated targets [y, y] and skips _version bumps.
    ref_x = _aten_ref(x) if repeat else utils.to_reference(x.clone())
    refs = run(
        torch.ops.aten._foreach_clamp_max_.ScalarList,
        ref_x,
    )
    actual = run(flag_gems._foreach_clamp_max__ScalarList, x)
    for result, ref in zip(actual, refs):
        utils.gems_assert_equal(result, ref)
