# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Public foreach copy compile, functionalization, and wide-tile regressions."""

import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.fixture
def registered_foreach_copy():
    # Parametrized tests create independent compiled callables from the same
    # Python code object. Do not let unrelated parameters share Dynamo's
    # recompile budget; each test still reuses its callable across alias changes.
    torch._dynamo.reset()
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["_foreach_copy_"])
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous
        torch._dynamo.reset()


@pytest.mark.foreach_copy_
def test_foreach_copy_compiled_read_after_write(registered_foreach_copy):
    def copy_then_read(first, second, src):
        torch.ops.aten._foreach_copy_.default(
            [first, second], [src, first.view_as(first)], True
        )
        return second + 1

    compiled = torch.compile(copy_then_read, backend="aot_eager", fullgraph=True)
    for shape in (17, 39):
        source = torch.arange(shape, dtype=torch.float32)
        first = torch.full_like(source, -1)
        second = torch.full_like(source, -2)
        utils.gems_assert_equal(compiled(first, second, source), source + 1)
        utils.gems_assert_equal(first, source)
        utils.gems_assert_equal(second, source)


@pytest.mark.foreach_copy_
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "mthreads"),
    reason="Inductor regression exercised on CUDA and MUSA",
)
@pytest.mark.parametrize(
    "copy_list", [torch._foreach_copy_, torch.ops.aten._foreach_copy_.default]
)
def test_foreach_copy_compiled_rechecks_shared_storage(
    copy_list, registered_foreach_copy
):
    def copy_then_read(first, second, source, tail):
        dests = [first, second]
        result = copy_list(dests, [source, tail])
        if copy_list is torch._foreach_copy_:
            return result, result[1] + 1
        return result, second + 1

    def inputs(shift, offset, device):
        base = torch.arange(76.0, device=device) - shift
        first = base[:37]
        second = torch.full_like(first, -1)
        source = torch.arange(37.0, device=device) + shift
        if offset is None:
            tail = (torch.arange(39.0, device=device) + 300)[:37]
        else:
            tail = base[offset : offset + 37].view_as(first)
        return first, second, source, tail

    with torch.no_grad():
        compiled = torch.compile(copy_then_read, fullgraph=True, dynamic=True)
        # Reuse a single compiled callable as only the input storage relation changes.
        for shift, offset in ((11, None), (21, 0), (31, 2), (41, None), (51, 0)):
            reference, expected, source, tail = inputs(shift, offset, "cpu")
            reference.copy_(source)
            expected.copy_(tail)
            actual = inputs(shift, offset, flag_gems.device)
            result, value = compiled(*actual)
            if copy_list is torch._foreach_copy_:
                assert isinstance(result, list)
                assert result[0] is actual[0] and result[1] is actual[1]
            else:
                assert result is None
            utils.gems_assert_equal(value.cpu(), expected + 1)
            utils.gems_assert_equal(actual[0].cpu(), reference)
            utils.gems_assert_equal(actual[1].cpu(), expected)


@pytest.mark.foreach_copy_
@pytest.mark.parametrize(
    "copy_list",
    [
        torch._foreach_copy_,
        torch.ops.aten._foreach_copy_,
        torch.ops.aten._foreach_copy_.default,
    ],
)
@pytest.mark.parametrize("container", [list, tuple])
def test_foreach_copy_compiled_return_contract(
    copy_list, container, registered_foreach_copy
):
    returns_list = copy_list is torch._foreach_copy_

    def copy_then_read(dests, sources):
        result = copy_list(dests, sources)
        if returns_list:
            return result, result[1] + 1
        return result, dests[1] + 1

    compiled = torch.compile(
        copy_then_read, backend="aot_eager", fullgraph=True, dynamic=True
    )
    for offset in (None, 0, 2, None):
        actual = torch.arange(39.0)
        source = torch.arange(17.0) + 101
        first = actual[:17]
        second = torch.full_like(first, -1)
        tail = (
            torch.full_like(first, 7)
            if offset is None
            else actual[offset : offset + 17]
        )
        expected_base = actual.clone()
        expected_base[:17].copy_(source)
        expected = (
            torch.full_like(first, 7)
            if offset is None
            else expected_base[offset : offset + 17]
        )
        dests = container((first, second))
        result, value = compiled(dests, container((source, tail)))
        if returns_list:
            assert isinstance(result, list)
            assert result is not dests
            assert result[0] is first and result[1] is second
        else:
            assert result is None
        utils.gems_assert_equal(first, source)
        utils.gems_assert_equal(second, expected)
        utils.gems_assert_equal(value, expected + 1)


@pytest.mark.foreach_copy_
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MUSA wide copy tile policy"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "width,expected_block",
    [((1 << 18) - 1, 1024), (1 << 18, 2048), ((1 << 18) + 1, 2048)],
)
def test_foreach_copy_musa_wide_group_contract(
    dtype, width, expected_block, monkeypatch, registered_foreach_copy
):
    module = importlib.import_module("flag_gems.ops._foreach_binary")
    group_kernel = module._group_kernel
    launches = []

    class ObserveKernel:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def observed_launch(*args, **kwargs):
                launches.append((grid, kwargs["BLOCK"]))
                return launch(*args, **kwargs)

            return observed_launch

    monkeypatch.setattr(
        module, "_group_kernel", lambda capacity: ObserveKernel(group_kernel(capacity))
    )
    # The 17th pair starts a new group; it must choose its own tile from its
    # actual maximum width rather than inherit the preceding group's tile.
    lengths = [*range(17, 33), width]
    expected = [
        (torch.arange(n, dtype=torch.int32) % 19 - 9).to(dtype) for n in lengths
    ]
    sources = [value.to(flag_gems.device) for value in expected]
    targets = [torch.full_like(source, -31) for source in sources]
    versions = [target._version for target in targets]

    assert torch.ops.aten._foreach_copy_.default(targets, sources) is None
    assert launches == [
        ((16, 1, 1), 1024),
        (((width + expected_block - 1) // expected_block, 1, 1), expected_block),
    ]
    for target, reference, version in zip(targets, expected, versions, strict=True):
        utils.gems_assert_equal(target, reference)
        assert target._version == version + 1
