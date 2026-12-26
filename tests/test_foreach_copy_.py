# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile/functionalization regression tests for the public foreach copy."""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.fixture
def registered_foreach_copy():
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["_foreach_copy_"])
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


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
        copy_list([first, second], [source, tail])
        return second + 1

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
            utils.gems_assert_equal(compiled(*actual).cpu(), expected + 1)
            utils.gems_assert_equal(actual[0].cpu(), reference)
            utils.gems_assert_equal(actual[1].cpu(), expected)
