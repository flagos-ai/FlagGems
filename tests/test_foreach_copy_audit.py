# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging
import os

import pytest
import torch

import flag_gems


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("count", [1, 16, 17, 35])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.int64, torch.bool]
)
def test_foreach_copy_typed_groups(count, dtype):
    source = [
        (torch.arange(17 + (i * 193) % 2049) % 11).to(dtype) for i in range(count)
    ]
    expected = [torch.empty_like(s) for s in source]
    assert torch.ops.aten._foreach_copy_.default(expected, source) is None
    dsts = [torch.empty_like(s, device=flag_gems.device) for s in source]
    srcs = [s.to(flag_gems.device) for s in source]
    assert flag_gems._foreach_copy_(dsts, srcs) is None
    for actual, want in zip(dsts, expected):
        torch.testing.assert_close(actual.cpu(), want)


@pytest.mark.foreach_copy_
@pytest.mark.parametrize(
    "dst_dtype", [torch.bool, torch.int8, torch.int16, torch.float16]
)
def test_foreach_copy_conversion(dst_dtype):
    source = torch.tensor([-129.0, -1.0, 0.0, 127.0, 128.0, 32768.0])
    if dst_dtype == torch.bool:
        source[-1] = float("nan")
    expected = torch.empty(source.shape, dtype=dst_dtype)
    torch.ops.aten._foreach_copy_.default([expected], [source])
    actual = torch.empty(source.shape, dtype=dst_dtype, device=flag_gems.device)
    assert flag_gems._foreach_copy_([actual], [source.to(flag_gems.device)]) is None
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.foreach_copy_
def test_foreach_copy_broadcast_and_independent_strides():
    source = torch.arange(4.0).reshape(1, 4)
    expected = torch.full((4, 8), -17.0)
    torch.ops.aten._foreach_copy_.default([expected[:, ::2]], [source])
    actual = torch.full((4, 8), -17.0, device=flag_gems.device)
    view = actual[:, ::2]
    assert flag_gems._foreach_copy_([view], [source.to(flag_gems.device)]) is None
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.foreach_copy_
def test_foreach_copy_prevalidates_late_shape_error():
    a = torch.full((2, 3), 41.0, device=flag_gems.device)
    b = torch.empty((2, 0), device=flag_gems.device)
    sources = [torch.zeros_like(a), torch.empty((3, 0), device=flag_gems.device)]
    with pytest.raises(RuntimeError):
        flag_gems._foreach_copy_([a, b], sources)
    torch.testing.assert_close(a.cpu(), torch.full((2, 3), 41.0))
    with pytest.raises(RuntimeError):
        flag_gems._foreach_copy_([], [])


@pytest.mark.foreach_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA transfer API")
@pytest.mark.parametrize("non_blocking", [False, True])
def test_foreach_copy_forwards_non_blocking_transfer(non_blocking):
    source = torch.arange(1025.0, pin_memory=True)
    dst = torch.empty(source.shape, device=flag_gems.device)
    assert flag_gems._foreach_copy_([dst], [source], non_blocking=non_blocking) is None
    torch.cuda.synchronize()
    torch.testing.assert_close(dst.cpu(), source)


@pytest.mark.foreach_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA graph API")
def test_foreach_copy_graph_replay_keeps_no_temporary_metadata():
    srcs = [torch.arange(257 + i * 3.0, device=flag_gems.device) for i in range(17)]
    dsts = [torch.empty_like(s) for s in srcs]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            flag_gems._foreach_copy_(dsts, srcs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        flag_gems._foreach_copy_(dsts, srcs)
    for i, (dst, src) in enumerate(zip(dsts, srcs)):
        src.add_(i + 11)
        dst.fill_(-100)
    # Reuse allocator space that an ephemeral metadata upload could have held.
    scratch = [
        torch.full((64,), 937, device=flag_gems.device, dtype=torch.int64)
        for _ in range(64)
    ]
    graph.replay()
    for dst, src in zip(dsts, srcs):
        torch.testing.assert_close(dst, src)
    del scratch


@pytest.mark.foreach_copy_
@pytest.mark.skipif(
    os.environ.get("FLAGGEMS_AUDIT_LARGE") != "1",
    reason="opt-in 128 MiB grid-boundary regression",
)
def test_foreach_copy_grid_y_boundary():
    source = torch.ones((1 << 26) + 1, dtype=torch.bool, device=flag_gems.device)
    dst = torch.zeros_like(source)
    assert flag_gems._foreach_copy_([dst], [source]) is None
    torch.testing.assert_close(dst, source)


@pytest.mark.foreach_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="generic dispatch log")
def test_foreach_copy_public_entry_log(caplog):
    dst = torch.empty((257,), device=flag_gems.device)
    src = torch.arange(257.0, device=flag_gems.device)
    with caplog.at_level(logging.DEBUG):
        assert flag_gems._foreach_copy_([dst], [src]) is None
    assert any(
        "GEMS _FOREACH_COPY_" in record.getMessage() for record in caplog.records
    )
    torch.testing.assert_close(dst, src)


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("read_after_write", [False, True])
def test_foreach_copy_alias_order(read_after_write):
    def tensors(device):
        return [torch.full((17,), value, device=device) for value in (1.0, 2.0, 3.0)]

    def pairs(buffers):
        a, b, c = buffers
        if read_after_write:
            return ([a, b], [c, a])
        return ([a, b], [b, c])

    reference = tensors("cpu")
    ref_dest, ref_src = pairs(reference)
    for dst, src in zip(ref_dest, ref_src, strict=True):
        dst.copy_(src)

    actual = tensors(flag_gems.device)
    dest, src = pairs(actual)
    assert flag_gems._foreach_copy_(dest, src) is None
    for result, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.foreach_copy_
def test_foreach_copy_partial_alias_rejected_before_writes():
    first = torch.full((5,), 11, device=flag_gems.device)
    source = torch.ones_like(first)
    shared = torch.arange(9, device=flag_gems.device)
    expected = shared.clone()
    with pytest.raises(RuntimeError, match="source and destination overlap"):
        flag_gems._foreach_copy_([first, shared[1:]], [source, shared[:-1]])
    torch.testing.assert_close(first, torch.full_like(first, 11))
    torch.testing.assert_close(shared, expected)


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("count", (2, 5))
@pytest.mark.parametrize("strided", (False, True))
def test_foreach_copy_updates_version_once(count, strided):
    dsts = [torch.zeros((5, 26), device=flag_gems.device) for _ in range(count)]
    if strided:
        dsts = [t[:, ::2] for t in dsts]
    srcs = [torch.ones_like(dst) for dst in dsts]
    before = [dst._version for dst in dsts]
    assert flag_gems._foreach_copy_(dsts, srcs) is None
    assert [dst._version - v for dst, v in zip(dsts, before)] == [1] * count
    for dst, src in zip(dsts, srcs):
        torch.testing.assert_close(dst, src)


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
        torch.testing.assert_close(compiled(first, second, source), source + 1)
        torch.testing.assert_close(first, source)
        torch.testing.assert_close(second, source)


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
            torch.testing.assert_close(compiled(*actual).cpu(), expected + 1)
            torch.testing.assert_close(actual[0].cpu(), reference)
            torch.testing.assert_close(actual[1].cpu(), expected)
