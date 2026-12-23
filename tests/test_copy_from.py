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

"""Accuracy and graph tests for ``aten::_copy_from``."""

from __future__ import annotations

import importlib
import logging
import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

SHAPES = [(1, 1024), (32, 64), (8, 16, 32)]
copy_from_module = importlib.import_module("flag_gems.ops.copy_from")


def _reference_copy_from(src, dst):
    """Independent reference: CPU ``dst.copy_(src)`` semantics."""
    ref_src = src.detach().cpu()
    ref_dst = dst.detach().cpu().clone()
    ref_dst.copy_(ref_src)
    return ref_dst


def _assert_same_as_reference(src, dst):
    expected = _reference_copy_from(src, dst)
    utils.gems_assert_equal(dst, expected)
    return dst


@pytest.mark.copy_from
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES)
def test_copy_from_contiguous(shape, dtype):
    if dtype.is_floating_point:
        src = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        src = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    dst = torch.zeros_like(src)

    result = flag_gems.copy_from(src, dst, False)
    assert result is dst
    _assert_same_as_reference(src, dst)


@pytest.mark.copy_from
def test_copy_from_logs_flag_gems_execution(caplog, monkeypatch):
    caplog.set_level(logging.DEBUG, logger="flag_gems.ops.copy_from")

    def fake_copy(dst, src, non_blocking=False):
        return dst

    monkeypatch.setattr(flag_gems, "copy_", fake_copy)
    src = torch.empty(4, device=flag_gems.device)
    dst = torch.empty(4, device=flag_gems.device)

    assert flag_gems.copy_from(src, dst, False) is dst
    assert "GEMS COPY_FROM" in caplog.text


_DTYPE_CAST_CASES = [
    (torch.float32, torch.int8),
    (torch.float32, torch.uint8),
    (torch.float32, torch.bool),
]
if utils.bf16_is_supported:
    _DTYPE_CAST_CASES.insert(0, (torch.float32, torch.bfloat16))
if utils.int64_is_supported:
    _DTYPE_CAST_CASES.append((torch.int32, torch.int64))


@pytest.mark.copy_from
@pytest.mark.parametrize("src_dtype,dst_dtype", _DTYPE_CAST_CASES)
def test_copy_from_dtype_cast(src_dtype, dst_dtype):
    if src_dtype == torch.float32:
        src = torch.randn((32, 64), dtype=src_dtype, device=flag_gems.device)
    else:
        src = torch.randint(
            -100, 100, (32, 64), dtype=src_dtype, device=flag_gems.device
        )
    dst = torch.zeros((32, 64), dtype=dst_dtype, device=flag_gems.device)

    result = flag_gems.copy_from(src, dst, False)
    assert result is dst
    _assert_same_as_reference(src, dst)


@pytest.mark.copy_from
def test_copy_from_strided_views():
    base = torch.randn((12, 16), dtype=torch.float32, device=flag_gems.device)
    src = base.transpose(0, 1)[::2]
    dst = torch.zeros(src.shape, dtype=src.dtype, device=src.device)

    result = flag_gems.copy_from(src, dst, False)
    assert result is dst
    _assert_same_as_reference(src, dst)

    src_t = torch.randn(
        (8, 12), dtype=utils.FLOAT_DTYPES[0], device=flag_gems.device
    ).t()
    dst_t = torch.zeros((8, 12), dtype=src_t.dtype, device=src_t.device).t()
    flag_gems.copy_from(src_t, dst_t, False)
    _assert_same_as_reference(src_t, dst_t)


@pytest.mark.copy_from
@pytest.mark.parametrize(
    "src_shape,dst_shape", [((1, 64), (8, 64)), ((64, 1), (64, 32))]
)
def test_copy_from_broadcast(src_shape, dst_shape):
    src = torch.randn(src_shape, dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros(dst_shape, dtype=src.dtype, device=src.device)

    result = flag_gems.copy_from(src, dst, False)
    assert result is dst
    _assert_same_as_reference(src, dst)


@pytest.mark.copy_from
def test_copy_from_empty_and_alias():
    empty_src = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    empty_dst = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    assert flag_gems.copy_from(empty_src, empty_dst, False) is empty_dst

    inp = torch.randn((4, 5), dtype=torch.float32, device=flag_gems.device)
    ref = inp.clone()
    assert flag_gems.copy_from(inp, inp, False) is inp
    torch.testing.assert_close(inp.cpu(), ref.cpu(), rtol=0, atol=0)


@pytest.mark.copy_from
def test_copy_from_internal_overlap_raises():
    src = torch.randn((4, 8), dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros((1, 8), dtype=torch.float32, device=flag_gems.device).expand(4, 8)

    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.copy_from(src, dst, False)


@pytest.mark.copy_from
def test_copy_from_unaligned_int8_view():
    src_base = torch.arange(17, dtype=torch.int8, device=flag_gems.device)
    dst_base = torch.zeros(17, dtype=torch.int8, device=flag_gems.device)
    src = src_base[1:]
    dst = dst_base[1:]

    result = flag_gems.copy_from(src, dst, False)

    assert result is dst
    torch.testing.assert_close(dst.cpu(), src.cpu(), rtol=0, atol=0)


@pytest.mark.copy_from
@pytest.mark.parametrize(
    "dst_dtype",
    [torch.bool, torch.int8, torch.uint8, torch.int16],
)
def test_copy_from_narrow_and_bool_cast_edges(dst_dtype):
    src = torch.tensor(
        [-1.0, 0.0, 0.5, 2.7, 300.0],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    dst = torch.zeros(src.shape, dtype=dst_dtype, device=flag_gems.device)
    expected = torch.zeros(src.shape, dtype=dst_dtype)
    expected.copy_(src.cpu())

    result = flag_gems.copy_from(src, dst, False)

    assert result is dst
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


@pytest.mark.copy_from
def test_copy_from_zero_tensor_source_and_destination():
    dst = torch.ones((2, 3), dtype=torch.float32, device=flag_gems.device)
    zero_src = torch._efficientzerotensor(
        (1,), dtype=torch.float32, device=flag_gems.device
    )

    result = flag_gems.copy_from(zero_src, dst, False)

    assert result is dst
    torch.testing.assert_close(dst, torch.zeros_like(dst), rtol=0, atol=0)

    zero_dst = torch._efficientzerotensor(
        (4,), dtype=torch.float32, device=flag_gems.device
    )
    with pytest.raises(RuntimeError, match="ZeroTensors are immutable"):
        flag_gems.copy_from(
            torch.ones((4,), dtype=torch.float32, device=flag_gems.device),
            zero_dst,
            False,
        )
    zero_empty_dst = torch._efficientzerotensor(
        (0,), dtype=torch.float32, device=flag_gems.device
    )
    with pytest.raises(RuntimeError, match="ZeroTensors are immutable"):
        flag_gems.copy_from(
            torch.empty((0,), dtype=torch.float32, device=flag_gems.device),
            zero_empty_dst,
            False,
        )


@pytest.mark.copy_from
@pytest.mark.parametrize("src_shape,dst_shape", [((2, 3), (3,)), ((2, 3), (4, 5))])
def test_copy_from_invalid_broadcast_shapes(src_shape, dst_shape):
    src = torch.randn(src_shape, dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros(dst_shape, dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.copy_from(src, dst, False)


@pytest.mark.copy_from
@pytest.mark.skipif(flag_gems.device == "cpu", reason="requires an accelerator device")
@pytest.mark.skipif(
    not copy_from_module._has_native_copy_from(),
    reason="requires a native aten::_copy_from kernel for fallback cases",
)
def test_copy_from_cross_device_fallback():
    src_cpu = torch.arange(32, dtype=torch.int32, device="cpu")
    dst_dev = torch.zeros(32, dtype=torch.int64, device=flag_gems.device)
    ref_h2d = _reference_copy_from(src_cpu, torch.zeros_like(dst_dev).cpu())

    result = flag_gems.copy_from(src_cpu, dst_dev, False)
    assert result is dst_dev
    utils.gems_assert_equal(dst_dev, ref_h2d)

    src_dev = torch.arange(32, dtype=torch.int32, device=flag_gems.device)
    dst_cpu = torch.zeros(32, dtype=torch.int64, device="cpu")
    ref_d2h = _reference_copy_from(src_dev, torch.zeros_like(dst_cpu))
    result = flag_gems.copy_from(src_dev, dst_cpu, False)
    assert result is dst_cpu
    utils.gems_assert_equal(dst_cpu, ref_d2h)


@pytest.mark.copy_from
@pytest.mark.skipif(
    not copy_from_module._has_native_copy_from(),
    reason="requires a native aten::_copy_from registration",
)
def test_copy_from_registered_dispatch(monkeypatch):
    src = torch.randn((32, 64), dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros_like(src)
    calls = []
    original_copy = flag_gems.copy_

    def _record_copy(dst_arg, src_arg, non_blocking=False):
        calls.append((dst_arg, src_arg, non_blocking))
        return original_copy(dst_arg, src_arg, non_blocking)

    monkeypatch.setattr(flag_gems, "copy_", _record_copy)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["copy_from"])
        result = torch.ops.aten._copy_from.default(src, dst, False)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert result is dst
    assert calls, "aten::_copy_from did not dispatch to the FlagGems implementation"
    _assert_same_as_reference(src, dst)


@pytest.mark.copy_from
@pytest.mark.skipif(
    not copy_from_module._has_native_copy_from(),
    reason="requires a native aten::_copy_from kernel for re-entry fallback",
)
def test_copy_from_redispatch_uses_native_without_recursion(monkeypatch):
    src = torch.randn((8,), dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros_like(src)
    sentinel = object()
    calls = []

    def _redispatching_copy_(dst_arg, src_arg, non_blocking=False):
        calls.append((dst_arg, src_arg, non_blocking))
        return copy_from_module.copy_from(src_arg, dst_arg, non_blocking)

    monkeypatch.setattr(flag_gems, "copy_", _redispatching_copy_)
    monkeypatch.setattr(
        copy_from_module,
        "_native_copy_from",
        lambda s, d, nb: sentinel,
    )

    assert copy_from_module.copy_from(src, dst, False) is sentinel
    assert len(calls) == 1


@pytest.mark.copy_from
def test_copy_from_forwards_non_blocking(monkeypatch):
    src = torch.randn((4, 4), dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros_like(src)
    calls = []

    def _fake_copy(dst_arg, src_arg, non_blocking=False):
        calls.append(non_blocking)
        return dst_arg

    monkeypatch.setattr(flag_gems, "copy_", _fake_copy)

    assert flag_gems.copy_from(src, dst, True) is dst
    assert calls == [True]


@pytest.mark.copy_from
def test_copy_from_does_not_retry_after_copy_failure(monkeypatch):
    src = torch.randn((4, 4), dtype=torch.float32, device=flag_gems.device)
    dst = torch.zeros_like(src)
    calls = []

    def _failing_copy(dst_arg, src_arg, non_blocking=False):
        calls.append(True)
        raise RuntimeError("copy failure")

    monkeypatch.setattr(flag_gems, "copy_", _failing_copy)

    with pytest.raises(RuntimeError, match="copy failure"):
        flag_gems.copy_from(src, dst, False)
    assert len(calls) == 1


@pytest.mark.copy_from
def test_copy_from_registration_guard_requires_native_kernel(monkeypatch):
    entries = [entry for entry in flag_gems._FULL_CONFIG if entry[0] == "_copy_from"]
    assert len(entries) == 1
    entry = entries[0]
    assert len(entry) == 3 and callable(entry[2])
    if copy_from_module._has_native_copy_from():
        assert entry[2]() is True

    monkeypatch.setattr(flag_gems, "_has_native_copy_from", lambda: False)
    assert entry[2]() is False


@pytest.mark.copy_from
@pytest.mark.skipif(flag_gems.device == "cpu", reason="requires an accelerator device")
@pytest.mark.skipif(
    not copy_from_module._has_native_copy_from(),
    reason="requires a native aten::_copy_from kernel for fallback cases",
)
def test_copy_from_registered_cross_device_uses_native_fallback(monkeypatch):
    calls = []
    original_native = copy_from_module._native_copy_from

    def _record_native(src_arg, dst_arg, non_blocking):
        calls.append((src_arg.device.type, dst_arg.device.type, non_blocking))
        return original_native(src_arg, dst_arg, non_blocking)

    monkeypatch.setattr(copy_from_module, "_native_copy_from", _record_native)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["copy_from"])

        src_cpu = torch.arange(32, dtype=torch.int32)
        dst_dev = torch.zeros(32, dtype=torch.int64, device=flag_gems.device)
        result_h2d = torch.ops.aten._copy_from.default(src_cpu, dst_dev, False)
        assert result_h2d is dst_dev
        torch.testing.assert_close(
            dst_dev.cpu(), torch.arange(32, dtype=torch.int64), rtol=0, atol=0
        )

        src_dev = torch.arange(32, dtype=torch.int32, device=flag_gems.device)
        dst_cpu = torch.zeros(32, dtype=torch.int64)
        result_d2h = torch.ops.aten._copy_from.default(src_dev, dst_cpu, False)
        assert result_d2h is dst_cpu
        torch.testing.assert_close(
            dst_cpu, torch.arange(32, dtype=torch.int64), rtol=0, atol=0
        )
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert calls, "registered cross-device call did not use native fallback"


@pytest.mark.copy_from
@pytest.mark.skipif(
    not copy_from_module._has_native_copy_from(),
    reason="requires a native aten::_copy_from kernel for overlap comparison",
)
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_copy_from_partial_overlap_matches_native(direction):
    native_base = torch.arange(10, dtype=torch.int64, device=flag_gems.device)
    if direction == "forward":
        native_src, native_dst = native_base[1:], native_base[:-1]
    else:
        native_src, native_dst = native_base[:-1], native_base[1:]
    expected = copy_from_module._native_copy_from(native_src, native_dst, False).clone()

    fg_base = torch.arange(10, dtype=torch.int64, device=flag_gems.device)
    if direction == "forward":
        fg_src, fg_dst = fg_base[1:], fg_base[:-1]
    else:
        fg_src, fg_dst = fg_base[:-1], fg_base[1:]
    result = flag_gems.copy_from(fg_src, fg_dst, False)

    assert result is fg_dst
    torch.testing.assert_close(fg_dst.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.copy_from
@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device for the performance-gated copy path",
)
def test_copy_from_large_strided_musa_uses_native_performance_gate(monkeypatch, caplog):
    # Packed QKV / KV-cache views are non-contiguous but same shape/dtype.
    caplog.set_level(logging.DEBUG, logger="flag_gems.ops.copy_from")
    src_base = torch.randn((2048, 6144), dtype=torch.bfloat16, device="musa")
    src = src_base[:, :4096]
    dst = torch.empty((2048, 4096), dtype=torch.bfloat16, device="musa")
    calls = []
    original_native = copy_from_module._native_copy_from

    def _record_native(src_arg, dst_arg, non_blocking):
        calls.append((src_arg.data_ptr(), dst_arg.data_ptr(), non_blocking))
        return original_native(src_arg, dst_arg, non_blocking)

    monkeypatch.setattr(copy_from_module, "_native_copy_from", _record_native)
    assert copy_from_module._can_delegate_large_musa_copy(src, dst)

    result = copy_from_module.copy_from(src, dst, False)
    assert result is dst
    assert len(calls) == 1
    assert "GEMS COPY_FROM" not in caplog.text
    _assert_same_as_reference(src, dst)


@pytest.mark.copy_from
@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device for the performance-gated copy path",
)
def test_copy_from_performance_gate_keeps_small_and_contiguous_on_flag_gems():
    small_base = torch.randn((64, 128), dtype=torch.bfloat16, device="musa")
    small_src = small_base[:, :64]
    small_dst = torch.empty((64, 64), dtype=torch.bfloat16, device="musa")
    assert not copy_from_module._can_delegate_large_musa_copy(small_src, small_dst)

    large_src = torch.randn((2048, 4096), dtype=torch.bfloat16, device="musa")
    large_dst = torch.empty_like(large_src)
    assert not copy_from_module._can_delegate_large_musa_copy(large_src, large_dst)


@pytest.mark.copy_from
@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device for the performance-gated copy path",
)
def test_copy_from_large_strided_gate_rejects_alias_and_dtype_cast():
    # Unsupported contracts must never enter the performance fast path.
    src_base = torch.empty((2048, 6144), dtype=torch.bfloat16, device="musa")
    src = src_base[:, :4096]
    alias_dst = src_base[:, :4096]
    dtype_dst = torch.empty((2048, 4096), dtype=torch.float16, device="musa")
    assert not copy_from_module._can_delegate_large_musa_copy(src, alias_dst)
    assert not copy_from_module._can_delegate_large_musa_copy(src, dtype_dst)


def _graph_class():
    graph_cls = getattr(torch.musa, "MUSAGraph", None)
    if graph_cls is None:
        graph_cls = getattr(torch.musa, "CUDAGraph", None)
    if graph_cls is None:
        pytest.skip("the MUSA runtime exposes no graph handle")
    return graph_cls


@pytest.mark.copy_from
@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device for graph capture/replay",
)
@pytest.mark.parametrize("case", ["flat", "pointwise"])
def test_copy_from_musa_graph_capture_and_replay(case):
    if case == "flat":
        src = torch.randn((8192,), dtype=torch.bfloat16, device="musa")
        dst = torch.zeros_like(src)
    else:
        src = torch.randn((64, 1), dtype=torch.float32, device="musa")
        dst = torch.zeros((64, 128), dtype=torch.bfloat16, device="musa")

    def run():
        flag_gems.copy_from(src, dst, False)

    side_stream = torch.musa.Stream()
    side_stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(side_stream):
        for _ in range(3):
            run()
    torch.musa.current_stream().wait_stream(side_stream)
    torch.musa.synchronize()

    graph = _graph_class()()
    with torch.musa.graph(graph):
        run()
    torch.musa.synchronize()

    # Update the captured input in place, poison the output, then replay.
    new_src = torch.randn_like(src)
    src.copy_(new_src)
    dst.fill_(math.nan)
    torch.musa.synchronize()

    graph.replay()
    torch.musa.synchronize()

    assert not torch.isnan(dst.float()).any(), "replay did not write the destination"
    expected = _reference_copy_from(src, dst)
    utils.gems_assert_equal(dst, expected)
