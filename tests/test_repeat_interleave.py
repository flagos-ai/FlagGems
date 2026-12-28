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

from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    REPEAT_INTERLEAVE_SHAPES = [
        (1024, 1024),
        (20, 320, 15),
    ]
    REPEAT_INTERLEAVE_DIM = [-1, 0]
else:
    REPEAT_INTERLEAVE_SHAPES = [
        (1024, 1024),
        (20, 320, 15),
        (16, 128, 64, 60),
        (16, 7, 57, 32, 29),
    ]
    REPEAT_INTERLEAVE_DIM = [-1, 0, None]


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.repeat_interleave
@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES + [(1,)])
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(ref_inp, repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int_non_contiguous(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)[::2]
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(ref_inp, repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_tensor
@pytest.mark.parametrize("shape", utils.UT_SHAPES_1D)
@pytest.mark.parametrize("dtype", [torch.int32])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_tensor(shape, dtype):
    repeats = torch.randint(0, 30, shape, dtype=dtype, device=flag_gems.device)
    ref_repeats = utils.to_reference(repeats)
    ref_out = torch.repeat_interleave(ref_repeats)

    res_out = flag_gems.repeat_interleave_tensor(repeats)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", [-1, 0, 1])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_tensor(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    repeats = torch.randint(0, 30, (shape[dim],), device=flag_gems.device)
    # GCU300's native repeat-interleave reference calls an unsupported Long
    # comparison. Keep the original device inputs and tested operator, and
    # compute the same-input reference independently with CPU ATen.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.int64_is_supported
        and repeats.dtype == torch.int64
    ):
        ref_inp, ref_repeats = inp.cpu(), repeats.cpu()
    else:
        ref_inp = utils.to_reference(inp)
        ref_repeats = utils.to_reference(repeats)

    ref_out = torch.repeat_interleave(ref_inp, ref_repeats, dim)
    res_out = flag_gems.repeat_interleave_self_tensor(inp, repeats, dim)

    assert res_out.device == inp.device and res_out.dtype == inp.dtype
    assert res_out.shape == ref_out.shape and res_out.stride() == ref_out.stride()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave
@pytest.mark.parametrize("dim", [0, 1, None])
@pytest.mark.parametrize("scalar", [False, True])
def test_repeat_interleave_output_size_and_strides(dim, scalar):
    x = torch.arange(9).reshape(3, 3).T
    repeats = torch.tensor(2) if scalar else torch.tensor([0, 2, 1])
    if dim is None and not scalar:
        repeats = torch.tensor([0, 2, 1] * 3)
    expected = torch.repeat_interleave(x, repeats, dim)
    output_size = expected.numel() if dim is None else expected.shape[dim]
    actual = flag_gems.repeat_interleave_self_tensor(
        x.to(flag_gems.device),
        repeats.to(flag_gems.device),
        dim,
        output_size=output_size,
    )
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.repeat_interleave
def test_repeat_interleave_empty_overloads():
    repeats = torch.empty(0, dtype=torch.int64, device=flag_gems.device)
    assert flag_gems.repeat_interleave_tensor(repeats, output_size=0).shape == (0,)
    x = torch.empty(0, 3, device=flag_gems.device)
    assert flag_gems.repeat_interleave_self_tensor(x, repeats).shape == (0,)
    assert flag_gems.repeat_interleave_self_int(x, 0, 1).shape == (0, 0)


@pytest.mark.repeat_interleave
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA graph API")
def test_repeat_interleave_graph_consumes_new_counts():
    x = torch.tensor([10.0, 20.0, 30.0], device=flag_gems.device)
    counts = torch.tensor([1, 2, 0], device=flag_gems.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            flag_gems.repeat_interleave_self_tensor(x, counts, output_size=3)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = flag_gems.repeat_interleave_self_tensor(x, counts, output_size=3)
    counts.copy_(torch.tensor([0, 1, 2], device=counts.device))
    out.fill_(-1)
    graph.replay()
    utils.gems_assert_equal(out.cpu(), torch.tensor([20.0, 30.0, 30.0]))


@pytest.mark.repeat_interleave
@pytest.mark.parametrize("counts", [[0, 0, 0], [0, 2, 1], [1, 0, 2]])
def test_repeat_interleave_zero_counts_public(counts):
    repeats = torch.tensor(counts, dtype=torch.int64)
    inp = torch.tensor([3.0, 7.0, 11.0])
    total = sum(counts)
    expected = torch.ops.aten.repeat_interleave.self_Tensor(
        inp, repeats, 0, output_size=total
    )
    with _registered_dispatch("repeat_interleave_self_tensor"):
        actual = torch.ops.aten.repeat_interleave.self_Tensor(
            inp.to(flag_gems.device), repeats.to(flag_gems.device), 0, output_size=total
        )
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.repeat_interleave
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("kind", ["int", "scalar", "vector"])
@pytest.mark.parametrize("output_size", [None, 2])
def test_repeat_interleave_scalar_explicit_dim(dim, kind, output_size, monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.repeat_interleave")
    inp = torch.tensor(7.0)
    counts = {"int": 2, "scalar": torch.tensor(2), "vector": torch.tensor([2])}[kind]
    with pytest.raises(IndexError):
        torch.repeat_interleave(inp, counts, dim, output_size=output_size)

    def unexpected(*args, **kwargs):
        pytest.fail(
            "scalar dimension must be checked before building a prefix or launching"
        )

    monkeypatch.setattr(common, "_prefix", unexpected)
    monkeypatch.setattr(common, "_launch", unexpected)
    operator = (
        common.repeat_interleave_self_int
        if kind == "int"
        else common.repeat_interleave_self_tensor
    )
    with pytest.raises(IndexError):
        operator(inp, counts, dim, output_size=output_size)


@pytest.mark.repeat_interleave
@pytest.mark.parametrize("kind", ["int", "scalar", "vector"])
@pytest.mark.parametrize("count", [0, 2])
def test_repeat_interleave_scalar_flatten(kind, count):
    data = torch.tensor([-5.0, 7.0])
    inp = data.to(flag_gems.device)[1]
    counts = {
        "int": count,
        "scalar": torch.tensor(count),
        "vector": torch.tensor([count]),
    }[kind]
    expected = torch.repeat_interleave(data[1], counts, output_size=count)
    if kind == "int":
        actual = flag_gems.repeat_interleave_self_int(inp, count, output_size=count)
    else:
        actual = flag_gems.repeat_interleave_self_tensor(
            inp, counts.to(inp.device), output_size=count
        )
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(inp.cpu(), data[1])


@pytest.mark.repeat_interleave_self_int
@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("transpose", [False, True])
def test_repeat_interleave_negative_view(dim, transpose):
    data = torch.arange(1, 14, dtype=torch.float32)
    storage = data.to(flag_gems.device)
    src = storage[1:].reshape(3, 4)
    host = data[1:].reshape(3, 4)
    if transpose:
        src, host = src.T, host.T
    x = torch._neg_view(src)
    assert x.is_neg()
    size = host.numel() if dim is None else host.shape[dim]
    counts = torch.arange(size, dtype=torch.int64) % 3 + 1
    total = int(counts.sum())
    expected = torch.repeat_interleave(-host, counts, dim, output_size=total)
    actual = flag_gems.repeat_interleave_self_tensor(
        x, counts.to(x.device), dim, output_size=total
    )
    utils.gems_assert_equal(actual.cpu(), expected)
    uniform = flag_gems.repeat_interleave_self_int(x, 2, dim)
    utils.gems_assert_equal(uniform.cpu(), torch.repeat_interleave(-host, 2, dim))
    assert x.is_neg()
    utils.gems_assert_equal(storage.cpu(), data)


@pytest.mark.repeat_interleave
def test_repeat_interleave_host_size_checks(monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.repeat_interleave")
    x = torch.empty(2, 3, dtype=torch.float64)
    counts = torch.ones(2, dtype=torch.int64)

    def unexpected(*args, **kwargs):
        pytest.fail("invalid size must be rejected before any device work")

    monkeypatch.setattr(common, "_prefix", unexpected)
    monkeypatch.setattr(common, "_launch", unexpected)
    for factor in (-1, 2**62, 2**61, 2**58):
        with pytest.raises(RuntimeError, match="non-negative|overflow"):
            common.repeat_interleave_self_int(x, factor, 0)
    with pytest.raises(RuntimeError, match="dimension overflow"):
        common.repeat_interleave_self_int(x[:, :0], 2**62, 0)
    with pytest.raises(RuntimeError, match="storage size overflow"):
        common.repeat_interleave_self_tensor(x, counts, 0, output_size=2**59)
    with pytest.raises(RuntimeError, match="storage size overflow"):
        common.repeat_interleave_tensor(counts, output_size=2**60)


@pytest.mark.repeat_interleave
@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.repeat_interleave_tensor
@pytest.mark.parametrize("length", [255, 256, 257])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_repeat_interleave_strided_negative_counts(length, dtype):
    counts = torch.arange(length, dtype=dtype) % 4
    total = int(counts.sum())
    backing = torch.stack((counts, -counts), dim=1).to(flag_gems.device)
    repeats = backing[:, 1]._neg_view()
    assert repeats.is_neg() and not repeats.is_contiguous()
    host = torch.arange(2 * length, dtype=torch.float32).view(length, 2).T
    inp = host.to(flag_gems.device)
    for output_size in (None, total):
        idx = flag_gems.repeat_interleave_tensor(repeats, output_size=output_size)
        expected = torch.repeat_interleave(counts, output_size=output_size)
        assert idx.dtype == expected.dtype and idx.device == repeats.device
        utils.gems_assert_equal(idx.cpu(), expected)
        result = flag_gems.repeat_interleave_self_tensor(
            inp, repeats, -1, output_size=output_size
        )
        gold = torch.repeat_interleave(host, counts, -1, output_size=output_size)
        assert result.dtype == inp.dtype and result.device == inp.device
        utils.gems_assert_equal(result.cpu(), gold)
    assert repeats.is_neg()
    utils.gems_assert_equal(backing.cpu(), torch.stack((counts, -counts), dim=1))


@pytest.mark.repeat_interleave_tensor
@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_repeat_interleave_multi_tile_counts(dtype):
    # A correct total can conceal an incorrect carry on the first tile.
    counts = ((torch.arange(51201) * 13 + 19) % 30).to(dtype)
    expected = torch.repeat_interleave(counts)
    device_counts = counts.to(flag_gems.device)
    indices = flag_gems.repeat_interleave_tensor(device_counts)
    utils.gems_assert_equal(indices.cpu(), expected)
    data = torch.arange(counts.numel(), dtype=torch.float32)
    out = flag_gems.repeat_interleave_self_tensor(
        data.to(flag_gems.device), device_counts, 0, output_size=expected.numel()
    )
    utils.gems_assert_equal(out.cpu(), torch.repeat_interleave(data, counts))


@pytest.mark.repeat_interleave_tensor
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1, 17, 255, 256, 257])
def test_repeat_interleave_short_spans(n, dtype):
    for total in (0, n * 32 - 1, n * 32, n * 32 + 1):
        # A single long run spanning the allocation threshold, surrounded
        # by zeros. The input has a nonzero storage offset and stride two.
        counts = torch.zeros((n, 2), dtype=dtype)
        counts[n // 2, 1] = total
        device_counts = counts.to(flag_gems.device)[:, 1]
        actual = flag_gems.repeat_interleave_tensor(device_counts)
        expected = torch.repeat_interleave(counts[:, 1])
        assert actual.is_contiguous() and actual.storage_offset() == 0
        assert actual.dtype == dtype and actual.device == device_counts.device
        assert actual.shape == expected.shape
        utils.gems_assert_equal(actual.cpu(), expected)
        utils.gems_assert_equal(device_counts.cpu(), counts[:, 1])


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("output_size", [None, 3])
def test_repeat_interleave_registered_backward(output_size):
    x = torch.tensor([1.0, 2.0], device=flag_gems.device, requires_grad=True)
    repeats = torch.tensor([2, 1], dtype=torch.int64, device=x.device)
    with _registered_dispatch("repeat_interleave_self_tensor"):
        y = torch.repeat_interleave(x, repeats, dim=0, output_size=output_size)
    utils.gems_assert_equal(y.cpu(), torch.tensor([1.0, 1.0, 2.0]))
    y.sum().backward()
    utils.gems_assert_equal(x.grad.cpu(), torch.tensor([2.0, 1.0]))


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("dim", [None, -1])
@pytest.mark.parametrize("view", ["plain", "conj", "negative", "both"])
def test_repeat_interleave_complex_vjp(dim, view):
    # Transfer real lanes for devices without a native complex copy kernel.
    host = torch.tensor(
        [[7 - 2j, 3j], [1 + 3j, 2 - 4j], [2 + 7j, -1 - 2j]],
        dtype=torch.complex64,
        requires_grad=True,
    )
    data = torch.view_as_real(host.detach()).to(flag_gems.device)
    src = torch.view_as_complex(data).requires_grad_()
    counts = torch.tensor([2, 0, 1, 2] if dim is None else [2, 1])
    total = int(counts.sum())

    def transform(t):
        t = t[1:].T
        assert t.storage_offset() == 2 and not t.is_contiguous()
        if view in ("negative", "both"):
            # Keep the lazy neg bit on the complex view but let its
            # upstream VJP use real lanes on devices without complex neg.
            t = torch.view_as_complex(torch.view_as_real(t)._neg_view())
            assert t.is_neg()
        if view in ("conj", "both"):
            t = t.conj()
        return t

    expected = torch.repeat_interleave(transform(host), counts, dim, output_size=total)
    with _registered_dispatch("repeat_interleave_self_tensor"):
        actual = torch.repeat_interleave(
            transform(src), counts.to(src.device), dim, output_size=total
        )
    assert actual.device == src.device and actual.dtype == host.dtype
    assert actual.shape == expected.shape and actual.stride() == expected.stride()

    def compare(got, want):
        got = torch.view_as_real(got.resolve_conj().resolve_neg())
        want = torch.view_as_real(want.resolve_conj().resolve_neg())
        utils.gems_assert_equal(got.cpu(), want)

    compare(actual, expected)
    weights = torch.arange(expected.numel() * 2, dtype=torch.float32)
    dz = torch.view_as_complex(weights.reshape(*expected.shape, 2)).requires_grad_()
    d_out = torch.view_as_complex(torch.view_as_real(dz.detach()).to(src.device))
    d_out.requires_grad_()
    (want,) = torch.autograd.grad(expected, host, dz, create_graph=True)
    (got,) = torch.autograd.grad(actual, src, d_out, create_graph=True)
    compare(got, want)
    (want2,) = torch.autograd.grad(want, dz, host.detach())
    (got2,) = torch.autograd.grad(got, d_out, src.detach())
    compare(got2, want2)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("n", [0, 2])
def test_repeat_interleave_empty_backward(n):
    inp = torch.empty(n, 4, device=flag_gems.device, requires_grad=True)
    repeats = torch.zeros(n, dtype=torch.int64, device=inp.device)
    with _registered_dispatch("repeat_interleave_self_tensor"):
        out = torch.repeat_interleave(inp, repeats, dim=0, output_size=0)
    assert out.shape == (0, 4)
    (grad,) = torch.autograd.grad(out, inp, torch.empty_like(out))
    utils.gems_assert_equal(grad.cpu(), torch.zeros(n, 4))


@pytest.mark.repeat_interleave
@pytest.mark.repeat_interleave_tensor
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dynamic scan")
def test_repeat_interleave_ascend_dynamic_prefix():
    import importlib

    common = importlib.import_module("flag_gems.ops.repeat_interleave")
    for values, error in [
        ([1] * 255 + [-1], "non-negative"),
        ([2**63 - 1, 1, 2**63 - 1, 7], "overflow"),
    ]:
        counts = torch.tensor(values, dtype=torch.int64, device=flag_gems.device)
        with pytest.raises(RuntimeError, match=error):
            common._prefix(counts, None)

    # Inspect a wide total without allocating the expanded output.
    counts = torch.tensor([2**32, 0, 3], dtype=torch.int64, device=flag_gems.device)
    prefix, total = common._prefix(counts, None)
    assert total == 2**32 + 3
    utils.gems_assert_equal(prefix.cpu(), torch.tensor([2**32, 2**32, 2**32 + 3]))


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("width", [4, 128])
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend TLE metadata")
def test_repeat_interleave_ascend_checked_counts(width):
    x = torch.arange(2 * width, dtype=torch.float32).reshape(2, width)
    inp = x.to(flag_gems.device)
    for counts, total, message in [
        ([1, 1], 3, "output_size"),
        ([1, 1], 1, "output_size"),
        ([1, -1], 0, "non-negative"),
        ([2], 3, "output_size"),
        ([2**32, 1], 1, "overflow"),
        ([2**31 - 1, 1], 2, "overflow"),
    ]:
        rep = torch.tensor(counts, dtype=torch.int64, device=inp.device)
        with pytest.raises(RuntimeError, match=message):
            flag_gems.repeat_interleave_self_tensor(inp, rep, 0, output_size=total)
    for counts in [torch.tensor(2), torch.tensor([2]), torch.tensor([2, 0])]:
        expected = torch.repeat_interleave(x, counts, 0)
        got = flag_gems.repeat_interleave_self_tensor(
            inp, counts.to(inp.device), 0, output_size=expected.shape[0]
        )
        utils.gems_assert_equal(got.cpu(), expected)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend TLE gather tile")
def test_repeat_interleave_ascend_full_slab():
    host = torch.arange(64 * 32, dtype=torch.float32).view(64, 32)
    counts = (torch.arange(64) * 17 + 11) % 31
    want = torch.repeat_interleave(host, counts, 0)
    got = flag_gems.repeat_interleave_self_tensor(
        host.to(flag_gems.device),
        counts.to(flag_gems.device),
        0,
        output_size=want.size(0),
    )
    utils.gems_assert_equal(got.cpu(), want)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("n", [1, 16, 31, 32, 33])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_repeat_interleave_wide_slices(n, dtype):
    # Repeated inclusive totals, offset counts and a masked final channel tile.
    counts = torch.zeros((n, 2), dtype=dtype)
    counts[::3, 1] = 2
    counts[-1, 1] = 3
    device_counts = counts.to(flag_gems.device)[:, 1]
    for width, offset in ((256, 0), (1025, 0), (2048, 1)):
        storage = torch.arange(n * width + offset, dtype=torch.int32)
        data = storage[offset:].view(n, width)
        expected = torch.repeat_interleave(data, counts[:, 1], 0)
        inp = storage.to(flag_gems.device)[offset:].view(n, width)
        assert inp.storage_offset() == offset
        for size in (None, expected.shape[0]):
            result = flag_gems.repeat_interleave_self_tensor(
                inp, device_counts, 0, output_size=size
            )
            assert result.dtype == data.dtype and result.device == inp.device
            assert result.shape == expected.shape and result.is_contiguous()
            utils.gems_assert_equal(result.cpu(), expected)
            utils.gems_assert_equal(device_counts.cpu(), counts[:, 1])
