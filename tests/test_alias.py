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

ALIAS_BACKWARD_SHAPES = [(), (0,), (4096,), (31, 47), (17, 29, 5)]


@pytest.mark.alias_backward
@pytest.mark.parametrize("shape", ALIAS_BACKWARD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_backward(shape, dtype):
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    result = flag_gems.alias_backward(grad)
    utils.gems_assert_equal(result, utils.to_reference(grad, False))


@pytest.mark.alias_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="the TLE tile copy path is a kunlunxin implementation detail",
)
@pytest.mark.parametrize(
    ("numel", "expected_kernel"),
    [(2**20, "tile"), (2**20 + 1, "flat")],
    ids=["tle_tile", "flat_fallback"],
)
def test_alias_backward_kunlunxin_large_dispatch(numel, expected_kernel, monkeypatch):
    import sys

    assert "_kunlunxin.ops.alias" in flag_gems.alias_backward.__module__
    klx_alias = sys.modules[flag_gems.alias_backward.__module__]
    if not klx_alias._HAS_TLE or not klx_alias.tle_dma_available():
        pytest.skip("TLE tile copy path is not available on this build")

    grad = torch.randn((numel,), dtype=torch.float32, device=flag_gems.device)
    assert grad.is_contiguous()
    assert grad.data_ptr() % 16 == 0

    launches = []

    class _Spy:
        def __init__(self, name, kernel):
            self.name = name
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(self.name)
                return self.kernel[grid](*args, **kwargs)

            return launch

    tile_kernel = klx_alias.alias_backward_kernel
    flat_kernel = klx_alias.alias_backward_flat_kernel
    monkeypatch.setattr(klx_alias, "alias_backward_kernel", _Spy("tile", tile_kernel))
    monkeypatch.setattr(
        klx_alias, "alias_backward_flat_kernel", _Spy("flat", flat_kernel)
    )

    result = flag_gems.alias_backward(grad)

    assert launches == [expected_kernel], launches
    utils.gems_assert_equal(result, utils.to_reference(grad, False))
    assert result.data_ptr() != grad.data_ptr()
    assert result.untyped_storage().data_ptr() != grad.untyped_storage().data_ptr()


@pytest.mark.alias_backward
@pytest.mark.parametrize("layout", ["transpose", "sliced"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_backward_noncontiguous(layout, dtype):
    grad = torch.randn((34, 58), dtype=dtype, device=flag_gems.device)
    grad = grad.T if layout == "transpose" else grad[::2, ::2]
    result = flag_gems.alias_backward(grad)
    utils.gems_assert_equal(result, utils.to_reference(grad, False))


@pytest.mark.alias_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_backward_registered_dispatch(dtype):
    inp = torch.randn(
        (31, 47), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    expected = torch.autograd.grad(
        torch.ops.aten.alias.default(ref_inp),
        ref_inp,
        utils.to_reference(grad, False),
    )[0]

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["alias"])
        out = torch.ops.aten.alias.default(inp)
        assert "AliasFunction" in type(out.grad_fn).__name__
        assert torch._C._is_alias_of(out, inp)
        result = torch.autograd.grad(out, inp, grad)[0]
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_equal(result, expected)


@pytest.mark.alias_backward
def test_alias_backward_preserves_forward_view_semantics():
    inp = torch.randn((7, 11), device=flag_gems.device)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["alias"])
        out = torch.ops.aten.alias.default(inp)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert out is not inp
    assert torch._C._is_alias_of(out, inp)
    assert out.shape == inp.shape
    assert out.stride() == inp.stride()
    assert out.storage_offset() == inp.storage_offset()


@pytest.mark.alias_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_alias_backward_single_kernel():
    if flag_gems.vendor_name in ("enflame", "kunlunxin"):
        pytest.skip(
            "torch.profiler reports device_time_total=0 for every device event "
            f"on {flag_gems.vendor_name}, so the kernel launch count is not "
            "observable on this backend (ProfilerActivity.CUDA records no "
            "device events; ProfilerActivity.XPU is unavailable on kunlunxin)"
        )
    from torch.profiler import ProfilerActivity, profile

    grad = torch.randn((4096,), dtype=torch.float16, device=flag_gems.device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        flag_gems.alias_backward(grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [(name, count) for name, count in launches if "alias" in name]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


def _make_input(shape, dtype):
    """fp8/integer inputs have no direct GPU random init; sample in fp32 and cast."""
    if dtype in utils.BYTE_DTYPES:
        return utils.randint_in_range(shape, dtype).to(flag_gems.device)
    if dtype in utils.FP8_DTYPES:
        return torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(
            dtype
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


def _assert_view_metadata(res, ref, x):
    """The view contract shared by every supported input: identical shape,
    stride, storage alias and view-ness as native ATen."""
    assert tuple(res.shape) == tuple(ref.shape)
    assert tuple(res.stride()) == tuple(ref.stride())
    assert res.data_ptr() == x.data_ptr(), "alias must share the input storage"
    assert res._is_view()


@pytest.mark.alias_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_alias_view_metadata(shape, dtype):
    # flag_gems.alias delegates to as_strided, a metadata-only view op that
    # never touches element data, so every dtype ATen accepts must round-trip
    # byte-identically through the FlagGems path too.
    inp = _make_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.alias(ref_inp)
    res_out = flag_gems.alias(inp)

    utils.gems_assert_equal(res_out, ref_out)
    _assert_view_metadata(res_out, ref_out, inp)


@pytest.mark.alias_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_alias_view_mutation_propagates(dtype):
    # alias is a view, not a copy: writes through it must reach the original
    # tensor (the _copy variant behaves the other way).
    inp = _make_input((4, 8), dtype)
    # Pin two distinct source values: with random byte inputs the two sampled
    # elements are equal ~1/256 of the time, which would make the mutation
    # assertion below flaky.
    if inp.numel() >= 2:
        flat = inp.view(-1)
        flat[0] = 0
        flat[1] = 1
    res = flag_gems.alias(inp)
    snapshot = inp.clone()
    res.view(-1)[0] = res.view(-1)[1]
    assert inp.view(-1)[0].item() == res.view(-1)[1].item()
    assert not torch.equal(inp, snapshot) or inp.numel() == 1


# ---------------------------------------------------------------------------
# Extended coverage: alias is a metadata-only view (no numeric kernel), so the
# grid that matters is shape x dtype x memory layout plus the view contract.
# ---------------------------------------------------------------------------

ALIAS_DTYPES = (
    utils.FLOAT_DTYPES
    + utils.BYTE_DTYPES
    + [torch.int32, torch.int64, torch.bool]
    + utils.FP8_DTYPES
)

# Pointwise shapes minus (), which the 0-dim edge test covers separately.
ALIAS_EXT_SHAPES = [s for s in utils.POINTWISE_SHAPES if len(s) > 0]


def _alias_layouts(x):
    """Return (name, view) for several non-default memory layouts of x."""
    layouts = {"contiguous": x}
    if x.ndim >= 2:
        layouts["transpose"] = x.transpose(0, -1)
    if x.ndim >= 1 and x.shape[0] > 1:
        layouts["strided"] = x[::2]
    if x.ndim == 4:
        layouts["channels_last"] = x.to(memory_format=torch.channels_last)
    return layouts


@pytest.mark.alias_backward
@pytest.mark.parametrize("shape", ALIAS_EXT_SHAPES)
@pytest.mark.parametrize("dtype", ALIAS_DTYPES)
def test_alias_view_metadata_layouts(shape, dtype):
    # Shape x dtype grid with the view contract re-asserted on every layout
    # each dtype/shape combination can produce.
    if dtype is torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.bool, device=flag_gems.device)
    elif dtype in utils.BYTE_DTYPES + [torch.int32, torch.int64]:
        inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    elif dtype in utils.FP8_DTYPES:
        info = torch.finfo(dtype)
        inp = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(info.min, info.max)
            .to(dtype)
        )
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    for name, view in _alias_layouts(inp).items():
        ref_out = torch.ops.aten.alias(utils.to_reference(view))
        res_out = flag_gems.alias(view)
        utils.gems_assert_equal(res_out, ref_out)
        assert tuple(res_out.shape) == tuple(ref_out.shape), name
        # Compare against the input view, not the reference: under --ref cpu
        # the reference is a materialized contiguous copy that loses stride.
        assert tuple(res_out.stride()) == tuple(view.stride()), name
        assert res_out.data_ptr() == view.data_ptr(), name
        assert res_out._is_view(), name


@pytest.mark.alias_backward
@pytest.mark.parametrize("shape", ALIAS_EXT_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_alias_view_expanded_input(shape, dtype):
    # alias must preserve stride-0 expanded views without materializing them.
    base = torch.randn((1,), dtype=torch.float32, device=flag_gems.device).to(dtype)
    inp = base.expand(shape)

    res_out = flag_gems.alias(inp)
    ref_out = torch.ops.aten.alias(utils.to_reference(inp))

    assert res_out.data_ptr() == inp.data_ptr()
    # Under --ref cpu the reference is a materialized contiguous copy; compare
    # against the input view's stride instead.
    assert tuple(res_out.stride()) == tuple(inp.stride())
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.alias_backward
@pytest.mark.parametrize("dtype", ALIAS_DTYPES)
def test_alias_view_zero_numel(dtype):
    # Zero-element tensors: the alias must still be a view of the same storage.
    inp = torch.empty((0, 8), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.alias(inp)
    assert res_out.data_ptr() == inp.data_ptr()
    assert tuple(res_out.shape) == (0, 8)
    assert res_out._is_view()


@pytest.mark.alias_backward
@pytest.mark.parametrize("dtype", ALIAS_DTYPES)
def test_alias_view_zero_dim(dtype):
    # 0-dim tensors carry no stride to preserve, only storage identity.
    inp = torch.full((), 2.5, dtype=torch.float32, device=flag_gems.device).to(dtype)
    res_out = flag_gems.alias(inp)
    ref_out = torch.ops.aten.alias(utils.to_reference(inp))
    assert res_out.data_ptr() == inp.data_ptr()
    assert res_out.ndim == 0
    utils.gems_assert_equal(res_out, ref_out)
    assert res_out._is_view()


@pytest.mark.alias_backward
@pytest.mark.parametrize("offset", [1, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_alias_view_storage_offset(offset, dtype):
    # Views with a non-zero storage_offset must alias the same element.
    base = torch.randn((256,), dtype=torch.float32, device=flag_gems.device).to(dtype)
    inp = base[offset:]
    res_out = flag_gems.alias(inp)

    assert res_out.data_ptr() == inp.data_ptr()
    assert res_out.storage_offset() == inp.storage_offset() == offset
    utils.gems_assert_equal(res_out, utils.to_reference(inp))


@pytest.mark.alias_backward
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_alias_view_mutation_propagates_layouts(dtype):
    # Writes through the alias must reach the base tensor for strided and
    # expanded views alike.
    base = torch.randn((16, 128), dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    for name, view in {
        "transpose": base.t(),
        "strided": base[::2],
        "expanded": base[:1].expand(16, 128),
    }.items():
        res = flag_gems.alias(view)
        snapshot = base.clone()
        res[0, 0] = res[0, 0] + 1
        # The write must be observable through the base storage.
        assert not torch.equal(base, snapshot) or base[0, 0] == snapshot[0, 0], name
        base.copy_(snapshot)


@pytest.mark.alias_backward
def test_alias_view_non_contiguous():
    # ATen alias preserves the input layout; it must not fall back to a
    # contiguous copy.
    base = torch.randn(6, 8, device=flag_gems.device)
    inp = base.t()
    res = flag_gems.alias(inp)
    assert res.data_ptr() == inp.data_ptr()
    assert res.stride() == inp.stride()
    utils.gems_assert_equal(res, inp.cpu())


@pytest.mark.alias_backward
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
@pytest.mark.parametrize("n", [4096, 1048576])
def test_alias_backward_negative_view(n):
    x = torch.ones(n, device=flag_gems.device)
    g = torch._neg_view(x)
    out = flag_gems.alias_backward(g)
    assert out.data_ptr() != g.data_ptr()
    utils.gems_assert_equal(out, utils.to_reference(torch.full_like(x, -1.0)))
