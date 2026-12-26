import importlib
import os

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.clone
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.clone(ref_inp)
    res_out = flag_gems.clone(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.clone
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend torch_npu converts non-contiguous dense tensors to contiguous "
        "when copying to CPU / building the reference, so stride comparison "
        "against the reference differs from the preserved NPU layout"
    ),
)
@pytest.mark.parametrize(
    "case",
    [
        "contiguous",
        "expanded",
        "stepped_slice",
        "transposed",
        "channels_last",
        "permuted",
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone_preserve_format_layout(dtype, case):
    torch.manual_seed(0)
    if case == "channels_last":
        inp = torch.randn((2, 4, 5, 3), dtype=dtype, device=flag_gems.device).permute(
            0, 3, 1, 2
        )
        assert inp.is_contiguous(memory_format=torch.channels_last)
    elif case == "permuted":
        inp = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device).permute(
            2, 0, 1
        )
    else:
        base = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
        if case == "contiguous":
            inp = base
        elif case == "expanded":
            inp = base[:, :1].expand(4, 8)
        elif case == "stepped_slice":
            inp = base[:, ::2]
        else:
            inp = base.t()

    if case == "channels_last" and flag_gems.vendor_name == "ascend":
        ref_inp = inp.cpu().contiguous(memory_format=torch.channels_last)
    else:
        ref_inp = utils.to_reference(inp)
    ref_out = torch.clone(ref_inp)
    res_out = flag_gems.clone(inp)

    assert res_out.shape == ref_out.shape
    assert tuple(res_out.stride()) == tuple(ref_out.stride())
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.clone
@pytest.mark.skipif(
    flag_gems.clone.__module__ != "flag_gems.ops.clone", reason="Generic clone only"
)
@pytest.mark.skipif(not utils.complex_is_supported, reason="Requires complex storage")
@pytest.mark.parametrize(
    "view",
    [
        pytest.param(lambda z: z.mH, id="adjoint"),
        pytest.param(lambda z: z.conj().imag[0, 0], id="imag-scalar"),
        pytest.param(torch._neg_view, id="negative"),
        pytest.param(lambda z: z[:, 1::2].conj(), id="conj"),
        pytest.param(lambda z: torch._neg_view(z[:, 1::2].conj()), id="both"),
    ],
)
def test_clone_registered_lazy_views(view, caplog):
    source = torch.tensor(
        [[1j, 1 + 2j, 3j, 3 - 1j, -5j], [7j, -2 + 1j, 8j, 1 + 0j, -10j]],
        dtype=torch.complex64,
    )
    base = source.to(flag_gems.device)
    x = view(base)
    flags = x.is_conj(), x.is_neg()
    assert any(flags)
    # CPU and CUDA can differ on signed zeros in complex negation.
    expected = torch.clone(x).cpu()

    # Register only clone: even the native resolvers can dispatch back to it.
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["clone"])
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.clone)):
            actual = torch.clone(x)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous

    assert f"{utils.gems_log_prefix(flag_gems.clone)} CLONE" in caplog.messages
    assert (x.is_conj(), x.is_neg()) == flags
    assert not actual.is_conj() and not actual.is_neg()
    assert not torch._C._is_alias_of(actual, x)
    assert actual.dtype == expected.dtype
    assert actual.device == x.device
    assert actual.stride() == expected.stride()
    actual = actual.cpu()
    if expected.is_complex():
        actual = torch.view_as_real(actual)
        expected = torch.view_as_real(expected)
    utils.gems_assert_equal(actual.view(torch.int32), expected.view(torch.int32))
    utils.gems_assert_equal(base.cpu(), source)


@pytest.mark.clone
@pytest.mark.skipif(
    flag_gems.clone.__module__ != "flag_gems.ops.clone", reason="Generic clone only"
)
def test_clone_real_negative_view():
    base = torch.tensor([[0.0, -0.0, 1.0], [-2.0, 3.0, -4.0]])
    x = torch._neg_view(base.to(flag_gems.device).t())
    actual = flag_gems.clone(x)
    assert not actual.is_neg()
    assert actual.stride() == x.stride()
    expected = -base.t()
    utils.gems_assert_equal(actual.cpu().view(torch.int32), expected.view(torch.int32))


@pytest.mark.clone
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone_non_contiguous_values(dtype):
    # Cloning a non-contiguous input must produce a tensor equal to the
    # logical values of the source.
    torch.manual_seed(0)
    base = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    for inp in (base[:, ::2], base.t()):
        ref_out = torch.clone(utils.to_reference(inp))
        res_out = flag_gems.clone(inp)
        utils.gems_assert_equal(res_out, ref_out.to(res_out.dtype))


@pytest.mark.clone
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_clone_autograd(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp.detach(), True).requires_grad_(True)

    res_out = flag_gems.clone(inp)
    ref_out = torch.clone(ref_inp)

    (res_in_grad,) = torch.autograd.grad(res_out.sum(), [inp])
    (ref_in_grad,) = torch.autograd.grad(ref_out.sum(), [ref_inp])

    utils.gems_assert_close(res_in_grad, ref_in_grad.to(dtype), dtype)


@pytest.mark.clone
def test_clone_autograd_non_contiguous():
    torch.manual_seed(0)
    base = torch.randn((4, 8), device=flag_gems.device, requires_grad=True)
    inp = base[:, ::2]
    ref_inp = utils.to_reference(inp.detach(), True).requires_grad_(True)

    res_out = flag_gems.clone(inp)
    ref_out = torch.clone(ref_inp)

    (res_in_grad,) = torch.autograd.grad(res_out.sum(), [inp])
    (ref_in_grad,) = torch.autograd.grad(ref_out.sum(), [ref_inp])

    utils.gems_assert_close(res_in_grad, ref_in_grad.to(torch.float32), torch.float32)


@pytest.mark.clone
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend torch_npu converts non-contiguous dense tensors to contiguous "
        "when copying to CPU / building the reference, so stride comparison "
        "against the reference differs from the preserved NPU layout"
    ),
)
@pytest.mark.parametrize("memory_format", [None, "contiguous", "preserve"])
@pytest.mark.parametrize("transpose", [False, True])
def test_clone_under_torch_compile(memory_format, transpose):
    """``clone`` must trace under ``torch.compile`` without reading a data pointer.

    ``aten::clone`` is a composite op whose Meta implementation is a "default
    backend kernel": shape propagation re-runs the registered backend
    implementation instead of a dedicated meta function.  Since FlagGems owns
    the device dispatch key, that fallback used to land in the Triton launcher,
    which calls ``data_ptr()`` on the FakeTensor and raises.  ``_clone_impl``
    now resolves the layout for metadata-only inputs instead of launching.
    """
    inp = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    if transpose:
        inp = inp.t()
    fmt = {"contiguous": torch.contiguous_format, "preserve": torch.preserve_format}
    kwargs = {} if memory_format is None else {"memory_format": fmt[memory_format]}

    expected = torch.ops.aten.clone.default(utils.to_reference(inp), **kwargs)
    compiled = torch.compile(
        lambda x: torch.ops.aten.clone.default(x, **kwargs),
        backend="eager",
        fullgraph=True,
    )
    actual = compiled(inp)

    utils.gems_assert_equal(actual, expected)
    assert actual.stride() == expected.stride()


@pytest.mark.clone
def test_clone_capped_grid_unaligned_tail(monkeypatch):
    # Exercise the generic capped-grid planner with a bounded legal tensor.
    clone_ops = importlib.import_module("flag_gems.ops.clone")
    monkeypatch.setattr(clone_ops, "_MAX_GRID_X", 2)
    source = torch.arange(3 * 1024 + 7, dtype=torch.int32, device="cpu")
    inp = source.to(flag_gems.device)
    actual = clone_ops.clone(inp)
    assert actual.data_ptr() != inp.data_ptr()
    utils.gems_assert_equal(actual, source)


@pytest.mark.clone
@pytest.mark.skipif(
    os.getenv("FLAGGEMS_AUDIT_LARGE_MEMORY") != "1",
    reason="requires more than 4 GiB for the input and clone",
)
def test_clone_wide_flat_offsets():
    boundary = 2**31
    inp = torch.full((boundary + 1,), 17, dtype=torch.uint8, device=flag_gems.device)
    inp[0] = 23
    inp[boundary - 1] = 31
    inp[boundary] = 47
    actual = flag_gems.clone(inp)
    assert actual.shape == inp.shape
    assert actual.data_ptr() != inp.data_ptr()
    assert actual[0].item() == 23
    assert actual[boundary - 1].item() == 31
    assert actual[boundary].item() == 47


@pytest.mark.clone
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Tests for Ascend clone kernel"
)
@pytest.mark.parametrize(
    "shape",
    [
        (73728 * 1024,),
        (1024, 65537),
        (64, 1024, 1025),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone_ascend_large_shapes(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.clone(ref_inp)
    res_out = flag_gems.clone(inp)

    utils.gems_assert_equal(res_out, ref_out)
