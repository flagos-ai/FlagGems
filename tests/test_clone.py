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


@pytest.mark.clone
def test_clone_cpu_tensor_stays_on_native_path():
    """Cloning a CPU tensor through FlagGems must stay on the native path.

    Regression test for #10793: vLLM's ``torch.compile`` path clones the CPU
    RNG state (``torch.clone(torch.random.get_rng_state())``) while FlagGems
    is enabled. CPU tensors must never enter the Triton copy kernel, and the
    result has to keep the requested dtype, layout and host device.
    """
    source = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    channels_last = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
    cases = [
        (source, torch.preserve_format),
        (source.t(), torch.preserve_format),
        (source[:, ::2], torch.preserve_format),
        (channels_last, torch.preserve_format),
        (channels_last, torch.contiguous_format),
        (source.to(torch.float32), torch.contiguous_format),
    ]
    for inp, memory_format in cases:
        expected = torch.ops.aten.clone.default(inp, memory_format=memory_format)
        actual = flag_gems.clone(inp, memory_format=memory_format)
        assert actual.device.type == "cpu"
        assert actual.data_ptr() != inp.data_ptr()
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert tuple(actual.stride()) == tuple(expected.stride())
        assert torch.equal(actual, expected)

    rng_state = torch.random.get_rng_state()
    state_copy = flag_gems.clone(rng_state)
    assert state_copy.device.type == "cpu"
    assert torch.equal(state_copy, rng_state)

    cpu_leaf = torch.randn(4, requires_grad=True)
    leaf_copy = flag_gems.clone(cpu_leaf)
    assert leaf_copy.device.type == "cpu"
    assert leaf_copy.grad_fn is not None
    (leaf_grad,) = torch.autograd.grad(leaf_copy.sum(), cpu_leaf)
    assert torch.equal(leaf_grad, torch.ones_like(cpu_leaf))


@pytest.mark.clone
def test_clone_cpu_dispatch_isolation():
    """Enabling ``clone`` must not hijack CPU ``torch.clone`` calls.

    The Autograd fallthrough belongs to the backend's own Autograd key and
    must be registered as a ``(key, impl)`` pair. When it was written as a
    flat tuple, the Triton clone kernel was bound to the generic Autograd key
    and CPU clones with grad enabled raised
    ``Expected a cuda device, but got: cpu`` (#10793).
    """
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["clone"])

        rng_state = torch.random.get_rng_state()
        assert torch.equal(torch.clone(rng_state), rng_state)

        cpu_leaf = torch.randn(8, 8, requires_grad=True)
        cpu_clone = torch.clone(cpu_leaf)
        assert cpu_clone.device.type == "cpu"
        assert cpu_clone.grad_fn is not None
        (cpu_grad,) = torch.autograd.grad(cpu_clone.sum(), cpu_leaf)
        assert torch.equal(cpu_grad, torch.ones_like(cpu_leaf))

        dev_inp = torch.randn(16, 16, device=flag_gems.device)
        dev_out = torch.clone(dev_inp)
        assert dev_out.device == dev_inp.device
        assert dev_out.data_ptr() != dev_inp.data_ptr()
        assert torch.equal(dev_out, dev_inp)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
