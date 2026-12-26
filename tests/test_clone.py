import importlib
import os

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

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


def _in_layout(tensor, layout):
    """A view of a (4, 8) tensor in one of the layouts; ``contiguous`` is the tensor."""
    if layout == "transposed":
        return tensor.t()
    if layout == "expanded":
        return tensor[:, :1].expand(4, 8)
    if layout == "strided":
        return tensor[:, ::2]
    return tensor


# The vendor clones of Ascend and of Enflame GCU300/GCU400 hand a view with a bit to
# copy_, as the generic clone does for a strided view. What the copy kernel does
# itself is the contract of the generic clone.
_GENERIC_CLONE = flag_gems.clone.__module__ == "flag_gems.ops.clone"
_KERNEL_ONLY = pytest.mark.skipif(
    not _GENERIC_CLONE, reason="the clone of this backend uses copy_"
)


@pytest.mark.clone
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "expanded", "strided"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone_negative_view(dtype, layout):
    # torch._neg_view sets a bit on an alias: the storage keeps the values without the
    # sign. The clone holds the values with the sign and no bit, as the clone of ATen.
    torch.manual_seed(0)
    base = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    host = base.cpu()
    view = torch._neg_view(_in_layout(base, layout))

    for memory_format in (torch.preserve_format, torch.contiguous_format):
        ref_out = torch.clone(
            torch._neg_view(_in_layout(host, layout)), memory_format=memory_format
        )
        res_out = flag_gems.clone(view, memory_format=memory_format)

        utils.gems_assert_equal(res_out, ref_out)
        # The bit state is that of the clone of ATen on this device. A backend whose
        # copy_ keeps the bit on its result (Enflame GCU) gets the same from both.
        native = torch.clone(view, memory_format=memory_format)
        assert res_out.is_neg() == native.is_neg()
        assert res_out.stride() == ref_out.stride()


_INT_VIEW = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


@_KERNEL_ONLY
@pytest.mark.clone
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_clone_negative_view_keeps_the_sign_of_a_zero(dtype):
    # The bit flips the sign of every value, a zero included, as ATen does. Unary minus
    # of Triton keeps +0.0 on an A100, so the kernel flips the sign bit itself.
    base = torch.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), -7.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    res_out = flag_gems.clone(torch._neg_view(base)).cpu()
    ref_out = torch.clone(torch._neg_view(base.cpu()))

    assert (
        res_out.view(_INT_VIEW[dtype]).tolist()
        == ref_out.view(_INT_VIEW[dtype]).tolist()
    )


class _NoCopy(TorchDispatchMode):
    """Fails on ``aten::copy_``: the copy kernel of FlagGems does the work on its own."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket.__name__ == "copy_":
            raise AssertionError("clone handed the view to copy_")
        return func(*args, **(kwargs or {}))


def _with_bits(tensor, bits):
    view = tensor.conj() if bits in ("conjugate", "both") else tensor
    return torch._neg_view(view) if bits in ("negative", "both") else view


# Every dtype the copy kernel negates; complex32 is left out as above.
_KERNEL_BIT_DTYPES = (
    utils.ALL_FLOAT_DTYPES
    + utils.SMALL_INT_DTYPES
    + utils.ALL_INT_DTYPES
    + [
        pytest.param(torch.complex64, marks=utils._SKIP_COMPLEX),
        pytest.param(torch.complex128, marks=[utils._SKIP_COMPLEX, utils._SKIP_FP64]),
    ]
)


@_KERNEL_ONLY
@pytest.mark.clone
@pytest.mark.parametrize("bits", ["negative", "conjugate", "both"])
@pytest.mark.parametrize("dtype", _KERNEL_BIT_DTYPES)
def test_clone_view_with_a_bit_takes_the_kernel(dtype, bits):
    # The copy kernel applies the bit itself: a contiguous view is not handed to copy_.
    if not dtype.is_complex and bits != "negative":
        pytest.skip("the conjugate bit of a real tensor is a no-op")
    torch.manual_seed(0)
    parts = torch.randn((2, 4, 8), dtype=torch.float32, device=flag_gems.device)
    base = torch.complex(parts[0], parts[1]) if dtype.is_complex else parts[0]
    base = base.to(dtype)

    with _NoCopy():
        res_out = flag_gems.clone(_with_bits(base, bits))

    ref_out = _with_bits(base.cpu(), bits).clone()
    assert res_out.device == base.device and not res_out.is_neg()
    assert not res_out.is_conj()
    torch.testing.assert_close(res_out.cpu(), ref_out)


@_KERNEL_ONLY
@pytest.mark.clone
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone_negative_view_dense_takes_the_kernel(dtype):
    # A transposed tensor is dense: the kernel negates its storage in any order.
    torch.manual_seed(0)
    base = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    view = torch._neg_view(base.t())

    with _NoCopy():
        res_out = flag_gems.clone(view)

    utils.gems_assert_equal(res_out, torch._neg_view(base.cpu().t()).clone())
    assert res_out.stride() == view.stride()


@pytest.mark.clone
def test_clone_negative_view_of_a_boolean():
    # ATen has no negation of a boolean. The view takes the copy of ATen, which
    # refuses it, instead of a copy of the storage without the bit.
    base = torch.rand((4, 8), device=flag_gems.device) > 0.5
    view = torch._neg_view(base)

    with pytest.raises(RuntimeError):
        flag_gems.clone(view)


@pytest.fixture
def register():
    """Register operators of FlagGems on private libraries, torn down after the test."""
    libraries = []
    previous = flag_gems.current_work_registrar

    def only(names):
        library = torch.library.Library("aten", "IMPL")
        libraries.append(library)
        flag_gems.only_enable(lib=library, include=names)

    yield only

    for library in libraries:
        library._destroy()
    flag_gems.current_work_registrar = previous


@pytest.mark.clone
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clone_negative_view_registered(dtype, caplog, register):
    # PyTorch materialises a view that carries a negative bit through clone before an
    # operator that has no kernel of its own for the bit. With the clone of FlagGems
    # registered, that clone and the operators routed through it give what ATen gives.
    torch.manual_seed(0)
    base = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    host = base.cpu()
    register(["clone"])

    def calls(view):
        in_place = torch._neg_view(view.clone())
        in_place.mul_(3)
        return [view.clone(), view.exp(), in_place], view.to(torch.float32).sum()

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.clone)):
        results, total = calls(torch._neg_view(base))
    assert f"{utils.gems_log_prefix(flag_gems.clone)} CLONE" in caplog.text

    expected, expected_total = calls(torch._neg_view(host))
    for res, ref in zip(results, expected):
        utils.gems_assert_close(res, ref, dtype)
    torch.testing.assert_close(total.cpu(), expected_total, rtol=1e-5, atol=1e-5)


# ATen itself cannot copy a conjugate or negative view of complex32 on the device.
_CLONE_BIT_DTYPES = [d for d in utils.COMPLEX_DTYPES if d != torch.complex32]


@_KERNEL_ONLY
@pytest.mark.clone
@pytest.mark.parametrize("bits", ["conjugate", "negative", "both"])
@pytest.mark.parametrize("dtype", _CLONE_BIT_DTYPES)
def test_clone_complex_view_with_a_bit_keeps_the_sign_of_a_zero(dtype, bits):
    # The sign of a zero flips where the bits say so: the conjugate on the imaginary
    # parts, the negative bit on both, both on the real parts. The clone of ATen on
    # the device is the reference: the negation of a complex zero on the CPU keeps
    # +0.0 on some vector units (AVX512).
    real = torch.tensor([0.0, -0.0, 1.0, float("inf")], device=flag_gems.device)
    imag = torch.tensor([0.0, -0.0, -0.0, float("-inf")], device=flag_gems.device)
    base = torch.complex(real, imag).to(dtype)
    int_dtype = _INT_VIEW[torch.float32 if dtype == torch.complex64 else torch.float64]
    view = _with_bits(base, bits)
    ref_out = torch.view_as_real(torch.clone(view).cpu())
    res_out = torch.view_as_real(flag_gems.clone(view).cpu())

    assert (
        res_out.contiguous().view(int_dtype).tolist()
        == ref_out.contiguous().view(int_dtype).tolist()
    )


@pytest.mark.clone
@pytest.mark.parametrize("bits", ["conjugate", "negative", "both"])
@pytest.mark.parametrize("dtype", _CLONE_BIT_DTYPES)
def test_clone_complex_view_with_a_bit(dtype, bits, caplog, register):
    # A complex view with the conjugate bit, with the negative bit, or with both. The
    # views are made before the operators are registered: conj of FlagGems materialises.
    torch.manual_seed(0)
    parts = torch.randn((2, 4, 8), dtype=torch.float32, device=flag_gems.device)
    base = torch.complex(parts[0], parts[1]).to(dtype)
    host = base.cpu()

    def with_bits(tensor):
        view = tensor.conj() if bits in ("conjugate", "both") else tensor
        return torch._neg_view(view) if bits in ("negative", "both") else view

    view, ref_view = with_bits(base), with_bits(host)
    assert view.is_conj() == ref_view.is_conj()
    assert view.is_neg() == ref_view.is_neg()

    def calls(source):
        # Kunlunxin has complex64 without float64 and downcasts complex128 silently.
        wider = [source.to(torch.complex128)] if utils.fp64_is_supported else []
        return [source.clone(), source.t().clone(), source.sum()] + wider

    results = [flag_gems.clone(view)]
    # With these operators registered, resolving the bit from inside clone recursed.
    register(["clone", "conj", "_conj", "resolve_conj", "conj_physical"])
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.clone)):
        results += calls(view)
    assert f"{utils.gems_log_prefix(flag_gems.clone)} CLONE" in caplog.text

    for res, ref in zip(results, [ref_view.clone()] + calls(ref_view)):
        torch.testing.assert_close(res.cpu(), ref, rtol=1e-4, atol=1e-4)
