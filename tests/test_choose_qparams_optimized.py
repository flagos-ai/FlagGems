import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# choose_qparams_optimized is float32-only in the aten reference and only has a
# CPU implementation, so we always compare against the CPU reference.
# The op makes discrete branch decisions by comparing float32 sums of squared
# quantization errors. CPU (sequential fp32) and GPU (tree reduction) summation
# diverge as the element count grows, which can flip the search and yield a
# different-but-equally-valid range. We therefore test element counts where the
# decisions are numerically stable across both reduction orders.
CQO_SHAPES = [(128,), (256,), (512,), (1024,), (64, 16)]
# choose_qparams_optimized is float32-only in the aten reference (CPU-only impl),
# so the tested dtype is restricted to float32 rather than utils.FLOAT_DTYPES.
CQO_DTYPES = [torch.float32]


@pytest.mark.choose_qparams_optimized
@pytest.mark.parametrize("shape", CQO_SHAPES)
@pytest.mark.parametrize("dtype", CQO_DTYPES)
@pytest.mark.parametrize("n_bins", [200, 100])
@pytest.mark.parametrize("ratio", [0.16, 0.5])
def test_choose_qparams_optimized(shape, dtype, n_bins, ratio):
    bit_width = 8
    torch.manual_seed(0)
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    numel = res_inp.numel()

    # aten reference is CPU-only float32; force CPU placement regardless of --ref.
    ref_inp = utils.to_reference(res_inp).cpu()
    ref_max, ref_min = torch.choose_qparams_optimized(
        ref_inp.view(-1), numel, n_bins, ratio, bit_width
    )
    # gems_assert_close moves res to CPU when TO_CPU and asserts ref is already on
    # CPU; only move the reference to device for the non-TO_CPU comparison path.
    if not utils.TO_CPU:
        ref_max = ref_max.to(flag_gems.device)
        ref_min = ref_min.to(flag_gems.device)

    res_max, res_min = flag_gems.choose_qparams_optimized(
        res_inp.view(-1), numel, n_bins, ratio, bit_width
    )

    utils.gems_assert_close(res_max, ref_max, torch.float32)
    utils.gems_assert_close(res_min, ref_min, torch.float32)


@pytest.mark.choose_qparams_optimized
def test_choose_qparams_optimized_constant_input():
    # data_range == 0 branch: all values identical.
    bit_width = 8
    n_bins = 200
    ratio = 0.16
    res_inp = torch.full((512,), 1.5, dtype=torch.float32, device=flag_gems.device)
    numel = res_inp.numel()

    ref_inp = utils.to_reference(res_inp).cpu()
    ref_max, ref_min = torch.choose_qparams_optimized(
        ref_inp, numel, n_bins, ratio, bit_width
    )
    if not utils.TO_CPU:
        ref_max = ref_max.to(flag_gems.device)
        ref_min = ref_min.to(flag_gems.device)

    res_max, res_min = flag_gems.choose_qparams_optimized(
        res_inp, numel, n_bins, ratio, bit_width
    )

    utils.gems_assert_close(res_max, ref_max, torch.float32)
    utils.gems_assert_close(res_min, ref_min, torch.float32)


def _check_ascend_prefix(device, host, arguments, atol=1e-4):
    # ATen reads the underlying prefix before making a contiguous copy for
    # the loss. Preserve the host view, including its storage offset.
    available = (
        host.untyped_storage().nbytes() // host.element_size() - host.storage_offset()
    )
    # An expanded view may not have a readable physical prefix. Use a
    # materialized CPU reference in this case, never the out-of-bounds view.
    ref = host.contiguous() if arguments[0] > available else host
    assert ref.device.type == "cpu"
    expected = torch.choose_qparams_optimized(ref, *arguments)
    target = host.device if utils.TO_CPU else device.device
    expected = tuple(t.to(target) for t in expected)
    original = host.to(target)
    result = flag_gems.choose_qparams_optimized(device, *arguments)
    assert len(result) == 2
    assert len({t.untyped_storage().data_ptr() for t in (device, *result)}) == 3
    for actual, reference in zip(result, expected, strict=True):
        assert actual.device == device.device
        assert reference.device == target
        assert actual.shape == reference.shape == (1,)
        assert actual.dtype == reference.dtype == torch.float32
        assert actual.requires_grad == reference.requires_grad
        utils.gems_assert_close(
            actual, reference, torch.float32, equal_nan=True, atol=atol
        )
    assert original.device == target
    utils.gems_assert_equal(device, original, equal_nan=True)


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend dynamic-shape path"
)
@pytest.mark.parametrize(
    "shape,numel,n_bins,ratio,bit_width",
    [
        ((), 1, 23, 0.5, 2),
        ((23,), 0, 73, 0.43, 4),
        ((32,), 31, 73, 0.43, 4),
        ((32,), 32, 73, 0.43, 4),
        ((33,), 33, 73, 0.43, 4),
        ((17, 17), 257, 100, 0.16, 8),
        ((256,), 255, 200, 0.16, 8),
        ((1025,), 1025, 200, 0.16, 8),
        ((2049,), 2049, 200, 0.16, 8),
        ((4096,), 4096, 200, 0.16, 8),
        ((32771,), 32771, 200, 0.16, 8),
        ((1025,), 1025, 200, 0.0, 8),
        ((4097,), 4097, 200, 0.16, 8),
        ((8192,), 8191, 73, 0.43, 4),
        ((8193,), 8192, 73, 0.43, 4),
        ((8193,), 8193, 73, 0.43, 4),
        ((16401,), 16400, 100, 0.16, 8),
    ],
)
def test_choose_qparams_optimized_dynamic_prefix(
    shape, numel, n_bins, ratio, bit_width
):
    host = torch.randn(
        shape, dtype=torch.float32, generator=torch.Generator().manual_seed(3948)
    )
    device = host.to(flag_gems.device)
    arguments = (numel, n_bins, ratio, bit_width)
    _check_ascend_prefix(device, host, arguments)


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend dynamic-shape path"
)
@pytest.mark.parametrize("layout", ["transpose", "stride", "uniform", "broadcast"])
def test_choose_qparams_optimized_strided_prefix(layout):
    host = torch.randn(
        (23, 25), dtype=torch.float32, generator=torch.Generator().manual_seed(711)
    )
    device = host.to(flag_gems.device)
    if layout == "uniform":
        host, device = host.flatten()[1::3], device.flatten()[1::3]
    elif layout == "broadcast":
        host, device = host[:1].expand(6, -1), device[:1].expand(6, -1)
    elif layout == "stride":
        host, device = host[2:, 1::2], device[2:, 1::2]
    else:
        host, device = host.T, device.T
    arguments = (97, 89, 0.23, 4)
    _check_ascend_prefix(device, host, arguments)


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP16 parameter rounding"
)
@pytest.mark.parametrize("scale", [2.0**-25, 2.0**-14, 1.0, 8192.0])
def test_choose_qparams_optimized_quantization_boundaries(scale):
    host = torch.linspace(-1.1, 1.05, 513, dtype=torch.float32) * scale
    host[1] = 1.875 * scale
    device = host.to(flag_gems.device)
    arguments = (host.numel(), 37, 0.45, 8)
    _check_ascend_prefix(
        device, host, arguments, atol=min(1e-4, max(scale * 1e-6, 1e-10))
    )


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend prefix search")
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -0.0])
def test_choose_qparams_optimized_special_values(value):
    host = torch.linspace(-2, 3, 2049)
    host[0] = value
    _check_ascend_prefix(host.to(flag_gems.device), host, (host.numel(), 200, 0.16, 8))


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend prefix search")
def test_choose_qparams_optimized_multi_wave():
    host = torch.linspace(-1, 1, 512 * 1024)
    device = host.to(flag_gems.device)
    _check_ascend_prefix(device[::2], host[::2], (230001, 200, 0.16, 8))


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend prefix validation"
)
@pytest.mark.parametrize("size,numel", [(0, 0), (8, -1), (8, 9)])
def test_choose_qparams_optimized_invalid_prefix(size, numel):
    device = torch.empty(size, device=flag_gems.device, dtype=torch.float32)
    with pytest.raises(ValueError, match="numel"):
        flag_gems.choose_qparams_optimized(device, numel, 200, 0.16, 8)


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend prefix packing")
@pytest.mark.parametrize("numel", [0, 612, 4095, 4096, 4097, 32901])
def test_choose_qparams_optimized_expanded_storage(numel):
    base = torch.linspace(-2.5, 1.5, 7).reshape(1, 7)
    host = base.expand(5000, -1)
    device = base.to(flag_gems.device).expand_as(host)
    assert device.untyped_storage().nbytes() // device.element_size() < 612
    _check_ascend_prefix(device, host, (numel, 200, 0.16, 8))


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend prefix packing")
@pytest.mark.parametrize("layout", ["dense", "transpose", "strided", "linear"])
@pytest.mark.parametrize("numel", [0, 97, 197])
def test_choose_qparams_optimized_negative_view(layout, numel):
    base = torch.randn((23, 25), generator=torch.Generator().manual_seed(0))
    device = base.to(flag_gems.device)

    def view(x):
        if layout == "transpose":
            x = x.T
        elif layout == "strided":
            x = x[:, 1::2]
        elif layout == "linear":
            x = x.flatten()[1::2]
        return x._neg_view()

    host, negative = view(base), view(device)
    assert negative.is_neg()
    _check_ascend_prefix(negative, host, (numel, 89, 0.23, 4))
    utils.gems_assert_equal(device, base if utils.TO_CPU else base.to(device.device))


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend output contract")
def test_choose_qparams_optimized_grad_input():
    # ATen builds fresh bounds from scalars without a gradient edge to input.
    host = torch.linspace(-2, 2, 513, requires_grad=True)
    device = host.detach().to(flag_gems.device).requires_grad_()
    _check_ascend_prefix(device, host, (511, 200, 0.16, 8))
    assert device.grad is None and host.grad is None


@pytest.mark.choose_qparams_optimized
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dispatch")
def test_choose_qparams_optimized_dispatch(caplog):
    op = flag_gems.choose_qparams_optimized
    host = torch.linspace(-1, 1, 257)
    device = host.to(flag_gems.device)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        _check_ascend_prefix(device, host, (257, 200, 0.16, 8))
    assert f"{utils.gems_log_prefix(op)} CHOOSE_QPARAMS_OPTIMIZED" in caplog.text
