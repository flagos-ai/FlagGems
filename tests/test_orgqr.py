import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import _SKIP_FP64

_COMPLEX_DTYPES = (
    [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
    if utils.complex_is_supported
    else []
)

ORGQR_SHAPES = [(3, 0), (4, 3), (8, 5), (16, 8), (32, 16), (64, 32), (128, 64)]
ORGQR_BATCH_SHAPES = [(0, 4, 3), (2, 8, 5), (2, 3, 16, 8)]
# The enflame GCU backend has no float64 arithmetic unit, but its gcu400 orgqr
# specialization runs the reflector sweep in fp32 over the compact float64
# payload, matching the native behaviour (max deviation vs an fp64 CPU
# reference is ~1.3e-7, far inside the assert_close tolerance). Only this
# backend keeps the float64 coverage instead of skipping the dtype wholesale.
ORGQR_DTYPES = [
    torch.float32,
    (
        torch.float64
        if flag_gems.vendor_name == "enflame"
        else pytest.param(torch.float64, marks=_SKIP_FP64)
    ),
]


def make_reflectors(shape, dtype):
    matrix = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return torch.geqrf(matrix)


def _musa_orgqr_cpu_reference(input, tau):
    # Apply the packed Householder reflectors to the first n identity columns.
    # This PyTorch build does not provide CPU LAPACK.
    m, n = input.shape[-2:]
    q = torch.eye(m, n, dtype=input.dtype, device=input.device)
    q = q.expand(*input.shape[:-2], m, n).clone()
    for idx in range(tau.shape[-1] - 1, -1, -1):
        tail = input[..., idx + 1 :, idx]
        v = torch.cat((torch.ones_like(input[..., idx : idx + 1, idx]), tail), dim=-1)
        block = q[..., idx:, :]
        projection = (v.conj().unsqueeze(-1) * block).sum(dim=-2)
        q[..., idx:, :] = block - (
            (tau[..., idx, None] * v).unsqueeze(-1) * projection.unsqueeze(-2)
        )
    return q


def _reference_orgqr(input, tau):
    try:
        return torch.orgqr(input, tau)
    except RuntimeError as error:
        if (
            flag_gems.vendor_name != "mthreads"
            or input.device.type != "cpu"
            or "requires compiling PyTorch with LAPACK" not in str(error)
        ):
            raise

    return _musa_orgqr_cpu_reference(input, tau)


def _reference_orgqr_out(input, tau, out):
    if flag_gems.vendor_name == "mthreads" and input.device.type == "cpu":
        reference = _musa_orgqr_cpu_reference(input, tau)
        out.resize_(reference.shape)
        return out.copy_(reference.to(out.dtype))
    return torch.orgqr(input, tau, out=out)


@pytest.mark.orgqr
@pytest.mark.parametrize("shape", ORGQR_SHAPES + ORGQR_BATCH_SHAPES)
@pytest.mark.parametrize("dtype", ORGQR_DTYPES)
def test_accuracy_orgqr(shape, dtype):
    use_empty_cpu_reference = flag_gems.vendor_name == "mthreads" and shape[-1] == 0
    if use_empty_cpu_reference:
        # The zero-column Q and reflector vector are empty, including without LAPACK.
        ref = torch.empty(shape, dtype=dtype, device="cpu")
        input = ref.to(flag_gems.device)
        tau = torch.empty((*shape[:-2], 0), dtype=dtype, device=input.device)
    else:
        input, tau = make_reflectors(shape, dtype)
        ref = _reference_orgqr(utils.to_reference(input), utils.to_reference(tau))
    result = flag_gems.orgqr(input, tau)
    if use_empty_cpu_reference:
        assert result.device == input.device
    utils.gems_assert_close(result, ref, dtype)


@pytest.mark.orgqr
@pytest.mark.parametrize("k", [0, 2, 5])
def test_orgqr_k_cases(k):
    input, tau = make_reflectors((7, 5), torch.float32)
    tau = tau[:k]
    ref = _reference_orgqr(utils.to_reference(input), utils.to_reference(tau))
    result = flag_gems.orgqr(input, tau)
    utils.gems_assert_close(result, ref, torch.float32)


@pytest.mark.orgqr
def test_orgqr_invalid_shapes():
    with pytest.raises(RuntimeError):
        flag_gems.orgqr(
            torch.randn((2, 3), device=flag_gems.device),
            torch.randn((2,), device=flag_gems.device),
        )
    with pytest.raises(RuntimeError):
        flag_gems.orgqr(
            torch.randn((4, 3), device=flag_gems.device),
            torch.randn((4,), device=flag_gems.device),
        )


@pytest.mark.orgqr
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason=(
        "enflame GCU has no complex aten::geqrf/aten::orgqr kernel: "
        "make_reflectors aborts the process inside aten::geqrf, so the native "
        "complex reference used by this case cannot be produced"
    ),
)
@pytest.mark.parametrize("dtype", _COMPLEX_DTYPES)
def test_orgqr_complex_is_explicitly_unsupported(dtype):
    input, tau = make_reflectors((4, 3), dtype)
    assert torch.orgqr(input, tau).dtype == dtype
    with pytest.raises(RuntimeError, match="complex dtypes are not supported"):
        flag_gems.orgqr(input, tau)


@pytest.mark.orgqr_out
@pytest.mark.parametrize("shape", ORGQR_SHAPES)
@pytest.mark.parametrize("dtype", ORGQR_DTYPES)
def test_accuracy_orgqr_out(shape, dtype):
    if flag_gems.vendor_name == "mthreads" and shape[-1] == 0:
        # Zero columns imply zero reflectors and an empty Q with the input shape.
        # The empty result is defined without calling geqrf or LAPACK.
        ref_out = torch.empty(shape, dtype=dtype, device="cpu")
        input = ref_out.to(flag_gems.device)
        tau = torch.empty((*shape[:-2], 0), dtype=dtype, device=input.device)
    else:
        input, tau = make_reflectors(shape, dtype)
        ref_input = utils.to_reference(input)
        ref_tau = utils.to_reference(tau)
        ref_out = torch.empty(0, dtype=dtype, device=ref_input.device)
        assert _reference_orgqr_out(ref_input, ref_tau, ref_out) is ref_out
    out = torch.empty(0, dtype=dtype, device=flag_gems.device)
    result = flag_gems.orgqr_out(input, tau, out=out)
    assert result is out
    assert out.shape == input.shape
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.orgqr_out
@pytest.mark.parametrize("dtype", ORGQR_DTYPES)
@pytest.mark.parametrize("layout", ["transposed_batch", "sliced_batch"])
def test_orgqr_out_multiple_noncontiguous_batch_dimensions(dtype, layout):
    input, tau = make_reflectors((2, 3, 7, 5), dtype)
    ref_input = utils.to_reference(input)
    ref_tau = utils.to_reference(tau)

    def make_out(device):
        if layout == "transposed_batch":
            return torch.full(
                (3, 2, 7, 5), float("nan"), dtype=dtype, device=device
            ).transpose(0, 1)
        return torch.full((4, 3, 7, 5), float("nan"), dtype=dtype, device=device)[::2]

    out = make_out(flag_gems.device)
    ref_out = make_out(ref_input.device)
    original_stride = out.stride()
    original_pointer = out.data_ptr()
    assert not out.is_contiguous()
    # These batch layouts cannot be flattened without allocating a copy.
    with pytest.raises(RuntimeError):
        out.view(6, 7, 5)

    reference = _reference_orgqr_out(ref_input, ref_tau, ref_out)
    result = flag_gems.orgqr_out(input, tau, out=out)

    assert result is out
    assert out.stride() == original_stride
    assert out.data_ptr() == original_pointer
    utils.gems_assert_close(out, reference, dtype)


@pytest.mark.orgqr_out
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is not supported")
@pytest.mark.parametrize("output_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("nonflattenable", [False, True])
def test_orgqr_out_casts_only_final_result(output_dtype, nonflattenable):
    matrix = torch.randn((2, 3, 31, 19), dtype=torch.float64, device=flag_gems.device)
    input, tau = torch.geqrf(matrix)
    ref_input, ref_tau = utils.to_reference(input), utils.to_reference(tau)
    if nonflattenable:
        out = torch.empty(
            (3, 2, 31, 19), dtype=output_dtype, device=input.device
        ).transpose(0, 1)
        ref_out = torch.empty(
            (3, 2, 31, 19), dtype=output_dtype, device=ref_input.device
        ).transpose(0, 1)
    else:
        out = torch.empty(matrix.shape, dtype=output_dtype, device=input.device)
        ref_out = torch.empty(matrix.shape, dtype=output_dtype, device=ref_input.device)
    original_pointer, original_stride = out.data_ptr(), out.stride()
    reference = _reference_orgqr_out(ref_input, ref_tau, ref_out)
    result = flag_gems.orgqr_out(input, tau, out=out)
    assert result is out and result.data_ptr() == original_pointer
    assert result.stride() == original_stride
    actual, expected = utils.to_cpu(result, reference), reference
    precision = torch.finfo(output_dtype)
    # Allow one final-output ULP, including CPU half-cast double rounding;
    # repeated low-precision reflector updates exceed this bound.
    torch.testing.assert_close(
        actual, expected, rtol=precision.eps, atol=precision.tiny * precision.eps
    )


@pytest.mark.orgqr_out
def test_orgqr_out_stride_alias_dtype_and_device_contract():
    input, tau = make_reflectors((7, 5), torch.float32)
    ref_input = utils.to_reference(input)
    ref_tau = utils.to_reference(tau)

    out = torch.empty((5, 7), device=flag_gems.device).T
    ref_out = torch.empty((5, 7), device=ref_input.device).T
    result = flag_gems.orgqr_out(input, tau, out=out)
    ref = _reference_orgqr_out(ref_input, ref_tau, ref_out)
    assert result is out
    assert ref is ref_out
    assert not result.is_contiguous()
    utils.gems_assert_close(result, ref, torch.float32)

    alias_input, alias_tau = make_reflectors((7, 5), torch.float32)
    ref_alias_input = utils.to_reference(alias_input).clone()
    ref_alias_tau = utils.to_reference(alias_tau)
    ref_alias = _reference_orgqr_out(ref_alias_input, ref_alias_tau, ref_alias_input)
    result = flag_gems.orgqr_out(alias_input, alias_tau, out=alias_input)
    assert result is alias_input
    utils.gems_assert_close(result, ref_alias, torch.float32)

    bad_out = torch.empty((7, 5), dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        torch.orgqr(input, tau, out=bad_out)
    with pytest.raises(RuntimeError):
        flag_gems.orgqr_out(input, tau, out=bad_out)

    cpu_out = torch.empty((7, 5), device="cpu")
    with pytest.raises(RuntimeError):
        torch.orgqr(input, tau, out=cpu_out)
    with pytest.raises(RuntimeError):
        flag_gems.orgqr_out(input, tau, out=cpu_out)


@pytest.mark.orgqr_out
def test_orgqr_out_widen_dtype_contract():
    input, tau = make_reflectors((7, 5), torch.float32)
    ref_input = utils.to_reference(input)
    ref_tau = utils.to_reference(tau)
    wide_out = torch.empty((7, 5), dtype=torch.float64, device=flag_gems.device)
    if flag_gems.vendor_name == "kunlunxin" and wide_out.dtype != torch.float64:
        pytest.skip("Kunlunxin out factory narrows requested float64 to float32")
    wide_ref = torch.empty((7, 5), dtype=torch.float64, device=ref_input.device)
    result = flag_gems.orgqr_out(input, tau, out=wide_out)
    ref = _reference_orgqr_out(ref_input, ref_tau, wide_ref)
    utils.gems_assert_close(result, ref, torch.float64)


@pytest.mark.orgqr
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
@pytest.mark.parametrize("n", [5, 32])
@pytest.mark.parametrize("layout", ["transpose", "slice"])
def test_orgqr_noncontiguous_batch(n, layout):
    # Complements test_orgqr_out_multiple_noncontiguous_batch_dimensions, which
    # keeps input/tau contiguous and makes only the out view noncontiguous.
    # Here input/tau themselves have non-contiguous batch axes, exercising the
    # backend kernel's per-axis batch-stride offsets (the prior P1 defect).
    input, tau = make_reflectors((4, 3, n + 2, n), torch.float32)
    if layout == "transpose":
        input, tau = input.transpose(0, 1), tau.transpose(0, 1)
    else:
        input, tau = input[1::2], tau[1::2]
    reference = torch.orgqr(utils.to_reference(input), utils.to_reference(tau))
    result = flag_gems.orgqr(input, tau)
    utils.gems_assert_close(result, reference, torch.float32)


@pytest.mark.orgqr
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin validation regression"
)
@pytest.mark.parametrize("mismatch", ["dtype", "device"])
def test_orgqr_rejects_mismatched_tau(mismatch):
    inp = torch.empty((4, 3), device=flag_gems.device, dtype=torch.float32)
    tau = torch.empty(
        (3,),
        device="cpu" if mismatch == "device" else inp.device,
        dtype=torch.float16 if mismatch == "dtype" else inp.dtype,
    )
    with pytest.raises(RuntimeError, match="same dtype and device"):
        flag_gems.orgqr(inp, tau)


@pytest.mark.orgqr
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin tile limit")
def test_orgqr_large_row_limit():
    inp = torch.empty((2049, 1), device=flag_gems.device)
    tau = torch.empty((1,), device=flag_gems.device)
    with pytest.raises(NotImplementedError, match="limit 2048"):
        flag_gems.orgqr(inp, tau)
