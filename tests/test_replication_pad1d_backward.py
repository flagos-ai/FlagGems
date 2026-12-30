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
from .accuracy_utils import _SKIP_FP64

# 2D/3D shapes covering small to medium width; pad1d operates on last dim
REPLICATION_PAD1D_BACKWARD_SHAPES = [(2, 3, 8), (4, 16, 64), (1, 5, 16), (32, 256)]
# Asymmetric and symmetric padding combinations, including the negative padding
# that crops rather than replicates. Any combination is accepted as long as the
# resulting width stays positive: ATen's forward rejects a padding only when
# W_out <= 0, so (-2, -2) is valid for the widths used here (W >= 8 gives
# W_out >= 4). The error message quoted elsewhere ("input (W: 4) is too small.
# Calculated output W: 0") comes from W=4, which these shapes never use.
REPLICATION_PAD1D_BACKWARD_PADDING = [
    (1, 1),
    (0, 2),
    (2, 1),
    (1, 2),
    (-2, 1),
    (1, -2),
    (-1, 0),
    (0, -1),
    (-1, -1),
    (-2, -2),
    (-3, 2),
]

# ATen supports fp64 and complex64/complex128 natively on CUDA for this operator.
# utils.COMPLEX_DTYPES is not used as-is because it includes complex32, which
# ATen's own forward rejects ('"replication_pad1d" not implemented for
# ComplexHalf'), so there would be no reference to compare against.
REPLICATION_PAD1D_BACKWARD_DTYPES = utils.ALL_FLOAT_DTYPES + [
    torch.complex64,
    pytest.param(torch.complex128, marks=_SKIP_FP64),
]


def _cpu_pad_supports_complex64():
    """Whether the CPU reference can pad a complex64 tensor (PadImpl)."""
    try:
        torch.ops.aten.replication_pad1d(
            torch.zeros(1, 1, 2, dtype=torch.complex64), (1, 1)
        )
    except RuntimeError:
        return False
    return True


_CPU_PAD_COMPLEX64 = _cpu_pad_supports_complex64()

# The native XPU forward/backward reject negative padding and complex inputs,
# and its torch stack cannot fill a complex64 tensor on device. Build those
# test inputs on the CPU and move them; the candidate still runs on the XPU.
_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


def _randn_on_device(shape, dtype, device):
    if _KUNLUNXIN and dtype.is_complex:
        return torch.randn(shape, dtype=dtype, device="cpu").to(device)
    return torch.randn(shape, dtype=dtype, device=device)


def _ones_on_device(shape, dtype, device):
    if _KUNLUNXIN and dtype.is_complex:
        return torch.ones(shape, dtype=dtype, device="cpu").to(device)
    return torch.ones(shape, dtype=dtype, device=device)


@pytest.mark.replication_pad1d_backward
@pytest.mark.parametrize("shape", REPLICATION_PAD1D_BACKWARD_SHAPES)
@pytest.mark.parametrize("padding", REPLICATION_PAD1D_BACKWARD_PADDING)
@pytest.mark.parametrize(
    "dtype",
    [
        (
            pytest.param(
                dtype,
                marks=pytest.mark.xfail(
                    flag_gems.vendor_name == "iluvatar",
                    raises=AssertionError,
                    strict=True,
                    reason="Iluvatar Complex128 replication_pad1d_backward returns zero gradients",
                ),
            )
            if dtype == torch.complex128
            else dtype
        )
        for dtype in REPLICATION_PAD1D_BACKWARD_DTYPES
    ],
)
def test_replication_pad1d_backward(shape, padding, dtype):
    if (
        flag_gems.vendor_name == "ascend"
        and not utils.TO_CPU
        and dtype == torch.bfloat16
        and any(p < 0 for p in padding)
    ):
        pytest.skip("Ascend native BF16 negative-padding backward fails in PadV3Grad")
    if dtype.is_complex and flag_gems.vendor_name == "ascend":
        pytest.skip("Ascend randn does not support complex input construction")
    use_cpu_reference = flag_gems.vendor_name == "mthreads" and dtype == torch.complex64
    if use_cpu_reference and not _CPU_PAD_COMPLEX64:
        pytest.skip("CPU reference cannot pad ComplexFloat (PadImpl not implemented)")
    inp = _randn_on_device(shape, dtype, flag_gems.device)
    if _KUNLUNXIN:
        # Native XPU backward rejects negative padding and complex inputs, so
        # compute the oracle with the independent CPU ATen kernel.
        grad_shape = (*shape[:-1], shape[-1] + sum(padding))
        grad_output = _ones_on_device(grad_shape, dtype, inp.device)
        ref_inp, ref_grad = inp.cpu(), grad_output.cpu()
    elif flag_gems.vendor_name == "iluvatar" and dtype == torch.complex128:
        # Only the gradient's geometry depends on the forward call.
        grad_shape = (*inp.shape[:-1], inp.shape[-1] + sum(padding))
        grad_output = _ones_on_device(grad_shape, dtype, inp.device)
        ref_inp, ref_grad = inp.cpu(), grad_output.cpu()
    elif flag_gems.vendor_name == "mthreads" and dtype == torch.complex64:
        ref_inp = inp.cpu()
        padded_out = torch.ops.aten.replication_pad1d(ref_inp, padding)
        grad_output = torch.ones_like(padded_out, device=inp.device)
        ref_grad = grad_output.cpu()
    else:
        ref_inp = utils.to_reference(inp)
        # The backward input shape is known without running a forward kernel.
        # Ascend forward with negative padding can poison this process even
        # though its backward API supports the same padding.
        grad_shape = (*shape[:-1], shape[-1] + sum(padding))
        grad_output = _ones_on_device(grad_shape, dtype, inp.device)
        ref_grad = utils.to_reference(grad_output)

    ref_out = torch.ops.aten.replication_pad1d_backward(ref_grad, ref_inp, padding)
    res_out = flag_gems.replication_pad1d_backward(grad_output, inp, padding)

    assert res_out.device == inp.device
    assert res_out.dtype == inp.dtype
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.replication_pad1d_backward
def test_replication_pad1d_backward_grad_output_dtype_mismatch():
    """A gradient whose dtype differs from the input is rejected, as in ATen.

    ATen raises "expected scalar type Double but found Float" rather than
    promoting, and its output takes the *input's* options, so silently following
    grad_output would hand back a differently-typed gradient.
    """
    if (
        flag_gems.vendor_name in ("kunlunxin", "mthreads")
        and not utils.fp64_is_supported
    ):
        pytest.skip("float64 is not supported by this device")
    inp = torch.randn(2, 3, 8, dtype=torch.float64, device=flag_gems.device)
    grad_shape = (*inp.shape[:-1], inp.shape[-1] + 2)
    bad_grad = torch.ones(grad_shape, dtype=torch.float32, device=flag_gems.device)
    # Native backends use different messages for the same dtype rejection.
    with pytest.raises(RuntimeError):
        flag_gems.replication_pad1d_backward(bad_grad, inp, (1, 1))


@pytest.mark.replication_pad1d_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_replication_pad1d_backward_grad_input_takes_input_options(dtype):
    """grad_input has the input's dtype and device, matching at::empty_like(self)."""
    if (
        dtype == torch.float64
        and flag_gems.vendor_name in ("kunlunxin", "mthreads")
        and not utils.fp64_is_supported
    ):
        pytest.skip("float64 is not supported by this device")
    inp = torch.randn(2, 3, 8, dtype=dtype, device=flag_gems.device)
    grad_shape = (*inp.shape[:-1], inp.shape[-1] + 3)
    grad = torch.ones(grad_shape, dtype=dtype, device=flag_gems.device)
    res = flag_gems.replication_pad1d_backward(grad, inp, (2, 1))
    assert res.dtype == inp.dtype
    assert res.device == inp.device
    assert tuple(res.shape) == tuple(inp.shape)


@pytest.mark.replication_pad1d_backward
@pytest.mark.parametrize(
    "shape,padding",
    [
        ((2, 3, 8), (2, 1)),
        ((2, 2, 1300), (3, 5)),
        ((1, 2, 4), (1100, 1200)),
        ((3, 1500), (-2, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.PRIMARY_FLOAT_DTYPES)
def test_replication_pad1d_backward_non_uniform(shape, padding, dtype):
    """Non-uniform gradients, including widths beyond one 1024-lane tile."""
    grad_shape = (*shape[:-1], shape[-1] + sum(padding))
    inp = _randn_on_device(shape, dtype, flag_gems.device)
    grad_output = torch.randn(grad_shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )

    # Low-precision CPU edge sums accumulate in half precision and drift on
    # wide spans; grade the candidate against a float32 CPU reference instead.
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.replication_pad1d_backward(
            grad_output.cpu().to(torch.float32),
            inp.cpu().to(torch.float32),
            padding,
        ).to(dtype)
    else:
        ref_out = torch.ops.aten.replication_pad1d_backward(
            grad_output.cpu(), inp.cpu(), padding
        )
    res_out = flag_gems.replication_pad1d_backward(grad_output, inp, padding)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.replication_pad1d_backward
@pytest.mark.skipif(
    not utils.complex_is_supported,
    reason="complex tensors are not supported on this backend",
)
@pytest.mark.parametrize("padding", [(1, 1), (-1, 2)])
def test_replication_pad1d_backward_conjugated_grad(padding):
    """A lazy conjugated grad_output matches its materialized equivalent."""
    shape = (2, 3, 8)
    grad_shape = (*shape[:-1], shape[-1] + sum(padding))
    inp = _randn_on_device(shape, torch.complex64, flag_gems.device)
    base_cpu = torch.randn(grad_shape, dtype=torch.complex64, device="cpu")
    materialized = base_cpu.conj().resolve_conj().to(flag_gems.device)
    lazy_grad = base_cpu.to(flag_gems.device).conj()
    assert lazy_grad.is_conj()

    res_lazy = flag_gems.replication_pad1d_backward(lazy_grad, inp, padding)
    res_materialized = flag_gems.replication_pad1d_backward(materialized, inp, padding)
    ref_out = torch.ops.aten.replication_pad1d_backward(
        materialized.cpu(), inp.cpu(), padding
    )

    # Compare on the CPU so the assertion works under both ``--ref cpu`` and
    # the device-reference path used by the shared benchmark runner.
    utils.gems_assert_close(res_lazy, res_materialized.cpu(), torch.complex64)
    utils.gems_assert_close(res_lazy, ref_out, torch.complex64)
