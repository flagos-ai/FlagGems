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

"""Accuracy tests for ``_fft_c2c``.

``aten::_fft_c2c(self, dim, normalization, forward)`` is the shared backend of
``torch.fft.fft``/``ifft``/``fftn``/``ifftn`` on complex input; the autograd
backward is the same op with ``forward`` flipped (``derivatives.yaml``:
``self: _fft_c2c_symint(grad, dim, normalization, !forward)``). Tests compare
FlagGems against ``torch.ops.aten._fft_c2c`` (or the public ``torch.fft`` API,
which dispatches to the same op) and exercise the autograd chain both ways.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flag_gems.device

if cfg.QUICK_MODE:
    SHAPES_1D = [(8,), (4, 16)]
    SHAPES_2D = [(4, 8)]
    NORMS = [0, 2]
else:
    SHAPES_1D = [(7,), (8,), (4, 16), (2, 5, 32), (8, 64)]
    SHAPES_2D = [(4, 8), (2, 7, 15)]
    NORMS = [0, 1, 2]

DIMS_1D = [0, -1]
DIMS_2D = [[0, 1], [1, 0], [1], [-1]]


def _ref_norm(code: int, forward: bool) -> str:
    """ATen normalization code -> torch.fft norm string.

    The codes follow ATen's round-trip naming: on the forward side code 0 is
    the unscaled fft (``norm='backward'``) and code 2 the 1/n-scaled fft
    (``norm='forward'``); on the inverse side the meaning flips (code 0 is the
    unscaled ifft, ``norm='forward'``).
    """
    if forward:
        return {0: "backward", 1: "ortho", 2: "forward"}[code]
    return {0: "forward", 1: "ortho", 2: "backward"}[code]


def _reference(x, dim, normalization, forward):
    x_ref = utils.to_reference(x)
    nd = x_ref.ndim
    pos_dim = [d % nd for d in dim]
    ref_norm = _ref_norm(normalization, forward)
    if forward:
        return torch.fft.fftn(x_ref, dim=pos_dim, norm=ref_norm)
    return torch.fft.ifftn(x_ref, dim=pos_dim, norm=ref_norm)


def _compare(res, ref, dtype, reduce_dim):
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    utils.gems_assert_close(
        torch.view_as_real(res),
        torch.view_as_real(ref),
        real_dtype,
        equal_nan=True,
        reduce_dim=reduce_dim,
    )


@pytest.mark.fft_c2c
@pytest.mark.parametrize("shape", SHAPES_1D)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("forward", [True, False])
@pytest.mark.parametrize("dim", DIMS_1D)
def test__fft_c2c_1d(shape, dtype, normalization, forward, dim):
    if dtype == torch.complex128 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    ref_out = _reference(x, [dim], normalization, forward)
    res_out = flag_gems._fft_c2c(x, [dim], normalization, forward)
    assert res_out.dtype == ref_out.dtype
    _compare(res_out, ref_out, dtype, shape[dim % len(shape)])


@pytest.mark.fft_c2c
@pytest.mark.parametrize("shape", SHAPES_2D)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("forward", [True, False])
@pytest.mark.parametrize("dim", DIMS_2D)
def test__fft_c2c_2d(shape, dtype, normalization, forward, dim):
    if dtype == torch.complex128 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    torch.manual_seed(1)
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    ref_out = _reference(x, dim, normalization, forward)
    res_out = flag_gems._fft_c2c(x, dim, normalization, forward)
    assert res_out.dtype == ref_out.dtype
    reduce = 1
    for d in dim:
        reduce *= shape[d % len(shape)]
    _compare(res_out, ref_out, dtype, reduce)


@pytest.mark.fft_c2c
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("forward", [True, False])
def test__fft_c2c_non_contiguous(normalization, forward):
    torch.manual_seed(2)
    base = torch.randn(8, 16, dtype=torch.complex64, device=DEVICE)
    x = base.t()  # non-contiguous, transformed dim is the outer one
    ref_out = _reference(x, [1], normalization, forward)
    res_out = flag_gems._fft_c2c(x, [1], normalization, forward)
    _compare(res_out, ref_out, torch.complex64, 16)


@pytest.mark.fft_c2c
@pytest.mark.parametrize("normalization", NORMS)
def test__fft_c2c_conjugate_view(normalization):
    torch.manual_seed(3)
    x = torch.randn(8, 16, dtype=torch.complex64, device=DEVICE)
    xc = x.conj()
    ref_out = _reference(xc, [1], normalization, True)
    res_out = flag_gems._fft_c2c(xc, [1], normalization, True)
    _compare(res_out, ref_out, torch.complex64, 16)


@pytest.mark.fft_c2c
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("forward", [True, False])
def test__fft_c2c_empty_dim(normalization, forward):
    """``dim=[]`` is an identity: ATen returns a copy of the input."""
    torch.manual_seed(4)
    x = torch.randn(4, 8, dtype=torch.complex64, device=DEVICE)
    res_out = flag_gems._fft_c2c(x, [], normalization, forward)
    assert res_out.shape == x.shape
    x_ref = utils.to_reference(x)
    _compare(res_out, x_ref, torch.complex64, 1)


@pytest.mark.fft_c2c
def test__fft_c2c_empty_batch():
    torch.manual_seed(5)
    x = torch.randn(0, 8, dtype=torch.complex64, device=DEVICE)
    res_out = flag_gems._fft_c2c(x, [1], 0, True)
    assert res_out.shape == (0, 8)
    assert res_out.dtype == torch.complex64


@pytest.mark.fft_c2c
@pytest.mark.parametrize("length", [2, 3, 4, 5, 7, 8, 16, 1024, 2048, 4095, 1009])
@pytest.mark.parametrize("forward", [True, False])
def test__fft_c2c_lengths(length, forward):
    """Power-of-2, odd, prime and non-power-of-2 signal lengths."""
    torch.manual_seed(6)
    x = torch.randn(2, length, dtype=torch.complex64, device=DEVICE)
    ref_out = _reference(x, [1], 0, forward)
    res_out = flag_gems._fft_c2c(x, [1], 0, forward)
    _compare(res_out, ref_out, torch.complex64, length)


# ---------------------------------------------------------------------------
# Backward: the autograd rule for _fft_c2c is the same op with forward flipped
# (derivatives.yaml: self: _fft_c2c_symint(grad, dim, normalization, !forward)).
# References below compute that formula with ATen outside the FlagGems path.
# ---------------------------------------------------------------------------


def _grad_reference(grad_output, dim, normalization, forward):
    grad_ref = utils.to_reference(grad_output)
    nd = grad_ref.ndim
    pos_dim = [d % nd for d in dim]
    return torch.ops.aten._fft_c2c(grad_ref, pos_dim, normalization, not forward)


@pytest.mark.fft_c2c
@pytest.mark.parametrize("shape", SHAPES_1D)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("forward", [True, False])
def test__fft_c2c_backward_direct(shape, dtype, normalization, forward):
    """Direct call: the gradient of _fft_c2c is the same op with forward flipped."""
    if dtype == torch.complex128 and (
        not utils.fp64_is_supported or flag_gems.vendor_name == "ascend"
    ):
        pytest.skip("float64 FFT is not supported on this device")
    torch.manual_seed(7)
    grad_output = torch.randn(shape, dtype=dtype, device=DEVICE)
    ref = _grad_reference(grad_output, [1], normalization, forward)
    res = flag_gems._fft_c2c(grad_output, [1], normalization, not forward)
    _compare(res, ref, dtype, shape[-1])


@pytest.mark.fft_c2c
@pytest.mark.parametrize("normalization", NORMS)
@pytest.mark.parametrize("forward", [True, False])
def test__fft_c2c_autograd(normalization, forward):
    """autograd.grad through the registered op matches the ATen formula.

    Direct ``flag_gems._fft_c2c(...)`` calls bypass dispatch and build no
    autograd node, so the forward runs through the registered ATen overload
    (only_enable keeps every other op on ATen). The reference is computed
    before registering: repeated Library create/destroy cycles on one ATen
    overload can leave a stale CUDA dispatch entry behind (observed on
    torch 2.6), and the reference must not depend on it.
    """
    torch.manual_seed(8)
    x = torch.randn(4, 8, dtype=torch.complex64, device=DEVICE, requires_grad=True)
    grad_output = torch.randn(4, 8, dtype=torch.complex64, device=DEVICE)
    ref = _grad_reference(grad_output, [1], normalization, forward)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["_fft_c2c"])
        y = torch.ops.aten._fft_c2c(x, [1], normalization, forward)
        gx = torch.autograd.grad(y, [x], grad_outputs=grad_output)[0]
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
    _compare(gx, ref, torch.complex64, 8)


@pytest.mark.fft_c2c
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test__fft_c2c_autograd_torch_fft(norm):
    """torch.fft.fft/ifft on complex input route through _fft_c2c.

    The public norm string maps to a different ATen code per side
    (round-trip naming): fft(norm='backward') is forward code 0 while
    ifft(norm='backward') is inverse code 2. The backward of either is the
    same op with the code kept and forward flipped.
    """
    torch.manual_seed(9)
    x = torch.randn(4, 8, dtype=torch.complex64, device=DEVICE, requires_grad=True)
    grad_output = torch.randn(4, 8, dtype=torch.complex64, device=DEVICE)
    for op, forward in ((torch.fft.fft, True), (torch.fft.ifft, False)):
        code = {
            True: {"backward": 0, "ortho": 1, "forward": 2}[norm],
            False: {"forward": 0, "ortho": 1, "backward": 2}[norm],
        }[forward]
        y = op(x, dim=1, norm=norm)
        gx = torch.autograd.grad(y, [x], grad_outputs=grad_output)[0]
        ref = _grad_reference(grad_output, [1], code, forward)
        _compare(gx, ref, torch.complex64, 8)


@pytest.mark.fft_c2c
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test__fft_c2c_autograd_torch_fftn(norm):
    """torch.fft.fftn/ifftn multi-dim route through _fft_c2c."""
    torch.manual_seed(10)
    x = torch.randn(2, 3, 5, dtype=torch.complex64, device=DEVICE, requires_grad=True)
    grad_output = torch.randn(2, 3, 5, dtype=torch.complex64, device=DEVICE)
    for op, forward in ((torch.fft.fftn, True), (torch.fft.ifftn, False)):
        code = {
            True: {"backward": 0, "ortho": 1, "forward": 2}[norm],
            False: {"forward": 0, "ortho": 1, "backward": 2}[norm],
        }[forward]
        y = op(x, dim=[0, 2], norm=norm)
        gx = torch.autograd.grad(y, [x], grad_outputs=grad_output)[0]
        ref = _grad_reference(grad_output, [0, 2], code, forward)
        _compare(gx, ref, torch.complex64, 2 * 5)


@pytest.mark.fft_c2c
def test__fft_c2c_autograd_non_contiguous_grad():
    torch.manual_seed(11)
    base = torch.randn(8, 16, dtype=torch.complex64, device=DEVICE)
    x = base.t().requires_grad_(True)  # non-contiguous leaf, shape (16, 8)
    grad_output = torch.randn(16, 8, dtype=torch.complex64, device=DEVICE)
    # Compute the reference before registering: repeated Library create/destroy
    # cycles on one ATen overload can leave a stale CUDA dispatch entry behind
    # (observed on torch 2.6), and the reference must not depend on it.
    ref = _grad_reference(grad_output, [0], 0, True)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["_fft_c2c"])
        y = torch.ops.aten._fft_c2c(x, [0], 0, True)
        gx = torch.autograd.grad(y, [x], grad_outputs=grad_output)[0]
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
    _compare(gx, ref, torch.complex64, 16)


@pytest.mark.fft_c2c
def test__fft_c2c_rejects_real_input():
    x = torch.randn(4, 8, dtype=torch.float32, device=DEVICE)
    with pytest.raises(RuntimeError, match="complex"):
        flag_gems._fft_c2c(x, [1], 0, True)


@pytest.mark.fft_c2c
def test__fft_c2c_rejects_bad_norm():
    x = torch.randn(4, 8, dtype=torch.complex64, device=DEVICE)
    with pytest.raises(RuntimeError, match="normalization"):
        flag_gems._fft_c2c(x, [1], 3, True)
