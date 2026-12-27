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
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
    KEEPDIM_DIMS = [(True, 1)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    KEEPDIM_DIMS = list(zip([True, False] * 2, DIMS_LIST))


@pytest.mark.mean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp)
    res_out = flag_gems.mean(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mean
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_empty(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen torch.mean SIGABRTs on empty tensors; "
            "the FlagGems mean matches the CPU reference"
        )
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp)
    with flag_gems.use_gems():
        res_out = torch.mean(inp)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.mean
def test_mean_empty_explicit_dtype():
    inp = torch.empty((0,), dtype=torch.float16, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp, dtype=torch.float32)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dtype=torch.float32)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out.cpu(), ref_out, torch.float32, equal_nan=True)


@pytest.mark.mean
@pytest.mark.parametrize("dtype", [torch.int32, torch.bool])
def test_mean_empty_rejects_non_floating_input(dtype):
    inp = torch.empty((0,), dtype=dtype, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        with flag_gems.use_gems():
            torch.mean(inp)


@pytest.mark.mean
def test_mean_empty_rejects_non_floating_dtype():
    inp = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        with flag_gems.use_gems():
            torch.mean(inp, dtype=torch.int32)


@pytest.mark.mean
@pytest.mark.skipif(
    flag_gems.vendor_name != "spacemit", reason="SpacemiT flat reduction"
)
@pytest.mark.parametrize(
    "start, stop, step",
    [pytest.param(1, 3, 1, id="two-elements"), pytest.param(0, 2048, 2, id="strided")],
)
def test_mean_spacemit(start, stop, step, caplog):
    # A transpose alone would still visit every storage element.
    values = torch.arange(start, stop, dtype=torch.float32, device=flag_gems.device)
    inp = values[::step]
    ref = torch.mean(utils.to_reference(inp, True))
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.mean)):
        out = flag_gems.mean(inp)
    assert f"{utils.gems_log_prefix(flag_gems.mean)} MEAN" in caplog.text
    utils.gems_assert_close(out, ref, inp.dtype)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "spacemit"),
    reason="Exercises the Ascend and SpacemiT mean_dim implementations",
)
@pytest.mark.parametrize("dim", [None, [], ()])
@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_dim_reduce_all(dim, keepdim, caplog):
    inp = torch.randn((2, 3), device=flag_gems.device).t()
    ref = torch.mean(inp.cpu(), dim=dim, keepdim=keepdim)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.mean_dim)):
        out = flag_gems.mean_dim(inp, dim, keepdim)
    assert f"{utils.gems_log_prefix(flag_gems.mean_dim)} MEAN_DIM" in caplog.text
    assert out.shape == ref.shape
    utils.gems_assert_close(out, ref, inp.dtype)


@pytest.mark.mean_dim
@pytest.mark.skipif(flag_gems.vendor_name != "spacemit", reason="SpacemiT reduction")
@pytest.mark.parametrize(
    "shape, dim",
    [
        pytest.param((), 0, id="scalar"),
        pytest.param((2, 0), [1], id="empty-reduction"),
        pytest.param((0, 3), -1, id="empty-output"),
        pytest.param((2, 3, 4), (2, -3), id="non-adjacent"),
        pytest.param((513, 513), -1, id="grid-tail"),
        pytest.param((1, 2048, 8, 8), [2, 3], id="global-pooling"),
    ],
)
@pytest.mark.parametrize("keepdim", [True, False])
def test_mean_dim_spacemit(shape, dim, keepdim, caplog):
    inp = torch.randn(shape, generator=torch.Generator().manual_seed(42)).to(
        flag_gems.device
    )
    ref = torch.mean(utils.to_reference(inp, True), dim=dim, keepdim=keepdim)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.mean_dim)):
        out = flag_gems.mean_dim(inp, dim, keepdim)
    assert f"{utils.gems_log_prefix(flag_gems.mean_dim)} MEAN_DIM" in caplog.text
    assert out.shape == ref.shape
    utils.gems_assert_close(out, ref, inp.dtype, equal_nan=True)


@pytest.mark.mean_dim
@pytest.mark.skipif(flag_gems.vendor_name != "spacemit", reason="SpacemiT reduction")
@pytest.mark.parametrize(
    "dim, error",
    [
        (2, IndexError),
        ([-3], IndexError),
        ([-1, 1], RuntimeError),
        ([True], TypeError),
    ],
)
def test_mean_dim_invalid_axes_spacemit(dim, error):
    inp = torch.ones((2, 3), device=flag_gems.device)
    with pytest.raises(error):
        flag_gems.mean_dim(inp, dim)


@pytest.mark.mean_dim
@pytest.mark.skipif(flag_gems.vendor_name != "spacemit", reason="SpacemiT reduction")
def test_mean_dim_integer_input_spacemit(caplog):
    inp = torch.arange(12, dtype=torch.int32, device=flag_gems.device).reshape(4, 3).t()
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems.mean_dim(inp, [1])

    ref = torch.mean(inp.cpu(), dim=1, dtype=torch.float32)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.mean_dim)):
        out = flag_gems.mean_dim(inp, 1, dtype=torch.float32)
    assert f"{utils.gems_log_prefix(flag_gems.mean_dim)} MEAN_DIM" in caplog.text
    utils.gems_assert_close(out, ref, torch.float32)


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("keepdim, dim", KEEPDIM_DIMS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    res_out = flag_gems.mean_dim(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


MEAN_EMPTY_DIM_CASES = [
    ((2, 0), 1),
    ((0, 3), 0),
    ((0, 3), 1),
    ((2, 0), -1),
    ((2, 0, 3), [0, 1]),
    ((2, 0, 3), [1, 2]),
    ((0, 2, 3), [1, 2]),
]


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape, dim", MEAN_EMPTY_DIM_CASES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_empty(shape, dim, keepdim, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen torch.mean SIGABRTs on empty tensors; "
            "the FlagGems mean_dim matches the CPU reference"
        )
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp, dim, keepdim)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dim, keepdim)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_empty_explicit_dtype():
    inp = torch.empty((2, 0), dtype=torch.float16, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp, dim=1, dtype=torch.float32)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dim=1, dtype=torch.float32)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out.cpu(), ref_out, torch.float32, equal_nan=True)


# Shapes where K (product of dims after the reduction axis) exceeds the CUDA
# grid-Y limit of 65535, which used to trigger "Triton Error [CUDA]: invalid
# argument" before the mean_heur_tile_k grid-overflow fix.
MEAN_LARGE_K_SHAPES = [
    (1, 8, 256, 256),  # dim=1 → M=1, N=8, K=65536 (just over limit)
    (1, 4, 512, 512),  # dim=1 → M=1, N=4, K=262144 (well over limit)
]


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape", MEAN_LARGE_K_SHAPES)
@pytest.mark.parametrize("dim", [1])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_large_k(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    res_out = flag_gems.mean_dim(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


MEAN_LARGE_INNERDIM_SHAPES = [
    (1024, 1024, 1024),  # dim=1 → M=1, N=8, K=65536 (just over limit)
    (1024, 2048, 1024),  # dim=1 → M=1, N=4, K=262144 (well over limit)
]


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape", MEAN_LARGE_INNERDIM_SHAPES)
@pytest.mark.parametrize("dim", [1])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_large_innerdim(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    res_out = flag_gems.mean_dim(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


MEAN_BACKWARD_SHAPES = utils.REDUCTION_SHAPES + [
    (),
    (0,),
    (2, 0, 3),
]


def _mean_forward(api, inp, dim, keepdim, dtype_arg=None):
    if dim is None:
        out = api(inp, dtype=dtype_arg) if dtype_arg is not None else api(inp)
        return out.reshape([1] * inp.dim()) if keepdim else out
    if dtype_arg is not None:
        return api(inp, dim, keepdim, dtype=dtype_arg)
    return api(inp, dim, keepdim)


def _mean_backward_check(
    shape, dtype, dim=None, keepdim=False, dtype_arg=None, inp=None
):
    if inp is None:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp.requires_grad_(True)
    empty_input = inp.numel() == 0
    if empty_input:
        # Empty reductions have a defined ATen result even when native device
        # mean returns the wrong value. Use an independent CPU FP64 reference.
        ref_inp = (
            inp.detach().to(device="cpu", dtype=torch.float64).requires_grad_(True)
        )
    else:
        ref_inp = utils.to_reference(inp, True)

    res_out = _mean_forward(
        flag_gems.mean_dim if dim is not None else flag_gems.mean,
        inp,
        dim,
        keepdim,
        dtype_arg,
    )
    ref_out = _mean_forward(torch.mean, ref_inp, dim, keepdim, dtype_arg)
    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)
    assert res_out.grad_fn is not None

    out_grad = torch.randn(res_out.shape, dtype=res_out.dtype, device=flag_gems.device)
    ref_grad = (
        out_grad.to(device="cpu", dtype=ref_out.dtype)
        if empty_input
        else utils.to_reference(out_grad, True)
    )
    ref_grad_inp = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_grad_inp = torch.autograd.grad(res_out, inp, out_grad)[0]

    assert res_grad_inp.shape == ref_grad_inp.shape
    assert res_grad_inp.dtype == dtype
    utils.gems_assert_close(res_grad_inp, ref_grad_inp, dtype, equal_nan=True)
    return res_out, res_grad_inp


@pytest.mark.mean_backward
@pytest.mark.parametrize("shape", MEAN_BACKWARD_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_backward(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU and 0 in shape:
        pytest.skip(
            "enflame device-side ATen torch.mean SIGABRTs on empty tensors; "
            "the FlagGems mean backward matches the CPU reference"
        )
    res_out, _ = _mean_backward_check(shape, dtype)
    assert "MeanFunction" in res_out.grad_fn.name()


@pytest.mark.mean_backward
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_backward_keepdim_all_reduce(keepdim, dtype):
    # Small exact values isolate shape and gradient handling from the inherited
    # low-precision forward's rounding of partial sums after cancellation.
    inp = (
        torch.arange(64, device=flag_gems.device).remainder(4).reshape(2, 32).to(dtype)
    )
    _mean_backward_check(inp.shape, dtype, keepdim=keepdim, inp=inp)


@pytest.mark.mean_backward
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES + [(1, 8, 256, 256)])
@pytest.mark.parametrize("keepdim, dim", KEEPDIM_DIMS + [(True, 1), (False, 1)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_dim_backward(shape, dim, keepdim, dtype):
    _mean_backward_check(shape, dtype, dim=dim, keepdim=keepdim)


@pytest.mark.mean_backward
@pytest.mark.parametrize("shape, dim", MEAN_EMPTY_DIM_CASES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_dim_backward_empty(shape, dim, keepdim, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen torch.mean SIGABRTs on empty tensors; "
            "the FlagGems mean backward matches the CPU reference"
        )
    _mean_backward_check(shape, dtype, dim=dim, keepdim=keepdim)


@pytest.mark.mean_backward
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mean_backward_explicit_dtype(shape, dtype):
    res_out, _ = _mean_backward_check(shape, dtype, dtype_arg=torch.float32)
    assert res_out.dtype == torch.float32


@pytest.mark.mean_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_backward_non_contiguous(dtype):
    base = torch.randn((8, 64, 32), dtype=dtype, device=flag_gems.device)
    inp = base.permute(1, 0, 2)
    assert not inp.is_contiguous()
    inp.requires_grad_(True)
    ref_inp = utils.to_reference(inp, True)

    res_out = flag_gems.mean_dim(inp, 1, True)
    ref_out = torch.mean(ref_inp, 1, True)
    out_grad = torch.randn((32, 64, 1), dtype=dtype, device=flag_gems.device)
    out_grad = out_grad.permute(1, 2, 0)
    assert not out_grad.is_contiguous()
    ref_grad = utils.to_reference(out_grad, True)

    ref_grad_inp = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_grad_inp = torch.autograd.grad(res_out, inp, out_grad)[0]
    assert res_grad_inp.shape == ref_grad_inp.shape
    utils.gems_assert_close(res_grad_inp, ref_grad_inp, dtype, equal_nan=True)


@pytest.mark.mean_backward
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, [0, 1], [1, 0], None])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_backward_use_gems(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp.requires_grad_(True)
    ref_inp = utils.to_reference(inp, True)

    res_out = (
        flag_gems.mean(inp) if dim is None else flag_gems.mean_dim(inp, dim, False)
    )
    ref_out = torch.mean(ref_inp) if dim is None else torch.mean(ref_inp, dim, False)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn(res_out.shape, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)
    ref_grad_inp = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_grad_inp = torch.autograd.grad(res_out, inp, out_grad)[0]

    assert res_grad_inp.shape == ref_grad_inp.shape
    assert res_grad_inp.dtype == dtype
    utils.gems_assert_close(res_grad_inp, ref_grad_inp, dtype, equal_nan=True)


@pytest.mark.mean_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_backward_no_grad_input(dtype):
    inp = torch.randn((16, 16), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, 1)
    res_out = flag_gems.mean_dim(inp, 1)
    utils.gems_assert_close(res_out, ref_out, dtype)
    assert res_out.grad_fn is None


@pytest.mark.mean_backward
@pytest.mark.parametrize("dim", [None, 0, 1, [0, 1]])
def test_mean_backward_cpu_keeps_native_path(dim):
    # The backward is wired to this backend's device autograd key only, so CPU
    # tensors must keep torch's native mean autograd even inside use_gems().
    inp = torch.randn(8, 8, requires_grad=True)
    res_out = torch.mean(inp) if dim is None else torch.mean(inp, dim)
    assert type(res_out.grad_fn).__name__ in {"MeanBackward0", "MeanBackward1"}
    out_grad = torch.randn(res_out.shape)
    assert torch.autograd.grad(res_out, inp, out_grad)[0].shape == inp.shape


@pytest.mark.mean_backward
@pytest.mark.parametrize("dim", [None, 0])
@pytest.mark.parametrize(
    "dtype, out_dtype", [(torch.complex64, None), (torch.float32, torch.complex64)]
)
def test_mean_backward_rejects_complex(dim, dtype, out_dtype):
    inp = torch.ones((2, 3), dtype=dtype).to(flag_gems.device).requires_grad_(True)
    with pytest.raises(NotImplementedError, match="complex"):
        if dim is None:
            flag_gems.mean(inp, dtype=out_dtype)
        else:
            flag_gems.mean_dim(inp, dim, dtype=out_dtype)


@pytest.mark.mean_backward
@pytest.mark.parametrize(
    "grad_dtype, input_dtype",
    [(torch.complex64, torch.float32), (torch.float32, torch.complex64)],
)
def test_mean_backward_public_rejects_complex(grad_dtype, input_dtype):
    grad_output = torch.ones((), dtype=grad_dtype, device="cpu")
    with pytest.raises(NotImplementedError, match="complex"):
        flag_gems.mean_backward(grad_output, (2, 3), input_dtype)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "spacemit"),
    reason="Exercises the Ascend and SpacemiT mean_dim implementations",
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_dim_none_keepdim(keepdim):
    """dim=None must honour keepdim: scalar when False, [1] * ndim when True."""
    inp = torch.randn((2, 3, 4), device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim=None, keepdim=keepdim)
    res_out = flag_gems.mean_dim(inp, None, keepdim)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, inp.dtype)


@pytest.mark.mean_dim
@pytest.mark.parametrize("dim", [0, 1, [0, 1], None])
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, pytest.param(torch.float64, marks=utils._SKIP_FP64)],
)
def test_reduction_mean_explicit_dtype(dim, dtype):
    x = torch.full((2, 2), 2**30, dtype=torch.int32, device=flag_gems.device)
    expected = torch.mean(x.cpu(), dim=dim, keepdim=True, dtype=dtype)
    actual = flag_gems.mean_dim(x, dim=dim, keepdim=True, dtype=dtype)
    assert actual.dtype == dtype
    assert actual.device == x.device
    utils.gems_assert_equal(actual.cpu(), expected)


def _assert_ascend_fp64_mean(actual, expected, device):
    assert actual.dtype == expected.dtype == torch.float64
    assert actual.device == device
    actual_words = actual.reshape(-1).view(torch.int32)
    expected_words = expected.reshape(-1).view(torch.int32)
    assert actual_words.device == device
    assert actual_words.data_ptr() == actual.data_ptr()
    assert actual_words.shape == (2 * actual.numel(),)
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(actual_words.cpu(), expected_words)


@pytest.mark.mean
@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
@pytest.mark.parametrize("dim", [0, -1, [0, 1], None, []])
@pytest.mark.parametrize("keepdim", [False, True])
def test_reduction_mean_fp64_cancellation(dim, keepdim):
    pair = [2**30, -(2**30) + 1]
    cpu = torch.tensor([pair, pair[::-1]], dtype=torch.int32)
    x = cpu.to(flag_gems.device)
    dtype = torch.float64
    expected = torch.ops.aten.mean.dim(cpu, dim, keepdim, dtype=dtype)
    assert (expected == 0.5).all()

    actual = flag_gems.mean_dim(x, dim, keepdim, dtype=dtype)
    _assert_ascend_fp64_mean(actual, expected, x.device)

    with utils.scoped_reduction_registration("mean", "mean_dim"):
        assert {"mean", "mean.dim"}.issubset(flag_gems.all_registered_keys())
        actual = torch.ops.aten.mean.dim(x, dim, keepdim, dtype=dtype)
        if dim is None and not keepdim:
            full_result = torch.ops.aten.mean.default(x, dtype=dtype)
    _assert_ascend_fp64_mean(actual, expected, x.device)

    if dim is None and not keepdim:
        actual = flag_gems.mean(x, dtype=dtype)
        _assert_ascend_fp64_mean(actual, expected, x.device)
        _assert_ascend_fp64_mean(full_result, expected, x.device)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
def test_reduction_mean_fp64_across_tiles():
    cpu = torch.zeros((259, 2), dtype=torch.int32)
    cpu[0, 0], cpu[-1, 0] = 2**30, -(2**30) + 1
    cpu[:, 1] = -cpu[:, 0]
    x = cpu.to(flag_gems.device).t()
    assert not x.is_contiguous()
    expected = torch.mean(cpu.t(), dim=-1, dtype=torch.float64)
    with utils.scoped_reduction_registration("mean_dim"):
        assert "mean.dim" in flag_gems.all_registered_keys()
        actual = torch.mean(x, dim=-1, dtype=torch.float64)
    _assert_ascend_fp64_mean(actual, expected, x.device)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
def test_reduction_mean_fp64_partial_row_groups():
    # Two complete chunks plus a tail, across a full group and one more row.
    cpu = torch.zeros((513, 9), dtype=torch.int32)
    signs = torch.tensor([-1, 1] * 4 + [-1], dtype=torch.int32)
    cpu[0] = signs * (2**30)
    cpu[-1] = -cpu[0] + signs * torch.arange(1, 10, dtype=torch.int32)
    expected = torch.mean(cpu.t(), dim=-1, dtype=torch.float64)
    x = cpu.to(flag_gems.device).t()
    with utils.scoped_reduction_registration("mean_dim"):
        assert "mean.dim" in flag_gems.all_registered_keys()
        actual = torch.mean(x, dim=-1, dtype=torch.float64)
    _assert_ascend_fp64_mean(actual, expected, x.device)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
@pytest.mark.parametrize("dim", [0, -1, []])
def test_reduction_mean_fp64_scalar(dim):
    cpu = torch.tensor(2**30 + 1, dtype=torch.int32)
    x = cpu.to(flag_gems.device)
    expected = torch.ops.aten.mean.dim(cpu, dim, True, dtype=torch.float64)
    with utils.scoped_reduction_registration("mean_dim"):
        assert "mean.dim" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.mean.dim(x, dim, True, dtype=torch.float64)
    _assert_ascend_fp64_mean(actual, expected, x.device)


@pytest.mark.mean_backward
def test_mean_backward_large_rows_grid_y():
    """Rows > 65535 must not overflow CUDA's grid.y limit."""
    inp = torch.randn((65536, 2, 2), dtype=torch.float32, device=flag_gems.device)
    grad_out = torch.randn((65536, 2), dtype=torch.float32, device=flag_gems.device)
    res = flag_gems.mean_backward(grad_out, inp.shape, inp.dtype, dim=1)
    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref,) = torch.autograd.grad(
        torch.mean(ref_inp, dim=1), ref_inp, utils.to_reference(grad_out)
    )
    utils.gems_assert_close(res, ref, torch.float32)


@pytest.mark.mean_backward
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 not supported")
def test_mean_backward_fp64_large_grad():
    """FP64 upstream gradient > FP32 max must not overflow to inf."""
    inp = torch.zeros(
        (2,), dtype=torch.float64, device=flag_gems.device, requires_grad=True
    )
    out = flag_gems.mean(inp)
    grad_out = torch.tensor(1e40, dtype=torch.float64, device=flag_gems.device)
    (res,) = torch.autograd.grad(out, inp, grad_out)
    expected = torch.full((2,), 5e39, dtype=torch.float64, device=flag_gems.device)
    utils.gems_assert_close(res, utils.to_reference(expected), torch.float64)
