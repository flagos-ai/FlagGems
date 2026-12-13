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
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp)
    with flag_gems.use_gems():
        res_out = torch.mean(inp)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.mean
def test_mean_empty_explicit_dtype():
    inp = torch.empty((0,), dtype=torch.float16, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dtype=torch.float32)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dtype=torch.float32)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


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
    reason="Ascend and SpacemiT support dim=None",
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
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dim, keepdim)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_empty_explicit_dtype():
    inp = torch.empty((2, 0), dtype=torch.float16, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim=1, dtype=torch.float32)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dim=1, dtype=torch.float32)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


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


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "spacemit"),
    reason="The generic mean_dim requires an int, an iterable of ints or []",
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
