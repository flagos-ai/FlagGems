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

import logging
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    DIM_LIST = [1]
    FLOAT_DTYPES = [torch.float32]
else:
    DIM_LIST = [0, 1]
    FLOAT_DTYPES = utils.FLOAT_DTYPES

EMPTY_SHAPES = [(0, 5), (3, 0, 4), (2, 5, 0), (0,)]


# TODO: There are some bugs in argmax with large size.
@pytest.mark.argmax
@pytest.mark.parametrize("shape", utils.REDUCTION_SMALL_SHAPES + EMPTY_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST + [None])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_argmax(shape, dim, keepdim, dtype):
    rank = len(shape)
    is_empty_tensor = any(d == 0 for d in shape)

    if dim is not None:
        if rank == 0 or dim >= rank or dim < -rank:
            # Skip invalid input combination - dimension out of bound for shape
            return

    if is_empty_tensor:
        if dim is None:
            # The dim parameter must be specified for empty tensor for PyTorch
            return

        dim_index = dim % rank
        if shape[dim_index] == 0:
            # Zero-sized dimension is invalid input for PyTorch
            return

    if is_empty_tensor:
        inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Native torch_npu argmax returns shape [1] for a global reduction
    # with keepdim=True. The CPU reference retains every reduced axis.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name == "ascend" and dim is None and keepdim
        else utils.to_reference(inp)
    )
    ref_out = torch.argmax(ref_inp, dim=dim, keepdim=keepdim)
    res_out = flag_gems.argmax(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(res_out, ref_out)


# --- Kunlunxin P800 NaN index regression -----------------------------------
_P800_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="P800/Kunlunxin-specific NaN index regression",
)
_NAN = float("nan")
_FULL_VOCAB = 248320


@pytest.mark.argmax
@_P800_ONLY
@pytest.mark.parametrize("M", [1, 2, 3, 4, 7, 8])
def test_argmax_all_nan_full_vocab(M):
    inp = torch.randn(M, _FULL_VOCAB, dtype=torch.float32, device=flag_gems.device)
    inp = inp.to(torch.bfloat16).float()
    inp[0].fill_(_NAN)
    if M > 2:
        inp[2].fill_(_NAN)

    out = flag_gems.argmax(inp, dim=-1)

    assert bool(((out >= 0) & (out < _FULL_VOCAB)).all()), f"OOV index: {out}"
    assert out[0].item() == 0
    if M > 2:
        assert out[2].item() == 0

    ref_inp = utils.to_reference(inp).cpu()
    ref = torch.argmax(ref_inp, dim=-1)
    finite = ~torch.isnan(ref_inp).any(dim=-1)
    utils.gems_assert_equal(out[finite.to(out.device)], ref[finite])


@pytest.mark.argmax
@_P800_ONLY
@pytest.mark.parametrize("N", [8193, 131072])
def test_argmax_all_nan_mid_vocab(N):
    inp = torch.full((4, N), _NAN, dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.argmax(inp, dim=-1)
    assert bool(((out >= 0) & (out < N)).all())
    assert out[0].item() == 0


@pytest.mark.argmax
@_P800_ONLY
def test_argmax_partial_nan_is_in_range():
    inp = torch.randn(4, 8193, dtype=torch.float32, device=flag_gems.device)
    inp[0, 4000] = _NAN
    out = flag_gems.argmax(inp, dim=-1)
    assert bool(((out >= 0) & (out < 8193)).all())


@pytest.mark.argmax
@_P800_ONLY
def test_argmax_small_n_all_nan_is_in_range():
    inp = torch.full((4, 255), _NAN, dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.argmax(inp, dim=-1)
    assert bool(((out >= 0) & (out < 255)).all())


_C588_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 wide argmax backend",
)


@pytest.fixture
def metax_wide_argmax_launcher():
    module_name = flag_gems.argmax.__module__
    assert module_name.endswith("_metax.ops.argmax"), module_name
    backend = import_module(module_name)
    with patch.object(backend, "_wide_argmax", wraps=backend._wide_argmax) as launcher:
        yield launcher


@pytest.mark.argmax
@_C588_ONLY
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [128000, 128001, 131072, 151936, 262144])
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_metax_wide_last_dim(
    dtype, width, keepdim, caplog, metax_wide_argmax_launcher
):
    # Exercise the public API with two axes outside the reduction.
    cpu = torch.full((2, 3, width), -torch.inf, dtype=dtype)
    cpu[0, 0, -1] = torch.inf
    cpu[0, 1, 1023] = cpu[0, 1, -1] = 3
    cpu[0, 2, 2047] = cpu[0, 2, -1] = torch.nan
    cpu[1, 0, -2] = -0.0
    cpu[1, 0, -1] = 0.0
    cpu[1, 1, :] = torch.nan
    inp = cpu.to(flag_gems.device)
    expected = torch.argmax(cpu, dim=-1, keepdim=keepdim)
    op = flag_gems.argmax
    with caplog.at_level(logging.DEBUG, logger=utils.gems_log_logger(op)):
        actual = op(inp, dim=-1, keepdim=keepdim)
    metax_wide_argmax_launcher.assert_called_once()
    assert f"{utils.gems_log_prefix(op)} ARGMAX" in caplog.messages
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.argmax
@_C588_ONLY
@pytest.mark.parametrize(
    "rows,width,stride",
    [(4, 131072, 2), (1, 127999, 1), (1, 262145, 1), (33, 131072, 1)],
)
def test_argmax_metax_wide_fallback(
    rows, width, stride, caplog, metax_wide_argmax_launcher
):
    storage = torch.randn((rows, stride * width))
    expected = torch.argmax(storage[:, ::stride], dim=-1)
    inp = storage.to(flag_gems.device)[:, ::stride]
    op = flag_gems.argmax
    with caplog.at_level(logging.DEBUG, logger=utils.gems_log_logger(op)):
        actual = op(inp, dim=-1)
    metax_wide_argmax_launcher.assert_not_called()
    assert f"{utils.gems_log_prefix(op)} ARGMAX" in caplog.messages
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.argmax
@pytest.mark.parametrize(
    "shape, dim", [((32, 5, 3), 1), ((4, 3, 8), -2), ((8, 127, 4), 1)]
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_non_inner_padding(shape, dim, keepdim):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(23))
    expected = torch.argmax(x, dim=dim, keepdim=keepdim)
    actual = flag_gems.argmax(x.to(flag_gems.device), dim=dim, keepdim=keepdim)
    utils.gems_assert_equal(actual, expected)


@pytest.mark.argmax
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 2, 8), 1),  # tightest padding ratio, non-inner
        ((4, 3, 8), 1),  # non-power-of-2 N, non-inner
        ((4, 101, 8), 1),  # non-power-of-2 N, non-inner (K>1)
        ((8, 65, 4), 1),  # non-power-of-2 N, non-inner
        ((4, 127, 4), 1),  # non-power-of-2 N, non-inner
        ((37, 101, 53), 1),  # non-power-of-2 N, non-inner
        ((3, 5, 100, 7), 2),  # 4D, non-power-of-2 N, varied K
    ],
)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_argmax_non_power_of_2_non_inner(shape, dim, keepdim, dtype):
    # A non-inner reduction (K > 1) whose reduced dim N <= 128 and is not a
    # power of 2 used to crash: the tile heuristic returned N directly as
    # TILE_N, and tl.arange requires a power-of-2 length.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.argmax(ref_inp, dim=dim, keepdim=keepdim)
    res_out = flag_gems.argmax(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(res_out, ref_out)


# --- Ascend transposed & NaN regression (Issue #11883) ---------------------
_ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend-specific argmax transposed/NaN regression (Issue #11883)",
)


@pytest.mark.argmax
@_ASCEND_ONLY
@pytest.mark.parametrize("dim", [None, 0, 1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_argmax_ascend_transposed(dim, dtype):
    x = torch.tensor([[1.0, 3.0], [2.0, 0.0]], dtype=dtype, device=flag_gems.device).t()
    ref_x = utils.to_reference(x)
    utils.gems_assert_equal(flag_gems.argmax(x, dim=dim), torch.argmax(ref_x, dim=dim))

    big = torch.randn(
        (37, 19),
        dtype=dtype,
        generator=torch.Generator().manual_seed(11883),
    ).to(flag_gems.device)
    big_t = big.t()
    ref_big_t = utils.to_reference(big_t)
    utils.gems_assert_equal(
        flag_gems.argmax(big_t, dim=dim), torch.argmax(ref_big_t, dim=dim)
    )


@pytest.mark.argmax
@_ASCEND_ONLY
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_argmax_ascend_nan_flat(dtype):
    for vals in ([1.0, _NAN, 4.0], [_NAN, 5.0, _NAN], [1.0, 4.0, _NAN]):
        x = torch.tensor(vals, dtype=dtype, device=flag_gems.device)
        ref_x = utils.to_reference(x)
        utils.gems_assert_equal(flag_gems.argmax(x), torch.argmax(ref_x))

    # Multi-block 1-D tensor with NaNs in multiple chunks: must return leftmost NaN.
    long_x = torch.zeros(5000, dtype=dtype, device=flag_gems.device)
    long_x[10] = 100.0
    long_x[3000] = _NAN
    long_x[4500] = _NAN
    ref_long = utils.to_reference(long_x)
    utils.gems_assert_equal(flag_gems.argmax(long_x), torch.argmax(ref_long))


@pytest.mark.argmax
@_ASCEND_ONLY
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_argmax_ascend_nan_dim(dim, dtype):
    x = torch.zeros((4, 300), dtype=dtype, device=flag_gems.device)
    x[0, 5] = 10.0
    x[1, 1] = _NAN
    x[1, 200] = 99.0
    x[2, 260] = _NAN
    x[2, 10] = 50.0
    x[3, :] = _NAN
    ref_x = utils.to_reference(x)
    utils.gems_assert_equal(flag_gems.argmax(x, dim=dim), torch.argmax(ref_x, dim=dim))


@pytest.mark.argmax
@_ASCEND_ONLY
@pytest.mark.parametrize("N", [2048, 32768])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_argmax_ascend_nan_grouped(N, dtype):
    x = torch.full((64, N), -1.0, dtype=dtype, device=flag_gems.device)
    x[0, 5] = _NAN
    x[0, N - 1] = 99.0
    x[1, N // 2 + 17] = _NAN
    x[1, 10] = 50.0
    x[2, 5] = -0.0
    x[2, 600] = 0.0
    x[3, :] = _NAN
    # torch_npu treats +0.0 as greater than -0.0; compare against CPU reference.
    ref_x = x.cpu()
    utils.gems_assert_equal(flag_gems.argmax(x, dim=1), torch.argmax(ref_x, dim=1))
