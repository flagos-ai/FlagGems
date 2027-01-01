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


@pytest.mark.argmax
@pytest.mark.parametrize(
    "dtype",
    utils.ALL_FLOAT_DTYPES
    + [torch.int32]
    + ([torch.int64] if utils.int64_is_supported else []),
)
@pytest.mark.parametrize(
    "shape,dim,strided",
    [
        ((3, 160), -1, False),
        ((2, 65537), -1, False),
        ((2, 160, 3), 1, False),
        ((1, 4097, 17), 1, False),
        ((2, 4097), None, False),
        ((3, 321), -1, True),
    ],
)
@pytest.mark.parametrize(
    "mode", ["ties", "minimum", "random", "all_nan", "mixed_nan", "infinity"]
)
def test_argmax_valid_lane_and_nan_contract(dtype, shape, dim, strided, mode):
    if not dtype.is_floating_point and mode in ("all_nan", "mixed_nan", "infinity"):
        pytest.skip("Non-finite values require a floating dtype")
    rng = torch.Generator().manual_seed(42)
    x = torch.randint(-20, 20, shape, generator=rng, dtype=torch.int64).to(dtype)
    axis = x.ndim - 1 if dim is None else dim % x.ndim
    if mode == "ties":
        x.zero_()
    elif mode == "minimum":
        x.fill_(-float("inf") if dtype.is_floating_point else torch.iinfo(dtype).min)
    elif mode == "all_nan":
        x.fill_(float("nan"))
    elif mode in ("mixed_nan", "infinity"):
        x.zero_()
        selector = [slice(None)] * x.ndim
        positions = (2, shape[axis] - 3) if strided else (1, shape[axis] - 2)
        for position in positions:
            selector[axis] = position
            x[tuple(selector)] = float("nan") if mode == "mixed_nan" else float("inf")
    if strided:
        x = x[..., ::2]
    expected = torch.argmax(x, dim=dim, keepdim=True)
    gpu = x.to(device=flag_gems.device)
    if strided:
        backing = torch.empty(
            (*x.shape[:-1], x.shape[-1] * 2), dtype=dtype, device=flag_gems.device
        )
        backing[..., ::2].copy_(gpu)
        gpu = backing[..., ::2]
    actual = flag_gems.argmax(gpu, dim=dim, keepdim=True)
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.argmax
@pytest.mark.parametrize(
    "dtype", [torch.float32] + ([torch.bfloat16] if utils.bf16_is_supported else [])
)
def test_argmax_changing_graph_masked_last_block(dtype):
    device_api = flag_gems.runtime.torch_device_fn
    graph_type = next(
        (
            getattr(device_api, name)
            for name in ("CUDAGraph", "MUSAGraph", "NPUGraph")
            if callable(getattr(device_api, name, None))
        ),
        None,
    )
    if graph_type is None or not callable(getattr(device_api, "graph", None)):
        pytest.skip(f"{flag_gems.device} has no graph capture API")
    x = torch.zeros(2, 4097, device=flag_gems.device, dtype=dtype)
    flag_gems.argmax(x, dim=None, keepdim=True)
    flag_gems.argmax(x, dim=None, keepdim=True)
    device_api.synchronize()
    graph = graph_type()
    with device_api.graph(graph):
        output = flag_gems.argmax(x, dim=None, keepdim=True)
    for mode in ["minimum", "last", "nan"]:
        x.fill_(-float("inf"))
        if mode == "last":
            x[-1, -1] = 10
        elif mode == "nan":
            x[0, 17] = float("nan")
        graph.replay()
        expected = torch.argmax(x.cpu(), dim=None, keepdim=True)
        utils.gems_assert_equal(output.cpu(), expected)
