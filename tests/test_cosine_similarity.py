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

from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

# torch.cosine_similarity computes <x1, x2> / (max(||x1||_2, eps) * max(||x2||_2, eps))
# reduced over `dim`, broadcasting x1 and x2 to a common shape first. The gems
# kernel is expected to match torch across dtypes, reduction dims, broadcasting,
# and ndim >= 3 (every leading/trailing dim outside `dim` is a batch row).
if cfg.QUICK_MODE:
    # --quick smoke run restricts to fp32; full runs use utils.FLOAT_DTYPES.
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

# (shape, dim) pairs: reduce over the given dim; output drops that dim.
SHAPE_DIM = [
    ((7,), 0),  # 1-D: single pair of D-dim vectors -> scalar output
    ((64, 64), 1),
    ((64, 64), 0),
    ((1024, 257), 1),
    ((16, 32, 64), -1),
    ((16, 32, 64), 1),
    ((8, 4, 8, 16), 2),
    # Long rows that exercise the tiled path (d >= 1024): an exact block
    # multiple, short non-divisible tails, several X tiles with a partial
    # trailing tile, and non-last reduction dims moved to the last axis.
    ((4, 1025), 1),  # non-divisible tail
    ((8, 1024), 1),  # exact multiple, multiple X tiles
    ((64, 2500), 1),  # non-divisible, multiple X tiles
    ((33, 4096), 1),  # partial trailing X tile
    ((8, 1024, 64), 1),  # 3-D reduction dim, divisible
    ((8, 1025, 32), 1),  # 3-D reduction dim, non-divisible
]


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("shape, dim", SHAPE_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_cosine_similarity_accuracy(shape, dim, dtype, caplog):
    torch.manual_seed(0)
    x1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x1 = utils.to_reference(x1, True)
    ref_x2 = utils.to_reference(x2, True)

    ref_out = torch.cosine_similarity(ref_x1, ref_x2, dim=dim, eps=1e-8)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.cosine_similarity)
    ):
        res_out = flag_gems.cosine_similarity(x1, x2, dim=dim, eps=1e-8)
    assert (
        f"{utils.gems_log_prefix(flag_gems.cosine_similarity)} COSINE_SIMILARITY"
        in caplog.text
    )

    reduce_dim = shape[dim]
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim)


# (x1_shape, x2_shape, dim): torch broadcasts x1/x2 to a common shape, then
# reduces over `dim`. Requires the op to broadcast internally.
BROADCAST_SHAPES = [
    ((3, 4), (1, 4), 1),  # row-broadcast
    ((3, 1, 5), (1, 4, 5), 2),  # 3-D two-sided broadcast -> out (3, 4)
    ((2, 3, 4, 5), (5,), 3),  # 4-D vs trailing 1-D -> out (2, 3, 4)
    ((3, 4), (4,), 1),  # 2-D vs trailing 1-D
]


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("x1_shape, x2_shape, dim", BROADCAST_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_cosine_similarity_broadcast(x1_shape, x2_shape, dim, dtype):
    torch.manual_seed(0)
    x1 = torch.randn(x1_shape, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(x2_shape, dtype=dtype, device=flag_gems.device)
    ref_x1 = utils.to_reference(x1, True)
    ref_x2 = utils.to_reference(x2, True)

    ref_out = torch.cosine_similarity(ref_x1, ref_x2, dim=dim, eps=1e-8)
    res_out = flag_gems.cosine_similarity(x1, x2, dim=dim, eps=1e-8)

    reduce_dim = torch.broadcast_shapes(x1_shape, x2_shape)[dim]
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim)


# Near-zero vectors exercise the eps clamp: each L2 norm is clamped to eps before
# division, so a zero row yields 0 (not NaN).
@pytest.mark.cosine_similarity
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_cosine_similarity_eps_clamp(dtype):
    torch.manual_seed(0)
    x1 = torch.zeros((4, 8), dtype=dtype, device=flag_gems.device)
    x2 = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    ref_x1 = utils.to_reference(x1, True)
    ref_x2 = utils.to_reference(x2, True)

    ref_out = torch.cosine_similarity(ref_x1, ref_x2, dim=1, eps=1e-8)
    res_out = flag_gems.cosine_similarity(x1, x2, dim=1, eps=1e-8)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=8)


# float64 accuracy: verify fp64 inputs are accumulated in fp64 (not silently
# downcast to fp32, which would lose ~9 digits of precision).
FP64_SHAPE_DIM = [((64, 257), 1), ((16, 32, 64), -1)]


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("shape, dim", FP64_SHAPE_DIM)
def test_cosine_similarity_fp64(shape, dim):
    if not utils.fp64_is_supported:
        pytest.skip("fp64 not supported on this device")
    torch.manual_seed(0)
    x1 = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    x2 = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    ref_x1 = utils.to_reference(x1, True)
    ref_x2 = utils.to_reference(x2, True)

    ref_out = torch.cosine_similarity(ref_x1, ref_x2, dim=dim, eps=1e-8)
    res_out = flag_gems.cosine_similarity(x1, x2, dim=dim, eps=1e-8)

    utils.gems_assert_close(res_out, ref_out, torch.float64, reduce_dim=shape[dim])


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "rows, width, reverse, dim",
    [
        (2, 128, False, 1),
        (17, 385, True, -1),
        (5, 513, False, 1),
        (13, 3584, True, -1),
        (255, 768, False, -1),
        (127, 1536, True, 1),
        (9, 4096, False, 1),
        (8192, 128, True, -1),
    ],
)
def test_cosine_similarity_query(rows, width, reverse, dim, dtype):
    x = torch.randn((rows, width), dtype=dtype, device=flag_gems.device)
    x[0].zero_()
    shape = (1, width) if reverse else (width,)
    query = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    a, b = (query, x) if reverse else (x, query)
    ref = torch.cosine_similarity(
        utils.to_reference(a, True), utils.to_reference(b, True), dim=dim, eps=1e-5
    )
    result = flag_gems.cosine_similarity(a, b, dim=dim, eps=1e-5)
    utils.gems_assert_close(result, ref, dtype, reduce_dim=width)


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("scale", [0.0, 1e-7, 0.5])
def test_cosine_similarity_small_query(scale):
    x = torch.randn((5, 769), device=flag_gems.device, dtype=torch.float32)
    query = torch.full((769,), scale, device=flag_gems.device)
    x[0].zero_()
    ref = torch.cosine_similarity(
        utils.to_reference(x, True), utils.to_reference(query, True), dim=1, eps=1e-4
    )
    result = flag_gems.cosine_similarity(x, query, eps=1e-4)
    utils.gems_assert_close(result, ref, torch.float32, reduce_dim=769)


@pytest.mark.cosine_similarity
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 dispatch",
)
def test_cosine_similarity_c588_dispatch():
    backend = import_module(flag_gems.cosine_similarity.__module__)
    assert backend.__name__.endswith("xcore1089.ops.cosine_similarity")
    x = torch.randn((5, 769), device=flag_gems.device)
    q = torch.randn((769,), device=flag_gems.device)
    with patch.object(backend, "_compute", wraps=backend._compute) as fast:
        flag_gems.cosine_similarity(x, q)
        fast.assert_called_once()
        fast.reset_mock()
        flag_gems.cosine_similarity(x, x)
        fast.assert_not_called()
