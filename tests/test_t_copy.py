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
    T_COPY_SHAPES = [(2, 3)]
else:
    T_COPY_SHAPES = [(2, 3), (128, 256), (512, 512)]


T_COPY_DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES


def _make_t_copy_input(shape, dtype):
    # randn only supports float dtypes, so build in fp32 and cast down.
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return x.to(dtype)


@pytest.mark.t_copy
@pytest.mark.parametrize("shape", T_COPY_SHAPES)
@pytest.mark.parametrize("dtype", T_COPY_DTYPES)
def test_accuracy_t_copy(shape, dtype):
    x = _make_t_copy_input(shape, dtype)
    ref_x = utils.to_reference(x)
    ref_out = torch.ops.aten.t_copy(ref_x)

    act_out = flag_gems.t_copy(x)

    if dtype in utils.FP8_DTYPES:
        # Bitwise copy op: fp8 tensors must match exactly.
        utils.gems_assert_equal(act_out, ref_out)
    else:
        utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.t_copy_out
@pytest.mark.parametrize("shape", T_COPY_SHAPES)
@pytest.mark.parametrize("dtype", T_COPY_DTYPES)
def test_accuracy_t_copy_out(shape, dtype):
    x = _make_t_copy_input(shape, dtype)
    ref_x = utils.to_reference(x)
    out_shape = (shape[1], shape[0])
    ref_out_buf = torch.empty(out_shape, dtype=dtype, device=ref_x.device)
    act_out_buf = torch.empty(out_shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.ops.aten.t_copy(ref_x, out=ref_out_buf)

    act_out = flag_gems.t_copy_out(x, act_out_buf)

    if dtype in utils.FP8_DTYPES:
        # Bitwise copy op: fp8 tensors must match exactly.
        utils.gems_assert_equal(act_out, ref_out)
    else:
        utils.gems_assert_close(act_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# Extended coverage: 0/1/2-dim shapes (t() is <= 2 dims), dtype grid, and the
# 3+ dim rejection that both ATen and FlagGems enforce.
# ---------------------------------------------------------------------------

T_COPY_EDGE_SHAPES = [
    (),
    (1,),
    (256,),
    (1, 1),
    (1, 4),
    (4, 1),
    (16, 7),
    (20, 320),
    (1024, 1024),
]

T_COPY_REJECT_SHAPES = [(2, 3, 4), (16, 128, 64, 60), (16, 7, 57, 32, 29)]


@pytest.mark.t_copy
@pytest.mark.parametrize("shape", T_COPY_EDGE_SHAPES, ids=lambda s: str(s))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_accuracy_t_copy_edge_shapes(shape, dtype):
    x = _make_t_copy_input(shape, dtype)
    ref_x = utils.to_reference(x)
    ref_out = torch.ops.aten.t_copy(ref_x)

    act_out = flag_gems.t_copy(x)

    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.t_copy
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("shape", T_COPY_EDGE_SHAPES, ids=lambda s: str(s))
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_accuracy_t_copy_edge_shapes_fp8(shape, dtype):
    x = _make_t_copy_input(shape, dtype)
    ref_x = utils.to_reference(x)
    ref_out = torch.ops.aten.t_copy(ref_x)

    act_out = flag_gems.t_copy(x)

    # Bitwise copy op: fp8 tensors must match exactly.
    utils.gems_assert_equal(act_out, ref_out)


@pytest.mark.t_copy
@pytest.mark.parametrize("shape", T_COPY_REJECT_SHAPES, ids=lambda s: str(s))
def test_accuracy_t_copy_rejects_3d_and_above(shape):
    """ATen t() rejects > 2 dims; FlagGems must reject the same inputs."""
    x = _make_t_copy_input(shape, torch.float32)
    with pytest.raises(RuntimeError):
        flag_gems.t_copy(x)


@pytest.mark.t_copy_out
@pytest.mark.parametrize("shape", T_COPY_EDGE_SHAPES, ids=lambda s: str(s))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_accuracy_t_copy_out_edge_shapes(shape, dtype):
    x = _make_t_copy_input(shape, dtype)
    ref_x = utils.to_reference(x)
    if len(shape) == 2:
        out_shape = (shape[1], shape[0])
    else:
        out_shape = shape
    ref_out_buf = torch.empty(out_shape, dtype=dtype, device=ref_x.device)
    act_out_buf = torch.empty(out_shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.ops.aten.t_copy(ref_x, out=ref_out_buf)

    act_out = flag_gems.t_copy_out(x, act_out_buf)

    utils.gems_assert_close(act_out, ref_out, dtype)
