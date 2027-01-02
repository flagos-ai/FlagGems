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
    PAD1D_SHAPES = [(3, 33)]
    PAD1D_PADDINGS = [(1, 1)]
    PAD1D_OUT_SHAPES = [(3, 33)]
    PAD1D_OUT_PADDINGS = [(1, 1)]
else:
    PAD1D_SHAPES = [(3, 33), (2, 4, 64), (8, 16, 256), (32, 64, 2048)]
    PAD1D_PADDINGS = [(1, 1), (3, 5), (8, 8)]
    PAD1D_OUT_SHAPES = [(3, 33), (2, 4, 64), (32, 64, 2048)]
    PAD1D_OUT_PADDINGS = [(1, 1), (3, 5), (8, 8)]


@pytest.mark.reflection_pad1d
@pytest.mark.parametrize("shape", PAD1D_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("padding", PAD1D_PADDINGS)
def test_reflection_pad1d(shape, dtype, padding):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True)

    ref_out = torch.ops.aten.reflection_pad1d(ref_x, padding)
    act_out = flag_gems.reflection_pad1d(x, padding)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)


@pytest.mark.reflection_pad1d_out
@pytest.mark.parametrize("shape", PAD1D_OUT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("padding", PAD1D_OUT_PADDINGS)
def test_reflection_pad1d_out(shape, dtype, padding):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True)

    out_shape = list(shape)
    out_shape[-1] = out_shape[-1] + padding[0] + padding[1]
    out_shape = tuple(out_shape)

    ref_out_buf = torch.empty(out_shape, dtype=ref_x.dtype, device=ref_x.device)
    act_out_buf = torch.empty(out_shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.reflection_pad1d.out(ref_x, padding, out=ref_out_buf)
    act_out = flag_gems.reflection_pad1d_out(x, padding, act_out_buf)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)


@pytest.mark.reflection_pad1d_out
@pytest.mark.parametrize("padding", [(0, 0), (1, 2)])
def test_reflection_pad1d_out_strided_or_resized(padding):
    if flag_gems.reflection_pad1d_out.__module__ != "flag_gems.ops.reflection_pad1d":
        pytest.skip("requires the shared reflection_pad1d.out implementation")
    x = torch.arange(24, dtype=torch.float32, device=flag_gems.device).reshape(2, 12)
    expected = torch.ops.aten.reflection_pad1d(x.cpu(), padding)
    backing = torch.full((2, 2 * expected.shape[-1]), -9.0, device=x.device)
    view = backing[:, 1::2]
    assert flag_gems.reflection_pad1d_out(x, padding, view) is view
    utils.gems_assert_close(view, expected, x.dtype, atol=0)
    sentinel = torch.full(view.shape, -9.0, dtype=x.dtype, device="cpu")
    utils.gems_assert_equal(backing[:, ::2], sentinel)

    out = torch.empty(0, dtype=x.dtype, device=x.device)
    assert flag_gems.reflection_pad1d_out(x, padding, out) is out
    utils.gems_assert_close(out, expected, x.dtype, atol=0)
