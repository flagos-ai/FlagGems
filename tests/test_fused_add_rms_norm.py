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
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize(
    "shape", [*utils.REDUCTION_SHAPES, (16, 17), (16, 33), (16, 64), (16, 128)]
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_add_rms_norm(shape, dtype):
    N = shape[1]
    layer_shape = [
        N,
    ]
    inp = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    residual = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    weight = torch.randn(layer_shape, dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_residual = utils.to_reference(residual, True)
    ref_weight = utils.to_reference(weight, True)

    def _torch_fused_add_rms_norm(x, residual, weight, eps):
        x = x + residual
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + eps)
        return weight * hidden_states, x

    ref_out, ref_new_residual = _torch_fused_add_rms_norm(
        ref_inp,
        ref_residual,
        weight=ref_weight,
        eps=eps,
    )

    res_out, res_new_residual = flag_gems.fused_add_rms_norm(
        inp, residual, list(layer_shape), weight=weight, eps=eps
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_new_residual, ref_new_residual, dtype)


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("width, block, warps", [(17, 32, 1), (33, 64, 2), (64, 64, 2)])
def test_fused_add_rms_norm_nvidia_launch(monkeypatch, width, block, warps):
    from contextlib import nullcontext
    from importlib import import_module
    from unittest.mock import MagicMock

    op = import_module("flag_gems.fused.fused_add_rms_norm")
    monkeypatch.setattr(op, "device", MagicMock(vendor_name="nvidia"))
    monkeypatch.setattr(op, "torch_device_fn", MagicMock(device=nullcontext))
    kernel = MagicMock()
    monkeypatch.setattr(op, "fused_add_rms_norm_kernel", kernel)
    x = torch.empty(16, width)
    op.fused_add_rms_norm(x, torch.empty_like(x), [width], torch.empty(width))
    launch = kernel.__getitem__.return_value.call_args
    assert launch.args[-1] == block
    assert launch.kwargs["num_warps"] == warps
