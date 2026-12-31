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


def _snake_reference(x, alpha, eps=1e-9):
    x = utils.to_reference(x).float()
    a = utils.to_reference(alpha)[None, :, None]
    return x + torch.sin(x * a).square() / (a + eps)


@pytest.mark.snake
@pytest.mark.parametrize(
    "shape",
    [
        (0, 3, 17),
        (2, 0, 5),
        (1, 4, 0),
        (1, 1, 1),
        (2, 3, 513),
        (1, 64, 35521),
        (1, 128, 11840),
        (1, 256, 2368),
    ],
)
def test_snake(shape):
    x = torch.randn(shape, device=flag_gems.device, dtype=torch.float16)
    alpha = torch.rand(shape[1], device=x.device, dtype=torch.float32) + 0.25
    ref = _snake_reference(x, alpha)
    utils.gems_assert_close(
        flag_gems.snake(x, alpha), ref, torch.float32, atol=1e-5, rtol=1e-5
    )


@pytest.mark.snake
def test_snake_noncontiguous():
    x = torch.randn((2, 19, 3), device=flag_gems.device, dtype=torch.float16).transpose(
        1, 2
    )
    alpha = torch.tensor(
        [0.0, 5.0, -0.75, 5.0, 1.5], device=x.device, dtype=torch.float32
    )[::2]
    ref = _snake_reference(x, alpha, 1e-4)
    utils.gems_assert_close(
        flag_gems.snake(x, alpha, 1e-4), ref, torch.float32, atol=1e-5, rtol=1e-5
    )


@pytest.mark.snake
@pytest.mark.parametrize("operand", ["x", "alpha"])
def test_snake_neg_view(operand):
    x = torch.linspace(-1, 1, 102, dtype=torch.float16).reshape(2, 3, 17)
    alpha = torch.tensor([0.25, 1.0, 1.5])
    ref = _snake_reference(x, alpha)
    args = [
        (
            (-v).to(flag_gems.device)._neg_view()
            if name == operand
            else v.to(flag_gems.device)
        )
        for name, v in (("x", x), ("alpha", alpha))
    ]
    assert all(v.is_contiguous() for v in args) and any(v.is_neg() for v in args)
    utils.gems_assert_close(
        flag_gems.snake(*args), ref, torch.float32, atol=1e-5, rtol=1e-5
    )


@pytest.mark.snake
def test_snake_invalid_inputs():
    x = torch.zeros((2, 3, 17), device=flag_gems.device, dtype=torch.float16)
    a = torch.ones(3, device=x.device, dtype=torch.float32)
    with pytest.raises(ValueError):
        flag_gems.snake(x, a[:1])
    with pytest.raises(ValueError):
        flag_gems.snake(x, a.cpu())
    with pytest.raises(NotImplementedError):
        flag_gems.snake(x, a.half())
    with pytest.raises(NotImplementedError):
        flag_gems.snake(x.float(), a)
    with torch.enable_grad(), pytest.raises(NotImplementedError):
        flag_gems.snake(x, a.requires_grad_())
