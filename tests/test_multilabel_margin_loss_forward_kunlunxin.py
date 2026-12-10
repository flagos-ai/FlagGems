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

"""Kunlunxin-specific test for ``multilabel_margin_loss_forward_backward``.

The Kunlunxin device does not implement ``aten::multilabel_margin_loss_forward``
for ``bfloat16`` (nor does the CPU build), so the shared test's device-native
reference leg cannot produce a gradient for that dtype.  The Kunlunxin override
still supports ``bfloat16``; this file compares its gradient against a CPU
``float64`` reference.  It lives in its own vendor-scoped file so the shared
``tests/test_multilabel_margin_loss_forward.py`` stays unchanged.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

pytestmark = [
    pytest.mark.multilabel_margin_loss_forward_backward,
    pytest.mark.skipif(
        flag_gems.vendor_name != "kunlunxin",
        reason="requires the Kunlunxin multilabel_margin_loss_forward override",
    ),
]


def _make_target(shape, device):
    n_rows, n_classes = shape
    rows = torch.empty((n_rows, n_classes), dtype=torch.int64)
    stop = max(1, n_classes // 2)
    for row in range(n_rows):
        rows[row] = (torch.arange(n_classes, dtype=torch.int64) * 3 + row) % n_classes
        if stop > 1:
            rows[row, 1] = rows[row, 0]
        rows[row, stop] = -1
    return rows.to(device)


def test_multilabel_margin_loss_forward_backward_bf16_cpu_reference():
    """bfloat16 gradient against a CPU float64 reference."""
    shape = (3, 17)
    values = torch.randn(shape, dtype=torch.bfloat16, device=flag_gems.device)
    target = _make_target(shape, flag_gems.device)

    ref_input = values.detach().cpu().to(torch.float64).requires_grad_()
    ref_loss, _ = torch.ops.aten.multilabel_margin_loss_forward(
        ref_input, target.cpu(), 1
    )
    (ref_grad,) = torch.autograd.grad(ref_loss, (ref_input,), torch.ones_like(ref_loss))

    input = values.detach().clone().requires_grad_()
    loss, _ = flag_gems.multilabel_margin_loss_forward(input, target, 1)
    (input_grad,) = torch.autograd.grad(loss, (input,), torch.ones_like(loss))

    reference = ref_grad.cpu() if cfg.TO_CPU else ref_grad
    utils.gems_assert_close(
        input_grad,
        reference,
        torch.bfloat16,
        reduce_dim=shape[0] * shape[1],
    )
