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
    CASES = [((), "active"), ((3, 17), "mixed")]
    DTYPES = [torch.float32]
else:
    CASES = [
        ((), "active"),
        ((), "sentinel"),
        ((1,), "active"),
        ((7,), "middle"),
        ((3, 17), "mixed"),
        ((2, 257), "mixed"),
    ]
    DTYPES = utils.ALL_FLOAT_DTYPES


def _make_target(shape, pattern, device):
    if len(shape) == 0:
        value = -1 if pattern == "sentinel" else 0
        return torch.tensor(value, dtype=torch.int64, device=device)

    n_rows = shape[0] if len(shape) == 2 else 1
    n_classes = shape[-1]
    rows = torch.empty((n_rows, n_classes), dtype=torch.int64)
    for row in range(n_rows):
        rows[row] = (torch.arange(n_classes, dtype=torch.int64) * 3 + row) % n_classes

        row_pattern = pattern
        if pattern == "mixed":
            row_pattern = ("first", "middle", "none")[row % 3]
        if row_pattern == "first":
            rows[row, 0] = -1
        elif row_pattern == "middle":
            stop = max(1, n_classes // 2)
            if stop > 1:
                rows[row, 1] = rows[row, 0]
            rows[row, stop] = -1
        elif row_pattern == "sentinel":
            rows[row, 0] = -1
        elif row_pattern not in ("active", "none"):
            raise ValueError(f"unknown target pattern: {row_pattern}")

    target = rows.reshape(shape)
    return target.to(device)


def _make_wide_target(shape, device):
    """Active targets spread across the class axis, including the last class,
    terminated by a ``-1`` sentinel so only the short prefix is active."""
    n_rows, n_classes = shape
    target = torch.full(shape, -1, dtype=torch.int64, device=device)
    base_targets = [
        0,
        n_classes - 1,
        n_classes // 2,
        min(n_classes - 2, 513),
        min(n_classes - 3, 257),
    ]
    base_targets = list(dict.fromkeys(base_targets))
    for row in range(n_rows):
        row_targets = [(target_id + row) % n_classes for target_id in base_targets]
        target[row, : len(row_targets)] = torch.tensor(
            row_targets, dtype=torch.int64, device=device
        )
        target[row, len(row_targets)] = -1
    return target


def _reference(input, target, reduction):
    input_cpu = input.detach().cpu()
    target_cpu = target.detach().cpu()
    original_shape = input_cpu.shape
    n_rows = original_shape[0] if input_cpu.ndim == 2 else 1
    n_classes = original_shape[-1] if input_cpu.ndim != 0 else 1
    acc_dtype = torch.float64 if input_cpu.dtype == torch.float64 else torch.float32
    input_rows = input_cpu.reshape(n_rows, n_classes).to(acc_dtype)
    target_rows = target_cpu.reshape(n_rows, n_classes)
    mask = torch.zeros((n_rows, n_classes), dtype=input_cpu.dtype)
    row_losses = torch.zeros((n_rows,), dtype=acc_dtype)

    for row in range(n_rows):
        active_ids = []
        for target_id in target_rows[row].tolist():
            if target_id == -1:
                break
            active_ids.append(target_id)
            mask[row, target_id] = 1

        non_target = mask[row] == 0
        for target_id in active_ids:
            margins = 1.0 - input_rows[row, target_id] + input_rows[row]
            contributions = torch.where(margins > 0, margins, 0.0)
            row_losses[row] += contributions[non_target].sum()
        row_losses[row] /= n_classes

    if input_cpu.ndim <= 1:
        loss = row_losses[0].to(input_cpu.dtype)
    elif reduction == 0:
        loss = row_losses.to(input_cpu.dtype)
    elif reduction == 1:
        loss = row_losses.mean().to(input_cpu.dtype)
    else:
        loss = row_losses.sum().to(input_cpu.dtype)

    mask = mask.reshape(original_shape)
    if not utils.TO_CPU:
        loss = loss.to(input.device)
        mask = mask.to(input.device)
    return loss, mask


pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend: tests/test_multilabel_margin_loss_forward.py is in "
        "tools/ascend-daily-op-blacklist.txt"
    ),
)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("shape,pattern", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_multilabel_margin_loss_forward(shape, pattern, dtype, reduction):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = _make_target(shape, pattern, flag_gems.device)
    ref_loss, ref_mask = _reference(input, target, reduction)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    n_classes = shape[-1] if shape else 1
    n_rows = shape[0] if len(shape) == 2 else 1
    utils.gems_assert_close(
        loss,
        ref_loss,
        dtype,
        equal_nan=True,
        reduce_dim=max(1, n_rows * n_classes),
    )
    utils.gems_assert_equal(is_target, ref_mask)
    assert is_target.shape == input.shape
    assert is_target.dtype == input.dtype


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_multilabel_margin_loss_forward_empty_batch(reduction):
    input = torch.empty((0, 11), dtype=torch.float32, device=flag_gems.device)
    target = torch.empty((0, 11), dtype=torch.int64, device=flag_gems.device)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    assert is_target.shape == input.shape
    assert is_target.dtype == input.dtype
    if reduction == 0:
        assert loss.shape == (0,)
    elif reduction == 2:
        assert loss.shape == ()
        assert loss.item() == 0.0
    else:
        assert loss.shape == ()
        assert torch.isnan(loss).item()


@pytest.mark.multilabel_margin_loss_forward
def test_multilabel_margin_loss_forward_noncontiguous():
    shape = (3, 17)
    input = torch.randn(
        (shape[1], shape[0]), dtype=torch.float32, device=flag_gems.device
    ).transpose(0, 1)
    target_values = _make_target(shape, "mixed", flag_gems.device)
    target = torch.empty(
        (shape[1], shape[0]), dtype=torch.int64, device=flag_gems.device
    ).transpose(0, 1)
    target.copy_(target_values)
    assert not input.is_contiguous()
    assert not target.is_contiguous()
    ref_loss, ref_mask = _reference(input, target, 0)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, 0)

    utils.gems_assert_close(loss, ref_loss, torch.float32, reduce_dim=shape[1])
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
def test_multilabel_margin_loss_forward_nan_and_inf():
    input = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.5, -0.5],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    target = torch.tensor([0, 1, -1, 2, 3], dtype=torch.int64, device=flag_gems.device)
    ref_loss, ref_mask = _reference(input, target, 0)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, 0)

    utils.gems_assert_close(
        loss, ref_loss, torch.float32, equal_nan=True, reduce_dim=input.numel()
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
def test_multilabel_margin_loss_forward_large_class_watchdog_path():
    shape = (1, 2049)
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device).reshape(
        shape
    )
    target[:, 1:128] = 0
    target[:, 128] = -1
    ref_loss, ref_mask = _reference(input, target, 2)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, 2)

    utils.gems_assert_close(loss, ref_loss, torch.float32, reduce_dim=shape[1])
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
def test_multilabel_margin_loss_forward_large_class_full_target():
    shape = (2, 257)
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device).expand(
        shape
    )

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, 2)

    assert loss.shape == ()
    assert loss.item() == 0.0
    utils.gems_assert_equal(is_target, utils.to_reference(torch.ones_like(input)))


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("shape", [(2, 2048), (1, 4096)])
@pytest.mark.parametrize("reduction", [0, 1])
def test_multilabel_margin_loss_forward_large_class_duplicate(shape, reduction):
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    n_classes = shape[1]
    target = (
        torch.arange(n_classes, dtype=torch.int64, device=flag_gems.device)
        .expand(shape)
        .clone()
    )
    stop = n_classes // 4
    target[:, :stop] %= max(1, stop // 4)
    target[:, stop] = -1
    ref_loss, ref_mask = _reference(input, target, reduction)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    utils.gems_assert_close(
        loss,
        ref_loss,
        torch.float32,
        reduce_dim=shape[0] * shape[1],
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", [0, 1])
def test_multilabel_margin_loss_forward_large_class_duplicate_tail(dtype, reduction):
    shape = (1, 2049)
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = (
        torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device)
        .expand(shape)
        .clone()
    )
    stop = 257
    target[:, :stop] %= 64
    target[:, stop] = -1
    ref_loss, ref_mask = _reference(input, target, reduction)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    utils.gems_assert_close(
        loss,
        ref_loss,
        dtype,
        reduce_dim=shape[0] * shape[1],
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize(
    "shape",
    [(4, 513), (4, 1024), (2, 4101), (2, 8192)],
)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_multilabel_margin_loss_forward_wide_classes(shape, reduction):
    """Wide class rows exercise the multi-class-tile loss path (C > 512, with
    a non-power-of-two tail tile at C = 513) and the tiled validation fallback
    (C > 4096, non-power-of-two at C = 4101)."""
    n_rows, n_classes = shape
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = _make_wide_target(shape, flag_gems.device)
    ref_loss, ref_mask = _reference(input, target, reduction)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    utils.gems_assert_close(
        loss,
        ref_loss,
        torch.float32,
        reduce_dim=n_rows * n_classes,
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize(
    "shape,invalid_position",
    [
        ((2, 4101), 256),
        ((2, 4101), 4100),
        ((2, 8192), 8191),
    ],
)
def test_multilabel_margin_loss_forward_wide_classes_invalid_target_raises(
    shape, invalid_position
):
    """The tiled validation fallback (C > 4096) must reject an invalid class
    both in a full tile and in the partial tail tile, even past the sentinel."""
    n_rows, n_classes = shape
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = _make_wide_target(shape, flag_gems.device)
    target[0, invalid_position] = n_classes

    with pytest.raises(RuntimeError, match="target values"):
        flag_gems.multilabel_margin_loss_forward(input, target, 1)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("reduction", [0, 1])
def test_multilabel_margin_loss_forward_large_class_empty_prefix(reduction):
    shape = (1, 257)
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device).reshape(
        shape
    )
    target[:, 0] = -1

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    utils.gems_assert_equal(loss, utils.to_reference(torch.zeros_like(loss)))
    utils.gems_assert_equal(is_target, utils.to_reference(torch.zeros_like(input)))


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("reduction", [0, 1])
def test_multilabel_margin_loss_forward_large_class_bucket_boundaries(reduction):
    shape = (3, 257)
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = (
        torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device)
        .expand(shape)
        .clone()
    )
    target[0, 0] = -1
    target[1, 9] = -1
    target[2, 17] = -1
    ref_loss, ref_mask = _reference(input, target, reduction)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    utils.gems_assert_close(
        loss,
        ref_loss,
        torch.float32,
        reduce_dim=shape[0] * shape[1],
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
def test_multilabel_margin_loss_forward_many_rows_target_length_reduce():
    shape = (65, 257)
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = (
        torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device)
        .expand(shape)
        .clone()
    )
    for row in range(shape[0]):
        target[row, row % 18] = -1
    ref_loss, ref_mask = _reference(input, target, 0)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, 0)

    utils.gems_assert_close(
        loss,
        ref_loss,
        torch.float32,
        reduce_dim=shape[0] * shape[1],
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("shape", [(131072, 16), (2049, 16)])
@pytest.mark.parametrize("reduction", [1, 2])
def test_multilabel_margin_loss_forward_many_rows_large_batch(shape, reduction):
    """Large row counts must tile the final and invalid-flag row reductions.

    A single program cannot hold ``next_power_of_2(131072)`` lanes in its
    vector/register budget; both reductions stream fixed-width row tiles
    instead.  ``(2049, 16)`` adds a partial tail tile after the full tiles.
    Each row has one active target followed by the ``-1`` sentinel.
    """
    n_rows, n_classes = shape
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.full(shape, -1, dtype=torch.int64, device=flag_gems.device)
    target[:, 0] = (
        torch.arange(n_rows, dtype=torch.int64, device=flag_gems.device) % n_classes
    )

    # Vectorized equivalent of ``_reference`` for one active target per row.
    input_cpu = input.detach().cpu()
    active = target.detach().cpu()[:, 0]
    active_values = input_cpu.gather(1, active[:, None])
    margins = 1.0 - active_values + input_cpu
    ref_mask = torch.zeros_like(input_cpu)
    ref_mask.scatter_(1, active[:, None], 1.0)
    contributions = torch.where(
        (ref_mask == 0) & (margins > 0), margins, torch.zeros_like(margins)
    )
    row_losses = contributions.sum(dim=1) / n_classes
    ref_loss = row_losses.mean() if reduction == 1 else row_losses.sum()
    if not utils.TO_CPU:
        ref_loss = ref_loss.to(flag_gems.device)
        ref_mask = ref_mask.to(flag_gems.device)

    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)

    utils.gems_assert_close(
        loss,
        ref_loss,
        torch.float32,
        reduce_dim=n_rows * n_classes,
    )
    utils.gems_assert_equal(is_target, ref_mask)


@pytest.mark.multilabel_margin_loss_forward
def test_multilabel_margin_loss_forward_many_rows_invalid_target_raises():
    shape = (131072, 16)
    n_rows, n_classes = shape
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.full(shape, -1, dtype=torch.int64, device=flag_gems.device)
    target[:, 0] = (
        torch.arange(n_rows, dtype=torch.int64, device=flag_gems.device) % n_classes
    )
    target[-1, 1] = n_classes

    with pytest.raises(RuntimeError, match="target values"):
        flag_gems.multilabel_margin_loss_forward(input, target, 1)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize(
    "target_values",
    [
        [-2, 0, 1, 2],
        [4, 0, 1, 2],
        [-1, 4, 0, 1],
        [-(2**63), 0, 1, 2],
        [2**63 - 1, 0, 1, 2],
    ],
)
def test_multilabel_margin_loss_forward_invalid_target_values_raise(target_values):
    input = torch.randn((4,), dtype=torch.float32, device=flag_gems.device)
    target = torch.tensor(target_values, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="target values"):
        flag_gems.multilabel_margin_loss_forward(input, target, 1)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("invalid_position", [256, 2048])
def test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises(
    invalid_position,
):
    shape = (1, 2049)
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.arange(shape[1], dtype=torch.int64, device=flag_gems.device).reshape(
        shape
    )
    target[:, 0] = -1
    target[:, invalid_position] = -2

    with pytest.raises(RuntimeError, match="target values"):
        flag_gems.multilabel_margin_loss_forward(input, target, 1)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize(
    "input_shape,target_shape,target_dtype",
    [
        ((3,), (1,), torch.int64),
        ((), (1,), torch.int64),
        ((2, 3), (2, 3), torch.int32),
    ],
)
def test_multilabel_margin_loss_forward_invalid_target_metadata_raises(
    input_shape, target_shape, target_dtype
):
    input = torch.randn(input_shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.zeros(target_shape, dtype=target_dtype, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.multilabel_margin_loss_forward(input, target, 1)


@pytest.mark.multilabel_margin_loss_forward
@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 0)])
def test_multilabel_margin_loss_forward_invalid_input_shape_raises(shape):
    input = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    target = torch.zeros(shape, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.multilabel_margin_loss_forward(input, target, 1)


@pytest.mark.multilabel_margin_loss_forward_backward
@pytest.mark.parametrize("shape", [(3, 17), (2, 257)])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_multilabel_margin_loss_forward_backward(shape, reduction):
    """The public forward owns a correct custom autograd path."""
    dtype = torch.float32
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = _make_target(shape, "mixed", flag_gems.device)

    ref_input = input.detach().cpu()
    ref_target = target.detach().cpu()
    ref_loss, ref_is_target = torch.ops.aten.multilabel_margin_loss_forward(
        ref_input, ref_target, reduction
    )
    ref_grad = torch.linspace(
        0.75,
        1.25,
        max(1, ref_loss.numel()),
        dtype=dtype,
    ).reshape(ref_loss.shape)
    ref_input_grad = torch.ops.aten.multilabel_margin_loss_backward(
        ref_grad,
        ref_input,
        ref_target,
        reduction,
        ref_is_target,
    )

    input.requires_grad_()
    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)
    (input_grad,) = torch.autograd.grad(
        loss,
        (input,),
        ref_grad.to(flag_gems.device),
    )

    assert not is_target.requires_grad
    reference = ref_input_grad if cfg.TO_CPU else ref_input_grad.to(flag_gems.device)
    utils.gems_assert_close(
        input_grad,
        reference,
        dtype,
        reduce_dim=shape[0] * shape[1],
    )


@pytest.mark.multilabel_margin_loss_forward_backward
@pytest.mark.parametrize("dtype", DTYPES)
def test_multilabel_margin_loss_forward_backward_dtypes(dtype):
    """Cover every dtype against the device's native autograd formula."""
    if flag_gems.vendor_name == "enflame" and dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        pytest.skip(
            "reference leg unavailable: aten::multilabel_margin_loss_forward is "
            "not implemented for Half/BFloat16 on the enflame backend, so the "
            "device autograd formula cannot produce a reference gradient"
        )
    shape = (3, 17)
    values = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = _make_target(shape, "middle", flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin" and dtype == torch.bfloat16:
        # The native XPU autograd path rejects bfloat16; use a CPU float64
        # reference for the gradient instead.
        ref_input = values.detach().cpu().to(torch.float64).requires_grad_()
        ref_loss, _ = torch.ops.aten.multilabel_margin_loss_forward(
            ref_input, target.cpu(), 1
        )
    else:
        ref_input = values.detach().clone().requires_grad_()
        ref_loss, _ = torch.ops.aten.multilabel_margin_loss_forward(
            ref_input, target, 1
        )
    (ref_grad,) = torch.autograd.grad(ref_loss, (ref_input,), torch.ones_like(ref_loss))

    input = values.detach().clone().requires_grad_()
    loss, _ = flag_gems.multilabel_margin_loss_forward(input, target, 1)
    (input_grad,) = torch.autograd.grad(loss, (input,), torch.ones_like(loss))

    reference = ref_grad.cpu() if cfg.TO_CPU else ref_grad
    utils.gems_assert_close(
        input_grad,
        reference,
        dtype,
        reduce_dim=shape[0] * shape[1],
    )


@pytest.mark.multilabel_margin_loss_forward_backward
@pytest.mark.parametrize(
    "shape",
    [(4, 513), (4, 1024), (2, 4101), (2, 8192)],
)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_multilabel_margin_loss_forward_backward_wide_classes(shape, reduction):
    """Backward for wide class rows, matching the forward multi-class-tile
    (C > 512) and tiled-validation (C > 4096) coverage."""
    dtype = torch.float32
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = _make_wide_target(shape, flag_gems.device)

    ref_input = input.detach().cpu()
    ref_target = target.detach().cpu()
    ref_loss, ref_is_target = torch.ops.aten.multilabel_margin_loss_forward(
        ref_input, ref_target, reduction
    )
    ref_grad = torch.linspace(
        0.75,
        1.25,
        max(1, ref_loss.numel()),
        dtype=dtype,
    ).reshape(ref_loss.shape)
    ref_input_grad = torch.ops.aten.multilabel_margin_loss_backward(
        ref_grad,
        ref_input,
        ref_target,
        reduction,
        ref_is_target,
    )

    input.requires_grad_()
    loss, is_target = flag_gems.multilabel_margin_loss_forward(input, target, reduction)
    (input_grad,) = torch.autograd.grad(
        loss,
        (input,),
        ref_grad.to(flag_gems.device),
    )

    assert not is_target.requires_grad
    reference = ref_input_grad if cfg.TO_CPU else ref_input_grad.to(flag_gems.device)
    utils.gems_assert_close(
        input_grad,
        reference,
        dtype,
        reduce_dim=shape[0] * shape[1],
    )


@pytest.mark.multilabel_margin_loss_forward_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="ProfilerActivity.CUDA is only available on NVIDIA hardware",
)
def test_multilabel_margin_loss_forward_backward_single_kernel():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "torch.profiler reports device_time_total == 0 for every GCU event, "
            "so the single-kernel launch count is not observable on this backend"
        )
    from torch.profiler import ProfilerActivity, profile

    shape = (8, 128)
    input = torch.randn(
        shape, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    target = _make_target(shape, "middle", flag_gems.device)
    loss, _ = flag_gems.multilabel_margin_loss_forward(input, target, 1)
    grad = torch.ones_like(loss)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(loss, (input,), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [
        (name, count)
        for name, count in launches
        if "multilabel_margin_loss_forward_backward_kernel" in name
    ]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches
