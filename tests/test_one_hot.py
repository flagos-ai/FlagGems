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

device = flag_gems.device


@pytest.mark.one_hot
def test_one_hot():
    gems_one_hot = flag_gems.one_hot

    dev_type = torch.device(device).type
    expected_device = "cpu" if cfg.TO_CPU else device

    x = torch.tensor([3, 4, 1, 0], device=device, dtype=torch.int64)
    t = gems_one_hot(x)
    expected = torch.tensor(
        [[0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]],
        device=expected_device,
    )
    utils.gems_assert_equal(t, expected)

    t = gems_one_hot(x, -1)
    expected = torch.tensor(
        [[0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]],
        device=expected_device,
    )
    utils.gems_assert_equal(t, expected)

    t = gems_one_hot(x, 6)
    expected = torch.tensor(
        [
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
        ],
        device=expected_device,
    )
    utils.gems_assert_equal(t, expected)

    x2 = torch.tensor([[3, 4], [1, 0]], device=device, dtype=torch.int64)
    t = gems_one_hot(x2)
    expected = torch.tensor(
        [[[0, 0, 0, 1, 0], [0, 0, 0, 0, 1]], [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]]],
        device=expected_device,
    )
    utils.gems_assert_equal(t, expected)

    x0 = torch.tensor(4, device=device, dtype=torch.int64)
    t = gems_one_hot(x0)
    expected = torch.tensor([0, 0, 0, 0, 1], device=expected_device)
    utils.gems_assert_equal(t, expected)

    x_empty = torch.empty([4, 0], dtype=torch.long, device=device)
    t = gems_one_hot(x_empty, 100)
    expected = torch.empty([4, 0, 100], dtype=torch.long, device=expected_device)
    utils.gems_assert_equal(t, expected)

    if dev_type not in ("cuda", "xla", "mps", "ptpu", "mlu"):
        bad = torch.tensor([3, 4, -1, 0], dtype=torch.long)
        with pytest.raises(RuntimeError):
            gems_one_hot(bad.to(device), -1)

        bad = torch.tensor([3, 4, 1, 0], dtype=torch.long)
        with pytest.raises(RuntimeError):
            gems_one_hot(bad.to(device), 3)

    with pytest.raises(RuntimeError):
        gems_one_hot(torch.empty([4, 0], dtype=torch.long, device=device))

    with pytest.raises(RuntimeError):
        gems_one_hot(torch.tensor([3, 4, 1, 0], dtype=torch.long, device=device), -2)


@pytest.mark.one_hot
def test_one_hot_inference_mode():
    # Regression test: `F.one_hot` is CompositeImplicitAutograd, so the
    # non-CUDA fallback used to re-enter this kernel as soon as
    # torch.inference_mode() dropped the Autograd key, recursing until the
    # stack overflowed.
    gems_one_hot = flag_gems.one_hot
    expected_device = "cpu" if cfg.TO_CPU else device

    x = torch.tensor([0, 1, 2, 0], device=device, dtype=torch.int64)
    expected = torch.tensor(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], device=expected_device
    )
    with torch.inference_mode():
        utils.gems_assert_equal(gems_one_hot(x, 3), expected)

        # num_classes == -1 has to be resolved before the fallback expands
        x2 = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int64)
        utils.gems_assert_equal(
            gems_one_hot(x2),
            torch.tensor(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                device=expected_device,
            ),
        )


@pytest.mark.one_hot
@pytest.mark.parametrize(
    "shape, classes",
    [
        ((), 16384),
        ((7,), 16385),
        ((3, 5), 65537),
        ((31,), 131071),
        ((2, 3), 128256),
        ((33,), 151936),
        ((1,), 262144),
        ((256,), 16384),
        ((257,), 16384),
    ],
)
def test_one_hot_wide(shape, classes):
    x = torch.randint(classes, shape, dtype=torch.long, device=device)
    x.reshape(-1)[-1] = classes - 1
    expected = torch.nn.functional.one_hot(utils.to_reference(x, False), classes)
    result = flag_gems.one_hot(x, classes)
    utils.gems_assert_equal(result, expected)


@pytest.mark.one_hot
@pytest.mark.parametrize("stride", [1, 2])
def test_one_hot_offset_and_reuse(stride):
    # A fresh view can be contiguous without being 16-byte aligned.
    classes = 32769
    for offset in (0, 1, 0, 1):
        storage = torch.randint(classes, (16,), dtype=torch.long, device=device)
        x = storage[offset : offset + 7 * stride : stride]
        x[::2] = classes - 1
        x[1::2] = 0
        expected = torch.nn.functional.one_hot(utils.to_reference(x, False), classes)
        result = flag_gems.one_hot(x, classes)
        utils.gems_assert_equal(result, expected)


@pytest.mark.one_hot
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 dispatch",
)
def test_one_hot_c588_dispatch():
    backend = import_module(flag_gems.one_hot.__module__)
    assert backend.__name__.endswith("_metax.ops.one_hot")
    x = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    with patch.object(backend, "_encode", wraps=backend._encode) as fast:
        flag_gems.one_hot(x, 16385)
        fast.assert_called_once()
        fast.reset_mock()
        flag_gems.one_hot(x, 16383)
        fast.assert_not_called()
