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

import pytest
import torch

import flag_gems
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="requires the kunlunxin cosine_similarity vendor override",
)


@pytest.fixture(scope="module", autouse=True)
def _consume_stale_collection_error():
    """Absorb a pending accelerator error left by deprecated-test collection.

    ``tests/deprecated/test_apply_repetition_penalties.py`` runs a vllm custom
    op at import time; when the full ``tests/`` tree is collected for a marker
    run that op can leave one stale ``invalid device function`` error, which
    the next accelerator allocation reports. Consume it once so the real cases
    start from a clean device state.
    """
    if flag_gems.vendor_name != "kunlunxin":
        return
    try:
        torch.empty((8, 1025, 32), dtype=torch.float32, device=flag_gems.device)
    except RuntimeError:
        pass


def _module():
    return import_module(flag_gems.cosine_similarity.__module__)


class _FailingKernel:
    """Stand-in for the Triton kernel launcher that raises on every launch."""

    def __init__(self, exc_factory):
        self.calls = 0
        self._exc_factory = exc_factory

    def __getitem__(self, _grid):
        def launch(*_args, **_kwargs):
            self.calls += 1
            raise self._exc_factory()

        return launch


# The tile path is selected for long rows (d >= 1024). Replace the pointer
# launcher with a hard failure so any fall-through is caught, then check the
# divisible, non-divisible and multi-X-tile cases plus the dispatch log.
TLE_SHAPES = [
    ((4, 1025), 1),  # non-divisible tail
    ((8, 1024), 1),  # exact YBLOCK multiple, several X tiles
    ((64, 2500), 1),  # non-divisible, several X tiles
    ((33, 4096), 1),  # partial trailing X tile
    ((8, 1025, 32), 1),  # reduction dim moved to the last axis
]


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("shape, dim", TLE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cosine_similarity_kl3_tle_dispatch(shape, dim, dtype, caplog, monkeypatch):
    module = _module()
    assert module._HAS_TLE
    monkeypatch.setattr(module, "_TLE_DISABLED", False)

    def fail_ptr(*_args, **_kwargs):
        raise AssertionError("d >= 1024 should not use the pointer kernel")

    monkeypatch.setattr(module, "_launch_ptr", fail_ptr)

    torch.manual_seed(0)
    x1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref = torch.cosine_similarity(
        x1.cpu().double(), x2.cpu().double(), dim=dim, eps=1e-8
    )

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.cosine_similarity)
    ):
        out = flag_gems.cosine_similarity(x1, x2, dim=dim, eps=1e-8)

    assert (
        f"{utils.gems_log_prefix(flag_gems.cosine_similarity)} COSINE_SIMILARITY"
        in caplog.text
    )
    utils.gems_assert_close(out, ref, dtype, reduce_dim=shape[dim])


@pytest.mark.cosine_similarity
def test_cosine_similarity_kl3_tle_failure_latches_off(caplog, monkeypatch):
    module = _module()
    monkeypatch.setattr(module, "_TLE_DISABLED", False)
    kernel = _FailingKernel(lambda: RuntimeError("simulated lowering failure"))
    monkeypatch.setattr(module, "_cosine_similarity_tle_kernel", kernel)

    torch.manual_seed(0)
    shape = (8, 1024)
    x1 = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    x2 = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref = torch.cosine_similarity(x1.cpu().double(), x2.cpu().double(), dim=1, eps=1e-8)

    with caplog.at_level(
        "WARNING", logger=utils.gems_log_logger(flag_gems.cosine_similarity)
    ):
        out = flag_gems.cosine_similarity(x1, x2, dim=1, eps=1e-8)

    assert kernel.calls == 1
    assert module._TLE_DISABLED is True
    assert "using the pointer kernel" in caplog.text
    utils.gems_assert_close(out, ref, torch.float32, reduce_dim=shape[1])

    # The tile path stays disabled for the rest of the process.
    out2 = flag_gems.cosine_similarity(x1, x2, dim=1, eps=1e-8)
    assert kernel.calls == 1
    utils.gems_assert_close(out2, ref, torch.float32, reduce_dim=shape[1])


@pytest.mark.cosine_similarity
def test_cosine_similarity_kl3_tle_other_errors_propagate(monkeypatch):
    module = _module()
    monkeypatch.setattr(module, "_TLE_DISABLED", False)
    kernel = _FailingKernel(lambda: ValueError("not a toolchain failure"))
    monkeypatch.setattr(module, "_cosine_similarity_tle_kernel", kernel)

    x1 = torch.randn((8, 1024), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(ValueError, match="not a toolchain failure"):
        flag_gems.cosine_similarity(x1, x1, dim=1, eps=1e-8)
    assert kernel.calls == 1


@pytest.mark.cosine_similarity
@pytest.mark.parametrize(
    "shape, dim, expected",
    [
        ((3, 0), 1, (3,)),
        ((3, 0), 0, (0,)),
        ((0, 4), 0, (4,)),
        ((0, 4), 1, (0,)),
    ],
)
def test_cosine_similarity_kl3_empty_reduction(shape, dim, expected):
    x = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.cosine_similarity(x, x, dim=dim)
    ref = torch.cosine_similarity(x.cpu(), x.cpu(), dim=dim)
    assert out.shape == expected == ref.shape
    assert out.dtype == x.dtype
    utils.gems_assert_equal(out, ref)


@pytest.mark.cosine_similarity
@pytest.mark.parametrize(
    "shape, dim",
    [((3, 4), 2), ((3, 4), -3), ((7,), 1), ((7,), -2)],
)
def test_cosine_similarity_kl3_dim_out_of_range(shape, dim):
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(IndexError, match="Dimension out of range"):
        flag_gems.cosine_similarity(x, x, dim=dim)


@pytest.mark.cosine_similarity
@pytest.mark.parametrize("dim", [0, -1])
def test_cosine_similarity_kl3_scalar(dim):
    x = torch.tensor(2.0, dtype=torch.float32, device=flag_gems.device)
    y = torch.tensor(-3.0, dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.cosine_similarity(x, y, dim=dim)
    ref = torch.cosine_similarity(x.cpu(), y.cpu(), dim=dim)
    assert out.shape == ref.shape == torch.Size([])
    utils.gems_assert_close(out, ref, torch.float32, reduce_dim=1)
