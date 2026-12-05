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

from types import SimpleNamespace

import pytest

from flag_gems.runtime.backend._hygon import ARCH_MAP, get_arch_key
from flag_gems.runtime.backend._hygon import arch as hygon_arch


def _patch_triton_target(monkeypatch, arch_value, backend="hip"):
    active_driver = SimpleNamespace(
        get_current_target=lambda: SimpleNamespace(backend=backend, arch=arch_value)
    )
    monkeypatch.setattr(
        hygon_arch.triton.runtime, "driver", SimpleNamespace(active=active_driver)
    )


@pytest.mark.parametrize(
    ("raw_arch", "expected_arch", "expected_mmac", "expected_asm"),
    [
        ("gfx936", "gfx936", True, True),
        ("gfx938", "gfx938", True, False),
        ("gfx936:sramecc+:xnack-", "gfx936", True, True),
        ("gfx938:sramecc+:xnack-", "gfx938", True, False),
        ("gfx928", "gfx928", False, False),
    ],
)
def test_hygon_arch_from_triton_target(
    monkeypatch, raw_arch, expected_arch, expected_mmac, expected_asm
):
    _patch_triton_target(monkeypatch, raw_arch, backend="hip")
    assert hygon_arch.get_hygon_arch() == expected_arch
    assert hygon_arch.is_hygon_mmac_arch() is expected_mmac
    assert hygon_arch.supports_hygon_inline_asm() is expected_asm


def test_hygon_inline_asm_disabled_on_hcu_and_non_cuda_device(monkeypatch):
    _patch_triton_target(monkeypatch, "gfx936", backend="hcu")
    assert hygon_arch.is_hygon_mmac_arch() is True
    assert hygon_arch.supports_hygon_inline_asm() is False

    _patch_triton_target(monkeypatch, "gfx936", backend="hip")
    fake_flagos_device = SimpleNamespace(type="flagos")
    assert hygon_arch.supports_hygon_inline_asm(fake_flagos_device) is False
    fake_cuda_device = SimpleNamespace(type="cuda")
    assert hygon_arch.supports_hygon_inline_asm(fake_cuda_device) is True


def test_hygon_arch_fallback_to_device_properties(monkeypatch):
    def _raise():
        raise RuntimeError("no active triton driver")

    monkeypatch.setattr(
        hygon_arch.triton.runtime,
        "driver",
        SimpleNamespace(active=SimpleNamespace(get_current_target=_raise)),
    )
    fake_device_obj = SimpleNamespace(
        get_device_properties=lambda _dev: SimpleNamespace(
            gcnArchName="gfx938:sramecc+:xnack-"
        )
    )
    assert (
        hygon_arch.get_hygon_arch(device=0, torch_device_object=fake_device_obj)
        == "gfx938"
    )
    assert get_arch_key(fake_device_obj, device=0) == "gfx938"
    assert ARCH_MAP["gfx936"] == "gfx936"


def test_hygon_arch_ignores_non_gfx_placeholder(monkeypatch):
    _patch_triton_target(monkeypatch, "gfx938", backend="hip")
    fake_device_obj = SimpleNamespace(
        get_device_properties=lambda _dev: SimpleNamespace(gcnArchName="Ascend NPU 0")
    )
    assert (
        hygon_arch.get_hygon_arch(device=0, torch_device_object=fake_device_obj)
        == "gfx938"
    )
    assert get_arch_key(fake_device_obj, device=0) == "gfx938"
