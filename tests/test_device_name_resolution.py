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

"""Guards must compare against the device name tensors actually report (#7135)."""

import sys
import types

import pytest
import torch

from flag_gems.runtime import backend
from flag_gems.runtime.backend.device_finder import (
    DeviceDetector,
    resolve_guard_device_name,
)


@pytest.fixture
def cleanup_env(monkeypatch):
    monkeypatch.delenv("GEMS_DEVICE_NAME", raising=False)
    monkeypatch.delenv("FLAGGEMS_DEVICE_NAME", raising=False)
    return monkeypatch


def test_keeps_declared_name_when_backend_is_available(cleanup_env):
    cleanup_env.setattr(torch, "cuda", types.SimpleNamespace(is_available=lambda: True))
    assert resolve_guard_device_name("cuda") == "cuda"


def test_uses_registered_privateuse1_name(cleanup_env):
    # torch_fl registers the accelerator as ``flagos`` while the descriptor
    # still declares ``cuda``; ops compare against the former.
    cleanup_env.setattr(
        torch, "cuda", types.SimpleNamespace(is_available=lambda: False)
    )
    cleanup_env.setattr(torch._C, "_get_privateuse1_backend_name", lambda: "flagos")
    cleanup_env.setattr(torch, "flagos", types.SimpleNamespace(), raising=False)
    assert resolve_guard_device_name("cuda") == "flagos"


def test_env_override_wins(cleanup_env):
    cleanup_env.setenv("GEMS_DEVICE_NAME", "flagos")
    assert resolve_guard_device_name("cuda") == "flagos"


def test_falls_back_to_declared_name_without_privateuse1(cleanup_env):
    cleanup_env.setattr(
        torch, "cuda", types.SimpleNamespace(is_available=lambda: False)
    )
    cleanup_env.setattr(
        torch._C, "_get_privateuse1_backend_name", lambda: "privateuseone"
    )
    assert resolve_guard_device_name("cuda") == "cuda"


@pytest.fixture
def torch_fl_ascend(cleanup_env):
    for key in (
        "PPU_SDK",
        "GEMS_VENDOR",
        "FLAGGEMS_VENDOR",
        "GEMS_BACKEND",
        "FLAGGEMS_BACKEND",
    ):
        cleanup_env.delenv(key, raising=False)

    flagos = types.ModuleType("torch_fl.flagos")
    flagos.device_count = lambda: 2
    flagos.current_device = lambda: 1
    torch_fl = types.ModuleType("torch_fl")
    torch_fl.flagos = flagos
    torch_fl._build_accelerator = lambda: "ascend"
    cleanup_env.setitem(sys.modules, "torch_fl", torch_fl)
    cleanup_env.setattr(torch, "flagos", flagos, raising=False)
    cleanup_env.setattr(torch._C, "_get_privateuse1_backend_name", lambda: "flagos")
    cleanup_env.setattr(DeviceDetector, "_instance", None)
    cleanup_env.setattr(backend._state, "vendor_module", None)
    cleanup_env.setattr(backend._state, "device_name", None)
    cleanup_env.setattr(backend._state, "torch_device_object", None)
    return flagos


@pytest.mark.parametrize("with_npu", [False, True])
def test_torch_fl_ascend_binds_registered_runtime(
    cleanup_env, torch_fl_ascend, with_npu
):
    def unexpected_quick_probe(self):
        pytest.fail("Torch-FL already provided the vendor")

    cleanup_env.setattr(
        DeviceDetector, "_get_vendor_from_quick_cmd", unexpected_quick_probe
    )
    if with_npu:
        cleanup_env.setattr(
            torch,
            "npu",
            types.SimpleNamespace(is_available=lambda: True),
            raising=False,
        )
    else:
        cleanup_env.delattr(torch, "npu", raising=False)

    detector = DeviceDetector()

    assert detector.vendor_name == "ascend"
    assert detector.info.device_name == "npu"
    assert detector.name == "flagos"
    assert detector.dispatch_key == "PrivateUse1"
    assert detector.device_count == 2
    assert backend.gen_torch_device_object() is torch_fl_ascend
    assert backend.gen_torch_device_object().current_device() == 1


def test_native_ascend_uses_npu_before_torch_fl_registration(
    cleanup_env, torch_fl_ascend
):
    npu = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    cleanup_env.setattr(torch, "npu", npu, raising=False)
    cleanup_env.setattr(torch._C, "_get_privateuse1_backend_name", lambda: "npu")
    cleanup_env.setenv("GEMS_VENDOR", "ascend")

    detector = DeviceDetector()

    assert detector.name == "npu"
    assert detector.dispatch_key == "PrivateUse1"
    assert detector.device_count == 1
    assert backend.gen_torch_device_object() is npu


def test_explicit_vendor_keeps_existing_runtime_selection(cleanup_env, torch_fl_ascend):
    cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    cleanup_env.setattr(torch, "cuda", cuda)
    cleanup_env.setenv("GEMS_VENDOR", "nvidia")

    detector = DeviceDetector()

    assert detector.vendor_name == "nvidia"
    assert detector.name == "cuda"
    assert detector.dispatch_key == "CUDA"
    assert backend.gen_torch_device_object() is cuda
