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
from unittest.mock import Mock

import pytest

from flag_gems.runtime import backend
from flag_gems.runtime.backend.backend_utils import VendorDescriptor
from flag_gems.runtime.backend.device_finder import DeviceDetector
from flag_gems.runtime.configs_loader import TunedConfigLoader


@pytest.fixture
def fresh_singletons(monkeypatch):
    monkeypatch.setattr(DeviceDetector, "_instance", None)
    monkeypatch.setattr(TunedConfigLoader, "_instance", None)


@pytest.mark.parametrize("factory", [DeviceDetector, TunedConfigLoader])
def test_failed_device_probe_retries_on_next_call(
    monkeypatch, fresh_singletons, factory
):
    probe = Mock(side_effect=RuntimeError("probe failed"))
    monkeypatch.setattr(DeviceDetector, "get_vendor", probe)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="probe failed"):
            factory()
    assert probe.call_count == 2


def test_loader_recovers_after_failed_probe(monkeypatch, fresh_singletons):
    info = VendorDescriptor("metax", "cuda", "mx-smi")
    probe = Mock(side_effect=[RuntimeError("probe failed"), info])
    monkeypatch.setattr(DeviceDetector, "get_vendor", probe)
    monkeypatch.setattr(
        backend,
        "gen_torch_device_object",
        lambda name: SimpleNamespace(device_count=lambda: 1),
    )
    monkeypatch.setattr(TunedConfigLoader, "get_vendor_tune_config", lambda self: {})
    monkeypatch.setattr(TunedConfigLoader, "get_default_tune_config", lambda self: {})
    monkeypatch.setattr(TunedConfigLoader, "update_config_from_arch", lambda self: None)

    with pytest.raises(RuntimeError, match="probe failed"):
        TunedConfigLoader()
    loader = TunedConfigLoader()
    assert loader.device.vendor_name == "metax"
    assert loader.device is DeviceDetector()
    assert loader is TunedConfigLoader()
    assert probe.call_count == 2
