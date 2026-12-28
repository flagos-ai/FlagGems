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
from types import SimpleNamespace
from unittest.mock import Mock

import triton

from flag_gems.runtime.backend import pointwise as backend_pointwise
from flag_gems.runtime.backend.pointwise import PointwiseOverride
from flag_gems.utils.codegen_config_utils import CodeGenConfig

pd = import_module("flag_gems.utils.pointwise_dynamic")


@triton.jit
def _scalar(x):
    return x


def _config(tile_size):
    return CodeGenConfig(tile_size, (48, 1, 1), 1, False, True)


def test_arch_pointwise_overrides_vendor_rule(monkeypatch):
    vendor = SimpleNamespace(__name__="test_vendor")
    arch = SimpleNamespace(__name__="test_arch")
    arch_event = SimpleNamespace(is_available=lambda: True, arch_module=arch)
    override_a = PointwiseOverride(config=_config(128))
    override_b = PointwiseOverride(config=_config(256))
    modules = {
        "test_vendor.pointwise_overrides": SimpleNamespace(
            POINTWISE_OVERRIDES={"ops.a.kernel": override_a, "ops.b.kernel": override_a}
        ),
        "test_arch.pointwise_overrides": SimpleNamespace(
            POINTWISE_OVERRIDES={"ops.a.kernel": override_b}
        ),
    }
    monkeypatch.setattr(backend_pointwise, "get_vendor_module", lambda _: vendor)
    monkeypatch.setattr(backend_pointwise, "BackendArchEvent", lambda: arch_event)
    monkeypatch.setattr(backend_pointwise, "find_spec", modules.get)
    monkeypatch.setattr(backend_pointwise, "import_module", modules.__getitem__)
    backend_pointwise._active_overrides.cache_clear()
    try:
        assert (
            backend_pointwise.get_pointwise_override("flag_gems.ops.a", "kernel")
            is override_b
        )
        assert (
            backend_pointwise.get_pointwise_override("flag_gems.ops.b", "kernel")
            is override_a
        )
        assert (
            backend_pointwise.get_pointwise_override("test_vendor.ops.a", "kernel")
            is None
        )
    finally:
        backend_pointwise._active_overrides.cache_clear()


def test_backend_runner_handles_eager_and_manual_instantiation(monkeypatch):
    config = _config(256)
    runner = Mock(config=config)
    factory = Mock(return_value=runner)
    resolve = Mock(return_value=PointwiseOverride(factory, config))
    monkeypatch.setattr(pd, "get_pointwise_override", resolve)
    pointwise = pd.pointwise_dynamic(_scalar, promotion_methods=[(0, "DEFAULT")])

    assert pointwise(123, out0=456) is runner.return_value
    runner.assert_called_once_with(123, out0=456)
    assert pointwise.instantiate(2) is runner.instantiate.return_value
    runner.instantiate.assert_called_once_with(2)
    schema, scalar, runner_config = factory.call_args.args
    assert schema is pointwise.fx
    assert scalar is _scalar
    assert runner_config == config and runner_config is not config
    assert runner._scalar_fn_cache_key != pointwise._scalar_fn_cache_key
    resolve.assert_called_once()


def test_config_override_keeps_common_materialization(monkeypatch):
    config = _config(256)
    monkeypatch.setattr(
        pd, "get_pointwise_override", lambda *_: PointwiseOverride(config=config)
    )
    pointwise = pd.pointwise_dynamic(
        _scalar, promotion_methods=[(0, "DEFAULT")], config=_config(128)
    )
    eager = pointwise._backend_implementation
    assert eager.config == config and eager.config is not config
    assert eager._backend_implementation is None
    assert pointwise.materialize(1).max_tile_size == 128
    assert pointwise.get_kernel_info(1) is pointwise.materialize(1).kernel_info
