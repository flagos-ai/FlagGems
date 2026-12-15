#!/usr/bin/env python3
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

from flag_gems.runtime.backend import SpecOpRegistrar
from flag_gems.runtime.backend.backend_utils import declared_exports


class _FakeEvent:
    def __init__(self, ops, declared):
        self._ops = ops
        self._declared = declared

    def is_available(self):
        return True

    def get_ops(self, vendor=None):
        return self._ops

    def get_declared_names(self):
        return self._declared


class _FakeModule:
    __all__ = ["declared_op", "*"]


def _registrar(registry, event):
    registrar = SpecOpRegistrar(registry=registry, vendor="fake")
    registrar._get_specific_events = lambda: (event,)
    return registrar


def test_backend_overrides_existing_export():
    registry = {"existing_op": "generic"}
    _registrar(registry, _FakeEvent([("existing_op", "vendor")], set())).apply()
    assert registry["existing_op"] == "vendor"


def test_backend_adds_declared_name():
    registry = {}
    event = _FakeEvent([("declared_op", "vendor")], {"declared_op"})
    _registrar(registry, event).apply()
    assert registry["declared_op"] == "vendor"


def test_backend_internal_function_is_not_exported():
    registry = {}
    event = _FakeEvent([("internal_helper", "vendor")], {"declared_op"})
    _registrar(registry, event).apply()
    assert "internal_helper" not in registry


def test_declared_exports_ignores_wildcard():
    assert declared_exports(_FakeModule, None) == {"declared_op"}
