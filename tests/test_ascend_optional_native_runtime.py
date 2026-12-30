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

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flag_gems.runtime.backend._ascend import native_runtime


@pytest.mark.parametrize("backend", ["flagos", "npu"])
def test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu(
    monkeypatch, backend
):
    raw_stream = lambda index: index + 23
    torch_npu = SimpleNamespace(
        _C=SimpleNamespace(_npu_getCurrentRawStreamNoWait=raw_stream)
    )
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    monkeypatch.setattr(torch._C, "_get_privateuse1_backend_name", lambda: backend)
    if backend == "flagos":
        assert native_runtime.get_torch_npu() is None
        assert native_runtime.get_raw_stream_no_wait() is None
    else:
        assert native_runtime.get_torch_npu() is torch_npu
        assert native_runtime.get_raw_stream_no_wait() is raw_stream


@pytest.mark.parametrize("backend", ["flagos", "npu"])
def test_ascend_registry_loads_native_only_exports_on_the_native_runtime(
    monkeypatch, backend
):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch._C, "_get_privateuse1_backend_name", lambda: backend)
    loaded = set()

    def import_operator_module(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 2 and fromlist == ("native_runtime",):
            return SimpleNamespace(native_runtime=native_runtime)
        assert level == 1
        loaded.add(name)
        if name == "_wide_pointwise":
            return SimpleNamespace(apply=lambda: None)
        return SimpleNamespace(**dict.fromkeys(fromlist, object()))

    initializer = Path(native_runtime.__file__).with_name("ops") / "__init__.py"
    scope = {"__builtins__": {**vars(builtins), "__import__": import_operator_module}}
    exec(compile(initializer.read_text(), str(initializer), "exec"), scope)

    assert "new_ones" in loaded and "new_ones" in scope["__all__"]
    native_modules = {"matmul_int8", "rrelu_with_noise"}
    assert "matmul_int8" not in scope["__all__"]
    native_exports = {"rrelu_with_noise", "rrelu_with_noise_"}
    assert loaded & native_modules == (native_modules if backend == "npu" else set())
    assert set(scope["__all__"]) & native_exports == (
        native_exports if backend == "npu" else set()
    )
