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

"""Coverage for the Ascend MLIR bytecode compatibility shim.

``_ascend/toolchain_compat.py`` pins the bytecode version FlagTree's
``triton-mlir-opt`` writes to one the installed ``bishengir-opt`` can read
(FlagGems#11874).  The cases here drive the gate with stand-in emitters and a
fake ``triton-mlir-opt``: pinning must happen only when the installed emitter
lacks the flag and the tool understands it, the pinned emitter must really ask
for ``--emit-bytecode-version=4``, and a second call must be a no-op.

The module import is deferred into a fixture for the same reason as
``test_tensorview_ascend.py``: ``flag_gems.runtime.backend`` puts the vendor
directory on the import path while loading, so reaching ``_ascend`` at module
scope would turn a skip on another vendor into a collection error.
"""

import importlib
import types

import pytest

from flag_gems.runtime import device as runtime_device

_MODULE = "flag_gems.runtime.backend._ascend.toolchain_compat"


@pytest.fixture(scope="module")
def tc():
    if runtime_device.vendor_name != "ascend":
        pytest.skip("Ascend backend required")
    return importlib.import_module(_MODULE)


@pytest.fixture
def ascend_compiler(monkeypatch):
    """The real Triton compiler module, with a stable fake tool path."""
    compiler = importlib.import_module("triton.backends.ascend.compiler")
    monkeypatch.setattr(
        compiler, "_get_triton_mlir_opt_path", lambda: "/fake/triton-mlir-opt"
    )
    return compiler


def _legacy_emitter(linalg, metadata, opt):
    """Stand-in for a FlagTree emitter that writes the default version."""
    return b"unpatched"


def _pinned_emitter(linalg, metadata, opt):
    """Its source carries --emit-bytecode-version, as a fixed FlagTree does."""
    return b"pinned"


def _renamed_emitter(linalg, metadata, opt, extra):
    """A different signature: the shim must not replace a changed emitter."""
    return b"renamed"


class _FakeRun:
    """Records subprocess calls and fakes triton-mlir-opt's two invocations."""

    def __init__(self, help_text):
        self.calls = []
        self.help_text = help_text

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        if "--help" in cmd:
            return types.SimpleNamespace(stdout=self.help_text, stderr="")
        out_path = cmd[cmd.index("-o") + 1]
        with open(out_path, "wb") as stream:
            stream.write(b"BC!")
        return types.SimpleNamespace(stdout="", stderr="")


def test_emitter_that_already_pins_is_left_alone(tc, ascend_compiler, monkeypatch):
    monkeypatch.setattr(
        ascend_compiler, "linalg_to_bc_by_triton_mlir_opt", _pinned_emitter
    )
    fake = _FakeRun("--emit-bytecode-version")
    monkeypatch.setattr(tc.subprocess, "run", fake)

    assert tc.pin_mlir_bytecode_version() is False
    assert ascend_compiler.linalg_to_bc_by_triton_mlir_opt is _pinned_emitter
    assert fake.calls == []


def test_changed_emitter_signature_is_left_alone(tc, ascend_compiler, monkeypatch):
    monkeypatch.setattr(
        ascend_compiler, "linalg_to_bc_by_triton_mlir_opt", _renamed_emitter
    )
    fake = _FakeRun("--emit-bytecode-version")
    monkeypatch.setattr(tc.subprocess, "run", fake)

    assert tc.pin_mlir_bytecode_version() is False
    assert ascend_compiler.linalg_to_bc_by_triton_mlir_opt is _renamed_emitter
    assert fake.calls == []


def test_tool_without_version_flag_is_not_shimmed(tc, ascend_compiler, monkeypatch):
    monkeypatch.setattr(
        ascend_compiler, "linalg_to_bc_by_triton_mlir_opt", _legacy_emitter
    )
    fake = _FakeRun("--emit-bytecode")
    monkeypatch.setattr(tc.subprocess, "run", fake)

    assert tc.pin_mlir_bytecode_version() is False
    assert ascend_compiler.linalg_to_bc_by_triton_mlir_opt is _legacy_emitter
    assert fake.calls == [["/fake/triton-mlir-opt", "--help"]]


def test_pin_emits_compat_bytecode_version(tc, ascend_compiler, monkeypatch):
    monkeypatch.setattr(
        ascend_compiler, "linalg_to_bc_by_triton_mlir_opt", _legacy_emitter
    )
    fake = _FakeRun("--emit-bytecode --emit-bytecode-version")
    monkeypatch.setattr(tc.subprocess, "run", fake)

    assert tc.pin_mlir_bytecode_version() is True
    emit = ascend_compiler.linalg_to_bc_by_triton_mlir_opt
    assert emit is not _legacy_emitter
    assert getattr(emit, "_flag_gems_pinned_bytecode", False) is True
    assert tc.pin_mlir_bytecode_version() is False

    data = emit("module {}", {"hash": "h"}, types.SimpleNamespace(debug=False))
    assert data == b"BC!"
    emit_cmd = fake.calls[-1]
    assert "--emit-bytecode" in emit_cmd
    assert "--emit-bytecode-version=4" in emit_cmd


def test_pin_dumps_bytecode_when_debug_enabled(tc, ascend_compiler, monkeypatch):
    monkeypatch.setattr(
        ascend_compiler, "linalg_to_bc_by_triton_mlir_opt", _legacy_emitter
    )
    dumped = []

    class _DumpManager:
        def put(self, data, name, binary=False):
            dumped.append((data, name, binary))

    monkeypatch.setattr(
        ascend_compiler, "get_dump_manager", lambda _hash: _DumpManager()
    )
    fake = _FakeRun("--emit-bytecode --emit-bytecode-version")
    monkeypatch.setattr(tc.subprocess, "run", fake)

    assert tc.pin_mlir_bytecode_version() is True
    emit = ascend_compiler.linalg_to_bc_by_triton_mlir_opt
    data = emit("module {}", {"hash": "h"}, types.SimpleNamespace(debug=True))
    assert data == b"BC!"
    assert dumped == [(b"BC!", "kernel.mlirbc", True)]
