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

"""Compatibility shims for the FlagTree / CANN compiler boundary."""

import inspect
import logging
import os
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# MLIR bytecode version both sides of the boundary can read.  v5 introduced
# per-dialect versioned properties that require the reader to share the
# writer's exact dialect schema, so the python writer and the bishengir-opt
# built with LLVM 19.1.7 only agree on v4.
_COMPAT_BYTECODE_VERSION = "4"
_BYTECODE_VERSION_FLAG = "--emit-bytecode-version"
# Parameter list of triton.backends.ascend.compiler.linalg_to_bc_by_triton_mlir_opt.
# The replacement below carries a copy of its body, so a different signature
# means the installed FlagTree changed and must not be shimmed blindly.
_EMITTER_PARAMS = ("linalg", "metadata", "opt")


def pin_mlir_bytecode_version():
    """Keep FlagTree's MLIR bytecode readable by the installed bishengir-opt.

    FlagTree's triton-mlir-opt emits MLIR 22 bytecode v6 by default, while the
    bishengir-opt shipped with CANN 9.1/9.2.1 (LLVM 19.1.7) cannot deserialize
    some v6 modules and rejects them with "attempting to parse a byte at the
    end of the bytecode" (FlagGems#11874).  The kernels that hit that reader
    stage include mm with dot hints, the generic foreach executor and
    convolution.  Ask triton-mlir-opt for v4 instead, which both the writer
    and that reader accept; the emitted kernels are otherwise identical.

    Returns True when the emitter was patched.
    """
    try:
        from triton.backends.ascend import compiler as ascend_compiler
    except (ImportError, AttributeError):
        return False

    emitter = getattr(ascend_compiler, "linalg_to_bc_by_triton_mlir_opt", None)
    get_opt_path = getattr(ascend_compiler, "_get_triton_mlir_opt_path", None)
    if emitter is None or get_opt_path is None:
        return False
    if getattr(emitter, "_flag_gems_pinned_bytecode", False):
        return False  # Already patched by an earlier call.
    try:
        if tuple(inspect.signature(emitter).parameters) != _EMITTER_PARAMS:
            return False
        if _BYTECODE_VERSION_FLAG in inspect.getsource(emitter):
            return False  # This FlagTree already pins the writer itself.
    except (OSError, TypeError, ValueError):
        return False

    try:
        help_run = subprocess.run(
            [get_opt_path(), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:  # noqa: BLE001
        return False
    help_output = f"{help_run.stdout}\n{help_run.stderr}"
    if _BYTECODE_VERSION_FLAG not in help_output:
        return False  # Toolchain predates the flag; nothing to pin with.

    def linalg_to_bc_with_pinned_version(linalg, metadata, opt):
        with tempfile.TemporaryDirectory() as tmpdir:
            ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
            bc_path = os.path.join(tmpdir, "kernel.mlirbc")
            Path(ttadapter_path).write_text(linalg)
            subprocess.run(
                [
                    ascend_compiler._get_triton_mlir_opt_path(),
                    ttadapter_path,
                    "--emit-bytecode",
                    f"{_BYTECODE_VERSION_FLAG}={_COMPAT_BYTECODE_VERSION}",
                    "-o",
                    bc_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with open(bc_path, "rb") as stream:
                bc_data = stream.read()

        if getattr(opt, "debug", False):
            get_dump_manager = getattr(ascend_compiler, "get_dump_manager", None)
            if get_dump_manager is not None:
                get_dump_manager(metadata["hash"]).put(
                    bc_data, "kernel.mlirbc", binary=True
                )
        return bc_data

    linalg_to_bc_with_pinned_version._flag_gems_pinned_bytecode = True
    ascend_compiler.linalg_to_bc_by_triton_mlir_opt = linalg_to_bc_with_pinned_version
    logger.debug(
        "pinned FlagTree MLIR bytecode writer to version %s for bishengir-opt",
        _COMPAT_BYTECODE_VERSION,
    )
    return True
