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

"""Shared preload state for both public and vendor imports of gfx938 FP8 GEMM."""

from functools import lru_cache

import torch
import triton

operators = None
_fallback_library = None


def register_fallback(fn):
    # Vendor imports and fully qualified imports share this registration.
    global _fallback_library
    if _fallback_library is None and hasattr(
        torch.ops.flag_gems, "_hygon_fp8_fallback"
    ):
        lib = torch.library.Library("flag_gems", "IMPL", "CUDA")
        lib.impl("_hygon_fp8_fallback", fn)
        _fallback_library = lib


def _extension():
    # Older and non-HCU builds may provide c_operators without this adapter.
    from flag_gems import config

    if not config.use_c_extension:
        return None
    return getattr(config.c_operators, "_hygon_fp8_host", None)


_WHEEL_ERROR = (
    "HCU FP8 C++ requires matching flag-gems and flag-gems-cpp-hcu wheels. "
    "Install both from the same build and set USE_C_EXTENSION=1 before import."
)


def _verify_files(dist, paths):
    # Editable installs and source trees can shadow a valid distribution.
    # Check RECORD digests as well as paths, since a copied .so can replace
    # an installed file without changing its name.
    import base64
    import hashlib
    from pathlib import Path

    if not dist.read_text("WHEEL"):
        raise RuntimeError(f"{_WHEEL_ERROR} Missing WHEEL metadata for {dist.name}.")
    root = Path(dist.locate_file("")).resolve()
    records = {str(f): f.hash for f in dist.files or ()}
    for path in paths:
        path = Path(path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise RuntimeError(f"{_WHEEL_ERROR} Unexpected file path {path}.")
        digest = records.get(path.relative_to(root).as_posix())
        if digest is None:
            raise RuntimeError(
                f"{_WHEEL_ERROR} {path} is missing from {dist.name} RECORD."
            )
        hasher = hashlib.new(digest.mode)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        actual = base64.urlsafe_b64encode(hasher.digest()).rstrip(b"=").decode()
        if actual != digest.value:
            raise RuntimeError(
                f"{_WHEEL_ERROR} {path} differs from {dist.name} RECORD."
            )


@lru_cache(maxsize=1)
def _check_wheels(library):
    """Validate once, including direct native calls before worker preload."""
    from importlib import metadata
    from pathlib import Path

    import flag_gems
    from flag_gems import config

    if not config.use_c_extension:
        raise RuntimeError(_WHEEL_ERROR)
    try:
        python = metadata.distribution("flag-gems")
        native = metadata.distribution("flag-gems-cpp-hcu")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(_WHEEL_ERROR) from exc
    if not python.version or python.version != native.version:
        raise RuntimeError(
            f"{_WHEEL_ERROR} Found {python.version} and {native.version}."
        )
    backend = Path(__file__).parent
    _verify_files(
        python, [flag_gems.__file__, __file__, backend / "ops/mm_w8a8_fp8.py"]
    )
    kernels = Path(library).parent / "triton_src/hygon_fp8_kernels.py"
    _verify_files(native, [config.c_operators.__file__, library, kernels])


def hooks_active():
    knobs = triton.knobs
    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    chain = getattr(knobs, "HookChain", None)
    return (enter is not None and (type(enter) is not chain or enter.calls)) or (
        leave is not None and (type(leave) is not chain or leave.calls)
    )
