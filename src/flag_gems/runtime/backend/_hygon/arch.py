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

"""Architecture capability helpers for the Hygon backend."""

from __future__ import annotations

import torch
import triton

# Hygon BW-series architectures sharing the 16x16x16 MMAC + ldmatrix ISA.
HYGON_MMAC_ARCHS = ("gfx936", "gfx938")

# Architectures verified for hand-written GCN inline-assembly ring kernels.
HYGON_INLINE_ASM_ARCHS = ("gfx936",)


def _normalize_arch(arch: object) -> str:
    if not arch:
        return ""
    return str(arch).strip().split(":", 1)[0]


def _get_triton_target():
    try:
        return triton.runtime.driver.active.get_current_target()
    except Exception:
        return None


def get_hygon_arch(device=None, torch_device_object=None) -> str:
    """Return the normalized Hygon GPU architecture string (e.g. 'gfx936', 'gfx938').

    Prefers the active Triton target arch because PrivateUse1/Torch-FL builds
    may not expose ``torch.cuda.get_device_properties`` or may populate a
    placeholder ``gcnArchName``. Falls back to device properties when the
    Triton target does not report a ``gfx*`` architecture.
    """
    target = _get_triton_target()
    if target is not None:
        arch = _normalize_arch(getattr(target, "arch", ""))
        if arch.startswith("gfx"):
            return arch

    dev_obj = torch_device_object if torch_device_object is not None else torch.cuda
    try:
        dev_arg = 0 if device is None else device
        props = dev_obj.get_device_properties(dev_arg)
        arch = _normalize_arch(getattr(props, "gcnArchName", ""))
        if arch.startswith("gfx"):
            return arch
    except Exception:
        pass

    return ""


def is_hygon_mmac_arch(device=None) -> bool:
    """Return True if the active Hygon target supports the BW MMAC/ldmatrix ISA."""
    return get_hygon_arch(device=device) in HYGON_MMAC_ARCHS


def supports_hygon_inline_asm(device=None) -> bool:
    """Return True if raw GCN inline-asm ring kernels are safe on this target.

    Hand-written ``tl.inline_asm_elementwise`` ring/regular kernels pin
    gfx936-specific VGPR/SGPR clobber lists and require the native ROCm HIP
    compiler path; FlagTree's ``hcu`` compiler backend exhausts registers on
    those inline-asm blocks.
    """
    if device is not None and getattr(device, "type", None) not in (None, "cuda"):
        return False
    target = _get_triton_target()
    if target is not None and getattr(target, "backend", None) == "hcu":
        return False
    return get_hygon_arch(device=device) in HYGON_INLINE_ASM_ARCHS
