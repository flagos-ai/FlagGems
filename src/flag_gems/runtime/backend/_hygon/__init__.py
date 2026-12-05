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

from backend_utils import VendorDescriptor  # noqa: E402

from .arch import (
    HYGON_INLINE_ASM_ARCHS,
    HYGON_MMAC_ARCHS,
    get_hygon_arch,
    is_hygon_mmac_arch,
    supports_hygon_inline_asm,
)

vendor_info = VendorDescriptor(
    vendor_name="hygon",
    device_name="cuda",
    device_query_cmd="hy-smi",
    triton_extra_name="hip",
    tle_enabled=True,
)

# Only architectures whose arch-specific ops (including inline-asm kernels)
# are verified should be mapped to gfx936.
ARCH_MAP = {"gfx936": "gfx936"}


def get_arch_key(torch_device_object, device=0):
    arch = get_hygon_arch(device=device, torch_device_object=torch_device_object)
    return arch or None


CUSTOMIZED_UNUSED_OPS = ()

__all__ = [
    "*",
    "HYGON_INLINE_ASM_ARCHS",
    "HYGON_MMAC_ARCHS",
    "get_hygon_arch",
    "is_hygon_mmac_arch",
    "supports_hygon_inline_asm",
]
