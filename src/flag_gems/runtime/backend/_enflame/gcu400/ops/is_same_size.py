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

import logging

import torch

from flag_gems import runtime  # noqa: F401

logger = logging.getLogger(__name__)


def is_same_size(self: torch.Tensor, other: torch.Tensor) -> bool:
    """Implements ``aten::is_same_size(Tensor self, Tensor other) -> bool``.

    Returns whether the two tensors have identical shapes. ``is_same_size`` is
    a metadata-only operator: the answer is fully determined by the sizes of
    both operands, which the host already knows, and it never depends on
    tensor data. ATen's reference implementation likewise compares sizes on
    the host, so evaluating the comparison here returns the identical answer
    while skipping the staging of the shape vectors to the device, the
    reduction kernel launch, and the device-to-host sync of the flag --
    roughly 100us of round-trip overhead per call on GCU.

    Legacy nested tensors have no ``shape`` (their ``NestedTensorImpl`` rejects
    size queries), so their per-component sizes metadata is compared instead,
    matching the native ``NestedTensorCPU`` kernel.
    """
    # The gcu400-specific module is imported by the short name `gcu400.ops.*`, and accuracy_utils.gems_log_prefix
    # derives the common prefix "GEMS" from it; log text must match that derivation or engineering cases fail.
    logger.debug("GEMS_ENFLAME_GCU400 IS_SAME_SIZE")

    if self.is_nested or other.is_nested:
        if not (self.is_nested and other.is_nested):
            if self.is_nested:
                raise RuntimeError(
                    "Expected both self and other to be nested tensors. "
                    "Self is nested. While Other is not nested."
                )
            raise RuntimeError(
                "Expected both self and other to be nested tensors. "
                "Self is not nested. While Other is nested."
            )
        return (
            self._nested_tensor_size().tolist() == other._nested_tensor_size().tolist()
        )

    if not self.ndim:
        return not other.ndim

    # torch.Size is a tuple subclass, so this is a plain elementwise sizes
    # comparison -- exactly the check ATen performs.
    return self.shape == other.shape


# torch_gcu lacks the NestedTensorgcu kernel for aten::is_same_size that autograd's _make_grads calls.
if runtime.device.vendor_name == "enflame":
    _IS_SAME_SIZE_NESTED_LIB = torch.library.Library("aten", "IMPL")
    _IS_SAME_SIZE_NESTED_LIB.impl(
        "is_same_size",
        is_same_size,
        "NestedTensorPrivateUse1",
        allow_override=True,
    )
