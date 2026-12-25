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

import torch


def assert_no_overlap(destination, source, *, destination_numel=None):
    """Apply ATen's full/partial overlap check using tensor metadata only.

    Storage aliasing alone is not overlap: disjoint views are legal. Like
    ATen, a non-dense layout remains TooHard rather than being rejected.
    No tensor data is read and no device synchronization is introduced.
    destination_numel describes the contiguous footprint of an impending
    resize, so callers can reject an overlap before changing tensor metadata.
    """
    resizing = destination_numel is not None
    if destination_numel is None:
        destination_numel = destination.numel()
    if destination is source:
        overlaps = True
    elif destination_numel == 0 or source.numel() == 0:
        overlaps = False
    elif not torch._C._is_alias_of(destination, source):
        overlaps = False
    elif (
        not resizing and torch._debug_has_internal_overlap(destination) != 0
    ) or torch._debug_has_internal_overlap(source) != 0:
        # ATen get_overlap_status returns TooHard for non-dense layouts.
        overlaps = False
    else:
        dst_begin = destination.storage_offset() * destination.element_size()
        src_begin = source.storage_offset() * source.element_size()
        dst_end = dst_begin + destination_numel * destination.element_size()
        src_end = src_begin + source.numel() * source.element_size()
        overlaps = dst_begin < src_end and src_begin < dst_end
    if overlaps:
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and "
            "the written-to tensor refer to a single memory location. "
            "Please clone() the tensor before performing the operation."
        )
