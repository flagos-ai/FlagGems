# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Functionalization rules for operators registered by FlagGems."""

import torch


def _untyped_storage_address(tensor):
    return tensor.untyped_storage()._cdata


_storage_address = getattr(torch._C, "_storage_address", _untyped_storage_address)


def foreach_copy_functionalize(self, src, non_blocking=False):
    """Functionalize independent lists in bulk and preserve order for aliases."""
    if not self:
        raise RuntimeError("Tensor list must have at least one tensor")
    if len(self) != len(src):
        raise RuntimeError("Tensor lists must have the same number of tensors")

    tensors = (*self, *src)
    if not non_blocking and all(
        torch._is_functional_tensor(t) and t.layout == torch.strided for t in tensors
    ):
        from torch._subclasses.functional_tensor import CppFunctionalizeAPI

        api = CppFunctionalizeAPI()
        dests, sources = api.unwrap_tensors(self), api.unwrap_tensors(src)
        dest_storage = set(map(_storage_address, dests))
        if len(dest_storage) == len(dests) and dest_storage.isdisjoint(
            map(_storage_address, sources)
        ):
            with api.redispatch_to_next():
                updates = torch.ops.aten._foreach_copy.default(dests, sources)
            for dst, update in zip(self, updates):
                api.replace(dst, update)
                api.commit_update(dst)
                api.sync(dst)
            return

    # Later sources can refer to destinations written earlier in the list.
    for dst, value in zip(self, src):
        torch.ops.aten.copy_.default(dst, value, non_blocking)
