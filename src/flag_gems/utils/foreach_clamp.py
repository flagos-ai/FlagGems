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

"""Mutation and direct-call autograd for in-place foreach clamp_max ScalarList."""

import torch


class _ClampInplace(torch.autograd.Function):
    """Supply the missing autograd edge for a direct, unregistered call."""

    @staticmethod
    def forward(ctx, tensor, scalar, original, launch):
        ctx.save_for_backward(original)
        ctx.scalar = scalar
        launch([tensor], [scalar])
        ctx.mark_dirty(tensor)
        return tensor

    @staticmethod
    def backward(ctx, grad):
        from flag_gems import le_scalar, where_scalar_other

        (original,) = ctx.saved_tensors
        return (
            where_scalar_other(le_scalar(original, ctx.scalar), grad, 0.0),
            None,
            None,
            None,
        )


def _validate_inplace(tensors):
    grad_enabled = torch.is_grad_enabled()
    needs_grad = False
    for t in tensors:
        if t.is_neg():
            raise RuntimeError(
                "mutable TensorLists with negation inputs are unsupported"
            )
        if t.is_inference():
            # Thread-local mode query, with no tensor arguments or device work.
            enabled = torch.is_inference_mode_enabled()  # allow-torch-compute: TLS
            if not enabled:
                raise RuntimeError(
                    "Inplace update to inference tensor outside InferenceMode"
                )
        if not grad_enabled or not t.requires_grad:
            continue
        needs_grad = True
        base = t._base
        if base is not None:
            meta = torch._C._autograd._get_creation_meta(t)
            if meta != torch._C._autograd.CreationMeta.DEFAULT:
                raise RuntimeError(
                    f"view created in {meta.name} cannot be modified inplace"
                )
            if base.is_leaf and base.requires_grad:
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation."
                )
        if t.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
    return needs_grad


def clamp_max_inplace(tensors, scalars, launch):
    """Run a backend writer that leaves version accounting to the caller."""
    # Registered calls already run below ATen's autograd wrapper. Direct
    # calls need a history edge per distinct differentiable tensor.
    if _validate_inplace(
        tensors
    ) and not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.AutogradOther
    ):
        # ATen saves each original before any writes. If the same tensor
        # occurs repeatedly, its final history edge uses the last bound.
        # Keep distinct views separate even when they share storage.
        last = {id(t): i for i, t in enumerate(tensors)}
        originals = {
            key: tensors[i].detach().clone()
            for key, i in last.items()
            if tensors[i].requires_grad
        }
        for i, (t, s) in enumerate(zip(tensors, scalars)):
            if t.requires_grad and last[id(t)] == i:
                _ClampInplace.apply(t, s, originals[id(t)], launch)
            else:
                launch([t], [s])
                torch.autograd.graph.increment_version(t)
    else:
        launch(tensors, scalars)
        torch.autograd.graph.increment_version(tensors)
    return None
