# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Dynamo tracing for an explicit aten.is_same_size.default call."""


def _same_shape(self, other):
    return self.shape == other.shape


def install_exact_aten_is_same_size_rule() -> bool:
    """Install the process-local shape trace rule before calling torch.compile.

    Return whether a rule was installed. An existing Dynamo handler takes
    precedence.
    """
    import torch
    from torch._dynamo.variables import UserFunctionVariable
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

    target = torch.ops.aten.is_same_size.default
    handlers = TorchInGraphFunctionVariable._get_handlers()
    if target in handlers:
        return False

    def handle(_variable, tx, /, *args, **kwargs):
        return UserFunctionVariable(_same_shape).call_function(tx, list(args), kwargs)

    handlers[target] = handle
    return True
