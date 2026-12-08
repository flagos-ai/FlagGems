# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Dynamo tracing for an explicit aten.is_same_size.default call."""

from contextlib import contextmanager
from threading import RLock

import torch

_lock = RLock()
_scopes = []
_rule_active = False


def _same_shape(self, other):
    # Dynamo guards this flag so a cached trace respects a scope change.
    if not _rule_active:
        return torch.ops.aten.is_same_size.default(self, other)
    # Guard the symbolic equality and return the ATen schema's Python bool.
    if self.shape == other.shape:
        return True
    return False


def _handle_is_same_size(_variable, tx, /, *args, **kwargs):
    from torch._dynamo.variables import UserFunctionVariable

    return UserFunctionVariable(_same_shape).call_function(tx, list(args), kwargs)


def _get_dynamo_handlers():
    try:
        from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

        return TorchInGraphFunctionVariable._get_handlers()
    except (ImportError, AttributeError):
        return None


def _update_rule(handlers, target):
    global _rule_active
    # use_gems registers process-wide. The most recent live scope determines
    # whether our trace rule is visible, including an inner exclusion.
    if _scopes and _scopes[-1][1]:
        handlers.setdefault(target, _handle_is_same_size)
    elif handlers.get(target) is _handle_is_same_size:
        del handlers[target]
    _rule_active = handlers.get(target) is _handle_is_same_size


@contextmanager
def _scope_is_same_size_rule(enabled):
    """Set the process-wide rule for a serialized or same-thread nested scope."""
    with _lock:
        handlers = _get_dynamo_handlers() if enabled or _scopes else None
        if handlers is not None:
            target = torch.ops.aten.is_same_size.default
            scope = (object(), enabled)
            _scopes.append(scope)
            _update_rule(handlers, target)
    try:
        yield
    finally:
        if handlers is not None:
            with _lock:
                _scopes.remove(scope)
                _update_rule(handlers, target)
