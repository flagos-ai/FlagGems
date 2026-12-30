# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep the foreach copy storage dependencies in Dynamo and AOTAutograd caches."""

from collections import Counter
from functools import partial
from threading import Lock

import torch

from .functionalization import _storage_address, foreach_copy_functionalize

_compile_library = None
_compile_rule_lock = Lock()


def _storage_layout(tensors):
    first_indices = {}
    groups = tuple(
        first_indices.setdefault(_storage_address(tensor), index)
        for index, tensor in enumerate(tensors)
    )
    counts = Counter(groups)
    offsets = tuple(
        int(tensor.storage_offset()) if counts[group] > 1 else -1
        for tensor, group in zip(tensors, groups)
    )
    return groups, offsets


def _distinct_storage(tensors):
    return len(set(map(_storage_address, tensors))) == len(tensors)


def _source_name(source):
    name = source.name
    return name() if callable(name) else name


def _guard_storage_layout(builder, guard, *, sources, expected):
    names = [_source_name(source) for source in sources]
    refs = [builder.arg_ref(name) for name in names]
    args = "(" + ", ".join(refs) + ",)"
    if len(set(expected[0])) == len(sources):
        code = "_distinct_storage(" + args + ")"
        closure = {"_distinct_storage": _distinct_storage}
    else:
        code = "_storage_layout(" + args + ") == _expected_layout"
        closure = {"_storage_layout": _storage_layout, "_expected_layout": expected}
    builder.add_python_lambda_leaf_guard_to_root(
        [code], ["foreach_copy_ storage aliases: " + ", ".join(names)], closure
    )


def _redispatch_foreach_copy(self, src, storage_layout, non_blocking=False):
    return torch.ops.aten._foreach_copy_.default(self, src, non_blocking)


def _functionalize_tagged_copy(self, src, storage_layout, non_blocking=False):
    return foreach_copy_functionalize(self, src, non_blocking)


def install_foreach_copy_compile_rule():
    """Install the trace rule when the foreach Functionalize dispatch is enabled."""
    global _compile_library

    with _compile_rule_lock:
        if _compile_library is not None:
            return

        try:
            from torch._dynamo import variables as dynamo_variables
            from torch._dynamo.guards import GuardBuilder, install_guard
            from torch._dynamo.variables import BuiltinVariable, ConstantVariable
            from torch._dynamo.variables.torch import TorchInGraphFunctionVariable
        except ImportError:
            return
        get_handlers = getattr(TorchInGraphFunctionVariable, "_get_handlers", None)
        if get_handlers is None or not hasattr(
            GuardBuilder, "add_python_lambda_leaf_guard_to_root"
        ):
            return

        # Recent Dynamo versions expose a dedicated list constructor and
        # reject list in BuiltinVariable. Older versions use BuiltinVariable.
        list_builtin = getattr(dynamo_variables, "ListBuiltinVariable", BuiltinVariable)

        targets = (
            torch._foreach_copy_,
            torch.ops.aten._foreach_copy_,
            torch.ops.aten._foreach_copy_.default,
        )
        handlers = get_handlers()
        if any(target in handlers for target in targets):
            return

        library = torch.library.Library("flag_gems", "FRAGMENT")
        library.define(
            "_foreach_copy_with_storage_layout_(Tensor(a!)[] self, Tensor[] src, "
            "int[] storage_layout, bool non_blocking=False) -> ()"
        )
        library.impl(
            "_foreach_copy_with_storage_layout_",
            _redispatch_foreach_copy,
            "CompositeImplicitAutograd",
        )
        library.impl(
            "_foreach_copy_with_storage_layout_",
            _functionalize_tagged_copy,
            "Functionalize",
        )
        tagged = torch.ops.flag_gems._foreach_copy_with_storage_layout_.default

        def trace_foreach_copy(variable, tx, /, *args, **kwargs):
            from flag_gems import current_work_registrar

            if (
                current_work_registrar is None
                or "_foreach_copy_" not in current_work_registrar.get_all_keys()
            ):
                return None

            dsts = args[0] if args else kwargs.get("self")
            srcs = args[1] if len(args) > 1 else kwargs.get("src")
            non_blocking = args[2] if len(args) > 2 else kwargs.get("non_blocking")
            if not getattr(dsts, "items", None) or not getattr(srcs, "items", None):
                return None

            examples = []
            sources = {}
            derived_storages = set()
            for value in (*dsts.items, *srcs.items):
                proxy = value.as_proxy()
                fake = (
                    proxy.node.meta.get("example_value")
                    if isinstance(proxy, torch.fx.Proxy)
                    else None
                )
                if not isinstance(fake, torch.Tensor) or fake.layout != torch.strided:
                    return None
                examples.append(fake)
                if value.source is None:
                    derived_storages.add(_storage_address(fake))
                else:
                    sources[_source_name(value.source)] = (value.source, fake)

            if derived_storages:
                for argument in tx.output.tracked_fakes:
                    fake = argument.fake
                    if (
                        argument.source is not None
                        and isinstance(fake, torch.Tensor)
                        and fake.layout == torch.strided
                        and _storage_address(fake) in derived_storages
                    ):
                        sources[_source_name(argument.source)] = (argument.source, fake)

            if len(sources) > 1:
                guard_sources, fake_inputs = zip(*sources.values())
                build = partial(
                    _guard_storage_layout,
                    sources=guard_sources,
                    expected=_storage_layout(fake_inputs),
                )
                install_guard(guard_sources[0].make_guard(build))

            # Dynamo guards trigger a new trace on alias changes. Include the
            # layout in the FX call so AOTAutograd also gets a distinct cache key.
            groups, offsets = _storage_layout(examples)
            call_args = [dsts, srcs, ConstantVariable.create((*groups, *offsets))]
            if non_blocking is not None:
                call_args.append(non_blocking)
            result = TorchInGraphFunctionVariable(tagged).call_function(
                tx, call_args, {}
            )
            if variable.value is torch._foreach_copy_:
                # The Python binding returns a new list containing the original
                # destination tensors; the underlying mutable ATen schema
                # returns None. Keep that distinction after emitting the FX op.
                return list_builtin(list).call_function(tx, [dsts], {})
            return result

        for target in targets:
            handlers[target] = trace_foreach_copy
        _compile_library = library
