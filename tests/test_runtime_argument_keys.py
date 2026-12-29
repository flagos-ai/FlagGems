# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import gc
import weakref

import torch

from flag_gems.utils.libentry import LibEntry


def _entry():
    result = object.__new__(LibEntry)
    result.divisibility = 16
    result._tensor_spec_fn = None
    return result


def test_runtime_tuple_keys_preserve_nested_abi_without_values():
    entry = _entry()
    key = lambda value: entry.key([], [value], [])
    assert key((3, (5, True))) == key((7, (9, False)))
    assert key((3, (5, True))) != key((3, (5, 1)))
    assert key((3, (2**31 - 1,))) != key((3, (2**31,)))
    assert key((3, (2**63 - 1,))) != key((3, (2**63,)))
    assert key((3, 4)) != key((3, 4, 5))
    assert key((3, 4)) != key([3, 4])


def test_tensor_tuple_keys_do_not_keep_tensor_storage_alive():
    entry = _entry()
    for specialized in (False, True):
        x = torch.empty(3)
        ref = weakref.ref(x)
        arguments = [((x,), 7)]
        key = (
            entry.key(arguments, [], [])
            if specialized
            else entry.key([], arguments, [])
        )
        cache = {key: object()}
        del arguments, x, key
        gc.collect()
        assert ref() is None
        assert len(cache) == 1


def test_tensor_tuple_keys_include_dtype_and_alignment():
    entry = _entry()
    x = torch.empty(16, dtype=torch.float32)
    y = torch.empty(16, dtype=torch.float64)
    assert entry.key([(x,)], [], []) != entry.key([(y,)], [], [])
    assert entry.key([(x,)], [], []) != entry.key([(x[1:],)], [], [])


def test_pointwise_schema_preserves_explicit_constexpr_arguments():
    import ast
    from types import SimpleNamespace

    from triton import language as tl

    from flag_gems.utils.code_utils import IndentedBuffer
    from flag_gems.utils.pointwise_dynamic import (
        CodeGenConfig,
        FunctionSchema,
        KernelGenerator,
    )

    schema = FunctionSchema(
        is_tensor=[True, False, False],
        dtypes=[None, None, tl.constexpr],
        promotion_methods=[(0, "DEFAULT")],
    )
    config = CodeGenConfig(1024, (65535, 65535, 65535), 4, False, True)
    generator = KernelGenerator(
        schema,
        SimpleNamespace(__name__="scalar_fn", __module__=__name__),
        1,
        "generated",
        config,
    )
    code = IndentedBuffer()
    generator.gen_decorators(code)
    generator.gen_signature_1d_tile(code)
    source = code.getvalue() + "    pass\n"
    ast.parse(source)
    assert "val1: tl.constexpr" in source
    assert "do_not_specialize=['val0']" in source
