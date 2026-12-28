# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing permissions
# and limitations under the License.
#
# Kunlunxin-only regression tests for the vendor override of sparse_resize_.
# Kept in a dedicated vendor-scoped file so changes here do not cause other
# backends' changed-file selection to re-run the shared
# tests/test_sparse_resize_.py.

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _make_sparse_coo(shape, dtype, density=0.4):
    """Build a coalesced sparse COO tensor on the device."""
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.rand(shape, device=flag_gems.device) < density
    return (x * mask).to_sparse().coalesce()


def _assert_same_sparse(res, ref, dtype):
    """Compare shape/layout/nnz/content of two sparse COO tensors."""
    assert res.shape == ref.shape
    assert res.layout == ref.layout
    assert res._nnz() == ref._nnz()
    assert res.is_coalesced() == ref.is_coalesced()
    utils.gems_assert_equal(res._indices(), ref._indices())
    utils.gems_assert_equal(res._values(), ref._values())


@pytest.mark.sparse_resize_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin-only native resize_as_sparse_ metadata fast path",
)
@pytest.mark.parametrize("coalesced", [False, True])
def test_sparse_resize__registered_dispatch(coalesced):
    """The registered Sparse dispatch entry must not re-enter resize_as_sparse_."""
    dtype = torch.float32
    if coalesced:
        inp = _make_sparse_coo((4, 5), dtype)
    else:
        indices = torch.tensor([[0, 0, 1], [1, 1, 2]], device=flag_gems.device)
        values = torch.randn(3, dtype=dtype, device=flag_gems.device)
        inp = torch.sparse_coo_tensor(indices, values, (4, 5))
    indices_ptr = inp._indices().data_ptr()
    values_ptr = inp._values().data_ptr()
    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.sparse_resize_((6, 7), 2, 0)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        # Scoped library registration is the CI-compliant equivalent of
        # use_gems() (banned in test files): it registers the same sparse pair
        # on the Sparse dispatch key and drives the public aten entry point.
        flag_gems.only_enable(lib=lib, include=["sparse_resize_", "resize_as_sparse_"])
        res_out = torch.ops.aten.sparse_resize_.default(inp, (6, 7), 2, 0)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert res_out is inp
    _assert_same_sparse(res_out, ref_out, dtype)
    assert res_out._indices().data_ptr() == indices_ptr
    assert res_out._values().data_ptr() == values_ptr


@pytest.mark.sparse_resize_
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin-only native resize_as_sparse_ metadata fast path",
)
def test_sparse_resize__template_cache_repeated_shapes_and_splits():
    from importlib import import_module
    from unittest.mock import patch

    backend = import_module(flag_gems.sparse_resize_.__module__)
    """Repeated resizes with varied targets, dtypes and splits reuse templates."""
    grow_a = torch.randn(4, 5, dtype=torch.float32, device=flag_gems.device).to_sparse()
    grow_b = torch.randn(4, 5, dtype=torch.float32, device=flag_gems.device).to_sparse()
    grow_f16 = torch.randn(
        4, 5, dtype=torch.float16, device=flag_gems.device
    ).to_sparse()
    grow_chain = torch.randn(
        4, 5, dtype=torch.float32, device=flag_gems.device
    ).to_sparse()
    empty_s1 = torch.sparse_coo_tensor(
        size=(2, 3), dtype=torch.float32, device=flag_gems.device
    )
    empty_s2 = torch.sparse_coo_tensor(
        size=(2, 3), dtype=torch.float32, device=flag_gems.device
    )
    hybrid_dense = torch.randn(
        4, 5, 6, dtype=torch.float32, device=flag_gems.device
    ).to_sparse(1)

    before = {
        "a": (grow_a._indices().data_ptr(), grow_a._values().data_ptr()),
        "b": (grow_b._indices().data_ptr(), grow_b._values().data_ptr()),
        "f16": (grow_f16._indices().data_ptr(), grow_f16._values().data_ptr()),
        "chain": (grow_chain._indices().data_ptr(), grow_chain._values().data_ptr()),
    }
    hybrid_keep = hybrid_dense._values().numel()

    ref_a = utils.to_reference(grow_a.clone()).sparse_resize_((6, 7), 2, 0)
    ref_b = utils.to_reference(grow_b.clone()).sparse_resize_((6, 7), 2, 0)
    ref_f16 = utils.to_reference(grow_f16.clone()).sparse_resize_((6, 7), 2, 0)
    ref_chain = utils.to_reference(grow_chain.clone())
    ref_chain = ref_chain.sparse_resize_((6, 7), 2, 0).sparse_resize_((8, 9), 2, 0)
    ref_empty_s1 = utils.to_reference(empty_s1.clone()).sparse_resize_((4, 5, 6), 1, 2)
    ref_empty_s2 = utils.to_reference(empty_s2.clone()).sparse_resize_((4, 5, 6), 2, 1)
    ref_hybrid = utils.to_reference(hybrid_dense.clone()).sparse_resize_(
        (4, 7, 6), 1, 2
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["sparse_resize_", "resize_as_sparse_"])
        res_a = torch.ops.aten.sparse_resize_.default(grow_a, (6, 7), 2, 0)
        res_b = torch.ops.aten.sparse_resize_.default(grow_b, (6, 7), 2, 0)
        res_f16 = torch.ops.aten.sparse_resize_.default(grow_f16, (6, 7), 2, 0)
        res_chain = torch.ops.aten.sparse_resize_.default(grow_chain, (6, 7), 2, 0)
        res_chain = torch.ops.aten.sparse_resize_.default(res_chain, (8, 9), 2, 0)
        res_empty_s1 = torch.ops.aten.sparse_resize_.default(empty_s1, (4, 5, 6), 1, 2)
        res_empty_s2 = torch.ops.aten.sparse_resize_.default(empty_s2, (4, 5, 6), 2, 1)
        with patch.object(
            backend, "_generic_sparse_resize_", wraps=backend._generic_sparse_resize_
        ) as generic:
            res_hybrid = torch.ops.aten.sparse_resize_.default(
                hybrid_dense, (4, 7, 6), 1, 2
            )
            generic.assert_called_once()
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    _assert_same_sparse(res_a, ref_a, torch.float32)
    _assert_same_sparse(res_b, ref_b, torch.float32)
    _assert_same_sparse(res_f16, ref_f16, torch.float16)
    _assert_same_sparse(res_chain, ref_chain, torch.float32)
    assert res_a is grow_a
    assert res_b is grow_b
    assert res_f16 is grow_f16
    assert res_chain is grow_chain
    for name, inp in (
        ("a", grow_a),
        ("b", grow_b),
        ("f16", grow_f16),
        ("chain", grow_chain),
    ):
        assert inp._indices().data_ptr() == before[name][0]
        assert inp._values().data_ptr() == before[name][1]

    for res_out, ref_out in (
        (res_empty_s1, ref_empty_s1),
        (res_empty_s2, ref_empty_s2),
    ):
        assert res_out.shape == ref_out.shape
        assert (res_out.sparse_dim(), res_out.dense_dim()) == (
            ref_out.sparse_dim(),
            ref_out.dense_dim(),
        )
        assert res_out._nnz() == ref_out._nnz() == 0
        assert res_out.is_coalesced() == ref_out.is_coalesced()
        assert res_out._values().shape == ref_out._values().shape
        assert res_out._indices().shape == ref_out._indices().shape

    assert res_hybrid is hybrid_dense
    assert res_hybrid.shape == ref_hybrid.shape
    assert (res_hybrid.sparse_dim(), res_hybrid.dense_dim()) == (1, 2)
    assert res_hybrid._nnz() == ref_hybrid._nnz()
    assert res_hybrid.is_coalesced() == ref_hybrid.is_coalesced()
    assert res_hybrid._values().dtype == ref_hybrid._values().dtype
    assert res_hybrid._values().shape == ref_hybrid._values().shape
    utils.gems_assert_equal(res_hybrid._indices(), ref_hybrid._indices())
    utils.gems_assert_equal(
        res_hybrid._values().reshape(-1)[:hybrid_keep],
        ref_hybrid._values().reshape(-1)[:hybrid_keep],
    )
