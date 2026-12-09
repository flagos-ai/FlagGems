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

from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    CAT_SHAPES = [
        [(1, 32), (8, 32)],
        [(16, 320, 15), (32, 320, 15), (64, 320, 15)],
    ]
else:
    CAT_SHAPES = [
        [(1, 32), (8, 32)],
        [(16, 128), (32, 128)],
        [(1024, 1024), (1024, 1024)],
        [(1, 1024, 256), (8, 1024, 256), (16, 1024, 256)],
        [(16, 320, 15), (32, 320, 15), (64, 320, 15)],
        [(16, 128, 64, 64), (16, 128, 64, 64), (24, 128, 64, 64), (32, 128, 64, 64)],
    ]


def gen_cat_shapes_dim(shapes):
    results = []
    for tensor_shapes in shapes:
        assert all(
            [len(s) == len(tensor_shapes[0]) for s in tensor_shapes]
        ), "All tensor rank must agree."

        assert all(
            [s[-1] == tensor_shapes[0][-1] for s in tensor_shapes]
        ), "All tensor must have same shape except cat dim."

        rank = len(tensor_shapes[0])
        results.append([tensor_shapes, 0])
        for dim in range(1, rank):
            results.append(
                [[(s[dim], *s[1:dim], s[0], *s[dim + 1 :]) for s in tensor_shapes], dim]
            )
            results.append(
                [
                    [(s[dim], *s[1:dim], s[0], *s[dim + 1 :]) for s in tensor_shapes],
                    dim - rank,
                ]
            )
    return results


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.cat
@pytest.mark.parametrize("shape, dim", gen_cat_shapes_dim(CAT_SHAPES))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
def test_cat(shape, dim, dtype):
    if dtype in utils.FLOAT_DTYPES:
        inp = [torch.randn(s, dtype=dtype, device=flag_gems.device) for s in shape]
    else:
        inp = [
            torch.randint(low=0, high=0x7FFF, size=s, dtype=dtype, device="cpu").to(
                flag_gems.device
            )
            for s in shape
        ]
    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = torch.cat(ref_inp, dim)

    res_out = flag_gems.cat(inp, dim)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.cat
@pytest.mark.parametrize(
    "shape, dim",
    [
        (((0, 3), (2, 3)), 0),
        (((0, 3), (0, 3)), 0),
        (((0,), (0,)), 0),
        (((0,), (1, 3)), -1),
        (((0,), (1, 2, 3)), -2),
        (((0,), (1, 1, 2, 3)), -3),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_cat_empty_tensor(shape, dim, dtype):
    inp = [torch.randn(s, dtype=dtype, device=flag_gems.device) for s in shape]
    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = torch.cat(ref_inp, dim)

    res_out = flag_gems.cat(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.cat_out
@pytest.mark.parametrize("dtype", [torch.float32])
def test_cat_out_matches_reference(dtype):
    a = torch.randn(3, 5, dtype=dtype, device=flag_gems.device)
    b = torch.randn(7, 5, dtype=dtype, device=flag_gems.device)
    dim = 0

    ref_a = utils.to_reference(a, True)
    ref_b = utils.to_reference(b, True)
    ref_out = torch.empty((10, 5), dtype=dtype, device=ref_a.device)
    torch.ops.aten.cat.out([ref_a, ref_b], dim, out=ref_out)

    out = torch.empty((10, 5), dtype=dtype, device=flag_gems.device)
    flag_gems.cat_out([a, b], dim, out=out)

    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.cat
def test_cat_single_input_is_a_copy():
    """`torch.cat([x])` must return a fresh tensor, not alias the input."""
    x = torch.randn((3, 4), device=flag_gems.device)
    ref_x = utils.to_reference(x, False)

    out = flag_gems.cat([x], dim=0)

    assert out.data_ptr() != x.data_ptr()
    utils.gems_assert_equal(out, ref_x)


# Batches with three or more inputs of uneven size: a batched kernel that
# selects the source tensor with an if/elif chain on program_id(1) can drop
# the third/fourth input on some compilers (seen on thead/PPU).
CAT_MULTI_TENSOR_CASES = [
    (((1, 512), (1, 512), (1, 1024)), -1),
    (((1, 512), (1, 1024), (1, 512)), -1),
    (((1, 512), (1, 512), (1, 512), (1, 1024)), -1),
    (((1, 256),) * 5, -1),
    (((1, 4, 64), (1, 4, 32), (1, 4, 128)), -1),
    (((1, 32, 64), (1, 32, 16), (1, 32, 128), (1, 32, 8)), -1),
    (((3, 5), (1, 5), (7, 5)), 0),
    (((2, 3, 8), (2, 7, 8), (2, 1, 8)), 1),
]


@pytest.mark.cat
@pytest.mark.parametrize("shape, dim", CAT_MULTI_TENSOR_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int32])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_cat_multi_tensor(shape, dim, dtype):
    if dtype in utils.INT_DTYPES:
        inp = [
            torch.randint(low=0, high=0x7FFF, size=s, dtype=dtype, device="cpu").to(
                flag_gems.device
            )
            for s in shape
        ]
    else:
        inp = [torch.randn(s, dtype=dtype, device=flag_gems.device) for s in shape]
    ref_inp = [utils.to_reference(_) for _ in inp]
    ref_out = torch.cat(ref_inp, dim)

    res_out = flag_gems.cat(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.cat
def test_cat_empty_participates_in_promotion():
    a = torch.empty(0, dtype=torch.float64)
    b = torch.tensor([1, 2], dtype=torch.float32)
    expected = torch.cat([a, b])
    actual = flag_gems.cat([a.to(flag_gems.device), b.to(flag_gems.device)])
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.cat_out
def test_cat_out_independent_stride_and_cast():
    a, b = torch.tensor([1, 2]), torch.tensor([3, 4])
    expected = torch.full((8,), -1.0, dtype=torch.float64)
    torch.cat([a, b], out=expected[::2])
    base = torch.full((8,), -1.0, dtype=torch.float64, device=flag_gems.device)
    view = base[::2]
    result = flag_gems.cat_out(
        [a.to(flag_gems.device), b.to(flag_gems.device)], out=view
    )
    assert result is view
    torch.testing.assert_close(base.cpu(), expected)


@pytest.mark.cat_out
@pytest.mark.parametrize("partial", [False, True])
def test_cat_out_overlap_guard_precedes_launch(monkeypatch, partial):
    import importlib

    common = importlib.import_module("flag_gems.ops.cat")
    base = torch.arange(8, dtype=torch.float32)
    out = base[:4]
    source = base[1:5] if partial else out
    before = base.clone()
    # ATen source requires rejection; the repaired host guard is tested below.

    def no_launch(*args, **kwargs):
        pytest.fail("overlap must be rejected before a kernel is reached")

    monkeypatch.setattr(common, "_cat_run_kernel", no_launch)
    with pytest.raises(RuntimeError, match="single memory location"):
        common.cat_out([source], out=out)
    torch.testing.assert_close(base, before)
    assert out.shape == (4,)


@pytest.mark.cat_out
def test_cat_out_empty_cast_checked_before_resize(monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.cat")
    source = torch.empty(0, dtype=torch.float32)
    out = torch.ones(3, dtype=torch.int64)
    with pytest.raises(TypeError):
        common.cat_out([source], out=out)
    assert out.shape == (3,)
    torch.testing.assert_close(out, torch.ones(3, dtype=torch.int64))


@pytest.mark.cat_out
@pytest.mark.parametrize("strided", [False, True])
def test_cat_out_shared_storage_disjoint_public(strided):
    cpu = torch.arange(12, dtype=torch.float32)
    expected = cpu.clone()
    ref_out = expected[::2] if strided else expected[:6]
    ref_source = expected[1::2] if strided else expected[6:]
    torch.ops.aten.cat.out([ref_source], 0, out=ref_out)
    storage = cpu.to(flag_gems.device)
    out = storage[::2] if strided else storage[:6]
    source = storage[1::2] if strided else storage[6:]
    with _registered_dispatch("cat_out"):
        assert "cat.out" in flag_gems.current_work_registrar.get_all_keys()
        result = torch.ops.aten.cat.out([source], 0, out=out)
    assert result is out
    torch.testing.assert_close(storage.cpu(), expected)


@pytest.mark.cat_out
def test_cat_out_resize_overlap_rejected_before_metadata_change(monkeypatch):
    import importlib

    common = importlib.import_module("flag_gems.ops.cat")
    storage = torch.arange(8, dtype=torch.float32)
    out = storage[:2]
    inputs = [torch.tensor([7.0, 8.0]), storage[2:4]]
    before = storage.clone()

    def no_launch(*args, **kwargs):
        pytest.fail("planned resize overlap must be rejected before launch")

    monkeypatch.setattr(common, "_cat_run_kernel", no_launch)
    with pytest.raises(RuntimeError, match="single memory location"):
        common.cat_out(inputs, out=out)
    assert out.shape == (2,)
    torch.testing.assert_close(storage, before)


@pytest.mark.cat_out
def test_cat_out_empty_alias_is_legal():
    out = torch.empty(0, device=flag_gems.device)
    with _registered_dispatch("cat_out"):
        result = torch.ops.aten.cat.out([out], 0, out=out)
    assert result is out
    assert result.shape == (0,)
