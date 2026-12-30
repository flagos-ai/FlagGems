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
@pytest.mark.parametrize(
    "empty_dtype, data_dtype",
    [(torch.float32, torch.float16)]
    + ([(torch.float64, torch.float32)] if utils.fp64_is_supported else []),
)
def test_cat_empty_participates_in_promotion(empty_dtype, data_dtype):
    values = [1.25, -2.5, 0.5]
    a_cpu = torch.empty((0,), dtype=empty_dtype)
    b_cpu = torch.tensor(values, dtype=data_dtype)
    a = torch.empty((0,), dtype=empty_dtype, device=flag_gems.device)
    b = torch.tensor(values, dtype=data_dtype, device=flag_gems.device)
    assert a.dtype == empty_dtype and b.dtype == data_dtype
    expected = torch.cat([a_cpu, b_cpu])
    with _registered_dispatch("cat"):
        assert "cat" in flag_gems.current_work_registrar.get_all_keys()
        actual = torch.ops.aten.cat.default([a, b], 0)
    assert actual.dtype == empty_dtype
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.cat_out
@pytest.mark.parametrize(
    ("input_dtype", "out_dtype"),
    [pytest.param(torch.float16, torch.float32, id="fp16-to-fp32")]
    + (
        [pytest.param(torch.int64, torch.float64, id="int64-to-fp64")]
        if utils.fp64_is_supported
        else []
    ),
)
def test_cat_out_independent_stride_and_cast(input_dtype, out_dtype):
    a = torch.tensor([1, 2], dtype=input_dtype)
    b = torch.tensor([3, 4], dtype=input_dtype)
    expected = torch.full((8,), -1.0, dtype=out_dtype)
    torch.cat([a, b], out=expected[::2])

    inputs = [a.to(flag_gems.device), b.to(flag_gems.device)]
    assert all(t.dtype == input_dtype for t in inputs)
    base = torch.full((8,), -1.0, dtype=out_dtype, device=flag_gems.device)
    assert base.dtype == out_dtype
    view = base[::2]
    pointer = view.data_ptr()
    storage_pointer = base.untyped_storage().data_ptr()
    assert all(t.untyped_storage().data_ptr() != storage_pointer for t in inputs)

    result = flag_gems.cat_out(inputs, out=view)
    assert result is view
    assert result.data_ptr() == pointer
    assert result.untyped_storage().data_ptr() == storage_pointer
    assert result.shape == (4,) and result.stride() == (2,)
    assert result.dtype == out_dtype
    utils.gems_assert_equal(base.cpu(), expected)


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
    utils.gems_assert_equal(base, before)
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
    utils.gems_assert_equal(out, torch.ones(3, dtype=torch.int64))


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
    utils.gems_assert_equal(storage.cpu(), expected)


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
    utils.gems_assert_equal(storage, before)


@pytest.mark.cat_out
def test_cat_out_empty_alias_is_legal():
    out = torch.empty(0, device=flag_gems.device)
    with _registered_dispatch("cat_out"):
        result = torch.ops.aten.cat.out([out], 0, out=out)
    assert result is out
    assert result.shape == (0,)


@pytest.fixture
def _cat_compile_registration(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor

    def reject_fake_pointer(self):
        raise AssertionError("cat accessed FakeTensor.data_ptr() during tracing")

    monkeypatch.setattr(FakeTensor, "data_ptr", reject_fake_pointer)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["cat", "cat_out"])
        yield
    finally:
        torch._dynamo.reset()
        lib._destroy()


@pytest.mark.cat
@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_cat_fake_tensor_never_reads_storage(
    _cat_compile_registration, requires_grad, direct
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty((2, 4), device=flag_gems.device, requires_grad=requires_grad)
        b = torch.empty((2, 6), device=flag_gems.device, requires_grad=requires_grad)
        out = flag_gems.cat((a, b), dim=-1) if direct else torch.cat((a, b), dim=-1)
        assert out.shape == (2, 10)
        assert out.dtype == a.dtype
        assert out.device == a.device
        assert out.requires_grad == requires_grad
        if requires_grad:
            ga, gb = torch.autograd.grad(out, (a, b), torch.ones_like(out))
            assert ga.shape == a.shape
            assert gb.shape == b.shape


@pytest.mark.cat
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("direct", [False, True])
def test_cat_export_uses_custom_op(_cat_compile_registration, dtype, direct):
    class RotateHalfCat(torch.nn.Module):
        def forward(self, q):
            q1 = q[..., : q.shape[-1] // 2]
            q2 = q[..., q.shape[-1] // 2 :]
            rot = (
                flag_gems.cat((-q2, q1), dim=-1)
                if direct
                else torch.cat((-q2, q1), dim=-1)
            )
            return rot * 2.0

    m = RotateHalfCat().to(device=flag_gems.device, dtype=dtype)
    q = torch.randn((2, 8, 128), device=flag_gems.device, dtype=dtype)

    q_cpu = q.cpu()
    q1_cpu = q_cpu[..., : q_cpu.shape[-1] // 2]
    q2_cpu = q_cpu[..., q_cpu.shape[-1] // 2 :]
    expected = torch.cat((-q2_cpu, q1_cpu), dim=-1) * 2.0

    ep = torch.export.export(m, (q,))
    if direct:
        targets = [n.target for n in ep.graph.nodes if n.op == "call_function"]
        assert torch.ops.flag_gems._cat_graph_v1.default in targets
        assert torch.ops.aten.cat.default not in targets

    export_out = ep.module()(q)
    utils.gems_assert_equal(export_out, expected)


@pytest.mark.cat
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "backend",
    [
        "eager",
        "aot_eager",
        pytest.param(
            "inductor",
            marks=pytest.mark.skipif(
                flag_gems.vendor_name != "nvidia",
                reason="Inductor integration regression is tested on NVIDIA",
            ),
        ),
    ],
)
def test_cat_compile_forward_and_backward(
    _cat_compile_registration, dtype, requires_grad, dynamic, backend
):
    def rotate_half(q):
        q1 = q[..., : q.shape[-1] // 2]
        q2 = q[..., q.shape[-1] // 2 :]
        return torch.cat((-q2, q1), dim=-1) * 2.0

    compiled = torch.compile(
        rotate_half, backend=backend, fullgraph=True, dynamic=dynamic
    )
    q = torch.randn(
        (2, 8, 128),
        device=flag_gems.device,
        dtype=dtype,
        requires_grad=requires_grad,
    )

    q_ref = q.detach().cpu().requires_grad_(requires_grad)
    expected = rotate_half(q_ref)

    actual = compiled(q)
    utils.gems_assert_equal(actual.detach(), expected.detach())
    if requires_grad:
        (grad,) = torch.autograd.grad(actual, q, torch.ones_like(actual))
        (expected_grad,) = torch.autograd.grad(
            expected, q_ref, torch.ones_like(expected)
        )
        utils.gems_assert_equal(grad, expected_grad)


@pytest.mark.cat_out
@pytest.mark.parametrize("direct", [False, True])
def test_cat_out_fake_meta_and_functionalize(_cat_compile_registration, direct):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty((2, 4), device=flag_gems.device, dtype=torch.float32)
        b = torch.empty((2, 6), device=flag_gems.device, dtype=torch.float32)
        out = torch.empty((0,), device=flag_gems.device, dtype=torch.float32)
        res = (
            flag_gems.cat_out((a, b), -1, out=out)
            if direct
            else torch.cat((a, b), -1, out=out)
        )
        assert res is out
        assert out.shape == (2, 10)

    ma = torch.empty((2, 4), device="meta", dtype=torch.float32)
    mb = torch.empty((2, 6), device="meta", dtype=torch.float32)
    mout = torch.empty((0,), device="meta", dtype=torch.float32)
    mres = flag_gems.cat_out((ma, mb), -1, out=mout)
    assert mres is mout
    assert mout.is_meta and mout.shape == (2, 10)

    a = torch.randn((2, 4), device=flag_gems.device, dtype=torch.float32)
    b = torch.randn((2, 6), device=flag_gems.device, dtype=torch.float32)
    out = torch.empty((2, 10), device=flag_gems.device, dtype=torch.float32)
    expected = torch.cat((a.cpu(), b.cpu()), dim=-1) * 2.0

    def fn(x, y, buf):
        res = (
            flag_gems.cat_out((x, y), -1, out=buf)
            if direct
            else torch.cat((x, y), -1, out=buf)
        )
        assert res is buf
        return buf * 2.0

    actual = torch.func.functionalize(fn)(a, b, out)
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(out, torch.cat((a.cpu(), b.cpu()), dim=-1))


@pytest.mark.cat
@pytest.mark.parametrize("requires_grad", [False, True])
def test_cat_meta_tensor(requires_grad):
    a = torch.empty(
        (2, 4), device="meta", dtype=torch.float32, requires_grad=requires_grad
    )
    b = torch.empty((2, 6), device="meta", dtype=torch.float32)

    out = flag_gems.cat([a, b], dim=-1)
    assert out.is_meta
    assert out.shape == (2, 10)
    assert out.dtype == torch.float32
    assert out.requires_grad == requires_grad
    if requires_grad:
        (ga,) = torch.autograd.grad(out, a, torch.ones_like(out))
        assert ga.is_meta and ga.shape == a.shape

    single = flag_gems.cat([a], dim=-1)
    assert single.is_meta and single.shape == (2, 4)

    empty = flag_gems.cat(
        [torch.empty((0,), device="meta", dtype=torch.float32)], dim=0
    )
    assert empty.is_meta and empty.shape == (0,)


@pytest.mark.cat
def test_cat_meta_empty_operand_participates_in_promotion():
    a = torch.empty((0,), device="meta", dtype=torch.float64)
    b = torch.empty((2, 4), device="meta", dtype=torch.float32)
    result = flag_gems.cat([a, b])
    assert result.shape == b.shape
    assert result.dtype == torch.float64


@pytest.mark.cat_out
def test_cat_out_meta_accepts_wider_output():
    a = torch.empty((2,), device="meta", dtype=torch.int32)
    b = torch.empty((3,), device="meta", dtype=torch.int32)
    out = torch.empty((0,), device="meta", dtype=torch.float64)
    assert flag_gems.cat_out([a, b], out=out) is out
    assert out.shape == (5,)


@pytest.mark.cat
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend cat fast path")
@pytest.mark.parametrize(
    "shapes,dim,dtype",
    [
        ([(131, 2, 8)] * 3, -1, torch.int64),
        ([(8201, 2, 8)] * 3, -1, torch.int64),
        ([(300001,), (300007,)], 0, torch.float32),
        ([(257, 1), (257, 8), (257, 16)], -1, torch.float16),
        ([(2, 1), (2, 5)], 1, torch.int64),
        ([(4, 3), (4, 6)], 1, torch.int32),
        ([(1,), (1,)], 0, torch.int64),
        ([(61,), (3,), (5,)], 0, torch.int64),
        ([(129, 512)] * 2, 1, torch.bfloat16),
        ([(127, 32), (1, 32), (29, 32)], 0, torch.float32),
        ([(1,), (31,)], 0, torch.bool),
        ([(1,), (2,), (3,), (4,), (5,)], 0, torch.int64),
        ([(2, 7)] * 7, 0, torch.float32),
        ([(416, 512)] * 2, 1, torch.float32),
    ],
)
def test_cat_ascend_trace_tiles(shapes, dim, dtype):
    xs = [
        torch.randint(
            0, 2 if dtype == torch.bool else 32, s, device=flag_gems.device
        ).to(dtype)
        for s in shapes
    ]
    expected = torch.cat([utils.to_reference(t) for t in xs], dim)
    result = flag_gems.cat(xs, dim)
    utils.gems_assert_equal(result, expected)
    out = torch.empty_like(expected, device=flag_gems.device)
    assert flag_gems.cat_out(xs, dim, out=out) is out
    utils.gems_assert_equal(out, expected)


@pytest.mark.cat
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend tiled cat")
def test_cat_ascend_trace_tile_grad():
    xs = [
        torch.randn((129, 16), device=flag_gems.device, dtype=torch.float16)
        for _ in range(3)
    ]
    xs[0].requires_grad_()
    xs[2].requires_grad_()
    out = flag_gems.cat(xs, -1)
    grad = torch.randn_like(out)
    left, right = torch.autograd.grad(out, (xs[0], xs[2]), grad)
    utils.gems_assert_equal(left, utils.to_reference(grad)[:, :16])
    utils.gems_assert_equal(right, utils.to_reference(grad)[:, 32:])
