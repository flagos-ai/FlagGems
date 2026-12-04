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
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cat_under_torch_export_and_compile(dtype):
    """Regression test for #10763: ``cat`` must trace under ``torch.export``
    and ``torch.compile`` without accessing FakeTensor/FunctionalTensor data pointers.
    """

    class RoPECat(torch.nn.Module):
        def forward(self, q, cos, sin):
            q1 = q[..., : q.shape[-1] // 2]
            q2 = q[..., q.shape[-1] // 2 :]
            rot = torch.cat((-q2, q1), dim=-1)
            return (q * cos) + (rot * sin)

    m = RoPECat().to(device=flag_gems.device, dtype=dtype)
    q = torch.randn((2, 8, 128), device=flag_gems.device, dtype=dtype)
    cos = torch.randn((2, 1, 128), device=flag_gems.device, dtype=dtype)
    sin = torch.randn((2, 1, 128), device=flag_gems.device, dtype=dtype)

    expected = utils.to_reference(m(q, cos, sin))
    with flag_gems.use_gems(include=["cat"]):
        ep = torch.export.export(m, (q, cos, sin))
        export_out = ep.module()(q, cos, sin)
        compiled_out = torch.compile(m, dynamic=True, backend="eager")(q, cos, sin)

    utils.gems_assert_equal(export_out, expected)
    utils.gems_assert_equal(compiled_out, expected)


@pytest.mark.cat
def test_cat_meta_tensor():
    """``cat`` on meta tensors derives output metadata without launching kernels."""
    a = torch.empty((2, 4), device="meta", dtype=torch.float32)
    b = torch.empty((2, 6), device="meta", dtype=torch.float32)

    out = flag_gems.cat([a, b], dim=-1)
    assert out.is_meta
    assert out.shape == (2, 10)
    assert out.dtype == torch.float32

    single = flag_gems.cat([a], dim=-1)
    assert single.is_meta
    assert single.shape == (2, 4)
