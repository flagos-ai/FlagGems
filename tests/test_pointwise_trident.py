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

import subprocess
import sys

import pytest
import torch
import triton

import flag_gems
from flag_gems.utils.codegen_config_utils import CodeGenConfig
from flag_gems.utils.pointwise_dynamic import ComplexMode, pointwise_dynamic
from flag_gems.utils.tensor_wrapper import StridedBuffer

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="NVIDIA Trident runtime"
)

MAX_GRID_SIZES = (65536, 65536, 65536)


def test_trident_module_not_imported_when_disabled(tmp_path):
    """Invariant #1: enable_trident_jit=False must not import pointwise_trident."""
    probe = tmp_path / "probe_disabled.py"
    probe.write_text(
        "import sys, triton\n"
        "from flag_gems.utils.pointwise_dynamic import pointwise_dynamic\n"
        "@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, 'DEFAULT')])\n"
        "@triton.jit\n"
        "def f(x):\n"
        "    return x\n"
        "assert 'flag_gems.utils.pointwise_trident' not in sys.modules\n"
        "assert f._trident_backend is None\n"
    )
    res = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_trident_basic_semantics_and_dynamic_shapes():
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def neg_op(x):
        return -x

    @pointwise_dynamic(
        is_tensor=[True, True, False],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_alpha(x, y, alpha):
        return x + y * alpha

    @pointwise_dynamic(
        is_tensor=[True, True],
        num_outputs=2,
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_sub(x, y):
        return x + y, x - y

    # Dynamic shapes in same tile bucket should not recompile
    for n in (1024, 2048, 4096):
        x = torch.randn((n,), device=flag_gems.device, dtype=torch.float32)
        y = torch.randn((n,), device=flag_gems.device, dtype=torch.float16)
        torch.testing.assert_close(neg_op(x), -x)
        # Mixed dtype promotion (fp32 + fp16 -> fp32) + scalar
        torch.testing.assert_close(add_alpha(x, y, 2), x + y.to(torch.float32) * 2)
        torch.testing.assert_close(add_alpha(x, y, 1.5), x + y.to(torch.float32) * 1.5)
        o0, o1 = add_sub(x, y)
        torch.testing.assert_close(o0, x + y)
        torch.testing.assert_close(o1, x - y)

    # Dynamic shapes above tile_size=1024 share a single compiled entry in L2
    assert len(neg_op._trident_backend._generator._compiled) == 1


def test_trident_out_inplace_and_view_alias():
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def neg_op(x):
        return -x

    x = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float32)
    ref = -x

    # External out=
    out = torch.empty_like(x)
    r_out = neg_op(x, out0=out)
    assert r_out is out
    torch.testing.assert_close(r_out, ref)

    # In-place out0 is x
    x_ip = x.clone()
    r_ip = neg_op(x_ip, out0=x_ip)
    assert r_ip is x_ip
    torch.testing.assert_close(r_ip, ref)

    # Distinct view aliasing the same storage: out0 = x.view_as(x)
    x_view_base = x.clone()
    x_view = x_view_base.view_as(x_view_base)
    assert x_view is not x_view_base
    r_view = neg_op(x_view_base, out0=x_view)
    assert r_view is x_view
    torch.testing.assert_close(r_view, ref)
    torch.testing.assert_close(x_view_base, ref)

    # Alternating external out= and in-place preserves identity & correctness
    out2 = torch.empty_like(x)
    r_out2 = neg_op(x, out0=out2)
    assert r_out2 is out2
    torch.testing.assert_close(r_out2, ref)


def test_trident_non_contiguous_broadcast_and_5d_fallback():
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        num_inputs=2,
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_op(x, y):
        return x + y

    a = torch.randn((32, 64), device=flag_gems.device, dtype=torch.float16)
    b = torch.randn((1, 64), device=flag_gems.device, dtype=torch.float16)
    c = torch.randn((32, 1), device=flag_gems.device, dtype=torch.float16)
    d = torch.randn((64,), device=flag_gems.device, dtype=torch.float16)

    # Transposed + broadcast
    torch.testing.assert_close(add_op(a.t(), a.t()), a.t() + a.t())
    torch.testing.assert_close(add_op(a, b), a + b)
    torch.testing.assert_close(add_op(c, b), c + b)
    torch.testing.assert_close(add_op(a, d), a + d)

    # 5D fallback (ndim > 4)
    x5 = torch.randn((2, 3, 4, 5, 6), device=flag_gems.device, dtype=torch.float32)
    y5 = torch.randn((1, 3, 1, 5, 6), device=flag_gems.device, dtype=torch.float32)
    torch.testing.assert_close(add_op(x5, y5), x5 + y5)


def test_trident_bug1_complex_tensor_dispatch():
    """Bug #1 regression: complex tensors must route to complex dispatch even when Trident is enabled."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        is_tensor=[True, True],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_real(x, y):
        return x + y

    add_real.register_complex(ComplexMode.ELEMENTWISE)

    for dtype in (torch.complex64, torch.complex128):
        a = torch.randn((16, 32), dtype=dtype, device=flag_gems.device)
        b = torch.randn((16, 32), dtype=dtype, device=flag_gems.device)
        out = add_real(a, b)
        assert out.dtype == dtype
        torch.testing.assert_close(out, a + b)


def test_trident_bug2_non_dense_strided_slice_with_block_pointer():
    """Bug #2 regression: non-dense views with holes (e.g. x[:, ::2].t()) under
    prefer_block_pointer=True must not mismatch empty_like's C-contiguous layout."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    config = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
        enable_trident_jit=True,
        trident_dynamic=True,
    )

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        config=config,
        enable_trident=True,
    )
    @triton.jit
    def neg_bptr(x):
        return -x

    base = torch.randn((32, 64), device=flag_gems.device, dtype=torch.float32)
    for view in (
        base[:, ::2],
        base[:, ::2].t(),
        base[::2, ::3],
        base[::2, ::3].t(),
        base[:1, :].expand(32, 64),
    ):
        out = neg_bptr(view)
        torch.testing.assert_close(out, -view)


def test_trident_bug3_config_not_mutated_across_calls():
    """Bug #3 regression: self.config.prefer_block_pointer must never be mutated at runtime."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    config = CodeGenConfig(
        max_tile_size=512,
        max_grid_size=MAX_GRID_SIZES,
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
        enable_trident_jit=True,
        trident_dynamic=True,
    )

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        config=config,
        enable_trident=True,
    )
    @triton.jit
    def copy_op(x):
        return x

    assert copy_op.config.prefer_block_pointer is True
    x = torch.randn((8, 16), device=flag_gems.device, dtype=torch.float32)
    torch.testing.assert_close(copy_op(x), x)
    # Explicitly invoking fallback with prefer_block_pointer=False must not mutate config
    ov = copy_op.instantiate(2, prefer_block_pointer=False)
    out = torch.empty_like(x)
    ov(x, out0=out)
    torch.testing.assert_close(out, x)
    assert copy_op.config.prefer_block_pointer is True


def test_trident_boundary_inputs_and_strided_buffer():
    """Boundary inputs: 0D scalar tensor, 0-elem tensor, and negative-stride StridedBuffer."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        num_inputs=1,
        promotion_methods=[(0, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def copy_op(x):
        return x

    # 0D tensor
    x0d = torch.tensor(3.5, device=flag_gems.device, dtype=torch.float32)
    torch.testing.assert_close(copy_op(x0d), x0d)

    # 0-element tensor
    x_empty = torch.empty((0, 8), device=flag_gems.device, dtype=torch.float32)
    out_empty = copy_op(x_empty)
    assert out_empty.shape == (0, 8)

    # Negative-stride StridedBuffer (flip pattern)
    a = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float16)
    flipped_buf = StridedBuffer(a, strides=(-32, -1), offset=16 * 32 - 1)
    out = torch.empty_like(a)
    ov = copy_op.instantiate(2)
    res = ov(flipped_buf, out0=out)
    assert res is out
    torch.testing.assert_close(out, torch.flip(a, (0, 1)))


def test_trident_lru_cache_bounded_and_preserves_hot_keys():
    """LRU cache must stay bounded at maxsize=512 without full-clear thrashing."""
    from flag_gems.utils.pointwise_trident import LRUDict

    cache = LRUDict(maxsize=512)
    cache.put_lru("hot", "hot_val")
    for i in range(600):
        # Touch hot key periodically so it stays MRU
        if i % 100 == 0:
            assert cache.get_lru("hot") == "hot_val"
        cache.put_lru(f"k{i}", i)
    assert len(cache) == 512
    assert cache.get_lru("hot") == "hot_val"
    assert cache.get_lru("k0") is None
