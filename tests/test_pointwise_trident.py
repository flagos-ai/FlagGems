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
from flag_gems.utils.pointwise_dynamic import pointwise_dynamic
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

    # Contiguous 1D fast path reuses a single per-ndim @trident.jit entrypoint
    assert ("alloc_like", None, 1, ()) in neg_op._trident_backend._c1d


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


def test_trident_contiguous_slice_with_independent_out_hits_fast_path():
    """Contiguous slices with independent out0 must hit _l1_out_cache; shared-storage
    slices and detach() views must safely fall back and produce exact results."""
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

    big = torch.randn((64, 32), device=flag_gems.device, dtype=torch.float32)
    s0 = big[:16]
    s1 = big[16:32]
    assert s0._base is not None and s1._base is not None
    assert s0.storage_offset() == 0 and s1.storage_offset() > 0

    out0 = torch.empty_like(s0)
    out1 = torch.empty_like(s1)

    # First call compiles & binds per-ndim external_out @trident.jit entrypoint
    r0 = neg_op(s0, out0=out0)
    assert r0 is out0
    torch.testing.assert_close(r0, -s0)
    assert ("external_out", None, 2, ()) in neg_op._trident_backend._c1d

    # Spy on fallback path to verify contiguous out0 fast-path hits vs safe fallbacks
    fb = neg_op._trident_backend._fallback
    orig_exec = fb.execute
    slow_calls = 0

    def _counting_exec(args, kwargs):
        nonlocal slow_calls
        slow_calls += 1
        return orig_exec(args, kwargs)

    fb.execute = _counting_exec
    try:
        # Both offset==0 slice and offset>0 slice with independent out0 must hit _out_1d directly
        r0_hit = neg_op(s0, out0=out0)
        assert r0_hit is out0
        torch.testing.assert_close(r0_hit, -s0)
        r1_hit = neg_op(s1, out0=out1)
        assert r1_hit is out1
        torch.testing.assert_close(r1_hit, -s1)
        assert slow_calls == 0

        # Non-overlapping slice sharing the same storage must safely fall back
        buf = torch.randn((64, 32), device=flag_gems.device, dtype=torch.float32)
        ref_slice = -buf[:16].clone()
        out_shared = buf[16:32]
        r_shared = neg_op(buf[:16], out0=out_shared)
        assert r_shared is out_shared
        torch.testing.assert_close(r_shared, ref_slice)
        assert slow_calls == 1

        # detach() view sharing data_ptr at offset 0 must safely fall back
        x_base = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float32)
        ref_detach = -x_base.clone()
        out_detach = x_base.detach()
        assert out_detach is not x_base
        r_detach = neg_op(x_base, out0=out_detach)
        assert r_detach is out_detach
        torch.testing.assert_close(r_detach, ref_detach)
        torch.testing.assert_close(x_base, ref_detach)
        assert slow_calls == 2
    finally:
        fb.execute = orig_exec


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


def test_trident_nd_5d_and_non_contiguous_out_fast_path():
    """5D non-contiguous, non-contiguous external out0=, and non-contiguous in-place
    must produce exact results via TridentFallbackExecutor (no L1/L2 ND cache)."""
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

    x5 = torch.randn((2, 4, 4, 8, 8), device=flag_gems.device, dtype=torch.float16).transpose(0, 1)
    torch.testing.assert_close(neg_op(x5), -x5)

    x2t = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float16).t()
    out2t = torch.empty_like(x2t)
    r_out = neg_op(x2t, out0=out2t)
    assert r_out is out2t
    torch.testing.assert_close(r_out, -x2t)

    x5_ip = x5.clone()
    ref5 = -x5_ip.clone()
    r_ip = neg_op(x5_ip, out0=x5_ip)
    assert r_ip is x5_ip
    torch.testing.assert_close(r_ip, ref5)


def test_trident_canonical_layout_and_tier1_dispatch():
    """Canonical layout collapses NHWC, strided views, and ND broadcasts to R1/R2
    without hitting Tier 2 TridentFallbackExecutor."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")
    from flag_gems.utils.pointwise_trident import canonicalize_pointwise_layout

    # Pure layout canonicalization checks
    assert canonicalize_pointwise_layout((2, 3, 4, 5), ((60, 20, 5, 1), (60, 20, 5, 1))) == (
        (120,),
        ((1,), (1,)),
    )
    # 4D NHWC (N=2, C=4, H=8, W=16) same-layout -> Rank 1 stride=1
    assert canonicalize_pointwise_layout((2, 4, 8, 16), ((512, 1, 64, 4), (512, 1, 64, 4))) == (
        (1024,),
        ((1,), (1,)),
    )
    # 4D Transformer (B, H, S, D) + (1, 1, 1, D) -> Rank 2
    assert canonicalize_pointwise_layout(
        (2, 4, 8, 16), ((512, 128, 16, 1), (0, 0, 0, 1), (512, 128, 16, 1))
    ) == ((64, 16), ((16, 1), (0, 1), (16, 1)))

    @pointwise_dynamic(
        is_tensor=[True, True],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_op(x, y):
        return x + y

    fb = add_op._trident_backend._fallback
    orig_exec = fb.execute
    fb_calls = 0

    def _counting_exec(args, kwargs):
        nonlocal fb_calls
        fb_calls += 1
        return orig_exec(args, kwargs)

    fb.execute = _counting_exec
    try:
        # 4D NHWC contiguous -> Tier 1 Rank 1
        a_nhwc = torch.randn((2, 4, 8, 16), device=flag_gems.device, dtype=torch.float16).to(
            memory_format=torch.channels_last
        )
        b_nhwc = torch.randn((2, 4, 8, 16), device=flag_gems.device, dtype=torch.float16).to(
            memory_format=torch.channels_last
        )
        torch.testing.assert_close(add_op(a_nhwc, b_nhwc), a_nhwc + b_nhwc)

        # 4D Transformer tail broadcast -> Tier 1 Rank 2
        q = torch.randn((2, 4, 8, 16), device=flag_gems.device, dtype=torch.float16)
        bias = torch.randn((1, 1, 1, 16), device=flag_gems.device, dtype=torch.float16)
        torch.testing.assert_close(add_op(q, bias), q + bias)

        # 2D row-major + col-major -> Tier 1 Rank 2
        m = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float16)
        n = torch.randn((32, 16), device=flag_gems.device, dtype=torch.float16).t()
        torch.testing.assert_close(add_op(m, n), m + n)

        # In-place broadcast out0=q -> Tier 1 Rank 2 (allow_sort=False)
        ref_ip = q + bias
        res_ip = add_op(q, bias, out0=q)
        assert res_ip is q
        torch.testing.assert_close(res_ip, ref_ip)

        assert fb_calls == 0
        # 4D NHWC (rank-1 stride=1) routed back to _c1d; 4D tail bcast & 2D row+col hit _canon rank-2
        assert ("alloc_like", None, 4, ()) in add_op._trident_backend._c1d
        assert any(k[0] == 2 for k in add_op._trident_backend._canon)
    finally:
        fb.execute = orig_exec
