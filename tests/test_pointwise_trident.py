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

import ast
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import triton

import flag_gems
from flag_gems.utils.codegen_config_utils import CodeGenConfig
from flag_gems.utils.pointwise_dynamic import KernelABI, pointwise_dynamic
from flag_gems.utils.tensor_wrapper import StridedBuffer

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="NVIDIA Trident runtime"
)

MAX_GRID_SIZES = (65536, 65536, 65536)


def test_trident_module_not_imported_when_disabled(tmp_path):
    """Test C (Original path isolation): enable_trident_jit=False must not import pointwise_trident."""
    probe = tmp_path / "probe_disabled.py"
    probe.write_text(
        "import sys, torch, triton\n"
        "from flag_gems.utils.pointwise_dynamic import pointwise_dynamic\n"
        "@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, 'DEFAULT')])\n"
        "@triton.jit\n"
        "def f(x):\n"
        "    return -x\n"
        "assert 'flag_gems.utils.pointwise_trident' not in sys.modules\n"
        "assert f._trident_backend is None\n"
        "x = torch.randn((8, 16), device='cuda', dtype=torch.float16)\n"
        "torch.testing.assert_close(f(x), -x)\n"
        "assert 'flag_gems.utils.pointwise_trident' not in sys.modules\n"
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

    # Dynamic shapes including both div-by-16 and non-div-by-16 sizes must work without GuardMatch
    for n in (1024, 1025, 2048, 2051, 4096, 17):
        x = torch.randn((n,), device=flag_gems.device, dtype=torch.float32)
        y = torch.randn((n,), device=flag_gems.device, dtype=torch.float16)
        torch.testing.assert_close(neg_op(x), -x)
        # Mixed dtype promotion (fp32 + fp16 -> fp32) + int/float/bool scalar
        torch.testing.assert_close(add_alpha(x, y, 2), x + y.to(torch.float32) * 2)
        torch.testing.assert_close(add_alpha(x, y, 1.5), x + y.to(torch.float32) * 1.5)
        torch.testing.assert_close(add_alpha(x, y, True), x + y.to(torch.float32) * 1)
        o0, o1 = add_sub(x, y)
        torch.testing.assert_close(o0, x + y)
        torch.testing.assert_close(o1, x - y)

    # Contiguous 1D fast path reuses a single per-ndim @trident.jit entrypoint (no shape in key)
    c1d_key = ("alloc_like", None, 1, None, ())
    assert c1d_key in neg_op._trident_backend._c1d
    # Only 2 SCM sub-modules: div16 and non-div16 (never grows per shape!)
    assert len(neg_op._trident_backend._c1d[c1d_key]._sub_modules) <= 2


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

    # Distinct view aliasing the same storage: out0 = x.view_as(x) -> explicit safe fallback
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


def test_trident_no_strided_buffer_and_no_expand_in_trident_path(monkeypatch):
    """Tests A & B: Trident path must NEVER construct StridedBuffer or call Tensor.expand()."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")
    import flag_gems.utils.tensor_wrapper as tw

    @pointwise_dynamic(
        is_tensor=[True, True],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_op(x, y):
        return x + y

    @pointwise_dynamic(
        is_tensor=[True, True],
        num_outputs=2,
        promotion_methods=[(0, 1, "DEFAULT"), (0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_sub_op(x, y):
        return x + y, x - y

    # Prepare all test tensors BEFORE patching Tensor.expand
    a2 = torch.randn((32, 64), device=flag_gems.device, dtype=torch.float16)
    b_row = torch.randn((1, 64), device=flag_gems.device, dtype=torch.float16)
    b_col = torch.randn((32, 1), device=flag_gems.device, dtype=torch.float16)
    b_1d = torch.randn((64,), device=flag_gems.device, dtype=torch.float16)
    a_nhwc = torch.randn(
        (2, 4, 8, 16), device=flag_gems.device, dtype=torch.float16
    ).to(memory_format=torch.channels_last)
    b_nhwc = torch.randn(
        (2, 4, 8, 16), device=flag_gems.device, dtype=torch.float16
    ).to(memory_format=torch.channels_last)
    a_cnn = torch.randn((4, 16, 8, 8), device=flag_gems.device, dtype=torch.float16)
    bias_cnn = torch.randn((1, 16, 1, 1), device=flag_gems.device, dtype=torch.float16)
    a_5d = torch.randn((2, 3, 4, 5, 6), device=flag_gems.device, dtype=torch.float16)
    b_5d = torch.randn((1, 3, 1, 5, 1), device=flag_gems.device, dtype=torch.float16)
    a_slice = a2[3:19, 8:40]  # storage_offset > 0, 16-byte aligned ptr
    b_slice = a2[5:21, 16:48]
    a_unaligned = a2[
        3:19, 7:39
    ]  # storage_offset > 0, unaligned ptr (explicit fallback)
    b_unaligned = a2[5:21, 2:34]
    ref_unaligned = a_unaligned + b_unaligned
    a_0d = torch.tensor(2.5, device=flag_gems.device, dtype=torch.float16)
    b_0d = torch.tensor(1.5, device=flag_gems.device, dtype=torch.float16)
    a_empty = torch.empty((0, 8), device=flag_gems.device, dtype=torch.float16)
    b_empty = torch.empty((0, 8), device=flag_gems.device, dtype=torch.float16)

    # Pre-compute reference outputs before patching expand
    cases = [
        (a2, a2, a2 + a2),
        (a2.t(), a2.t(), a2.t() + a2.t()),
        (a2, b_row, a2 + b_row),
        (b_col, b_row, b_col + b_row),
        (a2, b_1d, a2 + b_1d),
        (a_nhwc, b_nhwc, a_nhwc + b_nhwc),
        (a_cnn, bias_cnn, a_cnn + bias_cnn),
        (a_5d, b_5d, a_5d + b_5d),
        (a_slice, b_slice, a_slice + b_slice),
        (a_0d, b_0d, a_0d + b_0d),
        (a_empty, b_empty, a_empty + b_empty),
    ]
    ref_multi_0, ref_multi_1 = b_col + b_row, b_col - b_row

    def _forbid_strided_buffer(*args, **kwargs):
        raise AssertionError(
            "StridedBuffer must NOT be constructed in the Trident path!"
        )

    def _forbid_expand(self, *args, **kwargs):
        raise AssertionError("Tensor.expand() must NOT be called in the Trident path!")

    monkeypatch.setattr(tw.StridedBuffer, "__init__", _forbid_strided_buffer)
    monkeypatch.setattr(torch.Tensor, "expand", _forbid_expand)

    for x, y, ref in cases:
        out = add_op(x, y)
        torch.testing.assert_close(out, ref)

    # Multi-output broadcast must also use zero StridedBuffer and zero expand
    o0, o1 = add_sub_op(b_col, b_row)
    torch.testing.assert_close(o0, ref_multi_0)
    torch.testing.assert_close(o1, ref_multi_1)

    # External out= and in-place on broadcast / non-contiguous
    out_cnn = torch.empty_like(a_cnn)
    res_out = add_op(a_cnn, bias_cnn, out0=out_cnn)
    assert res_out is out_cnn
    torch.testing.assert_close(res_out, a_cnn + bias_cnn)

    ip_cnn = a_cnn.clone()
    ref_ip = a_cnn + bias_cnn
    res_ip = add_op(ip_cnn, bias_cnn, out0=ip_cnn)
    assert res_ip is ip_cnn
    torch.testing.assert_close(res_ip, ref_ip)

    # Restore patches and verify unaligned storage_offset>0 slice safely falls back
    monkeypatch.undo()
    torch.testing.assert_close(add_op(a_unaligned, b_unaligned), ref_unaligned)


def test_trident_layout_address_equivalence():
    """Test D: Aligned zero-stride & canonicalized offset mapping matches PyTorch logical elements."""
    from flag_gems.utils.pointwise_trident import (
        align_strides_to_shape,
        canonicalize_from_raw_metadata,
    )

    def _verify_mapping(t: torch.Tensor, bcast_shape, aligned_st):
        # Verify element_offset(coords) = storage_offset + sum(coords[i] * aligned_st[i])
        base_flat = t.untyped_storage()
        elem_size = t.element_size()
        # Use torch tensor view of flat storage to check exact values
        flat = torch.empty(0, dtype=t.dtype, device=t.device).set_(
            base_flat, 0, (base_flat.nbytes() // elem_size,), (1,)
        )
        ref = t.broadcast_to(bcast_shape)
        it_total = 1
        for s in bcast_shape:
            it_total *= s
        # Exhaustively verify every logical coordinate
        for lin in range(it_total):
            rem = lin
            coords = []
            for s in reversed(bcast_shape):
                coords.append(rem % s)
                rem //= s
            coords.reverse()
            off = t.storage_offset() + sum(c * d for c, d in zip(coords, aligned_st))
            assert flat[off].item() == ref[tuple(coords)].item()

    base = torch.arange(24, dtype=torch.float32, device=flag_gems.device).reshape(4, 6)
    layouts = [
        (base, (4, 6)),
        (base.t(), (6, 4)),
        (base[1:3, 2:5], (2, 3)),  # storage_offset > 0
        (base[::2, ::2], (2, 3)),  # non-contiguous positive stride
        (base[:1, :], (4, 6)),  # broadcast dim 0
        (base[:, :1], (4, 6)),  # broadcast dim 1
        (base[0], (4, 6)),  # lower-rank 1D -> 2D broadcast
        (
            torch.tensor(7.0, dtype=torch.float32, device=flag_gems.device),
            (2, 3),
        ),  # 0D -> 2D
    ]
    for t, bcast in layouts:
        st = align_strides_to_shape(bcast, tuple(t.shape), tuple(t.stride()))
        _verify_mapping(t, bcast, st)

    # Verify canonicalize_from_raw_metadata collapses NHWC & CNN bias accurately
    c_shape, c_strides = canonicalize_from_raw_metadata(
        (2, 4, 8, 16),
        ((2, 4, 8, 16), (2, 4, 8, 16)),
        ((512, 1, 64, 4), (512, 1, 64, 4)),
        ((512, 1, 64, 4),),
    )
    assert c_shape == (1024,) and c_strides == ((1,), (1,), (1,))

    c_shape, c_strides = canonicalize_from_raw_metadata(
        (2, 4, 8, 16),
        ((2, 4, 8, 16), (1, 4, 1, 1)),
        ((512, 128, 16, 1), (4, 1, 1, 1)),
        ((512, 128, 16, 1),),
    )
    assert c_shape == (2, 4, 128)
    assert c_strides == ((512, 128, 1), (0, 1, 0), (512, 128, 1))


def test_trident_kernel_invariance():
    """Test F: Trident backend reuses the unchanged KernelGenerator body & ABI."""
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    @pointwise_dynamic(
        is_tensor=[True, True],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=False,
    )
    @triton.jit
    def add_ref(x, y):
        return x + y

    @pointwise_dynamic(
        is_tensor=[True, True],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_tri(x, y):
        return x + y

    # Compare materialized kernel source for rank 1 and rank 2
    for rank, runtime_strides in [(1, False), (2, True), (3, True)]:
        abi = KernelABI(
            emit_libentry=False,
            runtime_strides=runtime_strides,
            explicit_offsets=False,
            prefer_block_pointer=False,
        )
        m_ref = add_ref.materialize_kernel(rank, abi)
        m_tri = add_tri.materialize_kernel(rank, abi)
        src_ref = open(m_ref.kernel_info.file_path).read().replace("add_ref", "OP")
        src_tri = open(m_tri.kernel_info.file_path).read().replace("add_tri", "OP")
        assert src_ref == src_tri
        assert m_ref.jit_function.arg_names == m_tri.jit_function.arg_names
        # Ensure no pruned-grid or FastDivmod code was injected into KernelGenerator
        assert "_fast_divmod_u32" not in src_tri
        assert "codegen_pruned_grid" not in src_tri


def test_trident_contiguous_slice_with_independent_out_hits_fast_path():
    """Contiguous slices with independent out0 hit c1d fast path; shared-storage
    slices and detach() views explicitly fall back before capture."""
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

    r0 = neg_op(s0, out0=out0)
    assert r0 is out0
    torch.testing.assert_close(r0, -s0)
    assert ("external_out", None, 2, None, ()) in neg_op._trident_backend._c1d

    orig_native = neg_op.call_native
    slow_calls = 0

    def _counting_native(*args, **kwargs):
        nonlocal slow_calls
        slow_calls += 1
        return orig_native(*args, **kwargs)

    neg_op.call_native = _counting_native
    try:
        r0_hit = neg_op(s0, out0=out0)
        assert r0_hit is out0
        torch.testing.assert_close(r0_hit, -s0)
        r1_hit = neg_op(s1, out0=out1)
        assert r1_hit is out1
        torch.testing.assert_close(r1_hit, -s1)
        assert slow_calls == 0

        # Non-overlapping slice sharing the same storage must explicitly fall back
        buf = torch.randn((64, 32), device=flag_gems.device, dtype=torch.float32)
        ref_slice = -buf[:16].clone()
        out_shared = buf[16:32]
        r_shared = neg_op(buf[:16], out0=out_shared)
        assert r_shared is out_shared
        torch.testing.assert_close(r_shared, ref_slice)
        assert slow_calls == 1

        # detach() view sharing data_ptr at offset 0 must explicitly fall back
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
        neg_op.call_native = orig_native


def test_trident_fill_scalar_nd_capped_grid(monkeypatch):
    pytest.importorskip("trident", reason="Trident runtime is not installed")

    config = CodeGenConfig(
        max_tile_size=64,
        max_grid_size=(8, 1, 1),
        max_num_warps_per_cta=4,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
        enable_trident_jit=True,
        trident_dynamic=True,
    )

    @pointwise_dynamic(
        is_tensor=[True, False],
        promotion_methods=[(0, "DEFAULT")],
        config=config,
        enable_trident=True,
    )
    @triton.jit
    def fill_scalar_nd_test(x, value):
        return value

    native_calls = 0
    original_native = fill_scalar_nd_test.call_native

    def counting_native(*args, **kwargs):
        nonlocal native_calls
        native_calls += 1
        return original_native(*args, **kwargs)

    monkeypatch.setattr(fill_scalar_nd_test, "call_native", counting_native)
    x = torch.zeros((64, 64), device=flag_gems.device, dtype=torch.float32).t()
    out = torch.full_like(x, -1.0)
    assert not x.is_contiguous()
    assert triton.cdiv(x.numel(), config.max_tile_size) > config.max_grid_size[0]
    result = fill_scalar_nd_test(x, 7.0, out0=out)
    assert result is out
    torch.testing.assert_close(result, torch.full_like(x, 7.0), rtol=0, atol=0)
    assert native_calls == 0


@pytest.mark.parametrize("prefer_block_pointer", [True, False])
@pytest.mark.parametrize("in_ndims", [(1, 1), (1, 0)])
def test_trident_nd_rank1_int32_guard(monkeypatch, prefer_block_pointer, in_ndims):
    from flag_gems.utils import pointwise_trident

    config = CodeGenConfig(
        max_tile_size=64,
        max_grid_size=(8, 1, 1),
        max_num_warps_per_cta=4,
        prefer_block_pointer=prefer_block_pointer,
        prefer_1d_tile=False,
        enable_trident_jit=True,
        trident_dynamic=True,
    )

    @pointwise_dynamic(
        num_inputs=2,
        promotion_methods=[(0, 1, "DEFAULT")],
        config=config,
        enable_trident=True,
    )
    @triton.jit
    def add_rank1_test(x, y):
        return x + y

    # Capture generated source before compilation; no device tensors or cache files are needed.
    materialized_abis = []

    def materialize_kernel(rank, abi):
        assert rank == 1
        materialized_abis.append(abi)
        return SimpleNamespace(jit_function=None)

    def capture_source(owner, **kwargs):
        return kwargs["code_str"]

    monkeypatch.setattr(add_rank1_test, "materialize_kernel", materialize_kernel)
    monkeypatch.setattr(pointwise_trident, "compile_and_bind", capture_source)
    source = pointwise_trident.build_nd_trident_wrapper(
        add_rank1_test,
        out_mode="external_out",
        alias_index=None,
        in_ndims=in_ndims,
        in_dtypes=(torch.float32, torch.float32),
        out_dtypes=(torch.float32,),
    )
    tree = ast.parse(source)
    c1d_branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Subscript)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "_k_rank_1_c1d"
            for stmt in node.body
        )
    )
    condition_source = ast.unparse(c1d_branch.test)
    assert ("num_tasks <= 2147483647" in condition_source) == prefer_block_pointer
    condition = compile(ast.Expression(c1d_branch.test), "<rank1_guard>", "eval")
    strides = [(1,), (0 if in_ndims[1] == 0 else 1,), (1,)]
    for num_tasks in (2147483647, 2147483648):
        selected = eval(condition, {"c_strides": strides, "num_tasks": num_tasks})
        assert selected == (not prefer_block_pointer or num_tasks <= 2147483647)
    assert "_k_rank_1[grid]" in ast.unparse(
        ast.Module(body=c1d_branch.orelse, type_ignores=[])
    )
    assert materialized_abis[0].prefer_block_pointer == prefer_block_pointer
    assert materialized_abis[1].prefer_block_pointer is False


def test_trident_bug2_non_dense_strided_slice_with_block_pointer():
    """Bug #2 regression: non-dense / expanded views under prefer_block_pointer=True."""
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
    ov = copy_op.instantiate(2, prefer_block_pointer=False)
    out = torch.empty_like(x)
    ov(x, out0=out)
    torch.testing.assert_close(out, x)
    assert copy_op.config.prefer_block_pointer is True


def test_trident_boundary_inputs_error_semantics_and_manual_instantiate():
    """Boundary inputs: 0D, 0-elem, overlapping out error, shape mismatch error, manual instantiate StridedBuffer."""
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

    @pointwise_dynamic(
        num_inputs=2,
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_op(x, y):
        return x + y

    # 0D tensor
    x0d = torch.tensor(3.5, device=flag_gems.device, dtype=torch.float32)
    torch.testing.assert_close(copy_op(x0d), x0d)
    out0d = torch.empty((), device=flag_gems.device, dtype=torch.float32)
    assert copy_op(x0d, out0=out0d) is out0d
    torch.testing.assert_close(out0d, x0d)

    # 0-element tensor
    x_empty = torch.empty((0, 8), device=flag_gems.device, dtype=torch.float32)
    out_empty = copy_op(x_empty)
    assert out_empty.shape == (0, 8)

    # Overlapping external out= must preserve original RuntimeError via explicit fallback
    x = torch.randn((4, 8), device=flag_gems.device, dtype=torch.float32)
    bad_out = torch.empty((1, 8), device=flag_gems.device, dtype=torch.float32).expand(
        4, 8
    )
    with pytest.raises(RuntimeError):
        copy_op(x, out0=bad_out)

    # Out shape mismatch must preserve original RuntimeError via explicit fallback
    wrong_out = torch.empty((4, 4), device=flag_gems.device, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        copy_op(x, out0=wrong_out)

    # Incompatible broadcast shapes must raise original FlagGems ValueError
    with pytest.raises(ValueError):
        add_op(
            torch.randn((3, 4), device=flag_gems.device),
            torch.randn((5, 6), device=flag_gems.device),
        )

    # Manual instantiate() preserves original StridedBuffer support (e.g. flip)
    a = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float16)
    flipped_buf = StridedBuffer(a, strides=(-32, -1), offset=16 * 32 - 1)
    out = torch.empty_like(a)
    ov = copy_op.instantiate(2)
    res = ov(flipped_buf, out0=out)
    assert res is out
    torch.testing.assert_close(out, torch.flip(a, (0, 1)))


def test_trident_nd_5d_non_contiguous_and_capture_stability():
    """Test E: 4D CNN bias, 5D non-contiguous, non-contiguous out/in-place, and
    capture/recompilation stability across 10+ dynamic shapes."""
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
        is_tensor=[True, True],
        promotion_methods=[(0, 1, "DEFAULT")],
        enable_trident=True,
        dynamic=True,
    )
    @triton.jit
    def add_op(x, y):
        return x + y

    # 5D transposed, 2D transposed external out0, 5D in-place
    x5 = torch.randn(
        (2, 4, 4, 8, 8), device=flag_gems.device, dtype=torch.float16
    ).transpose(0, 1)
    torch.testing.assert_close(neg_op(x5), -x5)

    x2t = torch.randn((16, 32), device=flag_gems.device, dtype=torch.float16).t()
    out2t = torch.empty_like(x2t)
    assert neg_op(x2t, out0=out2t) is out2t
    torch.testing.assert_close(out2t, -x2t)

    x5_ip = x5.clone()
    ref5 = -x5_ip.clone()
    assert neg_op(x5_ip, out0=x5_ip) is x5_ip
    torch.testing.assert_close(x5_ip, ref5)

    # 12 varying 4D CNN bias shapes (B, C, H, W) + (1, C, 1, 1) with C, H*W multiples of 16 -> 1 SCM!
    orig_native = add_op.call_native
    fb_calls = 0

    def _counting_native(*args, **kwargs):
        nonlocal fb_calls
        fb_calls += 1
        return orig_native(*args, **kwargs)

    add_op.call_native = _counting_native
    try:
        for b in (2, 4, 6, 8, 10, 12):
            for hw in (16, 32):
                x4 = torch.randn(
                    (b, 32, hw, hw), device=flag_gems.device, dtype=torch.float16
                )
                bias = torch.randn(
                    (1, 32, 1, 1), device=flag_gems.device, dtype=torch.float16
                )
                torch.testing.assert_close(add_op(x4, bias), x4 + bias)
        assert fb_calls == 0
        nd_key = (
            "alloc_inside",
            None,
            (4, 4),
            (torch.float16, torch.float16),
            (torch.float16,),
            (),
        )
        assert nd_key in add_op._trident_backend._nd
        # Bounded SCM count (all 12 shapes hit the exact same 1 or 2 div16 candidates!)
        assert len(add_op._trident_backend._nd[nd_key]._sub_modules) <= 2
    finally:
        add_op.call_native = orig_native
