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


def _require_gpu_memory_gib(min_gib: float) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < int(min_gib * (1024**3)):
        pytest.skip(f"Requires at least {min_gib:.1f} GiB free GPU memory")


@pytest.mark.nll_loss
def test_nll_loss_int64_index_overflow():
    _require_gpu_memory_gib(10.0)
    C = 130064
    N = 16600  # N * C = 2,159,062,400 > 2**31 - 1
    x = target = out = loss_sum = total_weight = grad_out = grad_x = None
    try:
        x = torch.zeros((N, C), device="cuda", dtype=torch.bfloat16)
        target = torch.zeros((N,), device="cuda", dtype=torch.long)
        target[-1] = C - 1
        x[-1, -1] = -3.5

        out, _ = flag_gems.nll_loss_forward(x, target, None, 0, -100)
        torch.cuda.synchronize()
        assert out[-1].item() == 3.5

        loss_sum, total_weight = flag_gems.nll_loss_forward(x, target, None, 2, -100)
        grad_out = torch.ones_like(loss_sum)
        grad_x = flag_gems.nll_loss_backward(
            grad_out, x, target, None, 2, -100, total_weight
        )
        torch.cuda.synchronize()
        assert grad_x[-1, -1].item() == -1.0
    finally:
        del x, target, out, loss_sum, total_weight, grad_out, grad_x
        torch.cuda.empty_cache()


@pytest.mark.mean
def test_mean_dim0_int64_index_overflow():
    _require_gpu_memory_gib(6.0)
    rows = 2048
    cols = (2**31 // rows) + 1024  # rows * cols > 2**31 - 1
    x = out = None
    try:
        x = torch.zeros((rows, cols), device="cuda", dtype=torch.bfloat16)
        x[-1, -1] = float(rows)
        out = flag_gems.mean_dim(x, 0)
        torch.cuda.synchronize()
        assert abs(out[-1].item() - 1.0) < 1e-2
    finally:
        del x, out
        torch.cuda.empty_cache()


@pytest.mark.huber_loss
def test_huber_loss_int64_index_overflow():
    _require_gpu_memory_gib(10.0)
    numel = 2**31 + 4096
    x = y = out = None
    try:
        x = torch.zeros((numel,), device="cuda", dtype=torch.bfloat16)
        y = torch.zeros((numel,), device="cuda", dtype=torch.bfloat16)
        x[-1] = 2.0
        out = flag_gems.huber_loss(x, y, reduction=2)
        torch.cuda.synchronize()
        assert abs(out.item() - 1.5) < 1e-2
    finally:
        del x, y, out
        torch.cuda.empty_cache()


@pytest.mark.swiglu
@pytest.mark.geglu
@pytest.mark.reglu
def test_fused_gated_activations_int64_index_overflow():
    _require_gpu_memory_gib(8.0)
    rows = (2**31 // 4096) + 16
    hidden = 4096
    x = out = None
    try:
        x = torch.zeros((rows, hidden), device="cuda", dtype=torch.bfloat16)
        x[-1, :] = 2.0
        for fn in (
            flag_gems.fused.swiglu,
            flag_gems.fused.geglu,
            flag_gems.fused.reglu,
        ):
            expected = fn(x[-1:, :].contiguous())[0, -1].item()
            assert expected > 0
            out = fn(x)
            torch.cuda.synchronize()
            assert out[0, -1].item() == 0.0
            assert abs(out[-1, -1].item() - expected) < 1e-2
            del out
            out = None
            torch.cuda.empty_cache()
    finally:
        del x, out
        torch.cuda.empty_cache()


@pytest.mark.underscore_weight_norm
def test_weight_norm_use_i64_matches_reference(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    import importlib
    from types import SimpleNamespace

    wn_mod = importlib.import_module("flag_gems.ops._weight_norm")
    small = torch.empty((2, 3), device="cuda", dtype=torch.float32)
    assert wn_mod._needs_i64(small) is False
    assert wn_mod._needs_i64(small, extra_elems=2**31) is True
    strided = SimpleNamespace(
        numel=lambda: 4, shape=(2, 2), stride=lambda: (2**31, 1)
    )
    assert wn_mod._needs_i64(strided) is True

    cases = [
        ((32, 64), 0),
        ((2, 2048), 0),
        ((32, 64), -1),
        ((2048, 32), -1),
        ((1024, 64), -1),
        ((4, 8, 16), 1),
    ]
    for use_i64 in (False, True):
        monkeypatch.setattr(wn_mod, "_needs_i64", lambda *a, _f=use_i64, **kw: _f)
        for shape, dim in cases:
            norm_dim = dim % len(shape)
            g_shape = [1 if i != norm_dim else shape[i] for i in range(len(shape))]
            v = torch.randn(
                shape, device="cuda", dtype=torch.float32, requires_grad=True
            )
            g = torch.randn(
                g_shape, device="cuda", dtype=torch.float32, requires_grad=True
            )
            ref_v = v.detach().clone().requires_grad_(True)
            ref_g = g.detach().clone().requires_grad_(True)
            out = flag_gems._weight_norm(v, g, dim)
            ref_out = torch.ops.aten._weight_norm(ref_v, ref_g, norm_dim)
            torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)

            grad = torch.randn_like(out)
            gv, gg = torch.autograd.grad(out, (v, g), grad_outputs=grad)
            ref_gv, ref_gg = torch.autograd.grad(
                ref_out, (ref_v, ref_g), grad_outputs=grad
            )
            torch.testing.assert_close(gv, ref_gv, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(gg, ref_gg, rtol=1e-4, atol=1e-4)


@pytest.mark.underscore_weight_norm
def test_weight_norm_int64_index_overflow():
    _require_gpu_memory_gib(10.0)
    rows = 8388616  # rows * 256 = 2,147,485,696 > 2**31 - 1
    cols = 256
    v = g = out = None
    try:
        v = torch.zeros((rows, cols), device="cuda", dtype=torch.float16)
        g = torch.zeros((rows, 1), device="cuda", dtype=torch.float16)
        v[-1, :] = 3.0
        g[-1, 0] = 2.0
        out = flag_gems._weight_norm(v, g, 0)
        torch.cuda.synchronize()
        # norm = sqrt(256 * 3^2) = 48; out = 3 * (2 / 48) = 0.125
        assert abs(out[-1, 0].item() - 0.125) < 1e-3
    finally:
        del v, g, out
        torch.cuda.empty_cache()
