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
    FLOAT_DTYPES = [torch.float32]
    NORM_SHAPES = [
        (2, 1, 2, 1),
    ]
    WEIGTH_BIAS = [True]
    USE_INPUT_BIAS = [True]
    HAS_RUN_STATS = [False]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    NORM_SHAPES = [
        (1, 1, 2, 2),
        (2, 1, 2, 2),
        (2, 3, 2, 2),
        (2, 3, 128, 128),
        (4, 16, 8, 8),
        (2, 3, 1024),
        (2, 3, 2048),
        (2, 3, 4096),
        (2, 3, 8192),
        (2, 3, 10240),
    ]
    WEIGTH_BIAS = [False, True]
    USE_INPUT_BIAS = [False, True]
    HAS_RUN_STATS = [False, True]

device = flag_gems.device


@pytest.mark.instance_norm
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("has_weight_bias", WEIGTH_BIAS)
@pytest.mark.parametrize("use_input_stats", USE_INPUT_BIAS)
@pytest.mark.parametrize("has_running_stats", HAS_RUN_STATS)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_instance_norm(
    shape, dtype, has_weight_bias, use_input_stats, has_running_stats
):
    if use_input_stats is False and has_running_stats is False:
        return

    B, C = shape[:2]
    inp = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)

    weight = None
    bias = None
    if has_weight_bias:
        weight = torch.randn(size=(C,), dtype=dtype, device=device, requires_grad=True)
        bias = torch.randn(size=(C,), dtype=dtype, device=device, requires_grad=True)

    running_mean = None
    running_var = None
    if has_running_stats:
        running_mean = torch.randn(size=(C,), dtype=torch.float32, device=device)
        r = torch.randn(size=(C,), dtype=torch.float32, device=device).abs()
        running_var = r + 1e-5

    momentum = 0.1
    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)

    ref_running_mean = utils.to_reference(None, True)
    ref_running_var = utils.to_reference(None, True)
    if has_running_stats:
        ref_running_mean = utils.to_reference(running_mean.clone(), True)
        ref_running_var = utils.to_reference(running_var.clone(), True)

    ref_out = torch.nn.functional.instance_norm(
        ref_inp,
        running_mean=ref_running_mean,
        running_var=ref_running_var,
        weight=ref_weight,
        bias=ref_bias,
        use_input_stats=use_input_stats,
        momentum=momentum,
        eps=eps,
    )

    res_out = flag_gems.instance_norm(
        inp,
        weight=weight,
        bias=bias,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=use_input_stats,
        momentum=momentum,
        eps=eps,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    if has_running_stats:
        utils.gems_assert_close(running_mean, ref_running_mean, running_mean.dtype)
        utils.gems_assert_close(running_var, ref_running_var, running_var.dtype)

    out_grad = torch.randn_like(inp)
    ref_grad = utils.to_reference(out_grad, True)

    if has_weight_bias:
        ref_in_grad, ref_weight_grad, ref_bias_grad = torch.autograd.grad(
            ref_out, (ref_inp, ref_weight, ref_bias), ref_grad
        )
        res_in_grad, res_weight_grad, res_bias_grad = torch.autograd.grad(
            res_out, (inp, weight, bias), out_grad
        )
    else:
        (ref_in_grad,) = torch.autograd.grad(ref_out, (ref_inp,), ref_grad)
        (res_in_grad,) = torch.autograd.grad(res_out, (inp,), out_grad)

    M = B * C
    N = inp.numel() // M

    if use_input_stats:
        utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=N)

        if has_weight_bias:
            utils.gems_assert_close(
                res_weight_grad, ref_weight_grad, dtype, reduce_dim=B * N
            )
            utils.gems_assert_close(
                res_bias_grad, ref_bias_grad, dtype, reduce_dim=B * N
            )


# Regression tests for issue #4885: the running-stats update kernel recovered
# the biased variance from rstd as (1 / rstd**2 + eps), but 1 / rstd**2 is
# already var + eps (rstd = rsqrt(var + eps)), so running_var was updated with
# (var + 2 * eps) instead of var. The default eps=1e-5 keeps the error below
# the accuracy tolerance, so these tests use a large eps to expose it. The
# shapes span all three forward kernels that store rstd: N <= 128 (multiline
# persistent), 128 < N <= 4096 (persistent) and N > 4096 (loop).
INSTANCE_NORM_RUNNING_STATS_EPS = [0.1, 1.0]
INSTANCE_NORM_RUNNING_STATS_SHAPES = [
    (4, 16, 8, 8),  # N=64, multiline persistent kernel
    (2, 3, 1024),  # N=1024, persistent kernel
    (2, 3, 128, 128),  # N=16384, loop kernel
]


@pytest.mark.instance_norm_running_stats
@pytest.mark.parametrize("shape", INSTANCE_NORM_RUNNING_STATS_SHAPES)
@pytest.mark.parametrize("eps", INSTANCE_NORM_RUNNING_STATS_EPS)
def test_instance_norm_running_var_recovery(shape, eps):
    torch.manual_seed(0)
    x = torch.randn(shape, device=device)
    C = shape[1]
    momentum = 0.1

    ref_running_mean = torch.zeros(C)
    ref_running_var = torch.ones(C)
    torch.nn.functional.instance_norm(
        x.cpu(),
        running_mean=ref_running_mean,
        running_var=ref_running_var,
        use_input_stats=True,
        momentum=momentum,
        eps=eps,
    )

    running_mean = torch.zeros(C, device=device)
    running_var = torch.ones(C, device=device)
    flag_gems.instance_norm(
        x,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=True,
        momentum=momentum,
        eps=eps,
    )

    utils.gems_assert_close(running_mean.cpu(), ref_running_mean, torch.float32)
    utils.gems_assert_close(running_var.cpu(), ref_running_var, torch.float32)


@pytest.mark.instance_norm_running_stats
@pytest.mark.parametrize("shape", [(2, 3, 16), (2, 3, 64)])
def test_instance_norm_running_var_non_negative(shape):
    """Near-constant channels: subtractive cancellation must not go negative."""
    torch.manual_seed(1)
    x = torch.ones(shape, device=device) + torch.randn(shape, device=device) * 1e-6
    C = shape[1]
    running_mean = torch.zeros(C, device=device)
    running_var = torch.ones(C, device=device)
    flag_gems.instance_norm(
        x,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=True,
        momentum=0.1,
        eps=1e-5,
    )
    assert bool(torch.all(running_var >= 0)), "running_var must stay non-negative"


@pytest.mark.instance_norm
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("n", [64, 257, 4097])
def test_instance_norm_large_finite(n):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((2, 3, n), generator=generator)
    x[0, :2] *= 1e20
    x[0, 2] *= 1e18
    x[1, 0] = torch.where(x[1, 0] > 0, 3e38, -3e38)
    x = x.to(device)

    # Use double precision on the CPU so the reference can square every input.
    ref = x.cpu().double()
    centered = ref - ref.mean(dim=-1, keepdim=True)
    ref = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)

    out = flag_gems.instance_norm(x)

    torch.testing.assert_close(out.cpu(), ref.float(), rtol=1e-5, atol=1e-6)


@pytest.mark.instance_norm
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize(
    ("n", "values"),
    [
        (64, (3e38, -3e38)),
        (257, (1e27, 3e38)),
        (4096, (1e30, 3e38)),
        (4097, (1e25, 1e34, 3e38)),
        (8192, (1e30, 3e38)),
    ],
)
def test_instance_norm_large_finite_constant(n, values):
    generator = torch.Generator().manual_seed(0)
    ordinary = torch.randn((1, 1, n), generator=generator)

    rows = [torch.full((1, 1, n), v, dtype=torch.float32) for v in values]
    base_v = torch.tensor(values[0], dtype=torch.float32)
    near_const = torch.full((1, 1, n), base_v.item(), dtype=torch.float32)
    near_const[0, 0, -1] = torch.nextafter(
        base_v, torch.tensor(float("inf"), dtype=torch.float32)
    )
    rows.extend([near_const, ordinary])
    x = torch.cat(rows, dim=1).to(device)

    ref = x.cpu().double()
    centered = ref - ref.mean(dim=-1, keepdim=True)
    ref = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)

    out = flag_gems.instance_norm(x, eps=1e-5)
    torch.testing.assert_close(out.cpu(), ref.float(), rtol=1e-5, atol=1e-5)

    # Ordinary rows in a mixed tile must not be perturbed by overflowing peers.
    x_ordinary_peers = torch.cat(
        [torch.zeros_like(ordinary) for _ in range(len(rows) - 1)] + [ordinary], dim=1
    ).to(device)
    out_ordinary_peers = flag_gems.instance_norm(x_ordinary_peers, eps=1e-5)
    assert torch.equal(out[:, -1:, :], out_ordinary_peers[:, -1:, :])

    # Verify saved mean/rstd in original units via running stats and backward.
    c = len(values)
    x_const = torch.cat(
        [torch.full((1, 1, n), v, dtype=torch.float32) for v in values], dim=1
    ).to(device)
    x_const.requires_grad_(True)
    weight = torch.linspace(0.5, 1.5, c, dtype=torch.float32, device=device)
    weight.requires_grad_(True)
    bias = torch.linspace(-1.0, 1.0, c, dtype=torch.float32, device=device)
    bias.requires_grad_(True)
    running_mean = torch.zeros(c, dtype=torch.float32, device=device)
    running_var = torch.ones(c, dtype=torch.float32, device=device)

    out_wb = flag_gems.instance_norm(
        x_const,
        weight=weight,
        bias=bias,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=True,
        momentum=0.1,
        eps=1e-5,
    )
    out_grad = torch.randn((1, c, n), generator=generator, dtype=torch.float32).to(
        device
    )
    in_grad, w_grad, b_grad = torch.autograd.grad(
        out_wb, (x_const, weight, bias), out_grad
    )

    x64 = x_const.detach().cpu().double().requires_grad_(True)
    w64 = weight.detach().cpu().double().requires_grad_(True)
    b64 = bias.detach().cpu().double().requires_grad_(True)
    c64 = x64 - x64.mean(dim=-1, keepdim=True)
    var64 = c64.square().mean(dim=-1, keepdim=True)
    ref_wb = c64 * torch.rsqrt(var64 + 1e-5) * w64.view(1, c, 1) + b64.view(1, c, 1)
    ref_in_grad, ref_w_grad, ref_b_grad = torch.autograd.grad(
        ref_wb, (x64, w64, b64), out_grad.cpu().double()
    )
    ref_rm = 0.1 * x64.detach().mean(dim=(0, 2))
    ref_rv = 0.9 * torch.ones(c, dtype=torch.float64) + 0.1 * (
        var64.detach().reshape(c) * n / (n - 1)
    )

    torch.testing.assert_close(
        out_wb.detach().cpu(), ref_wb.detach().float(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(running_mean.cpu(), ref_rm.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(running_var.cpu(), ref_rv.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(in_grad.cpu(), ref_in_grad.float(), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(w_grad.cpu(), ref_w_grad.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_grad.cpu(), ref_b_grad.float(), rtol=1e-4, atol=1e-4)


@pytest.mark.instance_norm
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize(("n", "val"), [(64, 3e38), (257, 1e27), (4097, 1e34)])
def test_instance_norm_large_finite_edge_semantics(n, val):
    x_const = torch.full((1, 2, n), val, dtype=torch.float32, device=device)
    out_zero_eps = flag_gems.instance_norm(x_const, eps=0.0)
    assert torch.isnan(out_zero_eps).all()

    one_nan = torch.full((1, 1, n), val, dtype=torch.float32)
    one_nan[0, 0, -1] = float("nan")
    one_inf = torch.full((1, 1, n), val, dtype=torch.float32)
    one_inf[0, 0, -1] = float("inf")
    mixed_inf = torch.full((1, 1, n), float("inf"), dtype=torch.float32)
    mixed_inf[0, 0, n // 2 :] = float("-inf")

    non_finite = torch.cat(
        [
            torch.full((1, 1, n), float("nan"), dtype=torch.float32),
            one_nan,
            torch.full((1, 1, n), float("inf"), dtype=torch.float32),
            torch.full((1, 1, n), float("-inf"), dtype=torch.float32),
            one_inf,
            mixed_inf,
        ],
        dim=1,
    ).to(device)
    out_non_finite = flag_gems.instance_norm(non_finite, eps=1e-5)
    assert torch.isnan(out_non_finite).all()
