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

"""Torch references for the mHC operators, shared by tests and benchmarks."""

import torch

EPS = 1e-10


def sinkhorn_normalize_ref(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def mhc_pre_ref(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch reference."""
    hc_mult = residual.shape[-2]
    residual_flat = residual.flatten(-2, -1).float()
    sqrsum = residual_flat.square().sum(-1)
    mixes = (
        residual_flat @ fn.T * (sqrsum.unsqueeze(-1) / fn.shape[-1] + rms_eps).rsqrt()
    )
    hc_scale_expanded = torch.cat(
        [
            hc_scale[0].expand(hc_mult),
            hc_scale[1].expand(hc_mult),
            hc_scale[2].expand(hc_mult * hc_mult),
        ]
    )
    mixes = mixes * hc_scale_expanded + hc_base
    pre_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(-1) + hc_pre_eps
    post_mix = (
        mixes[:, hc_mult : 2 * hc_mult].sigmoid() * hc_post_mult_value
    ).unsqueeze(-1)
    res_mix = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult)
    res_mix = sinkhorn_normalize_ref(
        res_mix, repeat=sinkhorn_repeat, eps=hc_sinkhorn_eps
    )
    layer_input = (residual * pre_mix).sum(-2).bfloat16()
    return post_mix, res_mix, layer_input


def mhc_post_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference implementation."""
    y = x.unsqueeze(-2) * post_layer_mix + torch.bmm(comb_res_mix.mT, residual.float())
    return y.type_as(x)


def mhc_bwd_ref(
    out: torch.Tensor,
    dout: torch.Tensor,
    cg_iters: int = None,
) -> torch.Tensor:
    """PyTorch reference implementation of Sinkhorn backward via implicit CG.

    Args:
        out: Sinkhorn output R, shape (seqlen, n_stream, n_stream), float32.
        dout: Upstream gradient dR, same shape as out, float32.
        cg_iters: Number of CG iterations. Defaults to 2 * n_stream.

    Returns:
        Gradient w.r.t. pre-Sinkhorn input, same shape as out.
    """
    seqlen, n_stream, _ = out.shape
    if cg_iters is None:
        cg_iters = 2 * n_stream

    R = out.float()
    dR = dout.float()

    # RdR = R * dR
    RdR = R * dR

    # b1 = sum(RdR, dim=-1), b2 = sum(RdR, dim=-2)
    b1 = RdR.sum(dim=-1)  # (seqlen, n_stream)
    b2 = RdR.sum(dim=-2)  # (seqlen, n_stream)

    # Initialize CG
    x1 = torch.zeros_like(b1)
    x2 = torch.zeros_like(b2)

    def matvec(r, x1_in, x2_in):
        # y1[i] = sum_j(R[i,j] * x2[j]) + x1[i]
        y1 = (r * x2_in.unsqueeze(-2)).sum(dim=-1) + x1_in
        # y2[j] = sum_i(R[i,j] * x1[i]) + x2[j]
        y2 = (r * x1_in.unsqueeze(-1)).sum(dim=-2) + x2_in
        return y1, y2

    # r = b - A*x (with x=0, r = b)
    r1, r2 = b1.clone(), b2.clone()
    p1, p2 = r1.clone(), r2.clone()
    r_normsq = (r1 * r1 + r2 * r2).sum(dim=-1)  # (seqlen,)

    for _ in range(cg_iters):
        # Ap = A * p
        Ap1, Ap2 = matvec(R, p1, p2)

        # pAp = dot(p, Ap)
        pAp = (p1 * Ap1 + p2 * Ap2).sum(dim=-1)  # (seqlen,)

        # alpha = r_normsq / (pAp + eps)
        alpha = r_normsq / (pAp + EPS)
        alpha = alpha.unsqueeze(-1)  # (seqlen, 1)

        # x = x + alpha * p
        x1 = x1 + alpha * p1
        x2 = x2 + alpha * p2

        # r = r - alpha * Ap
        r1 = r1 - alpha * Ap1
        r2 = r2 - alpha * Ap2

        # r_new_normsq = dot(r, r)
        r_new_normsq = (r1 * r1 + r2 * r2).sum(dim=-1)

        # beta = r_new_normsq / (r_normsq + eps)
        beta = r_new_normsq / (r_normsq + EPS)
        beta = beta.unsqueeze(-1)

        # p = r + beta * p
        p1 = r1 + beta * p1
        p2 = r2 + beta * p2

        r_normsq = r_new_normsq

    # res = (dR - x1 - x2) * R
    res = (dR - x1.unsqueeze(-1) - x2.unsqueeze(-2)) * R
    return res


def hc_head_fused_kernel_ref(
    hs_flat: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out: torch.Tensor,
    hidden_size: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int,
) -> torch.Tensor:
    """Pure PyTorch reference implementation for correctness testing."""
    if hs_flat.shape[0] == 0:
        return out
    x = hs_flat.reshape(hs_flat.shape[0], hc_mult * hidden_size).to(torch.float32)
    mixes = torch.matmul(x, fn.t())
    sqrsum = x.square().sum(dim=-1, keepdim=True)
    rsqrt = torch.rsqrt(sqrsum / (hc_mult * hidden_size) + rms_eps)
    pre_mix = torch.sigmoid(mixes * rsqrt * hc_scale[0] + hc_base) + hc_eps
    result = torch.sum(pre_mix.unsqueeze(-1) * hs_flat.to(torch.float32), dim=1).to(
        out.dtype
    )
    out.copy_(result)
    return out


def mhc_split_sinkhorn_torch_ref(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outer_shape = mixes.shape[:-1]
    mix_hc = (2 + hc_mult) * hc_mult
    assert mixes.shape[-1] == mix_hc

    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = mixes[..., 2 * hc_mult :].view(*outer_shape, hc_mult, hc_mult) * hc_scale[
        2
    ] + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)

    row_max = comb.max(dim=-1, keepdim=True).values
    comb = (comb - row_max).exp()
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb
