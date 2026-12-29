# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch


def differentiable_geqrf(inp):
    """Independent PyTorch forward decomposition, differentiated by autograd.

    Native aten::geqrf has no derivative. This is a reference implementation,
    not a native geqrf backward or a call into the FlagGems adjoint.
    """
    work = inp
    m, n = inp.shape[-2:]
    taus = []
    for j in range(min(m, n)):
        x = work[..., j:, j]
        alpha, tail = x[..., 0], x[..., 1:]
        x2 = tail.square().sum(-1)
        safe = x2 > 0
        norm = (alpha.square() + x2).sqrt()
        beta = torch.where(safe, -torch.where(alpha >= 0, 1.0, -1.0) * norm, alpha)
        divisor = torch.where(safe, alpha - beta, torch.ones_like(alpha))
        beta_safe = torch.where(safe, beta, torch.ones_like(beta))
        tau = torch.where(safe, (beta - alpha) / beta_safe, torch.zeros_like(beta))
        packed_tail = tail / divisor.unsqueeze(-1)
        v = torch.cat((torch.ones_like(alpha).unsqueeze(-1), packed_tail), -1)
        trailing = work[..., j:, j + 1 :]
        updated = trailing - (tau.unsqueeze(-1) * v).unsqueeze(-1) * (
            v.unsqueeze(-2) @ trailing
        )
        packed_col = torch.cat((beta.unsqueeze(-1), packed_tail), -1).unsqueeze(-1)
        bottom = torch.cat((work[..., j:, :j], packed_col, updated), -1)
        work = torch.cat((work[..., :j, :], bottom), -2)
        taus.append(tau)
    if not taus:
        return work, inp.new_empty((*inp.shape[:-2], 0))
    return work, torch.stack(taus, -1)
