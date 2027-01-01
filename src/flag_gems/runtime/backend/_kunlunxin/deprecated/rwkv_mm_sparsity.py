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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def rwkv_mm_sparsity_kernel(
    K,
    V,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_K)[:, None]
    vp = V + rows * N + cols[None, :]
    if USE_DOT:
        acc = tl.zeros((1, BLOCK_N), dtype=tl.float32)
    else:
        kp = K + rows
        acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for i in range(0, tl.cdiv(M, BLOCK_K)):
        if M % BLOCK_K == 0 and N % BLOCK_N == 0:
            b = tl.load(vp).to(tl.float32)
        else:
            valid = (i * BLOCK_K + rows < M) & (cols[None, :] < N)
            b = tl.load(vp, mask=valid, other=0.0).to(tl.float32)
        if USE_DOT:
            a = tl.load(K + i * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.float32)
            acc += tl.dot(a[None, :], b, allow_tf32=False)
        else:
            # Long FP32 dots on P800 introduce a bias for nonnegative k.
            # Sum interleaved products independently before reducing the tile.
            a = tl.load(kp).to(tl.float32)
            acc += a * b
            kp += BLOCK_K
        vp += BLOCK_K * N
    if USE_DOT:
        result = tl.reshape(acc, (BLOCK_N,))
    else:
        result = tl.sum(acc, axis=0)
    if N % BLOCK_N == 0:
        tl.store(Out + cols, result)
    else:
        tl.store(Out + cols, result, mask=cols < N)


def rwkv_mm_sparsity(k: torch.Tensor, v: torch.Tensor):
    assert k.dim() == 1 and v.dim() == 2
    assert k.size(0) == v.size(0)
    m, n = v.shape
    if not m:
        return torch.zeros(n, device=k.device, dtype=k.dtype)
    output = torch.empty(n, device=k.device, dtype=k.dtype)
    if not n:
        return output

    block_k = 128
    use_dot = k.dtype == v.dtype and k.dtype in (torch.float16, torch.bfloat16)
    block_n = 256 if use_dot else 512
    with torch_device_fn.device(k.device):
        if m % block_k:
            # Pad only the vector. The matrix load masks the final partial tile.
            padded = torch.zeros(
                triton.cdiv(m, block_k) * block_k, device=k.device, dtype=k.dtype
            )
            padded[:m].copy_(k)
            k = padded
        rwkv_mm_sparsity_kernel[(triton.cdiv(n, block_n),)](
            k.contiguous(), v.contiguous(), output, m, n, block_k, block_n, use_dot
        )
    return output
