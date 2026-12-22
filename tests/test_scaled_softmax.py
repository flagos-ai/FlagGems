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

import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    ATTN_HEADS = [2]
else:
    ATTN_HEADS = [2, 4, 8, 16, 32]

# Vendors whose reference is the plain torch softmax formulation below instead of
# NVIDIA TransformerEngine (unavailable on these backends).
TORCH_REFERENCE_VENDORS = ("enflame", "kunlunxin")

# Make sure every thread has same seed.
random.seed(time.time() // 100)


def _torch_scaled_softmax_forward(s, scale_factor):
    return torch.softmax(s * scale_factor, dim=-1)


def _torch_scaled_softmax_backward(grad_output, softmax_results, scale_factor):
    return (
        (grad_output - (grad_output * softmax_results).sum(dim=-1, keepdim=True))
        * softmax_results
        * scale_factor
    )


@pytest.mark.scaled_softmax_forward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("attn_heads", ATTN_HEADS)
@pytest.mark.parametrize("query_seq_len", [64, 128])
@pytest.mark.parametrize("key_seq_len", [128, 256, 512, 1024])
@pytest.mark.parametrize("scale_factor", [0.1])
def test_scaled_softmax_forward(
    batch_size, attn_heads, query_seq_len, key_seq_len, scale_factor, dtype
):
    s = torch.randn(
        (batch_size, attn_heads, query_seq_len, key_seq_len),
        dtype=dtype,
        device=flag_gems.device,
    )

    if flag_gems.vendor_name in TORCH_REFERENCE_VENDORS:
        p_ref = _torch_scaled_softmax_forward(s, scale_factor)
    else:
        try:
            from transformer_engine.pytorch import cpp_extensions as tex
        except ImportError:
            tex = None

        te_scaled_softmax_forward = getattr(tex, "scaled_softmax_forward", None)
        if te_scaled_softmax_forward is None:
            # TransformerEngine is unavailable; fall back to the torch
            # reference so the lane still validates the kernel.
            p_ref = _torch_scaled_softmax_forward(s, scale_factor)
        else:
            p_ref = te_scaled_softmax_forward(s, scale_factor)
    p_ref = utils.to_reference(p_ref)
    p = flag_gems.scaled_softmax_forward(s, scale_factor)

    utils.gems_assert_close(p, p_ref, dtype, equal_nan=True)


@pytest.mark.scaled_softmax_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("attn_heads", ATTN_HEADS)
@pytest.mark.parametrize("query_seq_len", [64, 128])
@pytest.mark.parametrize("key_seq_len", [128, 256, 512, 1024])
@pytest.mark.parametrize("scale_factor", [0.1])
def test_scaled_softmax_backward(
    batch_size, attn_heads, query_seq_len, key_seq_len, scale_factor, dtype
):
    out_grad = torch.randn(
        (batch_size, attn_heads, query_seq_len, key_seq_len),
        dtype=dtype,
        device=flag_gems.device,
    )
    s = torch.randn(
        (batch_size, attn_heads, query_seq_len, key_seq_len),
        dtype=dtype,
        device=flag_gems.device,
    )

    if flag_gems.vendor_name in TORCH_REFERENCE_VENDORS:
        p_ref = _torch_scaled_softmax_forward(s, scale_factor)
        te_scaled_softmax_backward = None
    else:
        try:
            from transformer_engine.pytorch import cpp_extensions as tex
        except ImportError:
            tex = None

        te_scaled_softmax_forward = getattr(tex, "scaled_softmax_forward", None)
        te_scaled_softmax_backward = getattr(tex, "scaled_softmax_backward", None)
        if te_scaled_softmax_forward is None or te_scaled_softmax_backward is None:
            # TransformerEngine is unavailable; use the torch reference for
            # both the softmax result and its backward.
            te_scaled_softmax_backward = None
            p_ref = _torch_scaled_softmax_forward(s, scale_factor)
        else:
            p_ref = te_scaled_softmax_forward(s, scale_factor)
    p = flag_gems.scaled_softmax_forward(s, scale_factor)
    in_grad = flag_gems.scaled_softmax_backward(out_grad, p, scale_factor)
    if te_scaled_softmax_backward is None:
        in_grad_ref = _torch_scaled_softmax_backward(out_grad, p_ref, scale_factor)
    else:
        in_grad_ref = te_scaled_softmax_backward(out_grad, p_ref, scale_factor)
    in_grad_ref = utils.to_reference(in_grad_ref)

    utils.gems_assert_close(
        in_grad, in_grad_ref, dtype, equal_nan=True, reduce_dim=s.shape[-1]
    )


@pytest.mark.scaled_softmax_forward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_softmax_forward_left_padded_keys(dtype):
    """A row whose first key tile is all -inf keeps finite probabilities (#12649)."""
    s = torch.randn((1, 2, 8, 4096), dtype=dtype, device=flag_gems.device)
    s[:, :, :, :2048] = float("-inf")
    scale_factor = 0.1

    p_ref = utils.to_reference(_torch_scaled_softmax_forward(s, scale_factor))
    p = flag_gems.scaled_softmax_forward(s, scale_factor)

    utils.gems_assert_close(p, p_ref, dtype, equal_nan=True)


@pytest.mark.scaled_softmax_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_softmax_backward_left_padded_keys(dtype):
    """The gradient of a left-padded row stays finite where the reference is (#12649)."""
    s = torch.randn((1, 2, 8, 4096), dtype=dtype, device=flag_gems.device)
    s[:, :, :, :2048] = float("-inf")
    scale_factor = 0.1
    out_grad = torch.randn_like(s)

    p_ref = _torch_scaled_softmax_forward(s, scale_factor)
    p = flag_gems.scaled_softmax_forward(s, scale_factor)
    in_grad = flag_gems.scaled_softmax_backward(out_grad, p, scale_factor)
    in_grad_ref = utils.to_reference(
        _torch_scaled_softmax_backward(out_grad, p_ref, scale_factor)
    )

    utils.gems_assert_close(
        in_grad, in_grad_ref, dtype, equal_nan=True, reduce_dim=s.shape[-1]
    )
