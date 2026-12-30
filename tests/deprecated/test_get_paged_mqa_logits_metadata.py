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

import pytest
import torch

import flag_gems

from .. import conftest as cfg

random.seed(42)

ASCEND_TEST_NUM_SMS = 80

try:
    from vllm.utils.deep_gemm import get_num_sms, get_paged_mqa_logits_metadata
    from vllm.utils.import_utils import has_deep_gemm

    DEEPGEMM_AVAILABLE = has_deep_gemm()
except Exception:
    DEEPGEMM_AVAILABLE = False

# DeepGEMM's SM90 schedule always splits KV into 256-token chunks and its
# metadata entry point only accepts ``block_kv == 64`` (the paged-cache page
# size).  Keep the native comparison to that one case; every other block size
# is checked against the CPU mirror below.
DEEPGEMM_REFERENCE = bool(
    flag_gems.vendor_name != "ascend"
    and DEEPGEMM_AVAILABLE
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 9
)

SPLIT_KV = 256


def _cpu_reference(context_lens_2d, num_sms):
    """CPU mirror of DeepGEMM's SM90 paged-MQA schedule.

    A sequence of ``ctx`` tokens is cut into ``ceil(ctx / 256)`` KV splits, and
    a 2D input is scheduled in groups of two decode slots (``num_next_n_atoms``
    groups of ``next_n_atom`` tokens).  The remainder is handed to the last SMs
    (``pivot`` allocation), and row ``num_sms`` is the end sentinel.
    """
    next_n = context_lens_2d.shape[1]
    next_n_atom = 1 if next_n == 1 else 2
    num_next_n_atoms = (next_n + next_n_atom - 1) // next_n_atom

    lens = context_lens_2d[:, -1].to(torch.int64)
    batch_size = int(lens.numel())
    num_segs = torch.div(lens + SPLIT_KV - 1, SPLIT_KV, rounding_mode="floor")
    raw_prefix = torch.cumsum(num_segs, dim=0)
    scaled_prefix = raw_prefix * num_next_n_atoms
    total = int(scaled_prefix[-1]) if batch_size else 0

    q, r = divmod(total, num_sms)
    pivot = num_sms - r
    out = torch.zeros((num_sms + 1, 2), dtype=torch.int32)
    for sm in range(num_sms):
        start = sm * q + (sm - pivot if sm > pivot else 0)
        q_idx = int((scaled_prefix <= start).sum())
        previous = int(raw_prefix[q_idx - 1]) if q_idx > 0 else 0
        if q_idx < batch_size:
            num_segs_q = int(raw_prefix[q_idx]) - previous
        else:
            num_segs_q = 0
        offset = start - previous * num_next_n_atoms
        atom_idx = offset // num_segs_q if num_segs_q > 0 else 0
        kv_split_idx = offset % num_segs_q if num_segs_q > 0 else 0
        out[sm, 0] = q_idx * num_next_n_atoms + atom_idx
        out[sm, 1] = kv_split_idx
    out[num_sms, 0] = batch_size * num_next_n_atoms
    out[num_sms, 1] = 0
    return out


def _reference(context_lens_2d, block_kv, num_sms):
    if DEEPGEMM_REFERENCE and block_kv == 64:
        return get_paged_mqa_logits_metadata(context_lens_2d, block_kv, num_sms)
    # vLLM's DeepGEMM plugin does not accept this block size (or is not
    # installed); the schedule is fully specified, so use the CPU mirror.
    return _cpu_reference(context_lens_2d.cpu(), num_sms)


# On Ascend use the existing CPU reference and a fixed scheduling width.
pytestmark = pytest.mark.skipif(
    not DEEPGEMM_REFERENCE
    and not torch.cuda.is_available()
    and flag_gems.vendor_name != "ascend",
    reason="vllm with deep_gemm (or a CUDA/Ascend device) is required.",
)

# Shape configs for QUICK_MODE
if cfg.QUICK_MODE:
    BATCH_NEXTN_SHAPES = [(4, 1)]
else:
    BATCH_NEXTN_SHAPES = [(4, 1), (2, 2)]


@pytest.mark.get_paged_mqa_logits_metadata
@pytest.mark.parametrize("batch_size, next_n", BATCH_NEXTN_SHAPES)
@pytest.mark.parametrize("avg_ctx_len", [1024, 2048])
@pytest.mark.parametrize("block_kv", [64, 256])
def test_get_paged_mqa_logits_metadata(batch_size, next_n, avg_ctx_len, block_kv):
    context_lens_2d = (
        torch.randint(
            int(0.8 * avg_ctx_len), int(1.2 * avg_ctx_len), (batch_size, next_n)
        )
        .to(flag_gems.device)
        .to(torch.int32)
    )

    if flag_gems.vendor_name == "ascend":
        num_sms = ASCEND_TEST_NUM_SMS
    elif DEEPGEMM_REFERENCE:
        num_sms = get_num_sms()
    else:
        num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count

    ref = _reference(context_lens_2d, block_kv, num_sms)
    res = flag_gems.get_paged_mqa_logits_metadata(context_lens_2d, block_kv, num_sms)

    assert torch.equal(ref.cpu(), res.cpu())
