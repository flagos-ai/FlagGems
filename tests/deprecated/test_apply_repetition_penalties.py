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

from .. import accuracy_utils as utils
from .. import conftest as cfg


def _torch_ref(logits, prompt_mask, output_mask, penalties):
    for i in range(logits.shape[0]):
        m = prompt_mask[i] | output_mask[i]
        logits[i][m] = torch.where(
            logits[i][m] > 0, logits[i][m] / penalties[i], logits[i][m] * penalties[i]
        )


def _init_ref_fn():
    if flag_gems.vendor_name == "ascend":
        return _torch_ref, True
    if not torch.cuda.is_available():
        return None, False
    try:
        from vllm._custom_ops import apply_repetition_penalties as fn

        t, m = torch.randn(2, 1024, device="cuda"), torch.zeros(
            2, 1024, dtype=torch.bool, device="cuda"
        )
        fn(t, m, m, torch.full((2,), 1.2, device="cuda"))
        # A custom op whose kernel cannot run on this device can fail silently
        # and leave a device error that only surfaces on the next call that
        # needs a fresh memory segment.  Probe with a large allocation here so
        # such a device takes the fallback below instead of poisoning every
        # later test in the pytest process (import happens during collection).
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
        return fn, True
    except (ImportError, RuntimeError, AttributeError):
        return _torch_ref, True


_ref_fn, _REF_OK = _init_ref_fn()

if cfg.QUICK_MODE:
    _REP_PENALTY_CFG = {
        "shapes": [
            (1, 1024),
        ],
        "penalties": [1.0, 1.2],
        "device": torch.device(flag_gems.device),
    }
else:
    _REP_PENALTY_CFG = {
        "shapes": [
            (1, 1024),
            (1, 4096),
            (1, 8192),
            (8, 4096),
            (16, 4096),
            (32, 1024),
            (8, 8192),
        ],
        "penalties": [1.0, 1.2, 1.5],
        "device": torch.device(flag_gems.device),
    }


@pytest.mark.apply_repetition_penalties
@pytest.mark.skipif(not _REF_OK, reason="CUDA or Ascend device required")
@pytest.mark.parametrize("shape", _REP_PENALTY_CFG["shapes"])
@pytest.mark.parametrize("penalty", _REP_PENALTY_CFG["penalties"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mask_mode", ["random", "empty"])
def test_apply_repetition_penalty(shape, penalty, dtype, mask_mode):
    device = _REP_PENALTY_CFG["device"]

    logits = torch.randn(shape, dtype=dtype, device=device).contiguous()
    logits_ori = logits.clone()

    if mask_mode == "random":
        prompt_mask = torch.randint(0, 2, shape, dtype=torch.bool, device=device)
        output_mask = torch.randint(0, 2, shape, dtype=torch.bool, device=device)
    else:
        prompt_mask = torch.zeros(shape, dtype=torch.bool, device=device)
        output_mask = torch.zeros(shape, dtype=torch.bool, device=device)

    penalties = torch.full((shape[0],), penalty, dtype=dtype, device=device)

    logits_ref = logits.clone()
    _ref_fn(logits_ref, prompt_mask.clone(), output_mask.clone(), penalties.clone())
    ref = utils.to_reference(logits_ref, True).to(dtype)

    flag_gems.apply_repetition_penalties(logits, prompt_mask, output_mask, penalties)
    res = utils.to_reference(logits, True).to(dtype)

    utils.gems_assert_close(res, ref, dtype)

    has_mask = (prompt_mask | output_mask).any().item()
    should_modify = has_mask and penalty != 1.0
    if should_modify:
        assert not torch.equal(
            utils.to_reference(logits, True), utils.to_reference(logits_ori, True)
        ), "In-place not working"
    elif mask_mode == "empty":
        utils.gems_assert_close(
            res, utils.to_reference(logits_ori, True).to(dtype), dtype
        )
