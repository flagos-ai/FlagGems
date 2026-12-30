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

from .. import base, consts

vendor_name = flag_gems.vendor_name


def _torch_apply_repetition_penalties(
    logits, prompt_mask, output_mask, repetition_penalties
):
    mask = prompt_mask | output_mask
    pens = repetition_penalties.unsqueeze(1).expand_as(logits)
    updated = torch.where(logits > 0, logits / pens, logits * pens)
    logits[mask] = updated[mask]


class RepetitionPenaltyBenchmark(base.Benchmark):
    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name, torch_op, dtypes)
        self.gems_op = None

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 1024),
            (1, 4096),
            (1, 8192),
            (8, 4096),
            (16, 4096),
            (32, 1024),
            (8, 8192),
            (64, 32000),
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            num_seqs, _ = shape
            yield (
                torch.randn(shape, dtype=dtype, device=self.device),
                torch.randint(0, 2, shape, dtype=torch.bool, device=self.device),
                torch.randint(0, 2, shape, dtype=torch.bool, device=self.device),
                torch.empty(num_seqs, dtype=dtype, device=self.device).uniform_(
                    1.0, 2.0
                ),
            )

    def set_gems(self, gems_op):
        self.gems_op = gems_op


UNSUPPORTED_VENDORS = {
    "metax",
    "kunlunxin",
    "mthreads",
    "hygon",
    "cambricon",
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(vendor_name in UNSUPPORTED_VENDORS, reason="Vendor not supported")
@pytest.mark.apply_repetition_penalties
def test_apply_repetition_penalties():
    try:
        from vllm._custom_ops import apply_repetition_penalties as ref_op
    except (ImportError, AttributeError):
        ref_op = _torch_apply_repetition_penalties

    bench = RepetitionPenaltyBenchmark(
        op_name="apply_repetition_penalties",
        torch_op=ref_op,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.apply_repetition_penalties)
    bench.run()
