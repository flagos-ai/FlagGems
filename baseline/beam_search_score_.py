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


"""NVIDIA native baseline for `beam_search_score_`.

Mirrors benchmark/test_beam_search_score.py (BeamSearchScoreBenchmark):
    op_name     = "beam_search_score_"
    torch_op    = lambda log_probs, beam_scores:
                      log_probs + beam_scores.unsqueeze(-1)
    dtypes      = consts.FLOAT_DTYPES, one per parametrize case
    is_inplace  = True
    shapes      = DEFAULT_SHAPES, hard-coded in the class because
                  init_user_config is overridden to skip core_shapes.yaml
    inputs      = (log_probs[batch, vocab], beam_scores[batch])

There is no aten beam_search_score: it is a FlagGems fused operator, and the
benchmark's reference is a broadcast add.  The device work is a single
aten::add.Tensor -- the unsqueeze is a metadata-only view that launches no
kernel -- but it cannot be moved out of the timed call: the benchmark passes
beam_scores with shape [batch], so config() has to record [batch], and a
build_inputs that handed over the [batch, 1] view instead would record a shape
the consumer never asks for and the lookup would miss it.  Expressing this
reference therefore needs two calls inside native(), which the no-stitching
rule does not allow, so native() returns None and the collector skips it.

The shapes and inputs below are kept complete so that the day torch gains a
single interface for this (or the rule changes), only native() has to change.
"""

import torch

OP_NAME = "beam_search_score_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = (
    "torch has no beam_search_score operator: the benchmark's reference is "
    "log_probs + beam_scores.unsqueeze(-1).  The timed device work is a "
    "single aten::add.Tensor, but the unsqueeze cannot leave native() "
    "without recording a shape the consumer never passes, and a stitched "
    "baseline is not permitted."
)

# BeamSearchScoreBenchmark.DEFAULT_SHAPES: (batch_size, vocab_size).
_SHAPES = [(16, 512), (32, 1024), (64, 2048), (128, 4096), (256, 8192)]


def native():
    # No single standard torch interface for this operator; see
    # NATIVE_UNAVAILABLE_REASON.  Returning None makes the collector skip it
    # rather than time a composition.
    return None


def grid():
    return [{"shape": list(s)} for s in _SHAPES]


def key_shape(binding):
    return list(binding["shape"])


def build_inputs(binding, dtype, device):
    batch_size, vocab_size = binding["shape"]
    log_probs = torch.randn((batch_size, vocab_size), dtype=dtype, device=device)
    beam_scores = torch.randn((batch_size,), dtype=dtype, device=device)
    return (log_probs, beam_scores), {}


def config(binding, dtype):
    batch_size, vocab_size = binding["shape"]
    dt = str(dtype)
    return {
        "inputs": {
            "args": [
                {"shape": [batch_size, vocab_size], "dtype": dt},
                {"shape": [batch_size], "dtype": dt},
            ],
            "kwargs": {},
        },
        "outputs": {"out": {"shape": [batch_size, vocab_size], "dtype": dt}},
        "dims": {"shape": [batch_size, vocab_size]},
    }
