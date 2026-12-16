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

"""Benchmark placeholder for ``le_backward_``.

``le`` (and therefore its in-place backward form) produces a boolean
comparison that carries no gradient; ``tests/test_le.py`` pins that
non-differentiability. There is no device kernel to time, so this file only
records the operator's absence from the performance surface rather than
timing a fabricated implementation.
"""

import pytest
import torch

from . import base, consts, utils


def _le_backward__input_fn(shape, cur_dtype, device):
    # the "backward" of a comparison has no meaningful numeric contract; feed
    # the forward operands so the placeholder still exercises the harness
    inp = utils.generate_tensor_input(shape, cur_dtype, device)
    other = utils.generate_tensor_input(shape, cur_dtype, device)
    yield inp, other


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skip(
    reason="le_backward_ has no gradient to compute: le returns a boolean "
    "comparison and is non-differentiable (see tests/test_le.py)"
)
@pytest.mark.le_backward_
def test_le_backward_():
    bench = base.GenericBenchmark(
        op_name="le_backward_",
        input_fn=_le_backward__input_fn,
        torch_op=torch.le,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
