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

from . import base, consts, utils


def huber_loss_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    target = utils.generate_tensor_input(shape, dtype, device)
    yield inp, target

    if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
        yield inp, target, {"reduction": "mean"}
        yield inp, target, {"reduction": "sum"}
        yield inp, target, {"reduction": "none"}


def huber_loss_out_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    target = utils.generate_tensor_input(shape, dtype, device)
    # The default reduction is mean, so aten::huber_loss.out writes a 0-dim
    # tensor; the same buffer is reused for every timed iteration the way the
    # other out= benchmarks do.
    out = torch.empty((), dtype=dtype, device=device)
    yield inp, target, {"out": out}


@pytest.mark.huber_loss
def test_huber_loss():
    bench = base.GenericBenchmark2DOnly(
        op_name="huber_loss",
        input_fn=huber_loss_input_fn,
        torch_op=torch.nn.functional.huber_loss,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


# ``huber_loss_out`` is a distinct operator id with no benchmark of its own, so
# tools/run_tests.py reported NOTFOUND for the performance stage. Measure the
# real out= path against aten instead of reusing the base case, whose record is
# stored under the ``huber_loss`` id.
@pytest.mark.huber_loss_out
def test_huber_loss_out():
    bench = base.GenericBenchmark2DOnly(
        op_name="huber_loss_out",
        input_fn=huber_loss_out_input_fn,
        torch_op=torch.ops.aten.huber_loss.out,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
