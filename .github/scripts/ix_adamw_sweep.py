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

import faulthandler
import importlib
import math
import operator
from statistics import median
from time import perf_counter_ns

import torch
import triton

import flag_gems
from benchmark.test_fused_adamw_ import _build_inputs, _case_fn
from flag_gems.ops._fused_adamw_ import _fused_adamw_kernel
from tests.test_fused_adamw_ import _check, _inputs, _kwargs


def invoke(groups, kw, block, warps):
    p, g, m, v, mx, steps = groups
    n = p[0].numel()
    b1, b2 = kw["beta1"], kw["beta2"]
    _fused_adamw_kernel[(triton.cdiv(n, block),)](
        p[0],
        g[0],
        m[0],
        v[0],
        (mx or v)[0],
        steps[0],
        None,
        None,
        None,
        n,
        kw["lr"],
        b1,
        b2,
        1 - b1,
        1 - b2,
        math.log(b1),
        math.log(b2),
        kw["weight_decay"],
        kw["eps"],
        DOUBLE=False,
        TENSOR_LR=False,
        AMSGRAD=kw["amsgrad"],
        MAXIMIZE=False,
        HAS_GRAD_SCALE=False,
        HAS_FOUND_INF=False,
        BLOCK_SIZE=block,
        enable_fp_fusion=False,
        num_warps=warps,
    )


def bench(fn):
    return round(
        triton.testing.do_bench(fn, warmup=12, rep=40, return_mode="median") * 1000, 3
    )


def profile():
    ix = importlib.import_module("flag_gems.runtime.backend._iluvatar.fused_adamw")
    for index in [3, 4]:
        for plan in _case_fn(index, torch.float32):
            *groups, kw = _build_inputs(plan, torch.float32, "cuda", tensor_lr=False)
            main = sum(groups[:-1], [])
            steps = groups[-1]
            table = tuple(tuple(map(torch.Tensor.data_ptr, g)) for g in groups if g)

            def call():
                flag_gems._fused_adamw_(*groups, **kw)

            def host(fn):
                fn()
                vals = []
                for _ in range(35):
                    t = perf_counter_ns()
                    fn()
                    vals.append((perf_counter_ns() - t) / 1000)
                return round(median(vals), 2)

            print(
                "host",
                len(steps),
                kw["amsgrad"],
                "us",
                "group",
                host(
                    lambda: torch._C._group_tensors_by_device_and_dtype([main], False)
                ),
                "layout",
                host(lambda: set(map(operator.attrgetter("layout"), main))),
                "contig",
                host(lambda: all(map(torch.Tensor.is_contiguous, main))),
                "shape",
                host(lambda: tuple(map(operator.attrgetter("shape"), main))),
                "size",
                host(lambda: tuple(map(torch.Tensor.size, main))),
                "steps",
                host(
                    lambda: set(
                        map(operator.attrgetter("dtype", "device", "layout"), steps)
                    )
                ),
                "ptr",
                host(lambda: tuple(map(torch.Tensor.data_ptr, main))),
                "pin",
                host(
                    lambda: torch.tensor(
                        table, dtype=torch.int64, device="cpu", pin_memory=True
                    )
                ),
                "call",
                host(call),
                "event",
                bench(call),
                ix.__file__,
            )


def sweep():
    configs = [
        (1024, 4),
        (1024, 2),
        (512, 4),
        (512, 2),
        (512, 1),
        (256, 4),
        (256, 2),
        (256, 1),
        (128, 2),
        (128, 1),
        (2048, 4),
        (2048, 8),
        (1024, 1),
    ]
    for block, warps in configs:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for plan in _case_fn(1, dtype):
                *groups, kw = _build_inputs(plan, dtype, "cuda", tensor_lr=False)
                ams = kw["amsgrad"]
                print("check", dtype, ams, block, warps)

                def op(*args, **opts):
                    invoke(args, opts, block, warps)

                _check(
                    op,
                    _inputs(dtype, ams, shapes=[(65536,)]),
                    _kwargs(amsgrad=ams, maximize=False),
                )
                for r in range(2):
                    print(
                        "single",
                        dtype,
                        ams,
                        r,
                        block,
                        warps,
                        bench(lambda: invoke(groups, kw, block, warps)),
                    )


if __name__ == "__main__":
    faulthandler.dump_traceback_later(90, repeat=True)
    torch.set_num_threads(1)
    print("start profiling")
    profile()
    sweep()
