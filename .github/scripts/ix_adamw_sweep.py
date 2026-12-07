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

import importlib
import math
from statistics import median
from time import perf_counter_ns

import torch
import triton
import triton.language as tl

import flag_gems
from benchmark.test_fused_adamw_ import _build_inputs, _case_fn
from flag_gems.ops._fused_adamw_ import _adamw_update
from tests.test_fused_adamw_ import _check, _inputs, _kwargs


@triton.jit(
    do_not_specialize=[
        "count",
        "lr",
        "b1",
        "b2",
        "c1",
        "c2",
        "l1",
        "l2",
        "decay",
        "eps",
    ]
)
def _packed(
    meta,
    count,
    lr,
    b1,
    b2,
    c1,
    c2,
    l1,
    l2,
    decay,
    eps,
    TYPE: tl.constexpr,
    AMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    p = tl.load(meta + i).to(tl.pointer_type(TYPE))
    g = tl.load(meta + count + i).to(tl.pointer_type(TYPE))
    m = tl.load(meta + 2 * count + i).to(tl.pointer_type(TYPE))
    v = tl.load(meta + 3 * count + i).to(tl.pointer_type(TYPE))
    mx = v
    if AMS:
        mx = tl.load(meta + 4 * count + i).to(tl.pointer_type(TYPE))
    step = tl.load(meta + 5 * count + i).to(tl.pointer_type(tl.float32))
    n = tl.load(meta + 6 * count + i)
    _adamw_update(
        i - i,
        p,
        g,
        m,
        v,
        mx,
        step,
        None,
        None,
        None,
        n,
        lr,
        b1,
        b2,
        c1,
        c2,
        l1,
        l2,
        decay,
        eps,
        False,
        False,
        AMS,
        False,
        False,
        False,
        BLOCK,
    )


def encode(groups):
    p, g, m, v, mx, s = groups
    return tuple(
        tuple(map(torch.Tensor.data_ptr, x)) for x in (p, g, m, v, mx or v, s)
    ) + (tuple(map(torch.Tensor.numel, p)),)


def upload(rows):
    return torch.tensor(rows, device="cpu", dtype=torch.int64, pin_memory=True).to(
        "cuda", non_blocking=True
    )


def invoke(groups, kw, meta, warps):
    b1, b2 = kw["beta1"], kw["beta2"]
    count = len(groups[0])
    tp = {
        torch.float16: tl.float16,
        torch.float32: tl.float32,
        torch.bfloat16: tl.bfloat16,
    }[groups[0][0].dtype]
    block = triton.next_power_of_2(groups[0][0].numel())
    _packed[(count,)](
        meta,
        count,
        kw["lr"],
        b1,
        b2,
        1 - b1,
        1 - b2,
        math.log(b1),
        math.log(b2),
        kw["weight_decay"],
        kw["eps"],
        tp,
        kw["amsgrad"],
        block,
        enable_fp_fusion=False,
        num_warps=warps,
    )


def wall(fn):
    stamps = []
    torch.cuda.synchronize()
    for _ in range(9):
        t = perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        stamps.append((perf_counter_ns() - t) / 1000)
    return round(median(stamps), 2)


def timed(fn):
    return round(
        triton.testing.do_bench(fn, warmup=15, rep=60, return_mode="median") * 1000, 3
    )


def profile(groups, kw):
    mod = importlib.import_module("flag_gems.ops._fused_adamw_")
    original = mod._adamw_flat_kernel
    times = []

    class Clock:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def launch(*a, **k):
                start = perf_counter_ns()
                self.fn[grid](*a, **k)
                times.append((start, perf_counter_ns()))

            return launch

    mod._adamw_flat_kernel = lambda *a: Clock(original(*a))
    metrics = []
    try:
        for _ in range(7):
            times.clear()
            start = perf_counter_ns()
            flag_gems._fused_adamw_(*groups, **kw)
            end = perf_counter_ns()
            torch.cuda.synchronize()
            metrics.append(
                [
                    (times[0][0] - start) / 1000,
                    sum(y - x for x, y in times) / 1000,
                    (end - start) / 1000,
                ]
            )
    finally:
        mod._adamw_flat_kernel = original
    print(
        "profile_us first_launch_prep sum_jit host_total",
        len(times),
        [round(median(x), 1) for x in zip(*metrics)],
    )


def run():
    torch.manual_seed(123)
    for index in (3, 4):
        for ams in (False, True):
            dtype = torch.float32
            plan = list(_case_fn(index, dtype))[int(ams)]
            *groups, kw = _build_inputs(plan, dtype, "cuda", tensor_lr=False)
            count = len(groups[0])
            sizes = [tuple(t.shape) for t in groups[0]]
            old = lambda: flag_gems._fused_adamw_(*groups, **kw)
            native = lambda: torch.ops.aten._fused_adamw_.default(*groups, **kw)
            _check(
                flag_gems._fused_adamw_,
                _inputs(dtype, ams, shapes=sizes),
                _kwargs(amsgrad=ams),
            )
            print(
                "input",
                count,
                ams,
                "old_event_wall",
                timed(old),
                wall(old),
                "native",
                timed(native),
                wall(native),
            )
            profile(groups, kw)
            rows = encode(groups)
            image = upload(rows)
            print(
                "pack_wall",
                wall(lambda: encode(groups)),
                "h2d_wall",
                wall(lambda: upload(rows)),
            )
            for w in (1, 2, 4):

                def fresh(*args, **kwargs):
                    invoke(args, kwargs, upload(encode(args)), w)

                _check(fresh, _inputs(dtype, ams, shapes=sizes), _kwargs(amsgrad=ams))
                kernel = lambda: invoke(groups, kw, image, w)
                full = lambda: fresh(*groups, **kw)
                print(
                    "warps",
                    w,
                    "resident_event_wall",
                    timed(kernel),
                    wall(kernel),
                    "packed_event_wall",
                    timed(full),
                    wall(full),
                )


if __name__ == "__main__":
    run()
