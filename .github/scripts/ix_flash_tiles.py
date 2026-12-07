# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded on-device timing of dense tile candidates, outside formal optest."""

import importlib.util
import inspect
import os
import statistics
import sys
import traceback
from pathlib import Path

import torch
from flash_attention_backward_probe import fingerprint, record

import flag_gems as fg
from benchmark.test_flash_attention_backward import flash_attention_backward_input_fn
from tests import accuracy_utils

fingerprint()
original = fg.flash_attention_backward
src = Path(inspect.getfile(original)).read_text()
temp = Path(os.environ["RUNNER_TEMP"]) / "ix-tiles"
temp.mkdir(exist_ok=True)


def load(label, code):
    path = temp / (label + ".py")
    path.write_text(code)
    spec = importlib.util.spec_from_file_location(label, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[label] = mod
    spec.loader.exec_module(mod)
    return mod.flash_attention_backward


def bench(fn, args, kw):
    for _ in range(4):
        fn(*args, **kw)
    values = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(10):
            fn(*args, **kw)
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 10)
    return statistics.median(values)


def variants():
    yield "base", original
    small = src.replace(".to(tl.int64)", ".to(tl.int32)")
    yield "int32", load("int32", small)
    for bm, bn, w, s in [
        (64, 64, 4, 2),
        (64, 64, 8, 1),
        (128, 64, 4, 1),
        (64, 128, 4, 1),
        (128, 128, 8, 1),
        (128, 64, 8, 1),
        (64, 128, 8, 1),
    ]:
        code = (
            small.replace("triton.cdiv(max_q, tile)", f"triton.cdiv(max_q, {bm})")
            .replace("triton.cdiv(max_k, tile)", f"triton.cdiv(max_k, {bn})")
            .replace("BM=tile,", f"BM={bm},")
            .replace("BN=tile,", f"BN={bn},")
            .replace("num_warps=num_warps,", f"num_warps={w},")
            .replace("num_stages=1,", f"num_stages={s},")
        )
        label = f"t{bm}_{bn}_{w}_{s}"
        yield label, load(label, code)


failures = 0
options = list(variants())
for dtype in [torch.float16, torch.bfloat16]:
    for causal in (True, False):
        torch.manual_seed(1224)
        config = (2, 16, 2048, 2048, 128, causal)
        *args, kw = next(flash_attention_backward_input_fn(config, dtype, fg.device))
        ref = torch.ops.aten._flash_attention_backward.default(*args, **kw)
        old = original(*args, **kw)
        for label, fn in options:
            try:
                got = fn(*args, **kw)
                same = [torch.equal(x, y) for x, y in zip(got, old)]
                passed = []
                for x, y in zip(got, ref):
                    try:
                        accuracy_utils.gems_assert_close(x.cpu(), y.cpu(), dtype)
                        passed.append(True)
                    except AssertionError:
                        passed.append(False)
                record(
                    tile=label,
                    dtype=dtype,
                    causal=causal,
                    same=same,
                    native=passed,
                    ms=bench(fn, args, kw),
                )
                if not all(passed):
                    failures += 1
            except Exception:
                traceback.print_exc()
                failures += 1
sys.exit(int(bool(failures)))
