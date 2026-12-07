# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Re-evaluate fixed inputs with independent rounding hypotheses, outside optest."""

import importlib.util
import inspect
import os
import sys
import traceback
from pathlib import Path

import pytest
import torch
from flash_attention_backward_probe import fingerprint, record

import flag_gems as fg

original = fg.flash_attention_backward
src = Path(inspect.getfile(original)).read_text()
temp = Path(os.environ["RUNNER_TEMP"]) / "ix-variants"
temp.mkdir(exist_ok=True)
partial = "(DIM == 128 or (DIM == 80 and not DROPOUT))"
chunk = "(DIM == 128 or DIM == 80 or (DIM == 96 and DROPOUT))"
grouped = """if DIM == 128:
                    delta = _corex_rowsum128_grouped(
                        O, DO, ((q0 + qm) * HQ + head) * DIM, qm < sq, BM
                    )
                else:
                    delta = _aten_flash_delta(
                        o, do, O, DO, ((q0 + qm) * HQ + head) * DIM, qm < sq, DIM, BM
                    )"""
before = """delta = _aten_flash_delta(
                    o, do, O, DO, ((q0 + qm) * HQ + head) * DIM, qm < sq, DIM, BM
                )"""


def variants(dim):
    yield "original", src
    if dim == 128:
        yield "grouped", src.replace(before, grouped).replace(
            "DIM == 128 and not DROPOUT", "DIM == 128"
        )
        yield "exp", src.replace("if NATIVE_D128:", "if False:")
        yield "gqa", src.replace(
            "dk += (dk_head * scale).to(k.dtype).to(tl.float32)",
            "dk += dk_head * scale",
        ).replace("dv += dv_head.to(v.dtype).to(tl.float32)", "dv += dv_head")
        yield "64tile", src.replace(
            "tile, num_warps = 32, 4", "tile, num_warps = 64, 4"
        )
    else:
        rounded = src.replace(partial, chunk)
        yield "partial128", rounded
        yield "partial64", rounded.replace("BN) % 128", "BN) % 64")
        yield "partial256", rounded.replace("BN) % 128", "BN) % 256")
        yield "partial128_exp", rounded.replace("if NATIVE_D128:", "if True:")
        yield "partial128_tile64", rounded.replace(
            "tile, num_warps = 32, 4", "tile, num_warps = 64, 4"
        )
    yield "fma", src.replace('"enable_fp_fusion": False', '"enable_fp_fusion": True')


cache = {}


def load(label, code):
    if label == "original":
        return original
    if label not in cache:
        assert code != src
        path = temp / (label + ".py")
        path.write_text(code)
        spec = importlib.util.spec_from_file_location(label, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[label] = mod
        spec.loader.exec_module(mod)
        cache[label] = mod.flash_attention_backward
    return cache[label]


class Trials:
    def pytest_collection_finish(self, session):
        test = next(i.module for i in session.items if hasattr(i.module, "_reference"))
        reference = test._reference

        def compare(case, route, q, k, v, do, bias=None, state=None):
            actual, expected = reference(case, route, q, k, v, do, bias, state)
            for label, code in variants(case.dim):
                try:
                    fg.flash_attention_backward = load(label, code)
                    got = test._backward(case, q, k, v, do, bias, state, native=False)
                    for tag, x, y in zip(("dq", "dk", "dv"), got, expected):
                        error = (x.cpu().float() - y.cpu().float()).abs()
                        try:
                            test.utils.gems_assert_close(x.cpu(), y.cpu(), q.dtype)
                            passed = True
                        except AssertionError:
                            passed = False
                        record(
                            trial=label,
                            dim=case.dim,
                            dtype=q.dtype,
                            p=case.dropout,
                            grad=tag,
                            passed=passed,
                            maxerr=error.max().item(),
                            unequal=error.count_nonzero().item(),
                        )
                except Exception:
                    traceback.print_exc()
                finally:
                    fg.flash_attention_backward = original
            return actual, expected

        test._reference = compare


fingerprint()
torch.manual_seed(20261020)
test = "tests/test_flash_attention_backward.py::test_flash_attention_backward_native_dropout"
nodes = ["batch2-gqa-0.5-f16"] + [
    f"long-{causal}-{p}-{dtype}"
    for causal in ["causal", "noncausal"]
    for p in [0.125, 0.25, 0.5]
    for dtype in ["f16", "bf16"]
]
sys.exit(
    pytest.main(
        ["-sv", "--tb=short", *(f"{test}[{n}]" for n in nodes)], plugins=[Trials()]
    )
)
