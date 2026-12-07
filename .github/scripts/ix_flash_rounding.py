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
    # Compare the same saved state, with one rounding / ordering decision per trial.
    raw = src.replace(partial, chunk).replace("if NATIVE_D128:", "if True:")
    yield "base128", raw
    eq = raw.replace(before, grouped).replace(
        "DIM == 128 and not DROPOUT", "DIM == 128"
    )
    eq = eq.replace("if DIM == 128:", "if True:").replace(
        "tl.static_range(0, 8)", f"tl.static_range(0, {dim // 16})"
    )
    yield f"group{dim}", eq
    normal = "((BM // 16 - 1 - row // 16) * 16 + row % 16)"
    for label, variant in (("std", raw), ("group", eq)):
        suffix = f"{label}{dim}"
        yield "tritonexp" + suffix, variant.replace("libdevice.exp2(", "tl.exp2(")
        yield "fma" + suffix, variant.replace(
            '"enable_fp_fusion": False', '"enable_fp_fusion": True'
        )
        yield "exp_ln" + suffix, variant.replace(
            "libdevice.exp2(\n            (scores * scale) * 1.4426950408889634 + lse[:, None]\n        )",
            "libdevice.exp(scores * scale + lse[:, None] * 0.6931471805599453)",
        )
        if dim == 128:
            yield "natural" + suffix, variant.replace(normal, "row")
            yield "reverse" + suffix, variant.replace(
                "for tile in range(lo // BM, tl.cdiv(tl.maximum(hi, 0), BM)):",
                "for pos in range(lo // BM, tl.cdiv(tl.maximum(hi, 0), BM)):\n"
                "            tile = tl.cdiv(tl.maximum(hi, 0), BM) - 1 - pos + lo // BM",
            )
            yield "acc" + suffix, variant.replace(
                "dk_head += tl.dot(tl.trans(ds.to(q.dtype)), q)",
                "dk_head = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_head)",
            )
            yield "tile16" + suffix, variant.replace(
                "tile, num_warps = 32, 4", "tile, num_warps = 16, 2"
            )
            yield "tile64" + suffix, variant.replace(
                "tile, num_warps = 32, 4", "tile, num_warps = 64, 4"
            )
        else:
            yield "acc" + suffix, variant.replace(
                "dq_partial += tl.dot(ds.to(q.dtype), k)",
                "dq_partial = tl.dot(ds.to(q.dtype), k, dq_partial)",
            )
            yield "tile128" + suffix, variant.replace("BN=tile,", "BN=128,").replace(
                "triton.cdiv(max_k, tile)", "triton.cdiv(max_k, 128)"
            )
            yield "fused_ds" + suffix, variant.replace(
                "ds = p * (dp - delta[:, None])", "ds = p * dp - p * delta[:, None]"
            )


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
