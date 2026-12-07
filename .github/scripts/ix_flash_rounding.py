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
    raw = src.replace(partial, chunk).replace("if NATIVE_D128:", "if True:")
    yield "base128", raw
    g = raw.replace(before, grouped).replace("DIM == 128 and not DROPOUT", "DIM == 128")
    g = g.replace("if DIM == 128:", "if True:").replace(
        "tl.static_range(0, 8)", f"tl.static_range(0, {dim // 16})"
    )
    yield f"group{dim}", g
    z = "(scores * scale) * 1.4426950408889634 + lse[:, None]"
    for label, variant in (("std", raw), ("group", g)):
        suffix = f"{label}{dim}"
        for k, expr in [
            ("fma", "tl.fma(scores * scale, 1.4426950408889634, lse[:, None])"),
            ("fma2", "tl.fma(scores, scale_log2, lse[:, None])"),
            ("logfirst", "(scores * 1.4426950408889634) * scale + lse[:, None]"),
            ("mul", "scores * scale_log2 + lse[:, None]"),
            (
                "ln",
                "(scores * scale + lse[:, None] * 0.6931471805599453) * 1.4426950408889634",
            ),
        ]:
            yield k + suffix, variant.replace(z, expr)
        if dim == 80:
            yield "keep" + suffix, variant.replace(
                "dp *= drop_scale", "dp -= delta[:, None] * (1.0 - threshold)"
            ).replace("ds = p * (dp - delta[:, None])", "ds = p * dp * drop_scale")
            yield "keep2" + suffix, variant.replace(
                "dp *= drop_scale", "dp -= delta[:, None] * (1.0 - threshold)"
            ).replace("ds = p * (dp - delta[:, None])", "ds = (p * drop_scale) * dp")
            yield "keep3" + suffix, variant.replace(
                "dp *= drop_scale", "dp -= delta[:, None] * (1.0 - threshold)"
            ).replace("ds = p * (dp - delta[:, None])", "ds = p * (dp * drop_scale)")
        else:
            yield "ds" + suffix, variant.replace(
                "ds = p * (dp - delta[:, None])", "ds = p * dp - p * delta[:, None]"
            )
            yield "fused" + suffix, variant.replace(
                "ds = p * (dp - delta[:, None])",
                "ds = tl.fma(p, dp, -(p * delta[:, None]))",
            )
            yield "scaled" + suffix, variant.replace(
                "dk_head += tl.dot(tl.trans(ds.to(q.dtype)), q)",
                "dk_head += tl.dot(tl.trans((ds * scale).to(q.dtype)), q)",
            ).replace(
                "dk += (dk_head * scale).to(k.dtype).to(tl.float32)",
                "dk += dk_head.to(k.dtype).to(tl.float32)",
            )
    # Split the row product into a power-of-two lane reduction followed by a block sum.
    start = raw.index("    # The native MR RowSum")
    for width in (2, 4, 8, 16, 32, 64):
        if dim % width:
            continue
        for mode in ("parallel", "series"):
            body = f"""
    lane = tl.arange(0, {width})
    delta = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM,{width}),0,tl.float32)
    for group in tl.static_range(0, {dim // width}):
        col = group * {width} + lane
        a = tl.load(OUT + base[:, None] + col[None, :], rows[:, None], 0).to(tl.float32)
        b = tl.load(DO + base[:, None] + col[None, :], rows[:, None], 0).to(tl.float32)
"""
            if mode == "parallel":
                body += "        acc += a*b\n    delta = tl.sum(acc, 1)\n"
            else:
                body += "        delta += tl.sum(a*b, 1)\n"
            yield f"r{mode}{width}d{dim}", g[:start] + body + g[
                g.index("    return delta", start) :
            ]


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
            again = test._backward(case, q, k, v, do, bias, state, native=True)
            record(native_repeat=[torch.equal(x, y) for x, y in zip(expected, again)])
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
nodes = ["batch2-gqa-0.5-f16", "long-causal-0.25-bf16"]
sys.exit(
    pytest.main(
        ["-sv", "--tb=short", *(f"{test}[{n}]" for n in nodes)], plugins=[Trials()]
    )
)
