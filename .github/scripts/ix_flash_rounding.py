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
    if dim != 128:
        yield "partial", raw
        yield "keep", raw.replace(
            "dp *= drop_scale", "dp -= delta[:, None] * (1.0 - threshold)"
        ).replace("ds = p * (dp - delta[:, None])", "ds = p * dp * drop_scale")
        yield "keep3", raw.replace(
            "dp *= drop_scale", "dp -= delta[:, None] * (1.0 - threshold)"
        ).replace("ds = p * (dp - delta[:, None])", "ds = p * (dp * drop_scale)")
        return
    g = raw.replace(before, grouped).replace("DIM == 128 and not DROPOUT", "DIM == 128")
    start = g.index("    # The native MR RowSum")
    body = """
    lane = tl.arange(0, 8)
    acc = tl.full((BM,8),0,tl.float32)
    for group in tl.static_range(0, 16):
        col = group * 8 + lane
        a = tl.load(OUT + base[:, None] + col[None, :], rows[:, None], 0).to(tl.float32)
        b = tl.load(DO + base[:, None] + col[None, :], rows[:, None], 0).to(tl.float32)
        acc += a*b
    delta = tl.sum(acc, 1)
"""
    g = g[:start] + body + g[g.index("    return delta", start) :]
    yield "lane8", g
    row = "((BM // 16 - 1 - row // 16) * 16 + row % 16)"
    original = "dk_head += tl.dot(tl.trans(ds.to(q.dtype)), q)"
    for tile in [16, 32, 64]:
        for direction in ["normal", "reverse", "reverse16", "swizzle8"]:
            if tile == 16 and direction == "reverse16":
                continue
            v = g.replace("tile, num_warps = 32, 4", f"tile, num_warps = {tile}, 4")
            if direction != "reverse16":
                v = v.replace(row, "row" if direction != "swizzle8" else "(row ^ 8)")
            if direction == "reverse":
                v = v.replace(
                    "for tile in range(lo // BM, tl.cdiv(tl.maximum(hi, 0), BM)):",
                    "for pos in range(lo // BM, tl.cdiv(tl.maximum(hi, 0), BM)):\n"
                    "            tile = tl.cdiv(tl.maximum(hi, 0), BM) - 1 - pos + lo // BM",
                )
            suffix = f"{tile}{direction}"
            yield "plain" + suffix, v
            yield "acc" + suffix, v.replace(
                original, "dk_head = tl.dot(tl.trans(ds.to(q.dtype)), q, dk_head)"
            )
            if tile == 32:
                yield "trans" + suffix, v.replace(
                    original, "dk_head += tl.trans(tl.dot(tl.trans(q), ds.to(q.dtype)))"
                )
    yield "scalar", g.replace(
        original,
        "dk_head += tl.dot(tl.trans(ds.to(q.dtype).to(tl.float32)), q.to(tl.float32), input_precision='ieee')",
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
            again = test._backward(case, q, k, v, do, bias, state, native=True)
            record(native_repeat=[torch.equal(x, y) for x, y in zip(expected, again)])
            if case.dim == 128:
                qh = case.hq // case.hk
                km, vm = (t.repeat_interleave(qh, dim=2) for t in (k, v))
                mha = case._replace(hk=case.hq)
                target = test._backward(mha, q, km, vm, do, bias, state, native=True)
                reduced = (
                    target[1]
                    .view(*k.shape[:3], qh, k.size(-1))
                    .float()
                    .sum(3)
                    .to(q.dtype)
                )
                record(native_gqa_diff=int((reduced != expected[1]).sum().item()))
            for label, code in variants(case.dim):
                try:
                    fg.flash_attention_backward = load(label, code)
                    got = test._backward(case, q, k, v, do, bias, state, native=False)
                    if case.dim == 128 and label == "lane8":
                        x = test._backward(
                            mha, q, km, vm, do, bias, state, native=False
                        )
                        for tag, u, ref in zip(("dq", "dk", "dv"), x, target):
                            entries = (u != ref).nonzero()[:20].tolist()
                            record(
                                split=tag,
                                values=[
                                    (i, u[tuple(i)].item(), ref[tuple(i)].item())
                                    for i in entries
                                ],
                            )
                        for tag, u, ref in zip(("dq", "dk", "dv"), got, expected):
                            entries = (u != ref).nonzero()[:20].tolist()
                            record(
                                merged=tag,
                                values=[
                                    (i, u[tuple(i)].item(), ref[tuple(i)].item())
                                    for i in entries
                                ],
                            )
                        for j in range(q.size(1)):
                            one = torch.zeros_like(do)
                            one[:, j] = do[:, j]
                            single = test._backward(
                                mha, q, km, vm, one, bias, state, native=True
                            )
                            check = test._backward(
                                mha, q, km, vm, one, bias, state, native=False
                            )
                            bad = (single[1] != check[1]).nonzero()[:10].tolist()
                            if bad:
                                record(
                                    row=j,
                                    values=[
                                        (
                                            i,
                                            single[1][tuple(i)].item(),
                                            check[1][tuple(i)].item(),
                                        )
                                        for i in bad
                                    ],
                                )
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
