# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
import inspect
import json
import os
import subprocess
import sys
import traceback
from importlib import metadata
from pathlib import Path

import pytest
import torch
import triton

import flag_gems as fg

OP = "flash_attention_backward"
ROOT = Path.cwd()
device = getattr(torch, fg.device)
op = fg.flash_attention_backward


def record(**data):
    print(json.dumps(data, default=str), flush=True)


def describe(t):
    if not isinstance(t, torch.Tensor):
        return t
    return [str(t.device), str(t.dtype), list(t.shape), list(t.stride())]


def fingerprint():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    vendor = os.environ["VENDOR"]
    name = device.get_device_name(0)
    record(
        sha=sha,
        name=name,
        op=op.__module__,
        path=fg.__file__,
        route=inspect.getfile(op),
        python=sys.version,
        torch=torch.__version__,
        compiler=triton.__file__,
        triton=triton.__version__,
        flagtree=metadata.version(os.environ["TREE_PACKAGE"]),
        forward=torch.ops.aten._flash_attention_forward.default._schema,
        backward=torch.ops.aten._flash_attention_backward.default._schema,
    )
    assert sha == os.environ["EXPECTED_SHA"]
    assert fg.vendor_name == vendor and os.environ["MODEL"] in name
    assert Path(fg.__file__).resolve().is_relative_to(ROOT / "src")
    assert Path(inspect.getfile(op)).resolve().is_relative_to(ROOT / "src")
    assert Path(triton.__file__).resolve().is_relative_to(Path(os.environ["TREE_DIR"]))
    if sha == os.environ["CANDIDATE"]:
        expected = ROOT / "src/flag_gems/runtime/backend" / f"_{vendor}" / "ops"
        assert Path(inspect.getfile(op)).resolve() == expected / f"{OP}.py"


class Replay:
    def pytest_collection_finish(self, session):
        test = next(i.module for i in session.items if hasattr(i.module, "_reference"))
        original = test._reference
        forward = test._native_forward
        checked = test._flash_bwd_checked_call

        def forward_probe(case, q, k, v, bias, **kw):
            try:
                state = checked(
                    lambda *args: forward(case, *args, **kw), (q, k, v, bias)
                )
            except BaseException as exc:
                record(case=case, forward_error=repr(exc))
                raise
            record(
                case=case,
                forward_inputs_unchanged=True,
                state=[describe(t) for t in state[:6]],
            )
            return state

        def trace_call(fn, args, kwargs=None):
            result = checked(fn, args, kwargs)
            record(backward=str(fn), inputs_unchanged=True)
            return result

        def compare(case, route, *args, **kwargs):
            record(case=case, route=route)
            actual, expected = original(case, route, *args, **kwargs)
            for tag, x, y in zip(("dQ", "dK", "dV"), actual, expected):
                err = (x.cpu().double() - y.cpu().double()).abs()
                record(
                    gradient=tag,
                    max_error=err.max().item(),
                    finite=torch.isfinite(err).all().item(),
                )
            return actual, expected

        test._native_forward = forward_probe
        test._flash_bwd_checked_call = trace_call
        test._reference = compare


def ix():
    test = "tests/test_flash_attention_backward.py::test_flash_attention_backward_"
    nodes = [
        "native_dropout[mha-0.125-f16]",
        "native_dropout[gqa-causal-tail-0.25-f16]",
        "native_dropout[batch2-gqa-0.5-f16]",
        "native_dropout[long-causal-0.25-bf16]",
        "native_dropout[long-noncausal-0.5-f16]",
        "dim_sweep[f16-32]",
        "dim_sweep[f16-80]",
        "cpu_oracle[varlen-mixed-gqa-local-tail-d80-f16]",
        "cpu_oracle[dense-gqa-causal-local-negative-scale-d96-f16]",
    ]
    bench = "benchmark/test_flash_attention_backward.py::test_perf_flash_attention_backward_native_families"
    rc = pytest.main(
        ["-sv", "--tb=long", *(test + n for n in nodes)], plugins=[Replay()]
    )
    code = subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-sv",
            "--tb=long",
            "--level",
            "core",
            bench + "[varlen-p0-case1]",
            bench + "[varlen-dropout-case1]",
        ]
    )
    return rc or code


def mtt():
    from benchmark.test_flash_attention_backward import (
        flash_attention_backward_input_fn,
    )
    from tests import accuracy_utils
    from tests.test_flash_attention_backward import _flash_bwd_checked_call

    module = importlib.import_module(op.__module__)
    launches = []
    original = module._d128_launch

    def launch(*args, **kwargs):
        launches.append("SDK")
        return original(*args, **kwargs)

    module._d128_launch = launch
    failures = 0
    for dtype in (torch.float16, torch.bfloat16):
        for dim, length, causal in [
            (64, 1024, True),
            (128, 2048, False),
            (128, 2048, True),
            (128, 4096, True),
            (128, 8192, True),
        ]:
            launches.clear()
            torch.manual_seed(120344)
            config = (2, 16, length, length, dim, causal)
            try:
                *args, kw = next(
                    flash_attention_backward_input_fn(config, dtype, fg.device)
                )
                ref = _flash_bwd_checked_call(
                    torch.ops.aten._flash_attention_backward.default, args, kw
                )
                got = _flash_bwd_checked_call(op, args, kw)
                device.synchronize()
                record(
                    config=config,
                    dtype=dtype,
                    sdk=launches,
                    inputs_unchanged=True,
                    layout=[describe(x) for x in args[:6]],
                )
                assert launches, "Unexpected SDK fallback"
                for x, y in zip(got, ref):
                    accuracy_utils.gems_assert_close(x, y, dtype)
            except Exception:
                failures += 1
                traceback.print_exc()
    return int(bool(failures))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
        info = json.loads((root / "summary.json").read_text())["result"][OP]
        statuses = []
        for stage in ("accuracy", "performance"):
            result = info[stage]
            record(stage=stage, result=result)
            statuses.append(
                result["exit_code"] if result["exit_code"] is not None else 2
            )
            assert (root / OP / (stage + "_result.json")).is_file()
        for status in statuses:
            if status:
                sys.exit(status)
        sys.exit(0)
    try:
        fingerprint()
    except Exception:
        traceback.print_exc()
        sys.exit(86)
    torch.manual_seed(20261020)
    if fg.vendor_name == "iluvatar":
        sys.exit(ix())
    if fg.vendor_name == "mthreads":
        sys.exit(mtt())

    if fg.vendor_name == "ascend":
        node = "tests/test_flash_attention_backward.py::test_flash_attention_backward_cpu_oracle"
        sys.exit(
            pytest.main(
                [
                    "-sv",
                    "--tb=long",
                    node + "[varlen-mixed-causal-packed-lse-d8-f16]",
                    node + "[varlen-mixed-causal-packed-lse-d8-bf16]",
                ]
            )
        )
