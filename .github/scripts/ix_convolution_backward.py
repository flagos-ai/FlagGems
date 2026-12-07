# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
#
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


"""Replay the BI-V150 cases on shared inputs, then audit optest output."""

import importlib
import importlib.metadata
import inspect
import json
import logging
import os
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ix")
artifacts = Path(os.environ["RESULTS"])
op = "convolution_backward"


def cases():
    for dtype in ("float16", "bfloat16", "float32"):
        for transposed in (False, True):
            yield dtype, transposed, 4, 16, 32, (128,), 3
        yield dtype, False, 4, 16, 32, (32, 32), 3
    yield "float32", True, 1, 3, 5, (3, 3, 3), 5


def replay():
    import torch
    import triton

    import flag_gems
    from tests.test_convolution_backward import _reference, gems_assert_close

    root = Path.cwd()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    name = torch.cuda.get_device_name(0)
    compiler = {
        d.name: d.version
        for d in importlib.metadata.distributions()
        if (d.name or "").lower().startswith(("flagtree", "triton"))
    }
    source = Path(inspect.getfile(flag_gems.convolution_backward)).resolve()
    log.info(
        "sha=%s device=%s torch=%s python=%s", sha, name, torch.__version__, sys.version
    )
    log.info(
        "FlagTree=%s Triton=%s %s Gems=%s op=%s",
        compiler,
        triton.__version__,
        triton.__file__,
        flag_gems.__file__,
        source,
    )
    assert sha == os.environ[root.name.upper() + "_SHA"]
    assert source == root / "src/flag_gems/ops/convolution_backward.py"
    assert Path(flag_gems.__file__).resolve().is_relative_to(root / "src")
    assert flag_gems.vendor_name == "iluvatar" and "V150" in name
    if os.environ["COMPILER_DIR"] != "/opt/flagtree":
        assert importlib.metadata.version("flagtree-iluvatar") == "0.7.1.dev20261125"
    assert (
        Path(triton.__file__).resolve().is_relative_to(Path(os.environ["COMPILER_DIR"]))
    )

    module = importlib.import_module("flag_gems.ops.convolution_backward")
    launch = module._launch_gradient
    snapshots = {}

    def record(kernel, grid, *args, **kwargs):
        kernel_name = kernel.jit_function.__name__
        log.info("kernel=%s grid=%s meta=%s", kernel_name, grid, args[3:])
        if kernel is module._merge_weight_gradient:
            snapshots["partials"] = args[0].cpu()
        return launch(kernel, grid, *args, **kwargs)

    module._launch_gradient = record
    torch.manual_seed(189)
    errors = 0
    for idx, (dt, trans, n, ci, co, spatial, k) in enumerate(cases()):
        path = artifacts / f"inputs-{idx}.pt"
        if not path.exists():
            dim = len(spatial)
            channels = (ci, co) if trans else (co, ci)
            out = spatial if k == 3 else (7,) * dim
            x, w, go = [
                torch.randn(shape, dtype=getattr(torch, dt))
                for shape in [
                    (n, ci, *spatial),
                    (*channels, *((k,) * dim)),
                    (n, co, *out),
                ]
            ]
            params = ([co] if k == 3 else None, [1], [int(k == 3)], [1], trans, [0], 1)
            torch.save((go, x, w, *params), path)
        saved = torch.load(path, weights_only=True)
        args = (*(t.cuda() for t in saved[:3]), *saved[3:])
        log.info(
            "case=%d %s transposed=%s shapes/strides=%s",
            idx,
            dt,
            trans,
            [(list(t.shape), t.stride()) for t in args[:3]],
        )
        reference = _reference(args)
        for mask in (
            (True, True, True),
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ):
            snapshots.clear()
            try:
                outputs = flag_gems.convolution_backward(*args, mask)
                for key, value, ref, requested in zip(
                    ("dx", "dw", "db"), outputs, reference, mask
                ):
                    if not requested:
                        assert value is None
                        continue
                    snapshots[key] = value.cpu()
                    try:
                        gems_assert_close(snapshots[key], ref, args[0].dtype)
                        log.info("case=%d mask=%s %s passed", idx, mask, key)
                    except AssertionError:
                        log.exception("case=%d mask=%s %s failed", idx, mask, key)
                        errors += 1
                if all(mask):
                    torch.save(
                        (snapshots, reference), artifacts / f"{root.name}-{idx}.pt"
                    )
            except Exception:
                log.exception("case=%d mask=%s runtime failure", idx, mask)
                errors += 1
    return int(errors > 0)


def audit(folder):
    record = json.loads((folder / "summary.json").read_text())["result"][op]
    codes = []
    for stage in ("accuracy", "performance"):
        data = record[stage]
        log.info(
            "%s %s exit=%s seconds=%s",
            folder.name,
            stage,
            data["exit_code"],
            data["duration"],
        )
        codes.append(data["exit_code"])
    acc = json.loads((folder / op / "accuracy_result.json").read_text())
    perf = json.loads((folder / op / "performance_result.json").read_text())[op]
    pairs = [(d["dtype"], r) for d in perf["details"] for r in d["result"]]
    ratios = [
        r["latency_base"] / r["latency"]
        for _, r in pairs
        if r["latency"]
        and r["latency_base"]
        and r["latency_base"] > 0
        and r["latency"] > 0
    ]
    failed = [key for key, value in acc.items() if value["result"] == "failed"]
    log.info(
        "failed=%s cases=%d rows=%d pairs=%d", failed, len(acc), len(pairs), len(ratios)
    )
    if ratios:
        log.info(
            "native/Gems mean=%f min=%f max=%f",
            statistics.mean(ratios),
            min(ratios),
            max(ratios),
        )
    assert len(pairs) == 144 and all(row["latency"] for _, row in pairs)
    assert len(acc) >= 778
    return next((code for code in codes if code), int(bool(failed)))


if __name__ == "__main__":
    try:
        sys.exit(replay() if len(sys.argv) == 1 else audit(Path(sys.argv[1])))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
