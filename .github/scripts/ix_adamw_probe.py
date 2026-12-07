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

"""Observe the PR coverage process without importing the device stack early."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

START = time.monotonic()
OUT = Path(os.environ["IX_OUT"])


def log(message):
    print(
        f"[IX pid={os.getpid()} +{time.monotonic() - START:.3f}s] {message}", flush=True
    )


def pytest_load_initial_conftests(early_config, parser, args):
    log(f"loading initial conftests {args!r}")


def pytest_sessionstart(session):
    log("session start")
    for name in (
        "torch",
        "triton",
        "triton._C.libtriton",
        "triton.backends.iluvatar.compiler",
        "flag_gems",
        "_iluvatar.ops._fused_adamw_",
    ):
        module = sys.modules.get(name)
        log(
            f"{name} {getattr(module, '__version__', '')} {getattr(module, '__file__', None)}"
        )
    helper = sys.modules.get("_iluvatar.ops.cholesky_solve_helper")
    if helper is not None:
        path = Path(helper.__file__)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        log(f"loaded helper {path} sha256={digest}")
    gems = sys.modules.get("flag_gems")
    for name in ("_fused_adamw_", "_fused_adamw__tensor_lr"):
        fn = getattr(gems, name, None)
        module = sys.modules.get(getattr(fn, "__module__", ""))
        path = getattr(module, "__file__", None)
        if path:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            log(f"route {name} {path} sha256={digest}")


def pytest_collectstart(collector):
    if collector.__class__.__name__ == "Module":
        log(f"collect {collector.nodeid}")


def pytest_collection_finish(session):
    log(f"collection finished selected={len(session.items)}")
    (OUT / "selected.json").write_text(
        json.dumps([i.nodeid for i in session.items], indent=2)
    )


def pytest_runtest_logstart(nodeid, location):
    log(f"start {nodeid}")


def pytest_runtest_logreport(report):
    with (OUT / "progress.jsonl").open("a") as stream:
        print(
            json.dumps(
                [
                    time.time(),
                    report.nodeid,
                    report.when,
                    report.outcome,
                    report.duration,
                ]
            ),
            file=stream,
        )
    if report.failed and not (OUT / "first-failure.log").exists():
        (OUT / "first-failure.log").write_text(report.longreprtext)


def pytest_sessionfinish(session, exitstatus):
    log(f"pytest session finish rc={exitstatus}")
    (OUT / "pytest.rc").write_text(str(int(exitstatus)) + "\n")
