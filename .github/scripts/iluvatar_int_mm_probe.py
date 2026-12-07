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
import importlib.metadata
import inspect
import json
import logging
import os
import sys
import traceback
from pathlib import Path

import torch
import triton
import triton.language as tl

import flag_gems

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ix")
op = importlib.import_module("flag_gems.ops.int_mm")
device = torch.cuda.get_device_name(0)
log.info("Python %s, torch %s, device %s", sys.version, torch.__version__, device)
log.info(
    "Triton %s %s, dot %s",
    triton.__version__,
    triton.__file__,
    inspect.signature(tl.dot),
)
log.info("FlagTree %s", importlib.metadata.version("flagtree-iluvatar"))
assert Path(triton.__file__).resolve().is_relative_to(Path("/opt/flagtree"))
assert importlib.metadata.version("flagtree-iluvatar") == "0.7.1.dev20261125"
log.info("Source SHA %s", os.environ["OPERATOR_SHA"])
log.info("FlagGems %s, operator %s", flag_gems.__file__, op.__file__)
assert "BI-V150" in device and flag_gems.vendor_name == "iluvatar"
assert Path(op.__file__).resolve() == Path("src/flag_gems/ops/int_mm.py").resolve()
assert flag_gems.int_mm is op.int_mm and flag_gems.int_mm_out is op.int_mm_out
assert op._BACKEND_LAUNCHER is op._launch_iluvatar
torch.manual_seed(42)
rows = []


def check(shape, tile, mode):
    m, n, k = shape
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-128, 128, (k, n), dtype=torch.int8, device="cuda")
    if k > 131071:
        a.fill_(-128)
        b.fill_(-128)
    out = torch.empty((m, n), dtype=torch.int32, device="cuda")
    args = (a, b, out, m, n, k)
    row = dict(shape=shape, tile=tile, mode=mode, strides=[a.stride(), b.stride()])
    rows.append(row)
    try:
        if mode == "outer":
            op._launch_outer(*args)
        else:
            bm, bn, bk, warps = tile
            op._launch_dot(
                *args,
                block_m=bm,
                block_n=bn,
                block_k=bk,
                num_warps=warps,
                explicit_out_dtype=mode == "explicit",
            )
        torch.cuda.synchronize()
        ref = (a.cpu().long() @ b.cpu().long()).int()
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
        row["equal"] = True
    except Exception:
        row["equal"] = False
        row["error"] = traceback.format_exc()
    log.info("%s", row)
    Path("../ix-results/probe.json").write_text(json.dumps(rows, indent=2))


small = (64, 64, 32, None)
medium = (64, 64, 64, None)
large = (128, 128, 64, 8)
check((3, 7, 5), small, "implicit")
for shape, tile in [
    ((32, 256, 256), small),
    ((64, 1024, 1024), medium),
    ((256, 2048, 2048), large),
]:
    check(shape, tile, "implicit")
for shape, tile in [
    ((3, 7, 5), small),
    ((32, 256, 256), small),
    ((64, 128, 64), medium),
    ((65, 67, 33), large),
    ((128, 128, 64), large),
]:
    check(shape, tile, "explicit")
check((1, 1, 131073), small, "outer")
for m, n, k in [(32, 256, 256), (64, 1024, 1024), (256, 2048, 2048)]:
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-128, 128, (k, n), dtype=torch.int8, device="cuda")
    ref = (a.cpu().long() @ b.cpu().long()).int()
    for name, fn in [
        ("native", torch._int_mm),
        ("gems", flag_gems.int_mm),
        ("native_out", torch.ops.aten._int_mm.out),
        ("gems_out", flag_gems.int_mm_out),
    ]:
        row = dict(shape=[m, n, k], mode=name)
        rows.append(row)
        try:
            if name.endswith("_out"):
                dst = torch.empty((m, n), dtype=torch.int32, device="cuda")
                value = fn(a, b, out=dst)
                assert value is dst
            else:
                value = fn(a, b)
            assert value.device == a.device
            torch.testing.assert_close(value.cpu(), ref, rtol=0, atol=0)
            row["equal"] = True
        except Exception:
            row["equal"] = False
            row["error"] = traceback.format_exc()
        log.info("%s", row)
        Path("../ix-results/probe.json").write_text(json.dumps(rows, indent=2))
assert all(row["equal"] for row in rows if row["mode"] != "implicit")
