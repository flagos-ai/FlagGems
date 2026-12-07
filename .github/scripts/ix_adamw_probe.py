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

import faulthandler
import hashlib
import importlib
import importlib.metadata as md
import inspect
import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def copy_one(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    p16,
    p17,
    p18,
    p19,
    p20,
    p21,
    p22,
    p23,
    p24,
    p25,
    p26,
    p27,
    p28,
    p29,
    p30,
    p31,
    src,
):
    tl.store(p0, tl.load(src))


def main(mode):
    from triton.runtime.jit import get_corex_sme

    if mode in ("overflow", "control"):
        x = torch.ones((2, 32), device="cuda")
        y = torch.zeros(64, device="cuda")
        args = [y] * 32 + [x if mode == "overflow" else x.view(-1)]
        print("mode", mode, "use_sme", get_corex_sme(args, [("ptr",)] * 33))
        copy_one[(1,)](*args)
        torch.cuda.synchronize()
        assert y[0].item() == 1
        return

    from triton._C import libtriton
    from triton.backends.iluvatar import compiler

    import flag_gems

    print(sys.version, sys.executable, torch.__version__, triton.__version__)
    print(
        torch.cuda.get_device_properties(0),
        triton.runtime.driver.active.get_current_target(),
    )
    print("selected vendor", flag_gems.vendor_name, "operator", flag_gems._fused_adamw_)
    print("TRITON_DISABLE_SME", os.getenv("TRITON_DISABLE_SME"))
    assert flag_gems.vendor_name == "iluvatar"
    root = Path.cwd().resolve()
    op = importlib.import_module("flag_gems.ops._fused_adamw_")
    entry = inspect.getmodule(flag_gems._fused_adamw_)
    if root.name == "candidate":
        expected = root / "src/flag_gems/runtime/backend/_iluvatar/ops/_fused_adamw_.py"
        assert Path(entry.__file__).resolve() == expected
        generic = Path(op.__file__).resolve()
        assert hashlib.sha256(generic.read_bytes()).hexdigest() == (
            "75060c2937388369c27131f63d8fca915f4b5475bf258d9b0217519d95fae835"
        )
        exports = importlib.import_module("_iluvatar.ops")
        assert importlib.import_module("_iluvatar.ops._fused_adamw_") is entry
        for name, aten in (
            ("_fused_adamw_", "_fused_adamw_"),
            ("_fused_adamw__tensor_lr", "_fused_adamw_.tensor_lr"),
        ):
            fn = getattr(flag_gems, name)
            assert name in exports.__all__
            assert fn is getattr(exports, name) is getattr(entry, name)
            assert fn is not getattr(op, name)
            assert any(
                row[0] == aten and row[1] is fn for row in flag_gems._FULL_CONFIG
            )
            print("IX registered", aten, fn.__module__, fn.__name__)
        for module in (entry, exports):
            path = Path(module.__file__).resolve()
            with path.open("rb") as f:
                print("IX source", path, hashlib.file_digest(f, "sha256").hexdigest())
    else:
        assert root.name == "parent"
        assert entry is op
    assert Path(op.__file__).resolve().is_relative_to(root / "src")
    for d in md.distributions():
        if d.name.lower().startswith(("flagtree", "triton", "flag-gems", "torch")):
            print(d.name, d.version, d.locate_file(""))
    for m in (
        flag_gems,
        op,
        torch,
        triton,
        inspect.getmodule(get_corex_sme),
        compiler,
        libtriton,
    ):
        path = Path(m.__file__).resolve()
        with path.open("rb") as f:
            print(m.__name__, path, hashlib.file_digest(f, "sha256").hexdigest())
    print(inspect.getsource(get_corex_sme))
    print(compiler.tle.passes.add_optimize_local_pointer_async_stores.__doc__)
    assert md.version("flagtree-iluvatar") == "0.7.1.dev20261125"
    helper = root / "src/flag_gems/runtime/backend/_iluvatar/fused_adamw.py"
    if helper.is_file():
        print(
            "IX implementation", helper, hashlib.sha256(helper.read_bytes()).hexdigest()
        )
    if mode == "lists":
        check_lists()
        return
    if mode == "wall":
        measure_wall()
        return
    if mode == "fingerprint":
        return

    from benchmark.test_fused_adamw_ import ADAMW_WORKLOADS
    from tests.test_fused_adamw_ import _check, _inputs, _kwargs

    torch.manual_seed(1234)
    if mode == "native":
        native = torch.ops.aten._fused_adamw_.default
        print(torch._C._dispatch_dump_table("aten::_fused_adamw_"))
        assert torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::_fused_adamw_", "CUDA"
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for ams in (False, True):
                groups = _inputs(dtype, ams, shapes=[(32, 64)] * 10)
                _check(native, groups, _kwargs(amsgrad=ams, weight_decay=0.01))
                print("native checked", dtype, ams)
        return
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for ams in (False, True):
            groups = _inputs(dtype, ams, shapes=ADAMW_WORKLOADS[-1][1])
            _check(
                flag_gems._fused_adamw_, groups, _kwargs(amsgrad=ams, weight_decay=0.01)
            )
            print("heterogeneous passed", dtype, ams)
        groups = _inputs(dtype, True, "transpose", shapes=[(32, 64)] * 10)
        kw = _kwargs(
            amsgrad=True,
            maximize=True,
            grad_scale=torch.tensor(4.0, device="cuda"),
            found_inf=torch.tensor(0.0, device="cuda"),
        )
        _check(flag_gems._fused_adamw_, groups, kw)
        kw["found_inf"].fill_(1)
        _check(flag_gems._fused_adamw_, groups, kw)
        print("transposed AMP + found_inf passed", dtype)


def check_lists():
    import flag_gems
    from tests.test_fused_adamw_ import (
        _assert_groups,
        _check,
        _clone,
        _inputs,
        _kwargs,
        _reference,
    )

    _stage_table = inspect.getmodule(flag_gems._fused_adamw_)._stage_table
    torch.set_num_threads(1)
    torch.manual_seed(237)
    op = flag_gems._fused_adamw_
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for ams in (False, True):
            for count, n in ((64, 257), (256, 33)):
                groups = _inputs(dtype, ams, shapes=[(n,)] * count)
                kw = _kwargs(amsgrad=ams, weight_decay=0.01)
                _check(op, groups, kw)
                _check(op, groups, dict(kw, lr=0.0004, maximize=True))
                print("nonzero list", dtype, count, ams, "two updates passed")
    _stage_table.cache_clear()
    groups = _inputs(torch.float32, True, shapes=[(64,)] * 64)
    kw = _kwargs(amsgrad=True)
    _check(op, groups, kw)
    _check(op, groups, dict(kw, lr=0.006, maximize=True))
    assert _stage_table.cache_info().hits == 1
    for group in groups[:5]:
        group[5] = group[5][:33]
    _check(op, groups, kw)
    groups[1][8] = groups[1][8].clone()
    _check(op, groups, kw)
    assert _stage_table.cache_info().misses == 3
    assert _stage_table.cache_info().currsize == 1
    print("table reuse, resizing at the same address and one changed gradient passed")
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for n in (1024, 1025, 65536, 131072, 131073):
            for ams in (False, True):
                groups = _inputs(dtype, ams, shapes=[(n,)])
                _check(op, groups, _kwargs(amsgrad=ams))
    print("medium single-tensor launch and boundary checks passed")
    for n in (1, 32, 65):
        shape = (64, 32) if n == 1 else (4, 8)
        for bad in ("shape", "stride", "step", "beta", "dtype"):
            groups = _inputs(torch.float32, True, shapes=[shape] * n)
            kw = _kwargs(amsgrad=True)
            if bad == "shape":
                groups[1][-1] = groups[1][-1].view(-1)
            elif bad == "stride":
                groups[3][-1] = groups[3][-1].t().contiguous().t()
            elif bad == "step":
                groups[5][-1] = groups[5][-1].long()
            elif bad == "beta":
                kw["beta2"] = 1.0
            else:
                groups[1][-1] = groups[1][-1].half()
            before = _clone(groups)
            try:
                op(*groups, **kw)
            except (ValueError, RuntimeError, TypeError):
                _assert_groups(groups, before)
            else:
                raise AssertionError((n, bad))
    print("malformed lists rejected before updates")
    held = []
    for offset in (1, 3):
        groups = _inputs(
            torch.float32, True, shapes=[(i % 8 + 1, 17) for i in range(65)]
        )
        guards = []
        for group in groups:
            for i, x in enumerate(group):
                base = torch.full(
                    (x.numel() + offset + 1,), 7.0, device="cuda", dtype=x.dtype
                )
                group[i] = base[offset:-1].view(x.shape).copy_(x)
                guards.append(base)
        held.append(groups)
        _check(op, groups, _kwargs(amsgrad=True))
        for base in guards:
            assert base[0].item() == 7.0 and base[-1].item() == 7.0
    print("fresh addresses, ragged offsets and guards passed")
    for size in (32, 63, 65, 129):
        groups = _inputs(
            torch.float32, True, mixed=True, shapes=[(7, 9)] * size + [(0,)]
        )
        kw = _kwargs(
            amsgrad=True,
            maximize=True,
            grad_scale=torch.tensor(2.0, device="cuda"),
            found_inf=torch.tensor(0.0, device="cuda"),
        )
        _check(op, groups, kw)
        kw["found_inf"].fill_(1.0)
        _check(op, groups, kw)
    print("mixed moments, empty tail, maximize, AMP and found_inf passed")
    groups = _inputs(torch.float32, True, shapes=[(33,)] * 64)
    kw = _kwargs(amsgrad=True)
    _stage_table.cache_clear()
    _check(op, groups, kw)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _check(op, groups, kw)
    torch.cuda.current_stream().wait_stream(stream)
    _check(op, groups, kw)
    assert _stage_table.cache_info().misses == 3
    before = _stage_table.cache_info()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(*groups, **kw)
    for _ in range(2):
        expected = _clone(groups, "cpu")
        _reference(expected, **kw)
        graph.replay()
        torch.cuda.synchronize()
        _assert_groups(groups, expected)
    assert _stage_table.cache_info() == before
    print("alternate stream and two graph replays passed")


def measure_wall():
    from statistics import median
    from time import perf_counter_ns

    import flag_gems
    from benchmark.test_fused_adamw_ import _build_inputs, _case_fn

    for index in (3, 4):
        for plan in _case_fn(index, torch.float32):
            *groups, kw = _build_inputs(plan, torch.float32, "cuda", tensor_lr=False)
            for name, op in (
                ("native", torch.ops.aten._fused_adamw_.default),
                ("gems", flag_gems._fused_adamw_),
            ):
                for _ in range(5):
                    op(*groups, **kw)
                torch.cuda.synchronize()
                times = []
                for _ in range(21):
                    t = perf_counter_ns()
                    op(*groups, **kw)
                    torch.cuda.synchronize()
                    times.append((perf_counter_ns() - t) / 1000)
                print("wall_us", name, len(groups[0]), kw["amsgrad"], median(times))


if __name__ == "__main__":
    if sys.argv[1] == "fingerprint":
        faulthandler.dump_traceback_later(30, repeat=True)
    try:
        main(sys.argv[1])
    finally:
        faulthandler.cancel_dump_traceback_later()
