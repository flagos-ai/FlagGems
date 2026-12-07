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
    assert flag_gems._fused_adamw_ is op._fused_adamw_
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


if __name__ == "__main__":
    main(sys.argv[1])
