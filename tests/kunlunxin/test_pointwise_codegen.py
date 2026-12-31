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

import concurrent.futures
import os
import threading
from importlib import import_module
from pathlib import Path

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import cache_dir_path
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="requires Kunlunxin backend",
)


@pytest.fixture
def _isolated_code_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("FLAGGEMS_CACHE_DIR", str(tmp_path))
    cache_dir_path.cache_clear()
    try:
        yield tmp_path
    finally:
        cache_dir_path.cache_clear()


@pytest.mark.parametrize(
    "op_name, kernel_name",
    [
        pytest.param("sub", "sub_func", marks=pytest.mark.sub),
        pytest.param("true_divide_", "true_div_func", marks=pytest.mark.true_divide_),
    ],
)
def test_pointwise_module_atomic_and_single_instantiation(
    _isolated_code_cache, monkeypatch, op_name, kernel_name
):
    op = getattr(flag_gems, op_name)
    kernel = getattr(import_module(op.__module__), kernel_name)
    codegen = import_module(type(kernel).__module__)
    monkeypatch.setattr(kernel, "overloads", {})

    # Pre-seed the target file on disk, then clear in-memory overloads to
    # verify both atomic replacement (no empty-file window) and single codegen.
    path = Path(kernel.instantiate(4).__code__.co_filename)
    source = path.read_bytes()
    kernel.overloads.clear()

    ready = threading.Event()
    resume = threading.Event()
    codegen_calls = 0

    class PausedBuffer(codegen.IndentedBuffer):
        def getvalue(self):
            nonlocal codegen_calls
            codegen_calls += 1
            ready.set()
            assert resume.wait(timeout=10)
            return super().getvalue()

    monkeypatch.setattr(codegen, "IndentedBuffer", PausedBuffer)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(kernel.instantiate, 4)
        assert ready.wait(timeout=10)
        # Target path remains intact on disk while the writer prepares its buffer.
        assert path.read_bytes() == source
        # A concurrent second caller waits for the first rather than duplicating codegen.
        second = pool.submit(kernel.instantiate, 4)
        resume.set()
        fn1 = first.result(timeout=10)
        fn2 = second.result(timeout=10)

    assert codegen_calls == 1
    assert fn1 is fn2 is kernel.instantiate(4)


@pytest.mark.sub
@pytest.mark.true_divide_
def test_pointwise_concurrent_rank4_normalize_dispatch(_isolated_code_cache):
    klx_sub = import_module(flag_gems.sub.__module__)
    klx_div = import_module(flag_gems.true_divide_.__module__)

    saved_sub = dict(klx_sub.sub_func.overloads)
    saved_div = dict(klx_div.true_div_func.overloads)
    klx_sub.sub_func.overloads.pop(4, None)
    klx_div.true_div_func.overloads.pop(4, None)

    num_threads = 16
    dev = torch.device(flag_gems.device, 0)
    mean = torch.tensor([0.5, 0.25, 0.75], dtype=torch.float32, device=dev).view(
        1, 3, 1, 1
    )
    std = torch.tensor([0.25, 0.5, 0.125], dtype=torch.float32, device=dev).view(
        1, 3, 1, 1
    )
    imgs = [
        torch.rand(4, 3, 64, 64, dtype=torch.float32, device=dev)
        for _ in range(num_threads)
    ]
    mean_ref = utils.to_reference(mean)
    std_ref = utils.to_reference(std)
    refs = [(utils.to_reference(img) - mean_ref) / std_ref for img in imgs]
    torch_device_fn.synchronize()

    library = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    barrier = threading.Barrier(num_threads)
    try:
        flag_gems.only_enable(
            lib=library,
            include=["sub", "true_divide_"],
            registrar=flag_gems.GeneralOpRegistrar,
        )

        def _normalize(idx):
            barrier.wait()
            out = imgs[idx].sub(mean).div_(std)
            torch_device_fn.synchronize()
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
            outputs = list(pool.map(_normalize, range(num_threads)))
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous_registrar
        klx_sub.sub_func.overloads.update(saved_sub)
        klx_div.true_div_func.overloads.update(saved_div)

    for actual, expected in zip(outputs, refs):
        utils.gems_assert_close(actual, expected, torch.float32)


@pytest.mark.sub
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_pointwise_fork_resets_pid_and_overload_cache(
    _isolated_code_cache, monkeypatch
):
    klx_sub = import_module(flag_gems.sub.__module__)
    monkeypatch.setattr(klx_sub.sub_func, "overloads", {})

    parent_fn = klx_sub.sub_func.instantiate(4)
    parent_pid = klx_sub.sub_func.pid
    pid = os.fork()
    if pid == 0:
        ok = (
            klx_sub.sub_func.pid == os.getpid() != parent_pid
            and 4 not in klx_sub.sub_func.overloads
            and klx_sub.sub_func.instantiate(4) is not parent_fn
        )
        os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
