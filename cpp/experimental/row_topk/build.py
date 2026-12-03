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

"""Build the optional FP32/BF16 row selection extension in a source checkout."""

import argparse
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


def run(command, cwd):
    subprocess.run([str(arg) for arg in command], cwd=cwd, check=True)


def build(backend):
    musa = backend == "musa"
    source = Path(__file__).resolve().parent
    root = Path(
        os.environ.get("MUSA_HOME" if musa else "CUDA_HOME", "/usr/local/" + backend)
    )
    include = [Path(p) for p in include_paths()] + [root / "include"]
    libraries = [Path(p) for p in library_paths()] + [root / "lib64"]
    cxx = os.environ.get("CXX", "g++")
    host_flags = []
    if musa:
        import torch_musa

        package = Path(torch_musa.__file__).resolve().parent
        include += [
            package.parent,
            package / "share/torch_musa/include",
            Path(sysconfig.get_path("include")),
        ]
        libraries.append(package / "lib")
        host_flags.append("-DFG_MUSA")
        compiler = [root / "bin/mcc", "-x", "musa", "--offload-arch=mp_31", "-fPIC"]
        runtime_libs = [
            str(p) for p in sorted((package / "lib").glob("*.so")) if "musa" in p.name
        ]
    else:
        libraries.append(root / "targets/x86_64-linux/lib")
        compiler = [
            root / "bin/nvcc",
            "--compiler-bindir",
            shutil.which(cxx) or cxx,
            "-arch=sm_90",
            "-Xcompiler=-fPIC",
        ]
        runtime_libs = ["-lc10_cuda", "-lcudart"]

    vendor = "_mthreads" if musa else "_nvidia"
    destination = source.parents[2] / "src/flag_gems/runtime/backend" / vendor / "ops"
    host_standard = (
        "-std=c++20"
        if torch.torch_version.TorchVersion(torch.__version__) >= (2, 14)
        else "-std=c++17"
    )
    with tempfile.TemporaryDirectory(prefix="flag-gems-row-topk-") as tmp:
        temp = Path(tmp)
        kernels = "libflag_gems_row_topk_kernels.so"
        extension = "libflag_gems_row_topk.so"
        unit = source / ("select_small.mu" if musa else "select_small.cu")
        run([*compiler, "-std=c++17", "-O3", "-shared", unit, "-o", kernels], temp)
        run(
            [
                cxx,
                "-O2",
                host_standard,
                "-fPIC",
                "-shared",
                source / "select_aten.cpp",
                "-o",
                extension,
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
                *host_flags,
                *["-I" + str(p) for p in include],
                *["-L" + str(p) for p in libraries],
                "-L.",
                "-Wl,-rpath,$ORIGIN",
                "-lflag_gems_row_topk_kernels",
                "-ltorch_cpu",
                "-lc10",
                "-ltorch",
                *runtime_libs,
            ],
            temp,
        )
        for name in (kernels, extension):
            shutil.copy2(temp / name, destination / name)
    print(f"Installed the {backend} row TopK extension in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cuda", "musa"])
    build(parser.parse_args().backend)
