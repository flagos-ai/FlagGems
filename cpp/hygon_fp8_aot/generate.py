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

"""Compile the built-in gfx938 inference policy without loading a device driver."""

import ast
import sys
from pathlib import Path
from types import ModuleType

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from link import link, verify_args
from policy import load, select
from triton.backends.compiler import GPUTarget
from triton.language.extra.hip import libdevice

_TARGET = GPUTarget("hip", "gfx938", 64)
_DTYPES = {
    torch.float8_e4m3fn: "*fp8e4nv",
    torch.float32: "*fp32",
    torch.bfloat16: "*bf16",
}


def kernels(path):
    # Keep the original filename and line numbers for Triton's source inspection.
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(ref, ast.Attribute) and ref.attr == "jit"
            for decorator in node.decorator_list
            for ref in ast.walk(decorator)
        )
    ]
    module = ModuleType("hygon_fp8_kernels")
    vars(module).update(
        triton=triton, tl=tl, tle=tle, hcu_libdevice=libdevice, __file__=str(path)
    )
    exec(compile(tree, str(path), "exec"), vars(module))
    return module


class Record:
    """Collect actual _pipeline arguments on meta tensors, including ASM/CON."""

    def __init__(self, fn, launches):
        self.fn = fn
        self.launches = launches

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            fn = self.fn
            options = {k: kwargs.pop(k) for k in list(kwargs) if k not in fn.arg_names}
            options.setdefault("num_stages", 2)
            if fn.__name__ == "_buffered_gemm":
                options["gemm_buffer_mode"] = "sync"
            bound = fn.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            types = []
            constants = []
            attrs = []
            scalars = []
            for i, v in enumerate(bound.arguments.values()):
                if isinstance(v, torch.Tensor):
                    types.append(_DTYPES[v.dtype])
                    # Mirrored by eligible() and the storage bound in try_run().
                    attrs.append((i, 16, 32))
                elif i in fn.constexprs or (v == 1 and fn.__name__ != "_asm_gemm"):
                    types.append("constexpr")
                    constants.append((i, v))
                else:
                    types.append("i32")
                    scalars.append(v)
                    if fn.__name__ != "_asm_gemm" and v % 16 == 0:
                        attrs.append((i, 16, 0))
            key = (
                fn.__name__,
                tuple(types),
                tuple(constants),
                tuple(attrs),
                tuple(sorted(options.items())),
            )
            self.launches.append((key, grid, scalars))

        return record


def collect(root):
    op = load(root)
    jit = kernels(Path(op.__file__))
    launches = []
    for name in (
        "_asm_gemm",
        "_buffered_gemm",
        "_mm_w8a8_fp8_kernel",
        "_splitk_kernel",
        "_splitk_reduce",
    ):
        setattr(op, name, Record(getattr(jit, name), launches))
    op.torch = torch
    jobs = {}
    projections = {}
    tiles = {}
    intervals = []
    for m, n, k, cfg in select(root):
        p = projections.setdefault((n, k), len(projections))
        tile = tuple(cfg[key] for key in ("FAMILY", "BLOCK_M", "BLOCK_N", "SPLIT_K"))
        config = tiles.setdefault(tile, len(tiles))
        f, bm, bn, sk = tile
        a = torch.empty((m, k), device="meta", dtype=torch.float8_e4m3fn)
        b = torch.empty((n, k), device="meta", dtype=a.dtype).T
        sa = torch.empty(m, device="meta", dtype=torch.float32)
        sb = torch.empty(n, device="meta", dtype=torch.float32)
        c = torch.empty((m, n), device="meta", dtype=torch.bfloat16)
        launches.clear()
        op._pipeline(a, b, sa, sb, c, m, n, k, m == 1, False, "meta", **cfg)
        # Fail the build if a new route no longer matches the C++ plan ABI.
        x, y = triton.cdiv(n, bn), triton.cdiv(m, bm)
        expected = [((x * y * sk,), [v for v in (m, n, k, k, k) if v != 1])]
        if f >= op._Algorithm.DIRECT_LDS:
            expected = [((x, y, 1), [m])]
        elif f == op._Algorithm.BUFFERED:
            expected = [((x * y,), [])]
        elif sk == 1:
            expected[0][1].append(n)
        else:
            expected.append(
                ((triton.cdiv(m * n, 1024),), [v for v in (m, n, n) if v != 1])
            )
        if [(grid, values) for _, grid, values in launches] != expected:
            raise ValueError(f"Unexpected FP8 launch ABI at {(m,n,k)}")
        ids = [jobs.setdefault(key, len(jobs)) for key, _, _ in launches]
        group = (p, config, ids[0], ids[1] if sk > 1 else -1)
        if intervals and intervals[-1][0] == group:
            intervals[-1] = (group, m)
        else:
            intervals.append((group, m))
    return jit, jobs, projections, tiles, intervals


def compile_one(jit, key, directory):
    name, types, constants, attrs, opts = key
    fn = getattr(jit, name)
    options = dict(opts)
    attributes = {}
    for i, alignment, extent in attrs:
        attributes[i,] = [["tt.divisibility", alignment]]
        if extent:
            attributes[i,].append(["tt.pointer_range", extent])
    src = triton.compiler.ASTSource(
        fn,
        dict(zip(fn.arg_names, types)),
        constexprs={(i,): v for i, v in constants},
        attrs=attributes,
    )
    obj = triton.compile(src, target=_TARGET, options=options)
    meta = obj.metadata
    if (
        meta.num_warps != options["num_warps"]
        or meta.num_stages != options["num_stages"]
        or meta.global_scratch_size
        or meta.profile_scratch_size
        or meta.launch_cooperative_grid
        or getattr(meta, "kernel_init_hooks", ())
        or "tt.pointer_range" not in obj.asm["ttir"]
    ):
        raise RuntimeError(f"Unsupported gfx938 launch metadata for {name}")
    directory.mkdir(exist_ok=True)
    path = directory / f"{name}.amdgcn"
    path.write_text(obj.asm["amdgcn"])
    path.with_suffix(".hsaco").write_bytes(obj.asm["hsaco"])
    return path, meta.shared


def generate(root, out):
    out.mkdir(parents=True, exist_ok=True)
    jit, jobs, projections, tiles, intervals = collect(root)
    print(f"gfx938 FP8: {len(jobs)} kernels, {len(intervals)} intervals", flush=True)
    compiled = [compile_one(jit, key, out / str(i)) for i, key in enumerate(jobs)]
    blob = link([path for path, _ in compiled], out / "fp8.hsaco")
    lines = ["// Generated from the built-in HCU FP8 dispatch rules."]

    def array(decl, rows):
        lines.append(f"inline constexpr {decl}[] = {{")
        for row in rows:
            lines.append("  {" + ", ".join(map(str, row)) + "},")
        lines.append("};")

    array("Projection projections", projections)
    array("Tile cfg", tiles)
    array("Interval intervals", ((p, m, c, i, j) for (p, c, i, j), m in intervals))
    bindings = []
    for i, (_, types, _, _, opts) in enumerate(jobs):
        warps = dict(opts)["num_warps"]
        sizes = [8 if t.startswith("*") else 4 for t in types if t != "constexpr"]
        verify_args(blob, i, sizes + [8, 8], warps)
        bindings.append((f'"fg_fp8_{i:03d}"', compiled[i][1], warps))
    array("Binding bindings", bindings)
    (out / "hygon_fp8_image.inc").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[2], Path(sys.argv[1]))
