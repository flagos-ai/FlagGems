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

"""Assemble the selected gfx938 kernels with one shared AMDGPU metadata note."""

import io
import re
from functools import lru_cache
from pathlib import Path

import msgpack
from elftools.elf.elffile import ELFFile

_TARGET = "amdgcn-amd-amdhsa--gfx938:xnack-"


@lru_cache(maxsize=1)
def _kernels(blob: bytes) -> dict:
    """Check the code object once, including all function entry relocations."""
    elf = ELFFile(io.BytesIO(blob))
    if elf["e_type"] != "ET_DYN" or elf["e_machine"] != "EM_AMDGPU":
        raise ValueError("Expected an AMDGPU shared code object")
    notes = [
        msgpack.unpackb(note.n_desc, raw=False)
        for section in elf.iter_sections()
        if section["sh_type"] == "SHT_NOTE"
        for note in section.iter_notes()
        if note.n_name == "AMDGPU" and note.n_type == 32
    ]
    if len(notes) != 1 or notes[0]["amdhsa.target"] != _TARGET:
        raise ValueError(f"Expected one AMDGPU metadata note targeting {_TARGET}")

    exports = elf.get_section_by_name(".dynsym")
    if exports is None:
        raise ValueError("Missing dynamic symbol table in device image")
    symbols = {}
    for sym in exports.iter_symbols():
        if not sym.name:
            continue
        if sym.name in symbols or not isinstance(sym["st_shndx"], int):
            raise ValueError(f"Duplicate or undefined device symbol {sym.name}")
        section = elf.get_section(sym["st_shndx"])
        addr, size = sym["st_value"], sym["st_size"]
        start = addr - section["sh_addr"]
        offset = section["sh_offset"] + start
        if (
            start < 0
            or size <= 0
            or start + size > section["sh_size"]
            or offset + size > len(blob)
        ):
            raise ValueError(f"Invalid device symbol extent for {sym.name}")
        symbols[sym.name] = addr, blob[offset : offset + size]

    kernels = {}
    for meta in notes[0]["amdhsa.kernels"]:
        name = meta.pop(".name")
        if name in kernels or meta.pop(".symbol") != name + ".kd":
            raise ValueError(f"Duplicate kernel or incorrect descriptor for {name}")
        if name not in symbols or name + ".kd" not in symbols:
            raise ValueError(f"Missing kernel or descriptor for {name}")
        addr, code = symbols.pop(name)
        base, desc = symbols.pop(name + ".kd")
        # The relative entry offset changes during linking. Validate it separately
        # so every other byte of the descriptor can be compared verbatim.
        entry = base + int.from_bytes(desc[16:24], "little", signed=True)
        if len(desc) != 64 or entry != addr or meta[".wavefront_size"] != 64:
            raise ValueError(f"Invalid gfx938 kernel descriptor for {name}")
        kernels[name] = code, desc[:16] + desc[24:], meta
    if symbols:
        raise ValueError(f"Unexpected device exports {list(symbols)}")
    return kernels


def _rename(path: Path, name: str):
    """Give LLVM local labels a private prefix and drop file-local debug data."""
    src = path.read_text()
    if re.findall(r'\.amdgcn_target\s+"([^"]+)"', src) != [_TARGET]:
        raise ValueError(f"Unexpected AMDGCN target in {path}")
    src = re.sub(rf"\b{re.escape(path.stem)}\b", name, src)
    body = re.split(
        r"(?m)^\s*\.(?:section\s+\.AMDGPU\.csdata|amdgpu_metadata)\b", src, maxsplit=1
    )[0]
    body = re.sub(r"(?m)^\s*\.(?:file\s|loc\s|cfi_|amdgcn_target\s).*$", "", body)
    body = body.replace(".L", f".L{name}_")

    # Preserve the compiler's YAML encoding, including HCU-specific fields.
    records = re.findall(
        r"(?ms)^amdhsa\.kernels:[ \t]*\n(.*?)(^amdhsa\.target:.*?)^[ \t]*\.end_amdgpu_metadata\b",
        src,
    )
    if len(records) != 1:
        raise ValueError(f"Expected one kernel metadata block in {path}")
    record, trailer = records[0]
    return body, record, trailer


def link(paths: list[Path], output: Path) -> bytes:
    """Link AMDGCN sources in dispatch order and check each original HSACO."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend

    if not paths:
        raise ValueError("No gfx938 kernels to link")
    parts = [f'\t.amdgcn_target "{_TARGET}"']
    records = []
    expected = {}
    trailer = None
    for index, path in enumerate(paths):
        name = f"fg_fp8_{index:03d}"
        original = _kernels(path.with_suffix(".hsaco").read_bytes())
        if set(original) != {path.stem}:
            raise ValueError(
                f"Expected the single exported kernel {path.stem} in {path}"
            )
        expected[name] = original[path.stem]
        body, record, common = _rename(path, name)
        if trailer is not None and common != trailer:
            raise ValueError(f"Incompatible AMDGPU metadata version in {path}")
        trailer = common
        parts.append(body)
        records.append(record)

    parts.extend(
        [
            "\t.amdgpu_metadata\n---\namdhsa.kernels:",
            "".join(records) + trailer + "\t.end_amdgpu_metadata\n",
        ]
    )
    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    blob = backend.make_hsaco("\n".join(parts), {}, backend.parse_options({}))
    actual = _kernels(blob)
    if actual.keys() != expected.keys():
        raise ValueError("Linked device exports do not match the dispatch table")
    for name, original in expected.items():
        for field, old, new in zip(
            ("instructions", "descriptor", "metadata"), original, actual[name]
        ):
            if old != new:
                raise ValueError(f"Device link changed {name} {field}")
    output.write_bytes(blob)
    return blob


def verify_args(blob: bytes, index: int, sizes: list[int], warps: int) -> None:
    """Check the packed HIP argument list, including both scratch pointers."""
    name = f"fg_fp8_{index:03d}"
    kernels = _kernels(blob)
    if name not in kernels:
        raise ValueError(f"No linked device function named {name}")
    meta = kernels[name][2]
    if warps <= 0 or warps * 64 > meta[".max_flat_workgroup_size"]:
        raise ValueError(f"Invalid workgroup size for {name}")
    args = meta[".args"]
    # HIP supplies optional hidden grid and LDS parameters after the explicit ABI.
    if len(args) < len(sizes) or any(
        not arg[".value_kind"].startswith("hidden_") for arg in args[len(sizes) :]
    ):
        raise ValueError(f"Incorrect argument count for {name}")
    offset = 0
    for i, (size, arg) in enumerate(zip(sizes, args)):
        if size not in (4, 8):
            raise ValueError(f"Invalid argument width {size} at {i} for {name}")
        kind = "by_value" if size == 4 else "global_buffer"
        offset = (offset + size - 1) // size * size
        if (arg[".offset"], arg[".size"], arg[".value_kind"]) != (offset, size, kind):
            raise ValueError(f"Incorrect argument {i} for {name}")
        offset += size
