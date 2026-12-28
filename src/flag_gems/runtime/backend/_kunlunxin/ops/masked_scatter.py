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

import logging

import torch
import triton

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# masked_scatter is  out[p] = where(mask[p], source[cumsum(mask)[p]-1], inp[p]).
#
# N > 4096 fast path (this file): a VENDOR-STYLE 2-LAUNCH, 768-thread, contiguous
# PARTITION model (ported from masked_scatter.xpu stage_1/stage_2):
#   stage_1: each of GRID*64 = 768 threads owns a 64-aligned contiguous partition
#            of N, counts its Trues, then an intra-cluster __shared__ prefix writes
#            per-thread counts tcnt[768] and per-cluster totals ctot[12] -- NO big
#            cumsum, NO base[] GM round-trip.
#   stage_2: each thread derives its global source base = sum(ctot[0..cluster-1])
#            + intra-cluster prefix(tcnt), then scatters its partition with the
#            rolling-source compaction loop.
# This keeps all 768 threads busy even for tiny N (fixes the 256^2/1024^2 launch-
# overhead floor) and removes a whole launch + two GM arrays vs the old 3-launch
# (count -> counts[] -> scan -> base[] -> where).  GRID=12 == the 12 physical
# clusters of this XPU (sibling histc tle.raw runs GRID=12 with exact sums, which
# requires all 768 workers; torch multi_processor_count==8 under-reports).


_MS_GRID = 12  # 12 physical clusters; grid=16/24 would drop clusters -> never exceed
_MS_TLE = {"init": False, "ok": False, "stage1": None, "stage2": {}}


# ---------------------------------------------------------------------------
# tle.raw payload sources live in ../payload/src/*.xpu and ship as the
# secrecy-hardened device object ../payload/obj/masked_scatter.o (packed with
# docs/xpu3/how_to_pack_payload/pack_payload.py --obj-dir, then merged from the
# per-entry .o with `ld.lld -r`).  The C++ is deliberately NOT kept in this
# file.  Entry symbols (stub name == entry symbol, signature == C++ ABI):
#   ms_stage1        <- payload/src/ms_stage1.xpu
#   ms_stage2_int    <- payload/src/ms_stage2_int.xpu    (elt=int,   WT=1024, KT=256)
#   ms_stage2_short  <- payload/src/ms_stage2_short.xpu  (elt=short, WT=1024, KT=512)
# ---------------------------------------------------------------------------
def _ms_tle_init():
    if _MS_TLE["init"]:
        return _MS_TLE["ok"]
    _MS_TLE["init"] = True
    try:
        import os as _os

        import triton as _triton
        import triton.experimental.tle as _tle

        # We ship the .o (not the .xpu source): the stub name must equal the
        # entry symbol and the signature must match the C++ ABI.  In object=
        # mode the merge-time signature check is skipped (the payload isn't in
        # IR), so a wrong signature fails at runtime, not compile -- keep the
        # stub in lockstep with the C++.  Re-pack after editing any .xpu: the
        # compile-cache key is the .o content digest, so a stale .o silently
        # keeps the old code.
        _PAY_OBJ = _os.path.join(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
            "payload",
            "obj",
        )
        # Both stages live in one merged object, so one path serves every stub.
        _MS_OBJ = _os.path.join(_PAY_OBJ, "masked_scatter.o")

        if not _os.path.isfile(_MS_OBJ):
            return False
        s1ns = {"_tle": _tle, "_OBJ": _MS_OBJ}
        exec(
            "@_tle.raw.dialect('xpu3', object=_OBJ, arch=3)\n"
            "def ms_stage1(tcnt, ctot, mask, N):\n"
            "    ...\n",
            s1ns,
        )
        _s1callee = s1ns["ms_stage1"]

        @_triton.jit
        def _s1(T, C, M, N):
            _tle.raw.call(_s1callee, (T, C, M, N))

        _MS_TLE["stage1"] = _s1

        for elt in ("int", "short"):
            sym = f"ms_stage2_{elt}"
            ns = {"_tle": _tle, "_OBJ": _MS_OBJ}
            exec(
                "@_tle.raw.dialect('xpu3', object=_OBJ, arch=3)\n"
                f"def {sym}(out, inp, mask, src, tcnt, ctot, N, ELT):\n"
                "    ...\n",
                ns,
            )
            callee = ns[sym]

            def _mk(callee=callee):
                @_triton.jit
                def _k(OUT, INP, M, S, T, C, N, ELT):
                    _tle.raw.call(callee, (OUT, INP, M, S, T, C, N, ELT))

                return _k

            _MS_TLE["stage2"][elt] = _mk()
        _MS_TLE["ok"] = True
    except Exception as _e:  # pragma: no cover - keep backend importable
        logger.debug("GEMS_KUNLUNXIN MASKED_SCATTER tle.raw init failed: %r", _e)
        _MS_TLE["ok"] = False
    return _MS_TLE["ok"]


def _tle_eligible(inp, mask, source):
    # The payload uses aligned partitions and has no source-length guard.
    # Broadcast masks, tight sources and views use the shared checked path.
    n = inp.numel()
    return (
        4096 < n < 2**31
        and n % 64 == 0
        and inp.shape == mask.shape
        and mask.dtype == torch.bool
        and inp.dtype == source.dtype
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.device == mask.device == source.device
        and source.numel() >= n
        and not inp.is_neg()
        and not source.is_neg()
        and inp.is_contiguous()
        and mask.is_contiguous()
        and source.is_contiguous()
        and inp.storage_offset() == 0
        and mask.storage_offset() == 0
        and source.storage_offset() == 0
        and inp.data_ptr() != source.data_ptr()
        and inp.data_ptr() != mask.data_ptr()
        and _ms_tle_init()
    )


def _tle_ms_where(out, inp, mask, src):
    # Only stage two writes the destination. Compilation errors precede its launch.
    n = inp.numel()
    elt = "int" if inp.dtype == torch.float32 else "short"
    s2 = _MS_TLE["stage2"][elt]
    u8mask = mask.view(-1).view(torch.uint8)
    tcnt = torch.empty(_MS_GRID * 64, dtype=torch.int32, device=inp.device)
    ctot = torch.empty(_MS_GRID * 16, dtype=torch.int32, device=inp.device)
    dst, data, values = out.view(-1), inp.view(-1), src.view(-1)
    if elt == "short":
        dst = dst.view(torch.int16)
        data = data.view(torch.int16)
        values = values.view(torch.int16)
    with torch_device_fn.device(inp.device):
        try:
            _MS_TLE["stage1"][(_MS_GRID,)](tcnt, ctot, u8mask, n)
            s2[(_MS_GRID,)](
                dst, data, u8mask, values, tcnt, ctot, n, inp.element_size()
            )
        except triton.compiler.errors.CompilationError as exc:
            logger.debug("GEMS_KUNLUNXIN MASKED_SCATTER TLE unavailable: %r", exc)
            _MS_TLE["ok"] = False
            return None
    return out


def masked_scatter(inp, mask, source):
    logger.debug("GEMS_KUNLUNXIN MASKED_SCATTER")
    from flag_gems.ops.masked_scatter import masked_scatter as common_scatter

    if _tle_eligible(inp, mask, source):
        result = _tle_ms_where(torch.empty_like(inp), inp, mask, source)
        if result is not None:
            return result
    return common_scatter(inp, mask, source)


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS_KUNLUNXIN MASKED_SCATTER_")
    from flag_gems.ops.masked_scatter import masked_scatter_ as common_scatter

    if _tle_eligible(inp, mask, source):
        result = _tle_ms_where(inp, inp, mask, source)
        if result is not None:
            return result
    return common_scatter(inp, mask, source)
