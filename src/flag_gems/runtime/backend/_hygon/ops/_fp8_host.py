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

"""gfx938 host adapter for single-launch FP8 GEMM plans."""

import logging

import triton

logger = logging.getLogger(__name__)


def _extension():
    # Older and non-HCU builds may provide c_operators without this adapter.
    from flag_gems import config

    if not config.use_c_extension:
        return None
    return getattr(config.c_operators, "_hygon_fp8_host", None)


def hooks_active():
    knobs = triton.knobs
    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    chain = getattr(knobs, "HookChain", None)
    return (enter is not None and (type(enter) is not chain or enter.calls)) or (
        leave is not None and (type(leave) is not chain or leave.calls)
    )


def _scalar_args(src, scalars):
    # Static assembly passes None. DEFAULT has nine shape/stride values
    # fixed by the exact plan, but Triton may specialize some out of the ABI.
    types = {
        "A": "*fp8e4nv",
        "B": "*fp8e4nv",
        "C": "*bf16",
        "SA": "*fp32",
        "SB": "*fp32",
    }
    names = (
        ("A", "B", "C", "SA", "SB") if scalars is None else ("A", "B", "SA", "SB", "C")
    )
    sig = list(src.signature.items())
    if sig[:5] != [(name, types[name]) for name in names]:
        return None
    if scalars is not None and len(scalars) == 1:
        # Dynamic assembly uses DEFAULT's pointer order. The binary may be
        # shared across M, but each exact launch plan binds its own row count.
        m = scalars[0]
        if (
            sig[5:7] != [("M", "i32"), ("ASM", "constexpr")]
            or any(ty != "constexpr" for _, ty in sig[7:])
            or src.attrs.get((5,))
            or (5,) in src.constants
            or type(m) is not int
            or not 0 < m < 2**31
        ):
            return None
        return [m]
    fields = (
        ()
        if scalars is None
        else (
            "M",
            "N",
            "K",
            "stride_am",
            "stride_ak",
            "stride_bn",
            "stride_bk",
            "stride_cm",
            "stride_cn",
        )
    )
    if tuple(k for k, _ in sig[5 : 5 + len(fields)]) != fields:
        return None
    if any(ty != "constexpr" for _, ty in sig[5 + len(fields) :]):
        return None
    if scalars is None:
        return []
    if len(scalars) != len(fields):
        return None
    packed = []
    for i, value in enumerate(scalars, start=5):
        if type(value) is not int or not 0 <= value < 2**31:
            return None
        ty = sig[i][1]
        if ty == "constexpr":
            if src.constants.get((i,)) != value:
                return None
        elif ty == "i32":
            packed.append(value)
        else:
            return None
    return packed


def bind(kernel, grid, device, scalars=None):
    """Called after LibEntry has already launched. Never retry that launch."""
    try:
        ext = _extension()
        if ext is None:
            return None
        launcher = kernel.run
        meta = kernel.metadata
        target = meta.target
        packed = _scalar_args(kernel.src, scalars)
        if (
            type(launcher).__module__ != "triton.backends.hcu.driver"
            or type(launcher).__name__ != "HIPLauncher"
            or target.backend != "hip"
            or target.arch != "gfx938"
            or target.warp_size != 64
            or not kernel.function
            or meta.num_ctas != 1
            or launcher.launch_cooperative_grid
            or launcher.global_scratch_size
            or launcher.profile_scratch_size
            or getattr(meta, "debug", False)
            or getattr(meta, "debug_enabled", False)
            or getattr(meta, "debug_launch_hidden_arg", False)
            or getattr(meta, "instrumentation_mode", "")
            or getattr(meta, "tensordesc_meta", None)
            or hooks_active()
            or kernel.packed_metadata != (meta.num_warps, 1, meta.shared)
            or packed is None
        ):
            return None
        ranges = 0
        for i in range(5):
            attrs = dict(kernel.src.attrs.get((i,), ()))
            if attrs.keys() - {"tt.pointer_range", "tt.divisibility"}:
                return None
            if attrs.get("tt.divisibility", 1) not in (1, 2, 4, 8, 16):
                return None
            if "tt.pointer_range" in attrs:
                if attrs["tt.pointer_range"] != 32:
                    return None
                ranges |= 1 << i
        submit = ext.Launch(
            kernel.function,
            *grid,
            meta.num_warps * 64,
            meta.shared,
            device,
            ranges,
            scalars is not None,
            packed,
        )
        return submit, ext.eligible
    except Exception as exc:
        logger.debug("Unsupported FP8 host ABI, using Triton: %s", exc)
        return None
