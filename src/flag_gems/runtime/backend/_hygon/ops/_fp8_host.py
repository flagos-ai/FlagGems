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
from functools import lru_cache
from pathlib import Path

import triton

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _extension():
    try:
        from torch.utils.cpp_extension import ROCM_HOME, load_inline

        sdk = Path(ROCM_HOME or "/opt/dtk")
        return load_inline(
            name="_flaggems_gfx938_fp8_host",
            cpp_sources=_SOURCE,
            with_cuda=False,
            no_implicit_headers=True,
            extra_include_paths=[str(sdk / "include")],
            extra_cflags=["-O2", "-D__HIP_PLATFORM_AMD__", "-DUSE_ROCM=1"],
            extra_ldflags=["-ltorch_hip", f"-L{sdk / 'lib'}", "-lamdhip64"],
        )
    except Exception as exc:
        logger.warning("FP8 host adapter unavailable, using Triton: %s", exc)
        return None


def hooks_active():
    knobs = triton.knobs
    enter = knobs.runtime.launch_enter_hook
    leave = knobs.runtime.launch_exit_hook
    chain = getattr(knobs, "HookChain", None)
    return (enter is not None and (type(enter) is not chain or enter.calls)) or (
        leave is not None and (type(leave) is not chain or leave.calls)
    )


def _scalar_args(src, scalars):
    # Caller passes None for assembly. DEFAULT has nine shape/stride values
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
        ext = _extension()
        if ext is None:
            return None
        submit = ext.bind(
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


_SOURCE = r"""
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <pybind11/stl.h>
#include <hip/hip_runtime_api.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

namespace py = pybind11;

static bool eligible(py::handle A, py::handle B, py::handle SA, py::handle SB, py::handle C) {
    for (auto h : {A, B, SA, SB, C}) {
        if (!THPVariable_CheckExact(h.ptr())) return false;
    }
    const auto& a = THPVariable_Unpack(A.ptr());
    const auto& b = THPVariable_Unpack(B.ptr());
    const auto& sa = THPVariable_Unpack(SA.ptr());
    const auto& sb = THPVariable_Unpack(SB.ptr());
    const auto& c = THPVariable_Unpack(C.ptr());
    if (!a.is_cuda() || a.dim() != 2 || b.dim() != 2 || c.dim() != 2 ||
        sa.dim() != 1 || sb.dim() != 1) return false;
    const auto m = a.size(0), k = a.size(1), n = b.size(1);
    if (b.size(0) != k || c.size(0) != m || c.size(1) != n ||
        sa.size(0) != m || sb.size(0) != n ||
        a.scalar_type() != at::kFloat8_e4m3fn || b.scalar_type() != a.scalar_type() ||
        c.scalar_type() != at::kBFloat16 || sa.scalar_type() != at::kFloat ||
        sb.scalar_type() != at::kFloat || a.stride(0) != k || a.stride(1) != 1 ||
        b.stride(0) != 1 || b.stride(1) != k || !c.is_contiguous() ||
        !sa.is_contiguous() || !sb.is_contiguous()) return false;
    for (auto t : {&a, &b, &c, &sa, &sb}) {
        if (t->device() != a.device() || (reinterpret_cast<uintptr_t>(t->const_data_ptr()) & 15))
            return false;
    }
    return true;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("eligible", &eligible);
    m.def("bind", [](uintptr_t fn, unsigned x, unsigned y, unsigned z, unsigned threads,
                     unsigned shared, int device, unsigned ranges, bool tiled,
                     std::vector<int32_t> scalars) {
        if (scalars.size() > 9) throw py::value_error("unexpected FP8 argument count");
        return py::cpp_function([=](py::handle a, py::handle b, py::handle c,
                                    py::handle sa, py::handle sb) {
            std::array<uintptr_t, 5> p{};
            unsigned i = 0;
            // Pointer attributes use the compiled signature order.
            using Handles = std::array<py::handle, 5>;
            for (auto h : tiled ? Handles{a, b, sa, sb, c} : Handles{a, b, c, sa, sb}) {
                if (!THPVariable_CheckExact(h.ptr())) return false;
                const auto& t = THPVariable_Unpack(h.ptr());
                if (!t.is_cuda() || t.get_device() != device) return false;
                p[i] = reinterpret_cast<uintptr_t>(t.const_data_ptr());
                if (!p[i] || (p[i] & 15) ||
                    ((ranges & (1u << i)) && t.storage().nbytes() > INT32_MAX)) return false;
                ++i;
            }
            int current;
            void* stream;
            if (hipGetDevice(&current) != hipSuccess || current != device ||
                aoti_torch_get_current_cuda_stream(device, &stream)) return false;
            hipStreamCaptureStatus capture;
            auto s = static_cast<hipStream_t>(stream);
            if (hipStreamIsCapturing(s, &capture) != hipSuccess ||
                capture != hipStreamCaptureStatusNone) return false;
            uintptr_t global_scratch = 0, profile_scratch = 0;
            void* args[5 + 9 + 2] = {&p[0], &p[1], &p[2], &p[3], &p[4]};
            for (const auto& value : scalars) args[i++] = const_cast<int32_t*>(&value);
            args[i++] = &global_scratch;
            args[i] = &profile_scratch;
            auto status = hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(fn),
                                                x, y, z, threads, 1, 1, shared, s, args, nullptr);
            // Submission may already have happened. Never fall back on a launch error.
            if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
            return true;
        });
    });
}
"""
