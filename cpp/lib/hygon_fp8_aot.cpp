// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "flag_gems/hygon_fp8_aot.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "flag_gems/backend_utils.h"
#include "flag_gems/hygon_fp8_host.h"
#include "hygon_fp8_plan.h"
#include "triton_jit/triton_jit_function.h"

namespace flag_gems::hygon_fp8::aot {
namespace {

  using Hcu = triton_jit::HcuBackend;
  extern "C" const unsigned char fg_fp8_image[];

  void checked(hipError_t status, const char* operation) {
    TORCH_CHECK(status == hipSuccess, operation, ": ", hipGetErrorString(status));
  }

  // Also releases the module if symbol resolution fails during initialization.
  struct Module {
    hipModule_t handle {};
    ~Module() {
      if (handle) (void)hipModuleUnload(handle);
    }
  };

  struct Table {
    int device;
    Module image;
    Plans plans;
    std::array<Hcu::KernelHandle, std::size(bindings)> kernels {};

    explicit Table(int index) : device(index) {
      build_plans(plans);
      hipDeviceProp_t props {};
      checked(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
      const std::string_view arch(props.gcnArchName);
      TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938" && arch.find("xnack+") == arch.npos &&
                      props.warpSize == Hcu::WARP_SIZE,
                  "Incompatible device for gfx938:xnack- image");
      checked(hipModuleLoadData(&image.handle, fg_fp8_image), "hipModuleLoadData");
      for (std::size_t i = 0; i < kernels.size(); ++i) {
        const auto& b = bindings[i];
        TORCH_CHECK(
            b.shared <= props.sharedMemPerBlock && b.warps * Hcu::WARP_SIZE <= props.maxThreadsPerBlock,
            "Unsupported HCU FP8 resources for ",
            b.symbol);
        checked(hipModuleGetFunction(&kernels[i], image.handle, b.symbol), b.symbol);
        TORCH_CHECK(kernels[i], "Missing HCU FP8 kernel ", b.symbol);
      }
      TORCH_CHECK(Hcu::get_device_index() == device, "Device changed during HCU FP8 preload");
    }

    void submit(const Launch& launch, hipStream_t stream, std::initializer_list<const void*> pointers) const {
      const auto& b = bindings[launch.id];
      pack(launch, pointers, [&](void** args, int) {
        Hcu::launch_kernel(stream,
                           kernels[launch.id],
                           launch.x,
                           launch.y,
                           1,
                           b.warps * Hcu::WARP_SIZE,
                           1,
                           1,
                           args,
                           {b.shared});
      });
    }
  };

  // prepare() owns the process-lifetime table. An unprepared worker uses the original path.
  std::atomic<const Table*> active {nullptr};

  bool inference_mode() {
    const char* wide = std::getenv("FLAGGEMS_HYGON_FP8_WS_WIDE");
    if (!wide) wide = std::getenv("FLAGGEMS_HYGON_FP8_K11_LAB");
    const char* tune = std::getenv("USE_FLAGTUNE");
    const char* mode = std::getenv("FLAGGEMS_HYGON_FP8_DISPATCH");
    const char* profile = std::getenv("FLAGGEMS_HYGON_FP8_PROFILE");
    const char* dist = std::getenv("FLAGTREE_LITE_DIST");
    return (!wide || !std::strcmp(wide, "1")) && tune && !std::strcmp(tune, "0") && mode &&
           !std::strcmp(mode, "heuristic") && (!profile || !*profile) && (!dist || !*dist);
  }

  bool run(const Table& table,
           const at::Tensor& a,
           const at::Tensor& b,
           const at::Tensor& sa,
           const at::Tensor& sb,
           const at::Tensor& out) {
    if (!eligible(a, b, sa, sb, out)) return false;
    const auto m = a.size(0), n = b.size(1);
    const int p = projection_index(n, a.size(1));
    if (p < 0 || m < 1 || m > kMaxM || out.stride(0) != n || out.stride(1) != 1 || sa.stride(0) != 1 ||
        sb.stride(0) != 1)
      return false;
    for (auto t : {&a, &b, &sa, &sb, &out})
      if (t->storage().nbytes() > INT32_MAX || !t->const_data_ptr()) return false;
    int device;
    if (hipGetDevice(&device) != hipSuccess || device != table.device || a.get_device() != device)
      return false;
    auto stream = backend::getRawStream(backend::getCurrentStream(a.device()));
    hipStreamCaptureStatus status;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess || status == hipStreamCaptureStatusInvalidated)
      return false;

    const auto& plan = table.plans[p][m - 1];
    const auto pa = a.const_data_ptr(), pb = b.const_data_ptr(), psa = sa.const_data_ptr(),
               psb = sb.const_data_ptr(), pc = out.const_data_ptr();
    // After the first submission all errors propagate, including failure of the reduction.
    if (plan.split == 1) {
      table.submit(plan.main, stream, {pa, pb, psa, psb, pc});
    } else {
      auto tmp = at::empty({plan.split, m, n}, out.options().dtype(at::kFloat));
      const auto ptr = tmp.const_data_ptr();
      if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15) || tmp.storage().nbytes() > INT32_MAX) return false;
      table.submit(plan.main, stream, {pa, pb, ptr});
      table.submit(plan.reduce, stream, {ptr, psa, psb, pc});
    }
    return true;
  }

}  // namespace

int prepare(int device) {
  TORCH_CHECK(device >= 0 && Hcu::get_device_index() == device, "Wrong HCU FP8 worker device");
  TORCH_CHECK(inference_mode() && !triton_jit::detail::get_launch_hooks_snapshot(),
              "HCU FP8 AOT requires the built-in inference policy and no launch hooks");
  auto stream = backend::getRawStream(backend::getCurrentStream());
  hipStreamCaptureStatus status;
  checked(hipStreamIsCapturing(stream, &status), "hipStreamIsCapturing");
  TORCH_CHECK(status == hipStreamCaptureStatusNone, "Cannot preload HCU FP8 during capture");
  triton_jit::detail::refuse_if_frozen(stream, "HCU FP8 preload");
  static const Table worker(device);
  TORCH_CHECK(worker.device == device, "HCU FP8 AOT supports one device per worker");
  active.store(&worker, std::memory_order_release);
  return static_cast<int>(worker.kernels.size());
}

bool try_run(const at::Tensor& a,
             const at::Tensor& b,
             const at::Tensor& sa,
             const at::Tensor& sb,
             const at::Tensor& out) {
  const auto* table = active.load(std::memory_order_acquire);
  if (!table || !inference_mode() || triton_jit::detail::get_launch_hooks_snapshot() || !a.is_cuda() ||
      !sa.is_contiguous() || !sb.is_contiguous())
    return false;
  if (sa.dim() != 1 || sb.dim() != 1) return run(*table, a, b, sa.view({-1}), sb.view({-1}), out);
  return run(*table, a, b, sa, sb, out);
}

}  // namespace flag_gems::hygon_fp8::aot
