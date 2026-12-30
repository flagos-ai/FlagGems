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

#include "flag_gems/hygon_fp8_jit.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>

#include "flag_gems/backend_utils.h"
#include "flag_gems/hygon_fp8_host.h"
#include "flag_gems/utils.h"
#include "triton_jit/triton_jit_function.h"

namespace flag_gems::hygon_fp8::jit {
namespace {
  using triton_jit::CompileOptions;
  using triton_jit::TritonJITFunction;
  using Hcu = triton_jit::HcuBackend;

  struct Projection {
    int n, k;
  };
  struct Config {
    int f, bm, bn, bk, g, sk, w, s, u, recipe;
  };
  struct Interval {
    int projection, last, config;
  };
#include "hygon_fp8_dispatch.inc"

  constexpr int kMaxM = 1024;
  static_assert(std::size(projections) == 7);

  TritonJITFunction& kernel(const char* name) {
    static const auto path =
        (utils::get_path_of_this_library().parent_path() / "triton_src" / "hygon_fp8_kernels.py").string();
    return TritonJITFunction::get_instance(path, name);
  }

  struct Preload {
    int device;
    std::set<std::tuple<const TritonJITFunction*, std::string, int, int, decltype(CompileOptions::extra)>>
        seen;
  };

  // Share the argument lists between preparation and submission. ArgHandle folds
  // specialized scalars (including stride=1) exactly as operator() does.
  template <typename... Args>
  void call(Preload* prep,
            const TritonJITFunction& fn,
            hipStream_t stream,
            int x,
            int y,
            const CompileOptions& opts,
            int runtime,
            const Args&... args) {
    if (!prep) {
      fn(stream, x, y, 1, opts, args...);
      return;
    }
    using triton_jit::ArgType;
    const auto& sig = fn.get_static_sig();
    TORCH_CHECK(sig.num_args == int(sizeof...(Args)), "HCU FP8 signature length mismatch");
    for (int i = 0; i < sig.num_args; ++i)
      TORCH_CHECK((sig.at(i) == ArgType::CONSTEXPR) == (i >= runtime),
                  "Unexpected HCU FP8 constexpr at argument ",
                  i);
    triton_jit::ParameterBuffer buf;
    c10::SmallVector<std::string> tokens;
    triton_jit::ArgHandle handler {sig, buf, tokens, 0};
    (handler.handle_arg(args), ...);
    auto key = triton_jit::join_sig(tokens);
    if (!prep->seen.emplace(&fn, key, opts.num_warps, opts.num_stages, opts.extra).second) return;
    fn.prepare(key, opts, prep->device, stream);
    TORCH_CHECK(fn.is_prepared(key, opts, prep->device), "HCU FP8 preload failed for ", key);
  }

  bool supported_pointer(const at::Tensor& t) {
    auto ptr = reinterpret_cast<uintptr_t>(t.const_data_ptr());
    return ptr && !(ptr & 15) && t.storage().nbytes() <= INT32_MAX;
  }

  // Family IDs and argument order follow _Algorithm and _pipeline in mm_w8a8_fp8.py.
  bool dispatch(const Config& q,
                int m,
                int n,
                int k,
                hipStream_t s,
                Preload* prep,
                const at::Tensor& a,
                const at::Tensor& b,
                const at::Tensor& sa,
                const at::Tensor& sb,
                const at::Tensor& c) {
    int bm = q.bm, bn = q.bn, bk = q.bk;
    int x = utils::cdiv(n, bn), y = utils::cdiv(m, bm);
    CompileOptions opt {q.w, q.s, {}};
    if (q.f >= 4) {
      static auto& jit = kernel("_asm_gemm");
      if (prep)
        TORCH_CHECK(jit.get_static_sig().at(5) == triton_jit::ArgType::NON_CONSTEXPR,
                    "Assembly M must remain dynamic");
      if (q.w == 10 || q.w == 12) opt.extra["enable_scalar_asm_workgroup"] = "true";
      call(prep, jit, s, x, y, opt, 6, a, b, sa, sb, c, m, q.recipe);
    } else if (q.f == 2) {
      static auto& jit = kernel("_buffered_gemm");
      opt.extra = {
          {           "kpack",    "2"},
          {"gemm_buffer_mode", "sync"}
      };
      call(prep, jit, s, x * y, 1, opt, 5, a, b, sa, sb, c, m, n, k, bm, bn, bk);
    } else if (q.sk > 1) {
      static auto& f = kernel("_splitk_kernel");
      static auto& g = kernel("_splitk_reduce");
      // Only execution needs a graph-local workspace. Preparation reuses the FP32 placeholder.
      auto tmp = prep ? sa : at::empty({q.sk, m, n}, c.options().dtype(at::kFloat));
      if (!supported_pointer(tmp)) return false;
      call(prep,
           f,
           s,
           x * y * q.sk,
           1,
           opt,
           10,
           a,
           b,
           tmp,
           m,
           n,
           k,
           k,
           1,
           k,
           1,
           bm,
           bn,
           bk,
           q.g,
           q.sk,
           k % bk == 0,
           m % bm == 0,
           n % bn == 0);
      call(prep,
           g,
           s,
           utils::cdiv(m * n, 1024),
           1,
           CompileOptions {4, 2, {}},
           8,
           tmp,
           sa,
           sb,
           c,
           m,
           n,
           n,
           1,
           1024,
           q.sk,
           1,
           1,
           m == 1,
           false,
           true);
    } else {
      static auto& f = kernel("_mm_w8a8_fp8_kernel");
      bool idx = q.f == 3;
      auto submit = [&](auto unroll) {
        call(prep,
             f,
             s,
             x * y,
             1,
             opt,
             14,
             a,
             b,
             sa,
             sb,
             c,
             m,
             n,
             k,
             k,
             1,
             k,
             1,
             n,
             1,
             bm,
             bn,
             bk,
             q.g,
             k % bk == 0,
             m % bm == 0,
             n % bn == 0,
             1,
             1,
             m == 1,
             false,
             unroll,
             idx,
             false,
             false,
             idx,
             idx && m < bm,
             idx);
      };
      if (idx)
        submit(q.u);
      else
        submit(std::nullopt);
    }
    return true;
  }

  struct Table {
    int device;
    int count;
    std::array<std::array<int, kMaxM>, std::size(projections)> plans {};

    explicit Table(int index, hipStream_t stream) : device(index) {
      hipDeviceProp_t props {};
      TORCH_CHECK(hipGetDeviceProperties(&props, device) == hipSuccess, "Cannot query HCU device");
      const std::string_view arch(props.gcnArchName);
      TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938" && arch.find("xnack+") == arch.npos &&
                      props.warpSize == Hcu::WARP_SIZE,
                  "Unsupported HCU FP8 target");

      // Tensor signature tokens depend only on dtype, alignment and storage range.
      // No kernel is launched and no input, output or workspace shapes are materialized.
      auto opts = at::TensorOptions().device(at::kCUDA, device);
      auto a = at::empty({1}, opts.dtype(at::kFloat8_e4m3fn));
      auto scale = at::empty({1}, opts.dtype(at::kFloat));
      auto out = at::empty({1}, opts.dtype(at::kBFloat16));
      TORCH_CHECK(supported_pointer(a) && supported_pointer(scale) && supported_pointer(out),
                  "Unexpected HCU FP8 placeholder alignment or storage size");
      Preload prep {device, {}};
      int last[std::size(projections)] {};
      for (const auto& r : intervals) {
        TORCH_CHECK(r.projection >= 0 && r.projection < int(std::size(projections)) && r.config >= 0 &&
                        r.config < int(std::size(configs)),
                    "Invalid HCU FP8 interval");
        const auto [n, k] = projections[r.projection];
        const auto& q = configs[r.config];
        int& i = last[r.projection];
        TORCH_CHECK(i < r.last && r.last <= kMaxM && q.bm > 0 && q.bn > 0 && q.bk > 0 && q.sk > 0 &&
                        (q.f >= 4) == (q.recipe >= 0) && q.w * Hcu::WARP_SIZE <= props.maxThreadsPerBlock,
                    "Invalid HCU FP8 configuration");
        for (; i < r.last; ++i) {
          TORCH_CHECK(dispatch(q, i + 1, n, k, stream, &prep, a, a, scale, scale, out),
                      "Failed to prepare HCU FP8 plan");
          plans[r.projection][i] = r.config;
        }
      }
      for (int m : last) TORCH_CHECK(m == kMaxM, "Incomplete HCU FP8 projection");
      TORCH_CHECK(Hcu::get_device_index() == device, "Device changed during HCU FP8 preload");
      count = static_cast<int>(prep.seen.size());
    }
  };

  int projection_index(int64_t n, int64_t k) {
    for (int p = 0; p < int(std::size(projections)); ++p)
      if (projections[p].n == n && projections[p].k == k) return p;
    return -1;
  }

  // prepare() owns the process-lifetime table. An unprepared worker uses the original path.
  std::atomic<const Table*> active {nullptr};
  std::atomic<WheelCheck> wheel_check {nullptr};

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
      if (!supported_pointer(*t)) return false;
    int device;
    if (hipGetDevice(&device) != hipSuccess || device != table.device || a.get_device() != device)
      return false;
    auto stream = backend::getRawStream(backend::getCurrentStream(a.device()));
    hipStreamCaptureStatus status;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess || status == hipStreamCaptureStatusInvalidated)
      return false;

    const auto& q = configs[table.plans[p][m - 1]];
    return dispatch(q, m, n, a.size(1), stream, nullptr, a, b, sa, sb, out);
  }

}  // namespace

void set_wheel_check(WheelCheck check) {
  wheel_check.store(check, std::memory_order_release);
}

void require_wheels() {
  auto check = wheel_check.load(std::memory_order_acquire);
  TORCH_CHECK(check, "HCU FP8 requires the flag-gems and flag-gems-cpp-hcu wheels");
  check();
}

int prepare(int device) {
  require_wheels();
  TORCH_CHECK(device >= 0 && Hcu::get_device_index() == device, "Wrong HCU FP8 worker device");
  TORCH_CHECK(inference_mode(), "HCU FP8 preload requires the built-in inference policy");
  auto stream = backend::getRawStream(backend::getCurrentStream());
  hipStreamCaptureStatus status;
  TORCH_CHECK(hipStreamIsCapturing(stream, &status) == hipSuccess && status == hipStreamCaptureStatusNone,
              "Cannot preload HCU FP8 during capture");
  static const Table worker(device, stream);
  TORCH_CHECK(worker.device == device, "HCU FP8 supports one device per worker");
  active.store(&worker, std::memory_order_release);
  return worker.count;
}

bool try_run(const at::Tensor& a,
             const at::Tensor& b,
             const at::Tensor& sa,
             const at::Tensor& sb,
             const at::Tensor& out) {
  const auto* table = active.load(std::memory_order_acquire);
  // A published table already passed validation. Guard direct pybind and
  // dispatcher calls before allowing the unprepared Python fallback.
  if (!table) {
    if (a.is_cuda()) require_wheels();
    return false;
  }
  if (!inference_mode() || !a.is_cuda() || !sa.is_contiguous() || !sb.is_contiguous()) return false;
  // Validate orientation before flattening. Equal element counts are not sufficient.
  if (sa.dim() != 1 && !(sa.dim() == 2 && sa.size(1) == 1)) return false;
  if (sb.dim() != 1 && !(sb.dim() == 2 && sb.size(0) == 1)) return false;
  if (sa.dim() != 1 || sb.dim() != 1) return run(*table, a, b, sa.view({-1}), sb.view({-1}), out);
  return run(*table, a, b, sa, sb, out);
}

}  // namespace flag_gems::hygon_fp8::jit
