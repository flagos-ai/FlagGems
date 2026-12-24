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

#include "flag_gems/hygon_fp8_host.h"
#include "flag_gems/backend_utils.h"

#include <array>
#include <utility>

namespace flag_gems::hygon_fp8 {

bool eligible(const at::Tensor& a,
              const at::Tensor& b,
              const at::Tensor& sa,
              const at::Tensor& sb,
              const at::Tensor& c) {
  if (!a.is_cuda() || a.dim() != 2 || b.dim() != 2 || c.dim() != 2 || sa.dim() != 1 || sb.dim() != 1)
    return false;
  const auto m = a.size(0), k = a.size(1), n = b.size(1);
  if (b.size(0) != k || c.size(0) != m || c.size(1) != n || sa.size(0) != m || sb.size(0) != n ||
      a.scalar_type() != at::kFloat8_e4m3fn || b.scalar_type() != a.scalar_type() ||
      c.scalar_type() != at::kBFloat16 || sa.scalar_type() != at::kFloat || sb.scalar_type() != at::kFloat ||
      a.stride(0) != k || a.stride(1) != 1 || b.stride(0) != 1 || b.stride(1) != k || !c.is_contiguous() ||
      !sa.is_contiguous() || !sb.is_contiguous())
    return false;
  for (auto t : {&a, &b, &c, &sa, &sb}) {
    if (t->device() != a.device() || (reinterpret_cast<uintptr_t>(t->const_data_ptr()) & 15)) return false;
  }
  return true;
}

Launch::Launch(uintptr_t function,
               unsigned x,
               unsigned y,
               unsigned z,
               unsigned threads,
               unsigned shared,
               int device,
               unsigned ranges,
               bool tiled,
               std::vector<int32_t> scalars)
    : function_(function),
      x_(x),
      y_(y),
      z_(z),
      threads_(threads),
      shared_(shared),
      device_(device),
      ranges_(ranges),
      tiled_(tiled),
      scalars_(std::move(scalars)) {
  TORCH_CHECK(function_ && x_ && y_ && z_ && threads_ && device_ >= 0, "Invalid HCU FP8 launch");
  TORCH_CHECK(scalars_.size() <= 9 && (tiled_ || scalars_.empty()), "Invalid HCU FP8 scalar arguments");
}

bool Launch::operator()(const at::Tensor& a,
                        const at::Tensor& b,
                        const at::Tensor& c,
                        const at::Tensor& sa,
                        const at::Tensor& sb) const {
  std::array<uintptr_t, 5> pointers {};
  unsigned i = 0;
  // Range attributes and pointers follow the compiled kernel signature.
  using Tensors = std::array<const at::Tensor*, 5>;
  for (auto t : tiled_ ? Tensors {&a, &b, &sa, &sb, &c} : Tensors {&a, &b, &c, &sa, &sb}) {
    if (!t->is_cuda() || t->get_device() != device_) return false;
    pointers[i] = reinterpret_cast<uintptr_t>(t->const_data_ptr());
    if (!pointers[i] || (pointers[i] & 15) || ((ranges_ & (1u << i)) && t->storage().nbytes() > INT32_MAX))
      return false;
    ++i;
  }
  int current;
  if (hipGetDevice(&current) != hipSuccess || current != device_) return false;
  c10::DeviceGuard guard(a.device());
  auto stream = backend::getRawStream(backend::getCurrentStream(a.device()));
  hipStreamCaptureStatus capture;
  if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
    return false;
  uintptr_t global_scratch = 0, profile_scratch = 0;
  void* args[5 + 9 + 2] = {&pointers[0], &pointers[1], &pointers[2], &pointers[3], &pointers[4]};
  for (const auto& value : scalars_) args[i++] = const_cast<int32_t*>(&value);
  args[i++] = &global_scratch;
  args[i] = &profile_scratch;
  auto status = hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(function_),
                                      x_,
                                      y_,
                                      z_,
                                      threads_,
                                      1,
                                      1,
                                      shared_,
                                      stream,
                                      args,
                                      nullptr);
  // Never retry a launch that may already have been enqueued.
  TORCH_CHECK(status == hipSuccess, "HCU FP8 launch failed: ", hipGetErrorString(status));
  return true;
}
}  // namespace flag_gems::hygon_fp8
