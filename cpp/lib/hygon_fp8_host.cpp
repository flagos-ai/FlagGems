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

#include <cstdint>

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

}  // namespace flag_gems::hygon_fp8
