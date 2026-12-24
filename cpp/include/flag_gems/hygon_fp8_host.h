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

#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

namespace flag_gems::hygon_fp8 {

bool eligible(const at::Tensor& a,
              const at::Tensor& b,
              const at::Tensor& sa,
              const at::Tensor& sb,
              const at::Tensor& c);

// Python's _LaunchPlan owns the compiled kernel. Never cache live tensor addresses or a stream.
class Launch {
 public:
  Launch(uintptr_t function,
         unsigned x,
         unsigned y,
         unsigned z,
         unsigned threads,
         unsigned shared,
         int device,
         unsigned ranges,
         bool tiled,
         std::vector<int32_t> scalars);

  // False means no work was submitted and LibEntry can safely handle this call.
  bool operator()(const at::Tensor& a,
                  const at::Tensor& b,
                  const at::Tensor& c,
                  const at::Tensor& sa,
                  const at::Tensor& sb) const;

 private:
  uintptr_t function_;
  unsigned x_, y_, z_, threads_, shared_;
  int device_;
  unsigned ranges_;
  bool tiled_;
  std::vector<int32_t> scalars_;
};

}  // namespace flag_gems::hygon_fp8
