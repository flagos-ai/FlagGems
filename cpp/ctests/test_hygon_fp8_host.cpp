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

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include "flag_gems/hygon_fp8_host.h"

namespace flag_gems::hygon_fp8 {

TEST(HygonFp8Host, RejectsInvalidBindings) {
  EXPECT_THROW(Launch(0, 1, 1, 1, 256, 0, 0, 0, true, {}), c10::Error);
  EXPECT_THROW(Launch(1, 1, 1, 1, 256, 0, 0, 0, true, std::vector<int32_t>(10)), c10::Error);
  EXPECT_THROW(Launch(1, 1, 1, 1, 256, 0, 0, 0, false, {1}), c10::Error);
}

TEST(HygonFp8Host, RejectsHostPointersBeforeSubmission) {
  auto a = at::empty({16, 32}, at::kFloat8_e4m3fn);
  auto b = at::empty({64, 32}, a.options()).t();
  auto c = at::empty({16, 64}, at::kBFloat16);
  auto sa = at::empty({16}, at::kFloat);
  auto sb = at::empty({64}, at::kFloat);
  EXPECT_FALSE(eligible(a, b, sa, sb, c));
  for (bool tiled : {false, true}) {
    Launch launch(1, 1, 1, 1, 256, 0, 0, 0, tiled, {});
    EXPECT_FALSE(launch(a, b, c, sa, sb));
  }
}

}  // namespace flag_gems::hygon_fp8
