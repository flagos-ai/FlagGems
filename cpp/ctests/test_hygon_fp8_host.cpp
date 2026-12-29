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
#include "flag_gems/hygon_fp8_jit.h"
#include "flag_gems/operators.h"

namespace flag_gems::hygon_fp8 {

TEST(HygonFp8Host, RejectsHostPointersBeforeSubmission) {
  auto a = at::empty({16, 32}, at::kFloat8_e4m3fn);
  auto b = at::empty({64, 32}, a.options()).t();
  auto c = at::empty({16, 64}, at::kBFloat16);
  auto sa = at::empty({16}, at::kFloat);
  auto sb = at::empty({64}, at::kFloat);
  EXPECT_THROW(flag_gems::mm_w8a8_fp8(a, b, sa, sb), c10::ValueError);
  EXPECT_THROW(flag_gems::mm_w8a8_fp8_out(a, b, sa, sb, {}, {}, at::kFloat, false, c), c10::ValueError);
  EXPECT_THROW(flag_gems::mm_w8a8_fp8(sa, sb, sa, sb), c10::ValueError);
  EXPECT_THROW(flag_gems::mm_w8a8_fp8(c, b, sa, sb), c10::ValueError);
  EXPECT_THROW(flag_gems::mm_w8a8_fp8(a.to(at::kFloat), b, sa, sb), c10::TypeError);
  EXPECT_FALSE(eligible(a, b, sa, sb, c));
  EXPECT_FALSE(jit::try_run(a, b, sa, sb, c));
}

}  // namespace flag_gems::hygon_fp8
