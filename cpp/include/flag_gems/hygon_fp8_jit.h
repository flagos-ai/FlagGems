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

namespace flag_gems::hygon_fp8::jit {

// The Python binding owns package discovery. Standalone library loads have no validator.
using WheelCheck = void (*)();
void set_wheel_check(WheelCheck check);
void require_wheels();

// Prepare all supported signatures before graph capture. Returns their unique count.
int prepare(int device);

// False permits the existing dispatcher to run. Submission errors always propagate.
bool try_run(const at::Tensor& a,
             const at::Tensor& b,
             const at::Tensor& sa,
             const at::Tensor& sb,
             const at::Tensor& out);

}  // namespace flag_gems::hygon_fp8::jit
