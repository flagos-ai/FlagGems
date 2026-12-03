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
#include <stdint.h>

// Compare in the original storage width. Signed zeros share one rank and all
// NaNs follow +inf in ascending order. The output is copied from the raw input.
template <class Raw>
__device__ __forceinline__ Raw rank_key(Raw bits, bool largest) {
  constexpr Raw sign = sizeof(Raw) == 2 ? Raw(0x8000u) : Raw(0x80000000u);
  constexpr Raw infinity = sizeof(Raw) == 2 ? Raw(0x7f80u) : Raw(0x7f800000u);
  Raw magnitude = bits & Raw(~sign);
  Raw key = bits & sign ? Raw(~bits) : Raw(bits ^ sign);
  if (magnitude == 0) key = sign;
  if (magnitude > infinity) key = Raw(~Raw(0));
  return largest ? key : Raw(~key);
}
