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

#include <musa_runtime.h>
#include <type_traits>
using Stream = musaStream_t;
#define set_func musaFuncSetAttribute
#define dyn_attr musaFuncAttributeMaxDynamicSharedMemorySize
inline auto fg_last_error() {
  return musaGetLastError();
}
#include "warp_topk.inc"

#include "bf_row_select.inc"

#include "bf_tile_candidates.inc"
