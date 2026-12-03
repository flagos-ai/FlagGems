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

#include "select_gpu.inc"
template <bool Merge, bool Final>
__global__ void small_chunk(const uint32_t* scores,
                            const uint64_t* prev,
                            uint64_t* next,
                            uint32_t* values,
                            int64_t* indices,
                            int rows,
                            int n,
                            int width,
                            int k,
                            bool largest) {
  constexpr int T = 128, I = 4, B = T * I;
  using Sort = cub::BlockRadixSort<unsigned long long, T, I>;
  __shared__ typename Sort::TempStorage temp;
  const int row = blockIdx.y;
  unsigned long long items[I];
#pragma unroll
  for (int j = 0; j < I; ++j) {
    int idx = blockIdx.x * B + threadIdx.x * I + j;
    unsigned long long key = 0;
    if (idx < width) {
      if constexpr (Merge)
        key = prev[(int64_t)row * width + idx];
      else
        key = ((unsigned long long)rank_key(scores[(int64_t)row * n + idx], largest) << 32) | ~(uint32_t)idx;
    }
    items[j] = key;
  }
  Sort(temp).SortDescendingBlockedToStriped(items);
#pragma unroll
  for (int j = 0; j < I; ++j) {
    int slot = j * T + threadIdx.x;
    if (slot < k) {
      if constexpr (Final) {
        uint32_t idx = ~(uint32_t)items[j];
        indices[(int64_t)row * k + slot] = idx;
        values[(int64_t)row * k + slot] = scores[(int64_t)row * n + idx];
      } else
        next[((int64_t)row * gridDim.x + blockIdx.x) * k + slot] = items[j];
    }
  }
}
extern "C" int small32(const uint32_t* scores,
                       const uint64_t* prev,
                       uint64_t* next,
                       uint32_t* v,
                       int64_t* idx,
                       int rows,
                       int n,
                       int width,
                       int k,
                       int desc,
                       int merge,
                       int final,
                       Stream st) {
  dim3 grid((width + 511) / 512, rows);
#define RUN(M, F) small_chunk<M, F><<<grid, 128, 0, st>>>(scores, prev, next, v, idx, rows, n, width, k, desc)
  if (merge) {
    if (final) {
      RUN(true, true);
    } else {
      RUN(true, false);
    }
  } else {
    if (final) {
      RUN(false, true);
    } else {
      RUN(false, false);
    }
  }
#undef RUN
  return (int)fg_last_error();
}
