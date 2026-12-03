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

#include <cub/block/block_scan.cuh>
#include "cub_sort.inc"

template <class Raw, int Shift>
__global__ void select_hist(const Raw* x, int* meta, int* counts, int n, bool largest) {
  const int row = blockIdx.y, lane = threadIdx.x, g = gridDim.x;
  int* m = meta + row * 7;
  if constexpr (Shift != 8 * (sizeof(Raw) - 1)) {
    if (m[0]) return;
  }
  const uint32_t prefix = Shift == 8 * (sizeof(Raw) - 1) ? 0u : static_cast<uint32_t>(m[1]);
  __shared__ int h[256];
  h[lane] = 0;
  __syncthreads();
  for (int i = blockIdx.x * 256 + lane; i < n; i += 256 * g) {
    const uint32_t key = rank_key(x[(int64_t)row * n + i], largest);
    if constexpr (Shift != 8 * (sizeof(Raw) - 1)) {
      if ((key >> (Shift + 8)) != prefix) continue;
    }
    atomicAdd(h + ((key >> Shift) & 255u), 1);
  }
  __syncthreads();
  counts[((int64_t)row * g + blockIdx.x) * 256 + lane] = h[lane];
}
template <int Shift, int First>
__global__ void select_pivot(int* meta, const int* counts, int n, int k, int cap, int shards) {
  const int row = blockIdx.x, lane = threadIdx.x;
  int* m = meta + row * 7;
  if constexpr (Shift != First) {
    if (m[0]) return;
  }
  const uint32_t prefix = Shift == First ? 0u : static_cast<uint32_t>(m[1]);
  const int above = Shift == First ? 0 : m[2];
  const int digit = 255 - lane;
  int count = 0;
  for (int g = 0; g < shards; ++g) count += counts[((int64_t)row * shards + g) * 256 + digit];
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage tmp;
  int before;
  Scan(tmp).ExclusiveSum(count, before);
  before += above;
  if (before < k && before + count >= k) {
    const uint32_t pref = (prefix << 8) | digit;
    m[0] = before + count <= cap ? 1 : (Shift == 0 ? 2 : 0);
    m[1] = static_cast<int>(pref);
    m[2] = before;
    m[3] = static_cast<int>(pref << Shift);
    m[4] = 0;
    m[5] = 0;
  }
}
template <class Raw, int Items>
__global__ void select_collect(const Raw* x, int* meta, uint64_t* keys, int n, int k, int cap, bool largest) {
  const int r = blockIdx.y, t = threadIdx.x;
  int* m = meta + r * 7;
  const uint32_t cut = m[3];
  const int mode = m[0], quota = k - m[2];
  int ids[Items];
  uint32_t rank[Items];
  int total = 0, equal = 0;
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int i = blockIdx.x * 256 * Items + j * 256 + t;
    ids[j] = i;
    rank[j] = i < n ? rank_key(x[(int64_t)r * n + i], largest) : 0;
    equal += i < n && rank[j] == cut;
  }
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ int start;
  int eq_rank = 0;
  if (mode == 2) {
    int all_equal;
    Scan(tmp).ExclusiveSum(equal, eq_rank, all_equal);
    if (!t) start = all_equal ? atomicAdd(m + 4, all_equal) : 0;
    __syncthreads();
    eq_rank += start;
    __syncthreads();
  }
  unsigned keep = 0;
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    bool take = ids[j] < n && rank[j] >= cut;
    if (mode == 2 && take && rank[j] == cut) take = (eq_rank++ < quota);
    if (take) {
      keep |= 1u << j;
      ++total;
    }
  }
  int offset, aggregate;
  Scan(tmp).ExclusiveSum(total, offset, aggregate);
  if (!t) start = aggregate ? atomicAdd(m + 5, aggregate) : 0;
  __syncthreads();
  offset += start;
#pragma unroll
  for (int j = 0; j < Items; ++j)
    if (keep & (1u << j)) keys[(int64_t)r * cap + offset++] = ((uint64_t)rank[j] << 32) | ~(uint32_t)ids[j];
}
template <class Raw>
int select_raw(int init,
               const Raw* x,
               int* m,
               int* hist,
               uint64_t* scratch,
               Raw* v,
               int64_t* ids,
               int rows,
               int n,
               int k,
               int cap,
               int shards,
               int largest,
               Stream st) {
  if (init) return segment_raw<Raw>(1, x, scratch, m, v, ids, rows, n, k, n, 7, 5, largest, cap, 1, st);
  dim3 grid(shards, rows);
#define DIGIT_PASS(shift)                                                \
  select_hist<Raw, shift><<<grid, 256, 0, st>>>(x, m, hist, n, largest); \
  select_pivot<shift, 8 * (sizeof(Raw) - 1)><<<rows, 256, 0, st>>>(m, hist, n, k, cap, shards)
  if constexpr (sizeof(Raw) == 4) {
    DIGIT_PASS(24);
    DIGIT_PASS(16);
  }
  DIGIT_PASS(8);
  DIGIT_PASS(0);
#undef DIGIT_PASS
  select_collect<Raw, 4><<<dim3((n + 1023) / 1024, rows), 256, 0, st>>>(x, m, scratch, n, k, cap, largest);
  return segment_raw<Raw>(0, x, scratch, m, v, ids, rows, n, k, n, 7, 5, largest, cap, 1, st);
}

extern "C" int select32(int init,
                        const uint32_t* x,
                        int* m,
                        int* hist,
                        uint64_t* scratch,
                        uint32_t* v,
                        int64_t* ids,
                        int rows,
                        int n,
                        int k,
                        int cap,
                        int shards,
                        int largest,
                        Stream st) {
  return select_raw<uint32_t>(init, x, m, hist, scratch, v, ids, rows, n, k, cap, shards, largest, st);
}

extern "C" int select16(int init,
                        const uint16_t* x,
                        int* m,
                        int* hist,
                        uint64_t* scratch,
                        uint16_t* v,
                        int64_t* ids,
                        int rows,
                        int n,
                        int k,
                        int cap,
                        int shards,
                        int largest,
                        Stream st) {
  return select_raw<uint16_t>(init, x, m, hist, scratch, v, ids, rows, n, k, cap, shards, largest, st);
}
