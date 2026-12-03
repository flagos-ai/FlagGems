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

#include <cub/block/block_radix_sort.cuh>
#include "score_key.inc"

template <class Raw, int Threads, int Items, bool Compact>
__global__ void sort_tile(const Raw* x,
                          const uint64_t* entries,
                          const int* meta,
                          Raw* v,
                          int64_t* ids,
                          int n,
                          int k,
                          int stride,
                          int meta_stride,
                          int offset,
                          bool largest) {
  constexpr int cap = Threads * Items;
  using Sort = cub::BlockRadixSort<Raw, Threads, Items, uint32_t>;
  extern __shared__ __align__(16) char space[];
  auto& tmp = *reinterpret_cast<typename Sort::TempStorage*>(space);
  int row = blockIdx.x;
  int valid = Compact ? meta[(int64_t)row * meta_stride + offset] : n;
  Raw rank[Items];
  uint32_t index[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int lane = threadIdx.x * Items + j;
    Raw score = Raw(~Raw(0));
    uint32_t idx = 0;
    if (lane < valid) {
      if constexpr (Compact) {
        uint64_t key = entries[(int64_t)row * cap + lane];
        score = Raw(~Raw(key >> 32));
        idx = ~static_cast<uint32_t>(key);
      } else {
        score = rank_key(x[(int64_t)row * stride + lane], !largest);
        idx = lane;
      }
    }
    rank[j] = score;
    index[j] = idx;
  }
  Sort(tmp).SortBlockedToStriped(rank, index);
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int dst = j * Threads + threadIdx.x;
    if (dst < k) {
      uint32_t idx = index[j];
      ids[(int64_t)row * k + dst] = idx;
      v[(int64_t)row * k + dst] = x[(int64_t)row * stride + idx];
    }
  }
}

template <class Raw, int T, int I, bool C>
int invoke(int init,
           const Raw* x,
           const uint64_t* entries,
           const int* meta,
           Raw* v,
           int64_t* ids,
           int rows,
           int n,
           int k,
           int stride,
           int ms,
           int off,
           bool largest,
           Stream stream) {
  int bytes = sizeof(typename cub::BlockRadixSort<Raw, T, I, uint32_t>::TempStorage);
  if (init) return bytes > 48 * 1024 ? (int)set_func(sort_tile<Raw, T, I, C>, dyn_attr, bytes) : 0;
  sort_tile<Raw, T, I, C>
      <<<rows, T, bytes, stream>>>(x, entries, meta, v, ids, n, k, stride, ms, off, largest);
  return (int)fg_last_error();
}
template <class Raw>
int segment_raw(int init,
                const Raw* x,
                const uint64_t* entries,
                const int* meta,
                Raw* v,
                int64_t* ids,
                int rows,
                int n,
                int k,
                int stride,
                int ms,
                int off,
                int largest,
                int cap,
                int compact,
                Stream stream) {
#define DISPATCH(T, I)                       \
  if (compact)                               \
    return invoke<Raw, T, I, true>(init,     \
                                   x,        \
                                   entries,  \
                                   meta,     \
                                   v,        \
                                   ids,      \
                                   rows,     \
                                   n,        \
                                   k,        \
                                   stride,   \
                                   ms,       \
                                   off,      \
                                   largest,  \
                                   stream);  \
  else                                       \
    return invoke<Raw, T, I, false>(init,    \
                                    x,       \
                                    entries, \
                                    meta,    \
                                    v,       \
                                    ids,     \
                                    rows,    \
                                    n,       \
                                    k,       \
                                    stride,  \
                                    ms,      \
                                    off,     \
                                    largest, \
                                    stream)
  switch (cap) {
    case 512: {
      DISPATCH(128, 4);
    }
    case 1024: {
      DISPATCH(256, 4);
    }
    case 2048: {
      DISPATCH(256, 8);
    }
    case 4096: {
      DISPATCH(256, 16);
    }
    case 8192: {
      DISPATCH(512, 16);
    }
    default:
      return -1;
  }
}

extern "C" int segment32(int init,
                         const uint32_t* x,
                         const uint64_t* entries,
                         const int* meta,
                         uint32_t* v,
                         int64_t* ids,
                         int rows,
                         int n,
                         int k,
                         int stride,
                         int ms,
                         int off,
                         int largest,
                         int cap,
                         int compact,
                         Stream stream) {
  return segment_raw<
      uint32_t>(init, x, entries, meta, v, ids, rows, n, k, stride, ms, off, largest, cap, compact, stream);
}

extern "C" int segment16(int init,
                         const uint16_t* x,
                         const uint64_t* entries,
                         const int* meta,
                         uint16_t* v,
                         int64_t* ids,
                         int rows,
                         int n,
                         int k,
                         int stride,
                         int ms,
                         int off,
                         int largest,
                         int cap,
                         int compact,
                         Stream stream) {
  return segment_raw<
      uint16_t>(init, x, entries, meta, v, ids, rows, n, k, stride, ms, off, largest, cap, compact, stream);
}
