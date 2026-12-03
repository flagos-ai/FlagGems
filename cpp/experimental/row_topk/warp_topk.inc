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

#include <type_traits>
#include "select_small.inc"

__device__ __forceinline__ uint32_t exchange_xor(uint32_t key, int mask) {
  return __shfl_xor_sync(0xffffffffu, key, mask);
}

__device__ __forceinline__ uint64_t exchange_xor(uint64_t key, int mask) {
  uint32_t hi = __shfl_xor_sync(0xffffffffu, uint32_t(key >> 32), mask);
  uint32_t lo = __shfl_xor_sync(0xffffffffu, uint32_t(key), mask);
  return (uint64_t(hi) << 32) | lo;
}
template <class Key>
__device__ __forceinline__ Key merge_descending(Key key, int lane) {
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    Key peer = exchange_xor(key, stride);
    key = (lane & stride) ? (key < peer ? key : peer) : (key > peer ? key : peer);
  }
  return key;
}
template <class Key>
__device__ __forceinline__ Key sort_ascending(Key key, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
    for (int stride = size / 2; stride > 0; stride >>= 1) {
      Key peer = exchange_xor(key, stride);
      bool take_max = bool(lane & size) != bool(lane & stride);
      key = take_max ? (key > peer ? key : peer) : (key < peer ? key : peer);
    }
  }
  return key;
}

template <class Raw, bool Merge, bool Final, int stripes>
__global__ void warp_select(const Raw* x,
                            const uint64_t* prev,
                            uint64_t* next,
                            Raw* values,
                            int64_t* ids,
                            int n,
                            int width,
                            int k,
                            bool largest) {
  constexpr int threads = 128;
  constexpr bool local16 = sizeof(Raw) == 2 && !Merge;
  using Key = std::conditional_t<local16, uint32_t, uint64_t>;
  int tile_base = blockIdx.x * (threads * stripes);
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, row = blockIdx.y;
  __shared__ Key local[4][32];
  Key best = 0;
#pragma unroll
  for (int s = 0; s < stripes; ++s) {
    int col = blockIdx.x * (threads * stripes) + s * threads + threadIdx.x;
    Key item = 0;
    if (col < width) {
      if constexpr (Merge)
        item = prev[(int64_t)row * width + col];
      else if constexpr (local16)
        item = (uint32_t(rank_key(x[(int64_t)row * n + col], largest)) << 16) |
               ((~uint32_t(col - tile_base)) & 0xffff);
      else
        item = (uint64_t(rank_key(x[(int64_t)row * n + col], largest)) << 32) | ~uint32_t(col);
    }
    Key incoming = sort_ascending(item, lane);
    best = merge_descending(best > incoming ? best : incoming, lane);
  }
  local[warp][lane] = best;
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      Key incoming = local[w][31 - lane];
      best = merge_descending(best > incoming ? best : incoming, lane);
    }
    if (lane < k) {
      if constexpr (Final) {
        uint32_t id = local16 ? tile_base + ((~uint32_t(best)) & 0xffff) : ~uint32_t(best);
        ids[(int64_t)row * k + lane] = id;
        values[(int64_t)row * k + lane] = x[(int64_t)row * n + id];
      } else {
        uint64_t stored = best;
        if constexpr (local16) {
          uint32_t id = tile_base + ((~uint32_t(best)) & 0xffff);
          stored = best == 0 ? 0 : ((uint64_t(best >> 16) << 32) | ~id);
        }
        next[((int64_t)row * gridDim.x + blockIdx.x) * k + lane] = stored;
      }
    }
  }
}
template <class Raw>
int warp_raw(const Raw* x,
             const uint64_t* prev,
             uint64_t* next,
             Raw* v,
             int64_t* ids,
             int rows,
             int n,
             int width,
             int k,
             int desc,
             int merge,
             int final,
             Stream stream) {
  dim3 grid((width + 1023) / 1024, rows);
  if (!merge && final && width > 1024 && width <= 2048) {
    warp_select<Raw, false, true, 16>
        <<<dim3(1, rows), 128, 0, stream>>>(x, prev, next, v, ids, n, width, k, desc);
    return int(fg_last_error());
  }
#define WARP(M, F) \
  warp_select<Raw, M, F, 8><<<grid, 128, 0, stream>>>(x, prev, next, v, ids, n, width, k, desc)
  if (merge) {
    if (final) {
      WARP(true, true);
    } else {
      WARP(true, false);
    }
  } else {
    if (final) {
      WARP(false, true);
    } else {
      WARP(false, false);
    }
  }
#undef WARP
  return int(fg_last_error());
}

extern "C" int warp32(const uint32_t* x,
                      const uint64_t* prev,
                      uint64_t* next,
                      uint32_t* v,
                      int64_t* ids,
                      int rows,
                      int n,
                      int width,
                      int k,
                      int desc,
                      int merge,
                      int final,
                      Stream stream) {
  return warp_raw<uint32_t>(x, prev, next, v, ids, rows, n, width, k, desc, merge, final, stream);
}

extern "C" int warp16(const uint16_t* x,
                      const uint64_t* prev,
                      uint64_t* next,
                      uint16_t* v,
                      int64_t* ids,
                      int rows,
                      int n,
                      int width,
                      int k,
                      int desc,
                      int merge,
                      int final,
                      Stream stream) {
  return warp_raw<uint16_t>(x, prev, next, v, ids, rows, n, width, k, desc, merge, final, stream);
}
