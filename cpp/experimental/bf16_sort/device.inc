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

#include <stdint.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#ifdef FG_MUSA
#include <musa_runtime.h>
using Stream = musaStream_t;
static auto fg_last_error() {
  return musaGetLastError();
}
#else
#include <cuda_runtime.h>
using Stream = cudaStream_t;
static auto fg_last_error() {
  return cudaGetLastError();
}
#endif

// Compare in the original storage width. Signed zeros share one rank and all
// NaNs follow +inf in ascending order. The output is copied from the raw input.
__device__ __forceinline__ uint16_t rank_key(uint16_t bits, bool largest) {
  constexpr uint16_t sign = 0x8000u;
  constexpr uint16_t infinity = 0x7f80u;
  uint16_t magnitude = bits & uint16_t(~sign);
  uint16_t key = bits & sign ? uint16_t(~bits) : uint16_t(bits ^ sign);
  if (magnitude == 0) key = sign;
  if (magnitude > infinity) key = uint16_t(~uint16_t(0));
  return largest ? key : uint16_t(~key);
}

__global__ void lsd_base(int* base) {
  int row = blockIdx.x, t = threadIdx.x;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage tmp;
  int v = base[row * 256 + t], ex;
  Scan(tmp).ExclusiveSum(v, ex);
  base[row * 256 + t] = ex;
}

template <int T, int I>
__global__ void block_stable_bf16(const uint16_t* x, uint16_t* v, int64_t* ids, int width, bool desc) {
  using Sort = cub::BlockRadixSort<uint32_t, T, I>;
  extern __shared__ __align__(16) char space[];
  auto& tmp = *reinterpret_cast<typename Sort::TempStorage*>(space);
  __shared__ uint16_t raw[T * I];
  int row = blockIdx.x;
  const auto* input = x + (int64_t)row * width;
#pragma unroll
  for (int item = 0; item < I; ++item) {
    int col = item * T + threadIdx.x;
    if (col < width) raw[col] = input[col];
  }
  __syncthreads();
  uint32_t keys[I];
#pragma unroll
  for (int item = 0; item < I; ++item) {
    int col = threadIdx.x * I + item;
    unsigned key = col < width ? rank_key(raw[col], !desc) : 0xffff;
    keys[item] = (key << 16) | unsigned(col);
  }
  Sort(tmp).SortBlockedToStriped(keys, 16, 32);
#pragma unroll
  for (int item = 0; item < I; ++item) {
    int col = item * T + threadIdx.x;
    if (col < width) {
      unsigned index = keys[item] & 65535;
      ids[(int64_t)row * width + col] = index;
      if (v) v[(int64_t)row * width + col] = raw[index];
    }
  }
}

template <int T, int I>
int launch_block_stable(
    const uint16_t* input, uint16_t* values, int64_t* ids, int rows, int width, bool desc, Stream stream) {
  constexpr int scratch = sizeof(typename cub::BlockRadixSort<uint32_t, T, I>::TempStorage);
  block_stable_bf16<T, I><<<rows, T, scratch, stream>>>(input, values, ids, width, desc);
  return int(fg_last_error());
}

extern "C" int bf_stable_block(
    const uint16_t* input, uint16_t* values, int64_t* ids, int rows, int width, bool desc, Stream stream) {
  if (width <= 512) return launch_block_stable<128, 4>(input, values, ids, rows, width, desc, stream);
  if (width <= 1024) return launch_block_stable<128, 8>(input, values, ids, rows, width, desc, stream);
  if (width <= 2048) return launch_block_stable<256, 8>(input, values, ids, rows, width, desc, stream);
  if (width <= 3072) return launch_block_stable<256, 12>(input, values, ids, rows, width, desc, stream);
  return launch_block_stable<256, 16>(input, values, ids, rows, width, desc, stream);
}

namespace {
constexpr int threads = 256;
constexpr int digits = 256;
constexpr int index_bits = 20;
constexpr unsigned index_mask = (1u << index_bits) - 1;
template <bool Final>
constexpr int digit_bit = Final ? index_bits : 16;

template <int Tile, bool Final>
__global__ void stable_order_tiles(const uint16_t* input,
                                   const uint32_t* first,
                                   uint32_t* local,
                                   int* counts,
                                   int* starts,
                                   int width,
                                   bool descend) {
  constexpr int per_thread = Tile / threads;
  using BlockSort = cub::BlockRadixSort<uint32_t, threads, per_thread>;
  __shared__ union {
    typename BlockSort::TempStorage sort;
    struct {
      int start[digits];
      int end[digits];
      unsigned char digit[Tile];
    } bins;
  } shared;
  const int block = blockIdx.x, row = blockIdx.y, thread = threadIdx.x;
  const int begin = block * Tile;
  const int valid = min(Tile, width - begin);
  const int64_t row_begin = (int64_t)row * width;
  uint32_t keys[per_thread];
#pragma unroll
  for (int item = 0; item < per_thread; ++item) {
    const int col = thread * per_thread + item;
    uint32_t key = ~0u;
    if (col < valid) {
      if constexpr (Final) {
        key = first[row_begin + begin + col];
      } else {
        const unsigned index = begin + col;
        key = (uint32_t(rank_key(input[row_begin + index], !descend)) << 16) | col;
      }
    }
    keys[item] = key;
  }
  BlockSort(shared.sort).SortBlockedToStriped(keys, digit_bit<Final>, digit_bit<Final> + 8);
  __syncthreads();
  shared.bins.start[thread] = 0;
  shared.bins.end[thread] = 0;
#pragma unroll
  for (int item = 0; item < per_thread; ++item) {
    const int col = item * threads + thread;
    shared.bins.digit[col] = (keys[item] >> digit_bit<Final>)&255;
    if (col < valid) local[row_begin + begin + col] = keys[item];
  }
  __syncthreads();
#pragma unroll
  for (int item = 0; item < per_thread; ++item) {
    const int col = item * threads + thread;
    const int digit = shared.bins.digit[col];
    if (col < valid) {
      if (!col || digit != shared.bins.digit[col - 1]) shared.bins.start[digit] = col;
      if (col + 1 == valid || digit != shared.bins.digit[col + 1]) shared.bins.end[digit] = col + 1;
    }
  }
  __syncthreads();
  const int64_t tab = ((int64_t)row * gridDim.x + block) * digits + thread;
  const int first_pos = shared.bins.start[thread];
  counts[tab] = shared.bins.end[thread] - first_pos;
  starts[tab] = first_pos;
}

// Load adjacent digits of one tile together, then scan tile offsets in warps.
__global__ void stable_prefix_tiles(int* counts, int* total, int tiles) {
  constexpr int group = 8, warp_width = 32;
  const int row = blockIdx.y, group_begin = blockIdx.x * group;
  const int thread = threadIdx.x, warp = thread / warp_width, lane = thread % warp_width;
  const int read_digit = thread % group, read_tile = thread / group;
  __shared__ int transpose[group][warp_width + 1];
  int prior = 0;
  for (int off = 0; off < tiles; off += warp_width) {
    const int idx = off + read_tile;
    const int64_t slot = ((int64_t)row * tiles + idx) * digits + group_begin + read_digit;
    transpose[read_digit][read_tile] = idx < tiles ? counts[slot] : 0;
    __syncthreads();
    int value = transpose[warp][lane];
    int end = value;
#pragma unroll
    for (int step = 1; step < warp_width; step *= 2) {
      int earlier = __shfl_up_sync(0xffffffffu, end, step, warp_width);
      if (lane >= step) end += earlier;
    }
    const int sum = __shfl_sync(0xffffffffu, end, warp_width - 1, warp_width);
    __syncthreads();
    transpose[warp][lane] = prior + end - value;
    prior += sum;
    __syncthreads();
    if (idx < tiles) counts[slot] = transpose[read_digit][read_tile];
    __syncthreads();
  }
  if (!lane) total[row * digits + group_begin + warp] = prior;
}

template <int Tile, bool Final>
__global__ void stable_scatter_tiles(const uint16_t* input,
                                     const uint32_t* local,
                                     uint32_t* first,
                                     const int* counts,
                                     const int* starts,
                                     const int* bins,
                                     uint16_t* values,
                                     int64_t* indices,
                                     int width) {
  constexpr int per_thread = Tile / threads;
  const int row = blockIdx.y, block = blockIdx.x, thread = threadIdx.x;
  const int begin = block * Tile;
  const int64_t row_begin = (int64_t)row * width;
  const int64_t tab = ((int64_t)row * gridDim.x + block) * digits;
  __shared__ int base[digits];
  base[thread] = counts[tab + thread] + bins[row * digits + thread] - starts[tab + thread];
  __syncthreads();
#pragma unroll
  for (int item = 0; item < per_thread; ++item) {
    int col = item * threads + thread;
    if (begin + col < width) {
      const uint32_t key = local[row_begin + begin + col];
      const int digit = (key >> digit_bit<Final>)&255;
      const int64_t dst = row_begin + base[digit] + col;
      if constexpr (Final) {
        unsigned index = key & index_mask;
        indices[dst] = index;
        if (values) values[dst] = input[row_begin + index];
      } else {
        // Keep only the high digit and the absolute index after the low digit pass.
        const uint32_t index = begin + (key & 65535);
        first[dst] = ((key >> 24) << index_bits) | index;
      }
    }
  }
}

template <int Tile, bool Final>
void stable_radix_pass(const uint16_t* input,
                       uint32_t* first,
                       uint32_t* local,
                       int* count,
                       int* start,
                       int* bins,
                       uint16_t* v,
                       int64_t* ids,
                       int rows,
                       int width,
                       int tiles,
                       bool descend,
                       Stream stream) {
  dim3 grid(tiles, rows);
  stable_order_tiles<Tile, Final>
      <<<grid, threads, 0, stream>>>(input, first, local, count, start, width, descend);
  stable_prefix_tiles<<<dim3(32, rows), threads, 0, stream>>>(count, bins, tiles);
  lsd_base<<<rows, threads, 0, stream>>>(bins);
  stable_scatter_tiles<Tile, Final>
      <<<grid, threads, 0, stream>>>(input, local, first, count, start, bins, v, ids, width);
}

template <int Tile>
int stable_radix(const uint16_t* input,
                 uint32_t* first,
                 uint32_t* local,
                 int* counts,
                 int* starts,
                 int* bins,
                 uint16_t* values,
                 int64_t* indices,
                 int rows,
                 int width,
                 bool descend,
                 Stream stream) {
  const int tiles = (width + Tile - 1) / Tile;
  stable_radix_pass<Tile, false>(input,
                                 first,
                                 local,
                                 counts,
                                 starts,
                                 bins,
                                 values,
                                 indices,
                                 rows,
                                 width,
                                 tiles,
                                 descend,
                                 stream);
  stable_radix_pass<Tile, true>(input,
                                first,
                                local,
                                counts,
                                starts,
                                bins,
                                values,
                                indices,
                                rows,
                                width,
                                tiles,
                                descend,
                                stream);
  return int(fg_last_error());
}
}  // namespace

extern "C" int bf16_stable_radix(const uint16_t* input,
                                 uint32_t* first,
                                 uint32_t* local,
                                 int* counts,
                                 int* starts,
                                 int* bins,
                                 uint16_t* values,
                                 int64_t* indices,
                                 int rows,
                                 int width,
                                 bool descend,
                                 int tile,
                                 Stream stream) {
#ifdef FG_MUSA
  if (tile == 4096)
    return stable_radix<
        4096>(input, first, local, counts, starts, bins, values, indices, rows, width, descend, stream);
  return stable_radix<
      2048>(input, first, local, counts, starts, bins, values, indices, rows, width, descend, stream);
#else
  return stable_radix<
      1024>(input, first, local, counts, starts, bins, values, indices, rows, width, descend, stream);
#endif
}
