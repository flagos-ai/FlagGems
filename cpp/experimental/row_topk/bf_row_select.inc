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
#include <cub/block/block_scan.cuh>

// Short rectangular BF16 batches can keep all digit counts and the selected
// keys on chip. Width is bounded by the 16-bit logical index in the packed key.
template <int Items>
__global__ void bf_row_select(const uint16_t* x, uint16_t* v, int64_t* ids, int n, int k, bool largest) {
  constexpr int T = 256;
  int row = blockIdx.x, lane = threadIdx.x, warp = lane / 32;
  const auto* row_x = x + (int64_t)row * n;
  using Scan = cub::BlockScan<int, T>;
  using Sort = cub::BlockRadixSort<uint32_t, T, Items>;
  __shared__ union Scratch {
    struct Hist {
      int counts[8][256];
      typename Scan::TempStorage scan;
    } hist;
    typename Sort::TempStorage sort;
  } tmp;
  __shared__ uint32_t chosen[T * Items];
  __shared__ int cut, above, gt_count, eq_count;
  if (!lane) {
    cut = 0;
    above = 0;
    gt_count = 0;
    eq_count = 0;
  }
  __syncthreads();
#pragma unroll
  for (int shift = 8; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < 8; ++w) tmp.hist.counts[w][lane] = 0;
    __syncthreads();
    for (int i = lane; i < n; i += T) {
      unsigned rank = rank_key(row_x[i], largest);
      if (shift || int(rank >> 8) == cut) atomicAdd(&tmp.hist.counts[warp][(rank >> shift) & 255], 1);
    }
    __syncthreads();
    int digit = 255 - lane, count = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) count += tmp.hist.counts[w][digit];
    int prefix;
    Scan(tmp.hist.scan).ExclusiveSum(count, prefix);
    int old_cut = cut, old_above = above;
    __syncthreads();
    prefix += old_above;
    if (prefix < k && prefix + count >= k) {
      cut = (old_cut << 8) | digit;
      above = prefix;
    }
    __syncthreads();
  }
  for (int i = lane; i < n; i += T) {
    uint32_t rank = rank_key(row_x[i], largest);
    if (rank >= (unsigned)cut) {
      int dest = rank > (unsigned)cut ? atomicAdd(&gt_count, 1) : above + atomicAdd(&eq_count, 1);
      if (dest < k) chosen[dest] = (rank << 16) | ((~unsigned(i)) & 0xffff);
    }
  }
  __syncthreads();
  uint32_t keys[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int off = lane * Items + j;
    keys[j] = off < k ? chosen[off] : 0;
  }
  Sort(tmp.sort).SortDescendingBlockedToStriped(keys);
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int slot = j * T + lane;
    if (slot < k) {
      unsigned ix = (~keys[j]) & 0xffff;
      ids[(int64_t)row * k + slot] = ix;
      v[(int64_t)row * k + slot] = row_x[ix];
    }
  }
}
extern "C" int bfrow(
    const uint16_t* x, uint16_t* v, int64_t* ids, int rows, int n, int k, int largest, Stream stream) {
#define LAUNCH_BF(I) bf_row_select<I><<<rows, 256, 0, stream>>>(x, v, ids, n, k, largest)
  if (k <= 256) {
    LAUNCH_BF(1);
  } else if (k <= 512) {
    LAUNCH_BF(2);
  } else if (k <= 1024) {
    LAUNCH_BF(4);
  } else {
    LAUNCH_BF(8);
  }
#undef LAUNCH_BF
  return int(fg_last_error());
}
