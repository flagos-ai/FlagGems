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

// Each tile retains the original rank keys in registers across both radix
// passes. The union of its local K winners with the other tiles contains a
// legal row TopK, including when several values are equal at the cutoff.
__global__ void bf_tile_candidates(
    const uint16_t* x, uint64_t* entries, int n, int tiles, int k, bool largest) {
  constexpr int T = 256, Items = 16, width = T * Items;
  const int tile = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  const int start = tile * width;
  const auto* src = x + (int64_t)row * n;
  auto* out = entries + ((int64_t)row * tiles + tile) * k;
  uint16_t keys[Items];
  using Scan = cub::BlockScan<int, T>;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ int hist[T / 32][256];
  __shared__ int cut, above, number_greater, number_equal;
  if (lane == 0) cut = above = number_greater = number_equal = 0;
  const int valid = min(width, n - start);
  const int keep = min(k, valid);
  for (int pos = keep + lane; pos < k; pos += T) out[pos] = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int off = i * T + lane;
    keys[i] = off < valid ? rank_key(src[start + off], largest) : 0;
  }
  __syncthreads();
#pragma unroll
  for (int shift = 8; shift >= 0; shift -= 8) {
    for (int i = lane; i < (T / 32) * 256; i += T) hist[i / 256][i % 256] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      if (i * T + lane < valid && (shift || (keys[i] >> 8) == cut))
        atomicAdd(&hist[lane / 32][(keys[i] >> shift) & 255], 1);
    }
    __syncthreads();
    int digit = 255 - lane, count = 0, prefix;
#pragma unroll
    for (int warp = 0; warp < T / 32; ++warp) count += hist[warp][digit];
    Scan(scratch).ExclusiveSum(count, prefix);
    int old_cut = cut, old_above = above;
    __syncthreads();
    prefix += old_above;
    if (prefix < keep && prefix + count >= keep) {
      cut = (old_cut << 8) | digit;
      above = prefix;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int off = i * T + lane;
    if (off >= valid || keys[i] < cut) continue;
    const int slot = keys[i] > cut ? atomicAdd(&number_greater, 1)
                                  : above + atomicAdd(&number_equal, 1);
    if (slot < keep) out[slot] = (uint64_t(keys[i]) << 32) | ~uint32_t(start + off);
  }
}

template <int I>
__global__ void bf_merge_candidates(
    const uint16_t* x, const uint64_t* entries, uint16_t* v, int64_t* ids, int n, int count, int k) {
  constexpr int T = 256, cap = T * I;
  using Sort = cub::BlockRadixSort<uint32_t, T, I>;
  __shared__ typename Sort::TempStorage scratch;
  const int row = blockIdx.x;
  entries += (int64_t)row * count;
  uint32_t keys[I];
#pragma unroll
  for (int i = 0; i < I; ++i) {
    const int pos = i*T + threadIdx.x;
    uint64_t candidate = pos < count ? entries[pos] : 0;
    // A positive low word separates every real BF16 key from padding, even
    // when the numerical rank is zero. The low word locates its original ID.
    keys[i] = candidate ? (uint32_t(candidate >> 32) << 16) | (cap - pos) : 0;
  }
  Sort(scratch).SortDescendingBlockedToStriped(keys);
#pragma unroll
  for (int i = 0; i < I; ++i) {
    const int slot = i*T + threadIdx.x;
    if (slot < k) {
      const int pos = cap - (keys[i] & 65535);
      uint32_t index = ~uint32_t(entries[pos]);
      ids[(int64_t)row * k + slot] = index;
      v[(int64_t)row * k + slot] = x[(int64_t)row * n + index];
    }
  }
}

extern "C" int bf_tiles(const uint16_t* x,
                        uint64_t* entries,
                        uint16_t* v,
                        int64_t* ids,
                        int rows,
                        int n,
                        int k,
                        bool largest,
                        Stream stream) {
  const int tiles = (n + 4095) / 4096;
  const int count = tiles * k;
  bf_tile_candidates<<<dim3(tiles, rows), 256, 0, stream>>>(x, entries, n, tiles, k, largest);
  int status = int(fg_last_error());
  if (status) return status;
#define MERGE_BF16(I) \
  bf_merge_candidates<I><<<rows, 256, 0, stream>>>(x, entries, v, ids, n, count, k)
  if (count <= 512) {
    MERGE_BF16(2);
  } else if (count <= 1024) {
    MERGE_BF16(4);
  } else if (count <= 2048) {
    MERGE_BF16(8);
  } else if (count <= 4096) {
    MERGE_BF16(16);
  } else {
    MERGE_BF16(32);
  }
#undef MERGE_BF16
  return int(fg_last_error());
}
