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

// BiSheng provides the CCE instructions. Only the rank-one MLIR
// descriptor crosses the custom-op ABI. Internal tiles use raw pointers.
#include <cstdint>
#include <type_traits>

#ifndef __aicore__
#define __aicore__ __attribute__((cce_aicore))
using namespace __cce_scalar;
#endif

#define AIC_INLINE __aicore__ __attribute__((always_inline))

#ifdef __DAV_C220_VEC__
extern "C" __aicore__ void _mlir_ciface_convolution_load3d_wait(int flag) asm(
    "_mlir_ciface_convolution_load3d_wait.vector");
extern "C" AIC_INLINE void _mlir_ciface_convolution_load3d_wait(int flag) {
  (void)flag;
  wait_flag_dev(5);
  pipe_barrier(PIPE_ALL);
}
#else

namespace {

template <typename T>
struct Buffer {
  __gm__ T *allocated;
  __gm__ T *aligned;
  int64_t offset, size, stride;
};

#ifdef CONV_MODE_FILTERS
constexpr int kFilters = CONV_MODE_FILTERS;
#else
constexpr int kFilters = 32;
#endif
constexpr uintptr_t kBufferBytes = 32 * 1024;  // Half of L0A/B

template <typename T>
AIC_INLINE uint16_t convolution_resident_filter_k(uint16_t reduction, uint16_t block) {
  constexpr int capacity = 64 * 1024 / (kFilters * sizeof(T));
  return reduction <= capacity ? reduction : (capacity / block > 2 ? capacity / block - 2 : 0) * block;
}

template <typename T>
AIC_INLINE void convolution_load_filter_l0b(__cb__ T *dst, __cbuf__ T *src, uint16_t k) {
  constexpr uint16_t kFractalElements = 16 * (32 / sizeof(T));
  const auto repeat = static_cast<uint8_t>(k * kFilters / kFractalElements);
  load_cbuf_to_cb(dst, src, uint16_t {0}, repeat, uint16_t {1}, uint16_t {0}, uint8_t {0}, false, inc);
}

struct Spec {
  int h, w, oh, ow, ci, co, kh, kw, sh, sw, dh, dw, top, left, right, rows, capacity, groups;
};

struct Window {
  int first, height, top, bottom, points;
};

AIC_INLINE Window get_window(int tile, const Spec &s) {
  const int row = tile * s.rows;
  const int out_rows = s.rows < s.oh - row ? s.rows : s.oh - row;
  const int first = row * s.sh - s.top;
  const int last = first + (out_rows - 1) * s.sh + (s.kh - 1) * s.dh + 1;
  const int clipped = first > 0 ? first : 0;
  return {clipped,
          (last < s.h ? last : s.h) - clipped,
          first < 0 ? -first : 0,
          last > s.h ? last - s.h : 0,
          (out_rows * s.ow + 15) / 16 * 16};
}

template <typename T>
AIC_INLINE void multiply(__cbuf__ T *feature,
                         __cbuf__ T *filter,
                         __cc__ float *result,
                         const Window &win,
                         const Spec &s,
                         bool initializeResidentFilter) {
  constexpr uint16_t c0 = 32 / sizeof(T);
  const auto points = static_cast<uint16_t>(win.points);
  // Each step double buffers both M x K in L0A and K x N in L0B.
  // A short final window can have fewer points than output filters.
  const auto extent = points < kFilters ? kFilters : points;
  const auto block = static_cast<uint16_t>(kBufferBytes / (extent * sizeof(T) * c0) * c0);
  const auto reduction = static_cast<uint16_t>(s.kh * s.kw * s.ci);
  const uint16_t residentK = convolution_resident_filter_k<T>(reduction, block);
  if (residentK && initializeResidentFilter)
    convolution_load_filter_l0b(reinterpret_cast<__cb__ T *>(uintptr_t {0}), filter, residentK);
  set_fmatrix(static_cast<uint64_t>(s.w) | (static_cast<uint64_t>(win.height) << 16) |
              (static_cast<uint64_t>(s.left) << 32) | (static_cast<uint64_t>(s.right) << 40) |
              (static_cast<uint64_t>(win.top) << 48) | (static_cast<uint64_t>(win.bottom) << 56));
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);

  for (uint16_t start = 0; start < reduction; start += block) {
    const auto chunk = static_cast<uint16_t>(block < reduction - start ? block : reduction - start);
    const bool odd = (start / block) % 2 != 0;
    const auto event = odd ? EVENT_ID6 : EVENT_ID7;
    const uintptr_t buffer = odd ? kBufferBytes : 0;
    auto *lhs = reinterpret_cast<__ca__ T *>(buffer);
    auto *rhs = reinterpret_cast<__cb__ T *>(buffer);
    wait_flag(PIPE_M, PIPE_MTE1, event);
    using LoadType = std::conditional_t<std::is_same_v<T, bfloat16_t>, half, T>;
    img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ LoadType *>(lhs),
                         reinterpret_cast<__cbuf__ LoadType *>(feature),
                         chunk,
                         points,
                         start,
                         0,
                         s.sw,
                         s.sh,
                         s.kw,
                         s.kh,
                         s.dw,
                         s.dh,
                         false,
                         false,
                         false,
                         false,
                         s.ci);
    if (start < residentK) {
      rhs = reinterpret_cast<__cb__ T *>(uintptr_t {start} * kFilters * sizeof(T));
    } else {
      if (residentK)
        rhs = reinterpret_cast<__cb__ T *>(static_cast<uintptr_t>(residentK + (odd ? block : 0)) * kFilters *
                                           sizeof(T));
      convolution_load_filter_l0b(rhs, filter + start * kFilters, chunk);
    }
    set_flag(PIPE_MTE1, PIPE_M, event);
    wait_flag(PIPE_MTE1, PIPE_M, event);
    const uint8_t unitFlag = start + chunk == reduction ? 3 : 2;
    // With short M tiles, consecutive MADs can reach the same L0C
    // accumulator before the preceding partial sum is visible.
    if (start && points < 128) pipe_barrier(PIPE_M);
    mad(result, lhs, rhs, points, chunk, kFilters, unitFlag, false, false, start == 0);
    set_flag(PIPE_M, PIPE_MTE1, event);
  }

  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
}

template <typename T>
AIC_INLINE void load_window(
    __gm__ T *input, __cbuf__ T *local, const Window &win, int64_t batch, const Spec &s) {
  constexpr int c0 = 32 / sizeof(T);
  const int64_t offset = batch * s.ci * s.h * s.w + static_cast<int64_t>(win.first) * s.w * c0;
  const int burst = win.height * s.w;
  const int64_t stride = static_cast<int64_t>(s.h - win.height) * s.w;
  if (stride <= UINT16_MAX) {
    copy_gm_to_cbuf(local, input + offset, 0, s.ci / c0, burst, stride, 0, pad_t::PAD_NONE);
  } else {
    // A large plane can exceed the DMA source skip field even when the tile fits L1.
    const int64_t plane = static_cast<int64_t>(s.h) * s.w * c0;
    for (int group = 0; group < s.ci / c0; ++group) {
      copy_gm_to_cbuf(local + group * burst * c0,
                      input + offset + group * plane,
                      0,
                      1,
                      burst,
                      0,
                      0,
                      pad_t::PAD_NONE);
    }
  }
}

template <typename T>
AIC_INLINE void store_tile(__gm__ T *dst, __cc__ float *acc, uint16_t points, QuantMode_t quant) {
  copy_matrix_cc_to_gm(dst, acc, 0, kFilters, points, kFilters, points, 3, quant, 0, false, true);
}

// Schedule [batch, window, group] while keeping the packed tensors in
// [batch, group, window] order. A core advancing by a multiple of groups
// can keep its own filter in L0B, including for split-K partial sums.
AIC_INLINE int64_t group_tile(int64_t id, int per, int groups) {
  if (groups == 1) return id;
  const int64_t window = id / groups;
  const int64_t batch = window / per;
  return (batch * groups + id % groups) * per + window % per;
}

template <typename T>
AIC_INLINE void convolve(__gm__ T *x,
                         __gm__ T *w,
                         __gm__ T *y,
                         int block,
                         int blocks,
                         int64_t tiles,
                         const Spec &s,
                         int bias_stride = -1) {
  constexpr auto quant = std::is_same_v<T, bfloat16_t> ? QuantMode_t::F322BF16
                         : std::is_same_v<T, half>     ? QuantMode_t::F322F16
                                                       : QuantMode_t::NoQuant;
  if (block >= tiles) return;
  // A preceding native convolution can leave HF32 enabled on this Cube
  // even after the host flag is restored. Guard both Load3D entry points.
  constexpr int kHF32ModeBit = 46;
  const auto ctrl = get_ctrl();
  if constexpr (std::is_same_v<T, float>) set_ctrl(sbitset0(ctrl, kHF32ModeBit));
  set_padding(uint64_t {0});

  const int tiles_per_image = (s.oh + s.rows - 1) / s.rows;
  const int filter_groups = (s.co + kFilters - 1) / kFilters;
  const int weight_bytes = s.ci * kFilters * s.kh * s.kw * sizeof(T);
  const int feature_bytes = s.ci * ((s.rows - 1) * s.sh + (s.kh - 1) * s.dh + 1) * s.w * sizeof(T);
  // A wide FP32 window with its halo may fit only once in L1.
#ifdef CONV_MODE_FILTERS
  const bool prefetch = weight_bytes + 2 * feature_bytes <= 512 * 1024;
#else
  constexpr bool prefetch = true;
#endif
  auto *local_w = reinterpret_cast<__cbuf__ T *>(uintptr_t {0});
  auto *buffer_a = reinterpret_cast<__cbuf__ T *>(static_cast<uintptr_t>(weight_bytes));
  auto *buffer_b = reinterpret_cast<__cbuf__ T *>(static_cast<uintptr_t>(weight_bytes + feature_bytes));
  auto *acc = reinterpret_cast<__cc__ float *>(uintptr_t {0});
  // Reuse L0B across windows only while the filter group and K blocking match.
  int previous_group = -1;
  int previous_points = 0;
  const int stripes = filter_groups == 1 && blocks % s.groups == 0 ? s.groups : 1;
  int64_t tile = group_tile(block, tiles_per_image, stripes);
  auto window = get_window(tile % tiles_per_image, s);
  load_window(x, buffer_a, window, tile / tiles_per_image / filter_groups, s);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  set_nd_para(uint64_t {1} | (uint64_t {1} << 16) | (uint64_t {1} << 32));
  for (int64_t id = block, step = 0; id < tiles; id += blocks, ++step) {
    const int64_t next = group_tile(id + blocks, tiles_per_image, stripes);
    const bool alternate = step % 2 != 0;
    const auto event = alternate ? EVENT_ID1 : EVENT_ID0;
    const auto next_event = alternate ? EVENT_ID0 : EVENT_ID1;
    auto *local_x = (prefetch && alternate) ? buffer_b : buffer_a;
    auto *next_x = alternate ? buffer_a : buffer_b;
    const int group = tile / tiles_per_image % (filter_groups * s.groups);
    const bool reload_filter = group != previous_group;
    if (reload_filter) {
      // Finish reading the old filter from L1 before MTE2 overwrites it.
      if (step) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      }
      copy_gm_to_cbuf(local_w,
                      w + static_cast<int64_t>(group) * weight_bytes / sizeof(T),
                      0,
                      1,
                      weight_bytes / 32,
                      0,
                      0,
                      pad_t::PAD_NONE);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }
    Window next_window {};
    if (prefetch && id + blocks < tiles) {
      if (step) wait_flag(PIPE_MTE1, PIPE_MTE2, next_event);
      next_window = get_window(next % tiles_per_image, s);
      load_window(x, next_x, next_window, next / tiles_per_image / filter_groups, s);
      set_flag(PIPE_MTE2, PIPE_MTE1, next_event);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, event);
    if (reload_filter) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    multiply(local_x, local_w, acc, window, s, reload_filter || previous_points != window.points);
    if (prefetch && id + 2 * blocks < tiles) set_flag(PIPE_MTE1, PIPE_MTE2, event);
    if (!prefetch && id + blocks < tiles) {
      next_window = get_window(next % tiles_per_image, s);
      set_flag(PIPE_MTE1, PIPE_MTE2, event);
      wait_flag(PIPE_MTE1, PIPE_MTE2, event);
      load_window(x, buffer_a, next_window, next / tiles_per_image / filter_groups, s);
      set_flag(PIPE_MTE2, PIPE_MTE1, next_event);
    }
    const auto points = static_cast<uint16_t>(window.points);
    const int64_t offset = tile * s.capacity * kFilters;
    if (bias_stride >= 0)
      store_tile(reinterpret_cast<__gm__ float *>(y) + offset, acc, points, QuantMode_t::NoQuant);
    else
      store_tile(y + offset, acc, points, quant);
#ifndef CONV_MODE_FILTERS
    // Signal the Vector wait on channel 5 only after Fixpipe has written this tile.
    ffts_cross_core_sync(PIPE_FIX, uint16_t {0x521});
#endif
    previous_group = group;
    previous_points = window.points;
    window = next_window;
    tile = next;
  }
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  if constexpr (std::is_same_v<T, float>) set_ctrl(ctrl);
}

}  // namespace

#ifdef CONV_MODE_FILTERS
// Cube-only specialization of the shared Triton Load3D custom operation.
using Element = CONV_MODE_TYPE;

#ifdef CONV_MODE_ENTRY
// CANN 9.0 FlagTree ABI. FFTS, lock, workspace and grid dimensions
// are implicit. The host verifies the complete layout before launch.
extern "C" __global__ __attribute__((cce_kernel)) __aicore__ void CONV_MODE_ENTRY(__gm__ void *,
                                                                                  __gm__ void *,
                                                                                  __gm__ void *,
                                                                                  __gm__ Element *x,
                                                                                  __gm__ Element *w,
                                                                                  __gm__ Element *y,
                                                                                  int tiles,
                                                                                  int h,
                                                                                  int width,
                                                                                  int oh,
                                                                                  int ow,
                                                                                  int ci,
                                                                                  int co,
                                                                                  int kh,
                                                                                  int kw,
                                                                                  int sh,
                                                                                  int sw,
                                                                                  int dh,
                                                                                  int dw,
                                                                                  int top,
                                                                                  int left,
                                                                                  int right,
                                                                                  int rows,
                                                                                  int capacity,
                                                                                  int groups,
                                                                                  int blocks,
                                                                                  int,
                                                                                  int) {
  convolve(x,
           w,
           y,
           block_idx,
           blocks,
           tiles,
           Spec {h, width, oh, ow, ci, co, kh, kw, sh, sw, dh, dw, top, left, right, rows, capacity, groups});
}
#else
#define MODE_PARAMS                                                                                        \
  Buffer<Element> *x, Buffer<Element> *w, Buffer<Element> *y, int block, int blocks, int64_t tiles, int h, \
      int width, int oh, int ow, int ci, int co, int kh, int kw, int sh, int sw, int dh, int dw, int top,  \
      int left, int right, int rows, int capacity, int groups
extern "C" __aicore__ void _mlir_ciface_convolution_load3d_tile(MODE_PARAMS);
extern "C" AIC_INLINE void _mlir_ciface_convolution_load3d_tile(MODE_PARAMS) {
  convolve(x->aligned + x->offset,
           w->aligned + w->offset,
           y->aligned + y->offset,
           block,
           blocks,
           tiles,
           Spec {h, width, oh, ow, ci, co, kh, kw, sh, sw, dh, dw, top, left, right, rows, capacity, groups});
}
#undef MODE_PARAMS
#endif
#else
// BiSheng needs the explicit device prototype to preserve the .cube symbol.
#define PARAMETERS(T)                                                                                      \
  Buffer<T> *x, Buffer<T> *w, Buffer<T> *y, int block, int blocks, int64_t tiles, int h, int w_in, int oh, \
      int ow, int ci, int co, int k, int s, int p, int rows, int capacity, int bias_stride
#define MIX_ENTRY(NAME, T)                                                                          \
  extern "C" __aicore__ void _mlir_ciface_##NAME(PARAMETERS(T)) asm("_mlir_ciface_" #NAME ".cube"); \
  extern "C" AIC_INLINE void _mlir_ciface_##NAME(PARAMETERS(T)) {                                   \
    convolve(x->aligned + x->offset,                                                                \
             w->aligned + w->offset,                                                                \
             y->aligned + y->offset,                                                                \
             block,                                                                                 \
             blocks,                                                                                \
             tiles,                                                                                 \
             Spec {h, w_in, oh, ow, ci, co, k, k, s, s, 1, 1, p, p, p, rows, capacity, 1},          \
             bias_stride);                                                                          \
  }

MIX_ENTRY(convolution_load3d_f16, half);
MIX_ENTRY(convolution_load3d_bf16, bfloat16_t);
MIX_ENTRY(convolution_load3d_f32, float);
#endif
#endif
