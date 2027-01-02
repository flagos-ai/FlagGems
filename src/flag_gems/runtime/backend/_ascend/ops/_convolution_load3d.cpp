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
#include <type_traits>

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

constexpr int kFilters = 32;
constexpr uintptr_t kBufferBytes = 32 * 1024;  // Half of L0A/B

template <typename T>
AIC_INLINE uint16_t convolution_resident_filter_k(uint16_t reduction, uint16_t block) {
  constexpr int capacity = 64 * 1024 / (32 * sizeof(T));
  return reduction <= capacity ? reduction : (capacity / block > 2 ? capacity / block - 2 : 0) * block;
}

template <typename T>
AIC_INLINE void convolution_load_filter_l0b(__cb__ T *dst, __cbuf__ T *src, uint16_t k) {
  constexpr uint16_t kFractalElements = 16 * (32 / sizeof(T));
  const auto repeat = static_cast<uint8_t>(k * 32 / kFractalElements);
  load_cbuf_to_cb(dst, src, uint16_t {0}, repeat, uint16_t {1}, uint16_t {0}, uint8_t {0}, false, inc);
}

struct Spec {
  int h, w, oh, ow, ci, co, k, s, p, rows, capacity;
};

struct Window {
  int first, height, top, bottom, points;
};

AIC_INLINE Window get_window(int tile, const Spec &s) {
  const int row = tile * s.rows;
  const int out_rows = s.rows < s.oh - row ? s.rows : s.oh - row;
  const int first = row * s.s - s.p;
  const int last = first + (out_rows - 1) * s.s + s.k;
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
  const auto block = static_cast<uint16_t>(kBufferBytes / (points * sizeof(T) * c0) * c0);
  const auto reduction = static_cast<uint16_t>(s.k * s.k * s.ci);
  const uint16_t residentK = convolution_resident_filter_k<T>(reduction, block);
  if (residentK && initializeResidentFilter)
    convolution_load_filter_l0b(reinterpret_cast<__cb__ T *>(uintptr_t {0}), filter, residentK);
  set_fmatrix(static_cast<uint64_t>(s.w) | (static_cast<uint64_t>(win.height) << 16) |
              (static_cast<uint64_t>(s.p) << 32) | (static_cast<uint64_t>(s.p) << 40) |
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
                         s.s,
                         s.s,
                         s.k,
                         s.k,
                         1,
                         1,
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

template <typename T>
AIC_INLINE void convolve(Buffer<T> *input,
                         Buffer<T> *weight,
                         Buffer<T> *output,
                         int block,
                         int blocks,
                         int64_t tiles,
                         const Spec &s,
                         int bias_stride) {
  constexpr auto quant = std::is_same_v<T, bfloat16_t> ? QuantMode_t::F322BF16
                         : std::is_same_v<T, half>     ? QuantMode_t::F322F16
                                                       : QuantMode_t::NoQuant;
  if (block >= tiles) return;
  const int tiles_per_image = (s.oh + s.rows - 1) / s.rows;
  const int filter_groups = (s.co + kFilters - 1) / kFilters;
  const int weight_bytes = s.ci * kFilters * s.k * s.k * sizeof(T);
  const int feature_bytes = s.ci * ((s.rows - 1) * s.s + s.k) * s.w * sizeof(T);
  auto *x = input->aligned + input->offset;
  auto *w = weight->aligned + weight->offset;
  auto *y = output->aligned + output->offset;
  auto *local_w = reinterpret_cast<__cbuf__ T *>(uintptr_t {0});
  auto *buffer_a = reinterpret_cast<__cbuf__ T *>(static_cast<uintptr_t>(weight_bytes));
  auto *buffer_b = reinterpret_cast<__cbuf__ T *>(static_cast<uintptr_t>(weight_bytes + feature_bytes));
  auto *acc = reinterpret_cast<__cc__ float *>(uintptr_t {0});
  // Reuse L0B across windows only while the filter group and K blocking match.
  int previous_group = -1;
  int previous_points = 0;
  auto window = get_window(block % tiles_per_image, s);
  load_window(x, buffer_a, window, block / tiles_per_image / filter_groups, s);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  set_nd_para(uint64_t {1} | (uint64_t {1} << 16) | (uint64_t {1} << 32));
  for (int64_t tile = block, step = 0; tile < tiles; tile += blocks, ++step) {
    const bool alternate = step % 2 != 0;
    const auto event = alternate ? EVENT_ID1 : EVENT_ID0;
    const auto next_event = alternate ? EVENT_ID0 : EVENT_ID1;
    auto *local_x = alternate ? buffer_b : buffer_a;
    auto *next_x = alternate ? buffer_a : buffer_b;
    const int group = tile / tiles_per_image % filter_groups;
    const bool reload_filter = group != previous_group;
    if (reload_filter) {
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
    if (tile + blocks < tiles) {
      if (step) wait_flag(PIPE_MTE1, PIPE_MTE2, next_event);
      const int64_t next = tile + blocks;
      next_window = get_window(next % tiles_per_image, s);
      load_window(x, next_x, next_window, next / tiles_per_image / filter_groups, s);
      set_flag(PIPE_MTE2, PIPE_MTE1, next_event);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, event);
    if (reload_filter) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    multiply(local_x, local_w, acc, window, s, reload_filter || previous_points != window.points);
    if (tile + 2 * blocks < tiles) set_flag(PIPE_MTE1, PIPE_MTE2, event);
    const auto points = static_cast<uint16_t>(window.points);
    const int64_t offset = tile * s.capacity * kFilters;
    if (bias_stride >= 0)
      store_tile(reinterpret_cast<__gm__ float *>(y) + offset, acc, points, QuantMode_t::NoQuant);
    else
      store_tile(y + offset, acc, points, quant);
    // Signal the Vector wait on channel 5 only after Fixpipe has written this tile.
    ffts_cross_core_sync(PIPE_FIX, uint16_t {0x521});
    previous_group = group;
    previous_points = window.points;
    window = next_window;
  }
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

}  // namespace

// BiSheng needs the explicit device prototype to preserve the .cube symbol.
#define PARAMETERS(T)                                                                                      \
  Buffer<T> *x, Buffer<T> *w, Buffer<T> *y, int block, int blocks, int64_t tiles, int h, int w_in, int oh, \
      int ow, int ci, int co, int k, int s, int p, int rows, int capacity, int bias_stride
#define MIX_ENTRY(NAME, T)                                                                          \
  extern "C" __aicore__ void _mlir_ciface_##NAME(PARAMETERS(T)) asm("_mlir_ciface_" #NAME ".cube"); \
  extern "C" AIC_INLINE void _mlir_ciface_##NAME(PARAMETERS(T)) {                                   \
    convolve(x,                                                                                     \
             w,                                                                                     \
             y,                                                                                     \
             block,                                                                                 \
             blocks,                                                                                \
             tiles,                                                                                 \
             Spec {h, w_in, oh, ow, ci, co, k, s, p, rows, capacity},                               \
             bias_stride);                                                                          \
  }

MIX_ENTRY(convolution_load3d_f16, half);
MIX_ENTRY(convolution_load3d_bf16, bfloat16_t);
MIX_ENTRY(convolution_load3d_f32, float);
#endif
