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
  load_cbuf_to_cb(dst,
                  src,
                  uint16_t {0},
                  static_cast<uint8_t>(k * 32 / kFractalElements),
                  uint16_t {1},
                  uint16_t {0},
                  uint8_t {0},
                  false,
                  inc);
}

template <typename T>
AIC_INLINE void multiply(__cbuf__ T *feature,
                         __cbuf__ T *filter,
                         __cc__ float *result,
                         uint64_t width,
                         uint64_t height,
                         uint16_t channels,
                         uint8_t size,
                         uint16_t points,
                         uint64_t horizontalPadding,
                         uint64_t padTop,
                         uint64_t padBottom,
                         uint8_t stride,
                         bool initializeResidentFilter) {
  constexpr uint16_t c0 = 32 / sizeof(T);
  const auto block = static_cast<uint16_t>(kBufferBytes / (points * sizeof(T) * c0) * c0);
  const auto reduction = static_cast<uint16_t>(size * size * channels);
  const uint16_t residentK = convolution_resident_filter_k<T>(reduction, block);
  if (residentK && initializeResidentFilter)
    convolution_load_filter_l0b(reinterpret_cast<__cb__ T *>(uintptr_t {0}), filter, residentK);
  set_fmatrix(width | (height << 16) | (horizontalPadding << 32) | (horizontalPadding << 40) |
              (padTop << 48) | (padBottom << 56));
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
                         stride,
                         stride,
                         size,
                         size,
                         1,
                         1,
                         false,
                         false,
                         false,
                         false,
                         channels);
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

struct Window {
  int first;
  int height;
  int top;
  int bottom;
  int points;
};

AIC_INLINE Window get_window(
    int tile, int height, int out_height, int out_width, int rows, int stride, int filter, int padding) {
  const int row = tile * rows;
  const int out_rows = rows < out_height - row ? rows : out_height - row;
  const int first = row * stride - padding;
  const int last = first + (out_rows - 1) * stride + filter;
  const int clipped = first > 0 ? first : 0;
  return {clipped,
          (last < height ? last : height) - clipped,
          first < 0 ? -first : 0,
          last > height ? last - height : 0,
          (out_rows * out_width + 15) / 16 * 16};
}

template <typename T>
AIC_INLINE void load_window(__gm__ T *input,
                            __cbuf__ T *local,
                            const Window &window,
                            int64_t batch,
                            int height,
                            int width,
                            int channels) {
  constexpr int c0 = 32 / sizeof(T);
  const int64_t offset = batch * channels * height * width + static_cast<int64_t>(window.first) * width * c0;
  const int burst = window.height * width;
  const int64_t stride = static_cast<int64_t>(height - window.height) * width;
  if (stride <= UINT16_MAX) {
    copy_gm_to_cbuf(local, input + offset, 0, channels / c0, burst, stride, 0, pad_t::PAD_NONE);
  } else {
    // A large plane can exceed the DMA source skip field even when the tile fits L1.
    const int64_t plane = static_cast<int64_t>(height) * width * c0;
    for (int group = 0; group < channels / c0; ++group) {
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
AIC_INLINE void convolve(Buffer<T> *input,
                         Buffer<T> *weight,
                         Buffer<T> *output,
                         int block,
                         int blocks,
                         int64_t tiles,
                         int height,
                         int width,
                         int out_height,
                         int out_width,
                         int channels,
                         int filters,
                         int filter_size,
                         int stride,
                         int padding,
                         int rows,
                         int tile_capacity,
                         int bias_stride) {
  constexpr int c0 = 32 / sizeof(T);
  constexpr auto quant = std::is_same_v<T, bfloat16_t> ? QuantMode_t::F322BF16
                         : std::is_same_v<T, half>     ? QuantMode_t::F322F16
                                                       : QuantMode_t::NoQuant;
  if (block >= tiles) return;
  const int tiles_per_image = (out_height + rows - 1) / rows;
  const int filter_groups = (filters + kFilters - 1) / kFilters;
  const int weight_bytes = channels * kFilters * filter_size * filter_size * sizeof(T);
  const int feature_bytes = channels * ((rows - 1) * stride + filter_size) * width * sizeof(T);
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
  auto window =
      get_window(block % tiles_per_image, height, out_height, out_width, rows, stride, filter_size, padding);
  load_window(x, buffer_a, window, block / tiles_per_image / filter_groups, height, width, channels);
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
      next_window = get_window(next % tiles_per_image,
                               height,
                               out_height,
                               out_width,
                               rows,
                               stride,
                               filter_size,
                               padding);
      load_window(x, next_x, next_window, next / tiles_per_image / filter_groups, height, width, channels);
      set_flag(PIPE_MTE2, PIPE_MTE1, next_event);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, event);
    if (reload_filter) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    multiply(local_x,
             local_w,
             acc,
             width,
             window.height,
             channels,
             filter_size,
             window.points,
             padding,
             window.top,
             window.bottom,
             stride,
             reload_filter || previous_points != window.points);
    if (tile + 2 * blocks < tiles) set_flag(PIPE_MTE1, PIPE_MTE2, event);
    const auto points = static_cast<uint16_t>(window.points);
    if (bias_stride >= 0) {
      copy_matrix_cc_to_gm(reinterpret_cast<__gm__ float *>(y) + tile * tile_capacity * kFilters,
                           acc,
                           0,
                           kFilters,
                           points,
                           kFilters,
                           points,
                           3,
                           QuantMode_t::NoQuant,
                           0,
                           false,
                           true);
    } else {
      copy_matrix_cc_to_gm(y + tile * tile_capacity * kFilters,
                           acc,
                           0,
                           kFilters,
                           points,
                           kFilters,
                           points,
                           3,
                           quant,
                           0,
                           false,
                           true);
    }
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
#define MIX_ENTRY(NAME, T)                                                                                  \
  extern "C" __aicore__ void _mlir_ciface_##NAME(PARAMETERS(T)) asm("_mlir_ciface_" #NAME ".cube");         \
  extern "C" AIC_INLINE void _mlir_ciface_##NAME(PARAMETERS(T)) {                                           \
    convolve(x, w, y, block, blocks, tiles, h, w_in, oh, ow, ci, co, k, s, p, rows, capacity, bias_stride); \
  }

MIX_ENTRY(convolution_load3d_f16, half);
MIX_ENTRY(convolution_load3d_bf16, bfloat16_t);
MIX_ENTRY(convolution_load3d_f32, float);
