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

#include <ATen/ATen.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>
#ifdef FG_MUSA
#include "torch_musa/csrc/core/MUSAStream.h"
static void* stream_for(int dev) {
  return reinterpret_cast<void*>(c10::musa::getCurrentMUSAStream(dev).stream());
}
#else
#include <c10/cuda/CUDAStream.h>
static void* stream_for(int dev) {
  return reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(dev).stream());
}
#endif
extern "C" int segment32(int,
                         const void*,
                         const void*,
                         const void*,
                         void*,
                         void*,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         void*);
extern "C" int segment16(int,
                         const void*,
                         const void*,
                         const void*,
                         void*,
                         void*,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         int,
                         void*);
extern "C" int select32(
    int, const void*, void*, void*, void*, void*, void*, int, int, int, int, int, int, void*);
extern "C" int select16(
    int, const void*, void*, void*, void*, void*, void*, int, int, int, int, int, int, void*);
extern "C" int small32(
    const void*, const void*, void*, void*, void*, int, int, int, int, int, int, int, void*);
extern "C" int warp32(
    const void*, const void*, void*, void*, void*, int, int, int, int, int, int, int, void*);
extern "C" int warp16(
    const void*, const void*, void*, void*, void*, int, int, int, int, int, int, int, void*);
#ifdef FG_MUSA
extern "C" int bf_tiles(const void*, void*, void*, void*, int, int, int, bool, void*);
#endif
extern "C" int bfrow(const void*, void*, void*, int, int, int, int, void*);
static int ceiling_pow2(int n) {
  int p = 1;
  while (p < n) p *= 2;
  return p;
}

extern "C" int prepare_selector() {
  void* s = nullptr;
  for (int c : {512, 1024, 2048, 4096, 8192}) {
    for (int compact : {0, 1}) {
      int rc = segment32(1, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, 1, c, compact, s);
      if (rc) return rc;
      rc = segment16(1, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, 1, c, compact, s);
      if (rc) return rc;
    }
  }
  return 0;
}

// Preparation is device-specific. Warm the selected path before capturing.
static std::tuple<at::Tensor, at::Tensor> run(
    const at::Tensor& input, c10::SymInt ks, int64_t dim, bool largest, bool sorted) {
  int64_t kval = ks.expect_int();
  c10::DeviceGuard guard(input.device());
  static thread_local int prepared_device = -1;
  if (prepared_device != input.device().index()) {
    TORCH_CHECK(prepare_selector() == 0, "could not prepare row topk kernels");
    prepared_device = input.device().index();
  }
  int rank = input.dim();
  int last = rank ? at::maybe_wrap_dim(dim, rank) : 0;
  bool bf16 = input.scalar_type() == at::kBFloat16;
  TORCH_CHECK((input.scalar_type() == at::kFloat || bf16) && rank > 0,
              "expected rows of float32 or bfloat16");
  auto x = last == rank - 1 ? input : input.movedim(last, -1);
  if (!x.is_contiguous()) x = x.contiguous();
  int64_t n64 = x.size(-1);
  TORCH_CHECK(kval >= 0 && kval <= n64 && kval <= 4096 && n64 <= 1000000, "unsupported row TopK geometry");
  auto shape = x.sizes().vec();
  shape.back() = kval;
  auto v = at::empty(shape, x.options());
  auto i = at::empty(shape, x.options().dtype(at::kLong));
  int n = n64, k = kval;
  int64_t rows = n ? x.numel() / n : 0;
  TORCH_CHECK(rows <= 65535, "too many rows for the row TopK grid");
  int r = static_cast<int>(rows), rc = 0;
  if (r && k) {
    void* stream = stream_for(x.device().index());
#ifdef FG_MUSA
    const int tiles = (n + 4095) / 4096;
    // Bound temporary storage and the final CTA's radix sort.
    if (bf16 && n > 32768 && k > 32 && k <= 256 && tiles * k <= 8192) {
      auto scratch = at::empty({r, tiles * k}, i.options());
      rc = bf_tiles(
          x.data_ptr(), scratch.data_ptr(), v.data_ptr(), i.data_ptr(), r, n, k, largest, stream);
    } else
#endif
    if (bf16 && r >= 32 && n >= 2048 && n <= 32768 && (n <= 16384 || r >= 64) && k > 32 && k <= 2048) {
      rc = bfrow(x.data_ptr(), v.data_ptr(), i.data_ptr(), r, n, k, largest, stream);
    } else if (k <= 32) {
      int width = n;
      bool merging = false;
      at::Tensor prev = i;
      while (true) {
        int tiles = (!merging && width <= 2048) ? 1 : (width + 1023) / 1024;
        bool final = tiles == 1;
        auto dest = final ? i : at::empty({r, (int64_t)tiles * k}, i.options());
        rc = (bf16 ? warp16 : warp32)(x.data_ptr(),
                                      prev.data_ptr(),
                                      dest.data_ptr(),
                                      v.data_ptr(),
                                      i.data_ptr(),
                                      r,
                                      n,
                                      width,
                                      k,
                                      largest,
                                      merging,
                                      final,
                                      stream);
        if (rc || final) break;
        prev = dest;
        width = tiles * k;
        merging = true;
      }
    } else if (n <= 8192) {
      int cap = std::max(512, ceiling_pow2(n));
      rc = (bf16 ? segment16 : segment32)(0,
                                          x.data_ptr(),
                                          nullptr,
                                          nullptr,
                                          v.data_ptr(),
                                          i.data_ptr(),
                                          r,
                                          n,
                                          k,
                                          n,
                                          0,
                                          0,
                                          largest,
                                          cap,
                                          0,
                                          stream);
    } else if (!bf16 && k <= 64
#ifdef FG_MUSA
               && n < 32768
#endif
    ) {
      int width = n;
      bool merging = false;
      at::Tensor prev = i;
      while (true) {
        int tiles = (width + 511) / 512;
        bool final = tiles == 1;
        auto dest = final ? i : at::empty({r, (int64_t)tiles * k}, i.options());
        rc = small32(x.data_ptr(),
                     prev.data_ptr(),
                     dest.data_ptr(),
                     v.data_ptr(),
                     i.data_ptr(),
                     r,
                     n,
                     width,
                     k,
                     largest,
                     merging,
                     final,
                     stream);
        if (rc || final) break;
        prev = dest;
        width = tiles * k;
        merging = true;
      }
    } else {
      int cap = std::max(512, 2 * ceiling_pow2(k)), sh = std::min(128, ceiling_pow2((n + 511) / 512));
      auto h = at::empty({r, sh, 256}, x.options().dtype(at::kInt));
      auto m = at::empty({r, 7}, h.options());
      auto s = at::empty({r, cap}, i.options());
      rc = (bf16 ? select16 : select32)(0,
                                        x.data_ptr(),
                                        m.data_ptr(),
                                        h.data_ptr(),
                                        s.data_ptr(),
                                        v.data_ptr(),
                                        i.data_ptr(),
                                        r,
                                        n,
                                        k,
                                        cap,
                                        sh,
                                        largest,
                                        stream);
    }
    TORCH_CHECK(!rc, "row selector launch error ", rc);
  }
  return last == rank - 1 ? std::make_tuple(v, i) : std::make_tuple(v.movedim(-1, last), i.movedim(-1, last));
}

TORCH_LIBRARY_FRAGMENT(flag_gems_row_topk, m) {
  m.def("select(Tensor input, SymInt k, int dim, bool largest, bool sorted) -> (Tensor, Tensor)");
}
#ifdef FG_MUSA
TORCH_LIBRARY_IMPL(flag_gems_row_topk, PrivateUse1, m) {
#else
TORCH_LIBRARY_IMPL(flag_gems_row_topk, CUDA, m) {
#endif
  m.impl("select", TORCH_FN(run));
}
