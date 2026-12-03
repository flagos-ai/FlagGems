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

extern "C" int bf_stable_block(const void*, void*, void*, int, int, bool, void*);
extern "C" int bf16_stable_radix(
    const void*, void*, void*, void*, void*, void*, void*, void*, int, int, bool, int, void*);

static std::tuple<at::Tensor, at::Tensor> stable_rows(const at::Tensor& input, int64_t dim, bool descending) {
  c10::DeviceGuard guard(input.device());
  dim = at::maybe_wrap_dim(dim, input.dim());
  TORCH_CHECK(input.dim() && input.scalar_type() == at::kBFloat16, "expected BF16 rows");
  auto x = input.movedim(dim, -1).contiguous();
  int64_t width = x.size(-1);
  TORCH_CHECK(width > 0 && width <= 1000000, "unsupported row width");
  int64_t rows = x.numel() / width;
  TORCH_CHECK(rows > 0 && rows <= 65535, "unsupported row count");
  auto values = at::empty_like(x);
  auto indices = at::empty(x.sizes(), x.options().dtype(at::kLong));
  auto stream = stream_for(x.device().index());
  int rc;
  if (width <= 4096) {
    rc =
        bf_stable_block(x.data_ptr(), values.data_ptr(), indices.data_ptr(), rows, width, descending, stream);
  } else {
#ifdef FG_MUSA
    int tile = width > 262144 ? 4096 : 2048;
#else
    int tile = 1024;
#endif
    int tiles = (width + tile - 1) / tile;
    auto integer = x.options().dtype(at::kInt);
    auto first = at::empty(x.sizes(), integer);
    auto local = at::empty_like(first);
    auto counts = at::empty({rows, tiles, 256}, integer);
    auto starts = at::empty_like(counts);
    auto bins = at::empty({rows, 256}, integer);
    rc = bf16_stable_radix(x.data_ptr(),
                           first.data_ptr(),
                           local.data_ptr(),
                           counts.data_ptr(),
                           starts.data_ptr(),
                           bins.data_ptr(),
                           values.data_ptr(),
                           indices.data_ptr(),
                           rows,
                           width,
                           descending,
                           tile,
                           stream);
  }
  TORCH_CHECK(!rc, "stable BF16 row sort failed ", rc);
  return {values.movedim(-1, dim), indices.movedim(-1, dim)};
}

TORCH_LIBRARY_FRAGMENT(flag_gems_bf16_sort, m) {
  m.def("stable_rows(Tensor input, int dim, bool descending) -> (Tensor, Tensor)");
}
#ifdef FG_MUSA
TORCH_LIBRARY_IMPL(flag_gems_bf16_sort, PrivateUse1, m) {
#else
TORCH_LIBRARY_IMPL(flag_gems_bf16_sort, CUDA, m) {
#endif
  m.impl("stable_rows", TORCH_FN(stable_rows));
}
