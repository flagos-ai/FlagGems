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

#include "flag_gems/hygon_fp8_jit.h"
#include "flag_gems/operators.h"

#include <ATen/core/dispatch/Dispatcher.h>

namespace flag_gems {
namespace {
  bool fp8(at::ScalarType dtype) {
    return dtype == at::kFloat8_e4m3fn || dtype == at::kFloat8_e5m2;
  }

  bool output_type(at::ScalarType dtype) {
    return fp8(dtype) || dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf;
  }

  void check_scale(const at::Tensor& scale, const at::Tensor& x, int axis, const char* name) {
    TORCH_CHECK_TYPE(scale.scalar_type() == at::kFloat, name, " must be a float32 tensor");
    TORCH_CHECK_VALUE(scale.device() == x.device(), name, " must be on the same device as the inputs");
    const auto size = x.size(axis);
    TORCH_CHECK_VALUE((scale.numel() == 1 && scale.dim() <= 2) ||
                          (scale.dim() == 1 && scale.size(0) == size) ||
                          (scale.dim() == 2 && scale.size(axis) == size && scale.size(1 - axis) == 1),
                      name,
                      " must be a scalar or a vector along axis ",
                      axis,
                      " of length ",
                      size);
  }

  void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& sa, const at::Tensor& sb) {
    TORCH_CHECK_VALUE(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0),
                      "mm_w8a8_fp8 expects compatible two-dimensional inputs");
    TORCH_CHECK_TYPE(fp8(a.scalar_type()) && fp8(b.scalar_type()), "mm_w8a8_fp8 requires FP8 inputs");
    TORCH_CHECK_VALUE(a.is_cuda() && a.device() == b.device(), "inputs must be on the same Hygon device");
    check_scale(sa, a, 0, "scale_a");
    check_scale(sb, b, 1, "scale_b");
  }

  // Never redispatch to the public operator. The HCU Python backend owns the
  // original FlagTune, profile and general-layout path outside the prepared table.
  void fallback(
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& sa, const at::Tensor& sb, at::Tensor& out) {
    static auto op = c10::Dispatcher::singleton()
                         .findSchemaOrThrow("flag_gems::_hygon_fp8_fallback", "")
                         .typed<void(const at::Tensor&,
                                     const at::Tensor&,
                                     const at::Tensor&,
                                     const at::Tensor&,
                                     at::Tensor&)>();
    op.call(a, b, sa, sb, out);
  }
}  // namespace

at::Tensor& mm_w8a8_fp8_out(const at::Tensor& input,
                            const at::Tensor& mat2,
                            const at::Tensor& scale_a,
                            const at::Tensor& scale_b,
                            const std::optional<at::Tensor>& bias,
                            const std::optional<at::Tensor>& scale_result,
                            std::optional<at::ScalarType> out_dtype,
                            bool use_fast_accum,
                            at::Tensor& out) {
  TORCH_CHECK_NOT_IMPLEMENTED(!bias && !scale_result,
                              "Hygon mm_w8a8_fp8 does not support bias or scale_result");
  TORCH_CHECK_VALUE(!out_dtype || *out_dtype == out.scalar_type(), "out_dtype must match out.dtype");
  // Both accumulation modes use FP32. The prepared path already checks the
  // stricter tensor contract and returns false only before any submission.
  if (hygon_fp8::jit::try_run(input, mat2, scale_a, scale_b, out)) return out;
  check_inputs(input, mat2, scale_a, scale_b);
  TORCH_CHECK_TYPE(output_type(out.scalar_type()), "unsupported output dtype");
  TORCH_CHECK_VALUE(out.device() == input.device() && out.is_contiguous(),
                    "out must be contiguous on the input device");
  const auto m = input.size(0), n = mat2.size(1);
  if (out.dim() != 2 || out.size(0) != m || out.size(1) != n) {
    TORCH_CHECK_VALUE(out.numel() == 0, "out must have shape [M,N] or be empty");
    out.resize_({m, n});
    if (hygon_fp8::jit::try_run(input, mat2, scale_a, scale_b, out)) return out;
  }
  if (m && n) fallback(input, mat2, scale_a, scale_b, out);
  return out;
}

at::Tensor mm_w8a8_fp8(const at::Tensor& input,
                       const at::Tensor& mat2,
                       const at::Tensor& scale_a,
                       const at::Tensor& scale_b,
                       const std::optional<at::Tensor>& bias,
                       const std::optional<at::Tensor>& scale_result,
                       std::optional<at::ScalarType> out_dtype,
                       bool use_fast_accum) {
  check_inputs(input, mat2, scale_a, scale_b);
  const auto dtype = out_dtype.value_or(at::kBFloat16);
  TORCH_CHECK_TYPE(output_type(dtype), "unsupported output dtype");
  auto out = at::empty({input.size(0), mat2.size(1)}, input.options().dtype(dtype));
  mm_w8a8_fp8_out(input, mat2, scale_a, scale_b, bias, scale_result, dtype, use_fast_accum, out);
  return out;
}
}  // namespace flag_gems
