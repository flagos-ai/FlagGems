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

#pragma once
#include <optional>
#include "torch/torch.h"

namespace flag_gems {
#ifdef FLAGGEMS_USE_HCU
// Dense prequantized FP8 GEMM. The out variant returns the caller's tensor.
at::Tensor mm_w8a8_fp8(const at::Tensor &input,
                       const at::Tensor &mat2,
                       const at::Tensor &scale_a,
                       const at::Tensor &scale_b,
                       const std::optional<at::Tensor> &bias = std::nullopt,
                       const std::optional<at::Tensor> &scale_result = std::nullopt,
                       std::optional<at::ScalarType> out_dtype = std::nullopt,
                       bool use_fast_accum = false);
at::Tensor &mm_w8a8_fp8_out(const at::Tensor &input,
                            const at::Tensor &mat2,
                            const at::Tensor &scale_a,
                            const at::Tensor &scale_b,
                            const std::optional<at::Tensor> &bias,
                            const std::optional<at::Tensor> &scale_result,
                            std::optional<at::ScalarType> out_dtype,
                            bool use_fast_accum,
                            at::Tensor &out);
#endif

at::Tensor &exponential_(at::Tensor &self,
                         double lambd = 1.0,
                         c10::optional<at::Generator> gen = c10::nullopt);
at::Tensor zeros(at::IntArrayRef size,
                 c10::optional<at::ScalarType> dtype = ::std::nullopt,
                 c10::optional<at::Layout> layout = ::std::nullopt,
                 c10::optional<at::Device> device = ::std::nullopt,
                 c10::optional<bool> pin_memory = ::std::nullopt);
#ifdef FLAGGEMS_POINTWISE_DYNAMIC
// add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
at::Tensor add_tensor(const at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha = 1);
// add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor
at::Tensor add_scalar(const at::Tensor &self, const at::Scalar &other, const at::Scalar &alpha = 1);
// add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)
at::Tensor &add_tensor_inplace(at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha = 1);
// add_.Scalar(Tensor(a!) self, Scalar other, Scalar alpha=1) -> Tensor(a!)
at::Tensor &add_scalar_inplace(at::Tensor &self, const at::Scalar &other, const at::Scalar &alpha = 1);

at::Tensor true_div(const at::Tensor &a, const at::Tensor &b);
at::Tensor true_div_(at::Tensor &a, const at::Tensor &b);
at::Tensor trunc_div(const at::Tensor &a, const at::Tensor &b);
at::Tensor trunc_div_(at::Tensor &a, const at::Tensor &b);
at::Tensor floor_div(const at::Tensor &a, const at::Tensor &b);
at::Tensor floor_div_(at::Tensor &a, const at::Tensor &b);
at::Tensor div_mode(const at::Tensor &a,
                    const at::Tensor &b,
                    const c10::optional<std::string> &rounding_mode);
at::Tensor div_mode_(at::Tensor &a, const at::Tensor &b, const c10::optional<std::string> &rounding_mode);
at::Tensor remainder_tt(const at::Tensor &a, const at::Tensor &b);
at::Tensor remainder_ts(const at::Tensor &a, double b_scalar);
at::Tensor remainder_st(double a_scalar, const at::Tensor &b);
at::Tensor remainder(const at::Tensor &a, const at::Tensor &b);
at::Tensor remainder_(at::Tensor &a, const at::Tensor &b);

at::Tensor fill_scalar(const at::Tensor &input, const c10::Scalar &value);
at::Tensor fill_tensor(const at::Tensor &input, const at::Tensor &value);
at::Tensor &fill_scalar_(at::Tensor &input, const c10::Scalar &value);
at::Tensor &fill_tensor_(at::Tensor &input, const at::Tensor &value);
#endif
std::vector<at::Tensor> act_quant_triton(const at::Tensor &x,
                                         int block_size = 128,
                                         std::optional<std::string> scale_fmt = std::nullopt);
at::Tensor mm_tensor(const at::Tensor &mat1, const at::Tensor &mat2);
at::Tensor &mm_out_tensor(const at::Tensor &mat1, const at::Tensor &mat2, at::Tensor &out);
at::Tensor sum_dim(const at::Tensor &self,
                   at::OptionalIntArrayRef dim,
                   bool keepdim = false,
                   ::std::optional<at::ScalarType> dtype = ::std::nullopt);
at::Tensor sum(const at::Tensor &self, ::std::optional<at::ScalarType> dtype = ::std::nullopt);
std::tuple<at::Tensor, at::Tensor> max_dim(const at::Tensor &self, int64_t dim, bool keepdim);
std::tuple<at::Tensor &, at::Tensor &> max_dim_max(
    const at::Tensor &self, int64_t dim, bool keepdim, at::Tensor &out_value, at::Tensor &out_index);
at::Tensor max(const at::Tensor &self);
at::Tensor rms_norm(const at::Tensor &input, const at::Tensor &weight, double epsilon = 1e-5);
at::Tensor gemma_rms_norm(const at::Tensor &input, const at::Tensor &weight, double epsilon = 1e-5);
void fused_add_rms_norm(at::Tensor &input,
                        at::Tensor &residual,
                        const at::Tensor &weight,
                        double epsilon = 1e-5);
at::Tensor addmm(const at::Tensor &self,
                 const at::Tensor &mat1,
                 const at::Tensor &mat2,
                 const at::Scalar &beta = 1,
                 const at::Scalar &alpha = 1);
at::Tensor &addmm_out(const at::Tensor &self,
                      const at::Tensor &mat1,
                      const at::Tensor &mat2,
                      const at::Scalar &beta,
                      const at::Scalar &alpha,
                      at::Tensor &out);
at::Tensor nonzero(const at::Tensor &inp);
// Rotary embedding
void rotary_embedding_inplace(at::Tensor &q,
                              at::Tensor &k,
                              const at::Tensor &cos,
                              const at::Tensor &sin,
                              const std::optional<at::Tensor> &position_ids = std::nullopt,
                              bool rotary_interleaved = false);
std::tuple<at::Tensor, at::Tensor> rotary_embedding(
    const at::Tensor &q,
    const at::Tensor &k,
    const at::Tensor &cos,
    const at::Tensor &sin,
    const std::optional<at::Tensor> &position_ids = std::nullopt,
    bool rotary_interleaved = false);
std::tuple<at::Tensor, at::Tensor> topk(
    const at::Tensor &x, int64_t k, int64_t dim = -1, bool largest = true, bool sorted = true);
at::Tensor contiguous(const at::Tensor &self, at::MemoryFormat memory_format = c10::MemoryFormat::Contiguous);
at::Tensor cat(const at::TensorList &tensors, int64_t dim = 0);
at::Tensor bmm(const at::Tensor &A, const at::Tensor &B);
at::Tensor embedding(const at::Tensor &weight,
                     const at::Tensor &indices,
                     int64_t padding_idx = -1,
                     bool scale_grad_by_freq = false,
                     bool sparse = false);
at::Tensor embedding_backward(const at::Tensor &grad_outputs,
                              const at::Tensor &indices,
                              int64_t num_weights,
                              int64_t padding_idx = -1,
                              bool scale_grad_by_freq = false,
                              bool sparse = false);
at::Tensor argmax(const at::Tensor &self, std::optional<int64_t> dim = std::nullopt, bool keepdim = false);
std::tuple<at::Tensor, at::Tensor> sort(const at::Tensor &self, int64_t dim = -1, bool descending = false);
std::tuple<at::Tensor, at::Tensor> sort_stable(const at::Tensor &inp,
                                               c10::optional<bool> stable,
                                               int64_t dim = -1,
                                               bool descending = false);

at::Tensor softmax(const at::Tensor &input, int64_t dim, bool half_to_float);

at::Tensor softmax_backward(const at::Tensor &grad_output,
                            const at::Tensor &output,
                            int64_t dim,
                            at::ScalarType input_dtype);
at::Tensor fp8_matmul(const at::Tensor &a,
                      const at::Tensor &a_s,
                      const at::Tensor &b,
                      const at::Tensor &b_s,
                      const at::ScalarType scale_dtype = at::kFloat);
at::Tensor fp8_matmul_direct(const at::Tensor &a,
                             const at::Tensor &a_s,
                             const at::Tensor &b,
                             const at::Tensor &b_s,
                             const at::ScalarType scale_dtype = at::kFloat);

void reshape_and_cache_flash(const at::Tensor &key,
                             const at::Tensor &value,
                             at::Tensor &key_cache,
                             at::Tensor &value_cache,
                             const at::Tensor &slot_mapping,
                             const std::string &kv_cache_dtype,
                             const std::optional<at::Tensor> &k_scale,
                             const std::optional<at::Tensor> &v_scale);

std::tuple<at::Tensor, at::Tensor> flash_attn_varlen_func(
    const at::Tensor &q,
    const at::Tensor &k,
    const at::Tensor &v,
    int64_t max_seqlen_q,
    const at::Tensor &cu_seqlens_q,
    int64_t max_seqlen_k,
    const std::optional<at::Tensor> &cu_seqlens_k = std::nullopt,
    const std::optional<at::Tensor> &seqused_k = std::nullopt,
    const std::optional<at::Tensor> &q_v = std::nullopt,
    double dropout_p = 0.0,
    const std::optional<double> &softmax_scale = std::nullopt,
    bool causal = false,
    c10::optional<at::IntArrayRef> window_size = std::nullopt,
    double softcap = 0.0,
    const std::optional<at::Tensor> &alibi_slopes = std::nullopt,
    bool deterministic = false,
    bool return_attn_probs = false,
    const std::optional<at::Tensor> &block_table = std::nullopt,
    bool return_softmax_lse = false,
    std::optional<at::Tensor> out = std::nullopt,
    const std::optional<at::Tensor> &scheduler_metadata = std::nullopt,
    const std::optional<at::Tensor> &q_descale = std::nullopt,
    const std::optional<at::Tensor> &k_descale = std::nullopt,
    const std::optional<at::Tensor> &v_descale = std::nullopt,
    std::optional<at::Tensor> s_aux = std::nullopt,
    int64_t num_splits = 0,
    int64_t cp_world_size = 1,
    int64_t cp_rank = 0,
    std::optional<at::Tensor> cp_tot_seqused_k = std::nullopt,
    int64_t fa_version = 2);

// cross_attention(Tensor query, Tensor key, Tensor value,
//                 Tensor? attn_mask=None, float? scale=None) -> Tensor
// BNSD forward-only dense cross attention (MHA / GQA / MQA, fp16 / bf16 /
// fp32).  Non-zero attn_mask entries block the corresponding key; fully masked
// query rows produce exact zeros.  Query and key share a head dimension, the
// value head dimension may be smaller.
at::Tensor cross_attention(const at::Tensor &query,
                           const at::Tensor &key,
                           const at::Tensor &value,
                           const std::optional<at::Tensor> &attn_mask = std::nullopt,
                           const std::optional<double> &scale = std::nullopt);

struct FlashFwdParams {
  // tensor pointers
  at::Tensor q;
  at::Tensor k;
  at::Tensor v;
  at::Tensor out;
  at::Tensor p;
  at::Tensor lse;
  // strides
  int64_t q_row_stride;
  int64_t k_row_stride;
  int64_t v_row_stride;
  int64_t q_head_stride;
  int64_t k_head_stride;
  int64_t v_head_stride;
  int64_t o_row_stride;
  int64_t o_head_stride;
  // batch strides
  int64_t q_batch_stride;
  int64_t k_batch_stride;
  int64_t v_batch_stride;
  int64_t o_batch_stride;
  // cu_seqlens / seqused_k flags & tensors
  bool is_cu_seqlens_q;
  at::Tensor cu_seqlens_q;
  bool is_cu_seqlens_k;
  at::Tensor cu_seqlens_k;
  bool is_seqused_k;
  at::Tensor seqused_k;
  // sizes
  int64_t batch_size;
  int64_t k_batch_size;
  int64_t num_heads;
  int64_t num_heads_k;
  int64_t h_hk_ratio;
  int64_t seqlen_q;
  int64_t seqlen_k;
  int64_t seqlen_q_rounded;
  int64_t seqlen_k_rounded;
  int64_t head_size;
  int64_t head_size_rounded;
  // scaling factors
  bool is_softcap;
  double softcap;
  double scale_softmax;
  double scale_softmax_log2e;
  // dropout
  bool is_dropout;
  double p_dropout;
  double rp_dropout;
  int64_t p_dropout_in_uint8_t;
  at::Tensor philox_args;
  bool return_softmax;
  // causal & sliding window attention
  bool is_causal;
  bool is_local;
  int64_t window_size_left;
  int64_t window_size_right;
  bool seqlenq_ngroups_swapped;
  // alibi
  bool is_alibi;
  at::Tensor alibi_slopes;
  int64_t alibi_slopes_batch_stride;
  // block table params
  int64_t total_q;
  at::Tensor page_table;
  int64_t page_table_batch_stride;
  int64_t block_size;
};
at::Tensor rwkv_mm_sparsity(const at::Tensor &k, const at::Tensor &v);

std::tuple<at::Tensor, at::Tensor, at::Tensor> rwkv_ka_fusion(const at::Tensor &k,
                                                              const at::Tensor &kk,
                                                              const at::Tensor &a,
                                                              const at::Tensor &ka,
                                                              int64_t H,
                                                              int64_t N);

at::Tensor to_copy(const at::Tensor &self,
                   c10::optional<at::ScalarType> dtype = c10::nullopt,
                   c10::optional<at::Layout> layout = c10::nullopt,
                   c10::optional<at::Device> device = c10::nullopt,
                   c10::optional<bool> pin_memory = c10::nullopt,
                   bool non_blocking = false,
                   c10::optional<at::MemoryFormat> memory_format = c10::nullopt);

at::Tensor &copy_(at::Tensor &dst, const at::Tensor &src, bool non_blocking = false);

// Set when the aten_patch extension registers flag_gems kernels for aten ops.
// The copy fallbacks only have to guard against recursive dispatch while those
// overrides are installed; without them the fallback must stay on the regular
// backend path, which some backends (e.g. MLU) need to service device copies.
void set_aten_patch_installed(bool installed);
bool aten_patch_installed();

}  // namespace flag_gems
