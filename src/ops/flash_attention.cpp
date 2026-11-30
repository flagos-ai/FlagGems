#include "flag_gems/ops/flash_attention.h"

#if defined(FLAG_GEMS_CUDA)
#include "cuda/flash_attention/fa_kernel.h"
#endif

#if defined(FLAG_GEMS_ILUVATAR)
#include "iluvatar/flash_attention/fa_kernel.h"
#endif

namespace flag_gems::ops {

void flash_attention_fwd(
    void* out,
    const void* q,
    const void* k,
    const void* v,
    const void* softmax_lse,
    int64_t batch_size,
    int64_t seq_len_q,
    int64_t seq_len_kv,
    int64_t head_dim,
    int64_t num_heads_q,
    int64_t num_heads_kv,
    float softmax_scale,
    bool is_causal,
    Stream stream)
{
#if defined(FLAG_GEMS_ILUVATAR)
    iluvatar::flash_attention_fwd(
        out, q, k, v, softmax_lse,
        batch_size, seq_len_q, seq_len_kv, head_dim,
        num_heads_q, num_heads_kv, softmax_scale, is_causal,
        static_cast<biStream_t>(stream.raw_handle()));
#elif defined(FLAG_GEMS_CUDA)
    cuda::flash_attention_fwd(
        out, q, k, v, softmax_lse,
        batch_size, seq_len_q, seq_len_kv, head_dim,
        num_heads_q, num_heads_kv, softmax_scale, is_causal,
        stream.raw_handle());
#else
    (void)out;(void)q;(void)k;(void)v;(void)softmax_lse;
    (void)batch_size;(void)seq_len_q;(void)seq_len_kv;(void)head_dim;
    (void)num_heads_q;(void)num_heads_kv;(void)softmax_scale;(void)is_causal;(void)stream;
#endif
}

void flash_attention_bwd(
    const void* dout,
    const void* q,
    const void* k,
    const void* v,
    const void* out,
    const void* softmax_lse,
    void* dq,
    void* dk,
    void* dv,
    int64_t batch_size,
    int64_t seq_len_q,
    int64_t seq_len_kv,
    int64_t head_dim,
    int64_t num_heads_q,
    int64_t num_heads_kv,
    float softmax_scale,
    bool is_causal,
    Stream stream)
{
#if defined(FLAG_GEMS_ILUVATAR)
    iluvatar::flash_attention_bwd(
        dout, q, k, v, out, softmax_lse, dq, dk, dv,
        batch_size, seq_len_q, seq_len_kv, head_dim,
        num_heads_q, num_heads_kv, softmax_scale, is_causal,
        static_cast<biStream_t>(stream.raw_handle()));
#elif defined(FLAG_GEMS_CUDA)
    cuda::flash_attention_bwd(
        dout, q, k, v, out, softmax_lse, dq, dk, dv,
        batch_size, seq_len_q, seq_len_kv, head_dim,
        num_heads_q, num_heads_kv, softmax_scale, is_causal,
        stream.raw_handle());
#else
    (void)dout;(void)q;(void)k;(void)v;(void)out;(void)softmax_lse;
    (void)dq;(void)dk;(void)dv;(void)batch_size;(void)seq_len_q;
    (void)seq_len_kv;(void)head_dim;(void)num_heads_q;(void)num_heads_kv;
    (void)softmax_scale;(void)is_causal;(void)stream;
#endif
}

} // namespace flag_gems::ops
