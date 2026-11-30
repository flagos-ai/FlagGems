#pragma once

#include <cstdint>
#if defined(FLAG_GEMS_ILUVATAR)
#include <bilu.h>
#endif

namespace flag_gems {
namespace iluvatar {

// 对齐 flag_gems/cuda flash attention 入参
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
#if defined(FLAG_GEMS_ILUVATAR)
    biStream_t stream
#else
    void* stream
#endif
);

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
#if defined(FLAG_GEMS_ILUVATAR)
    biStream_t stream
#else
    void* stream
#endif
);

} // namespace iluvatar
} // namespace flag_gems
