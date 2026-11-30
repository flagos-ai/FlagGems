#pragma once

#include <cstdint>

#if defined(FLAG_GEMS_ILUVATAR)
// 真实SDK环境才引入bilu
#include <bilu.h>
#else
// host stub 占位类型，不依赖SDK头文件
using biStream_t = void*;
#endif

namespace flag_gems {
namespace iluvatar {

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
    biStream_t stream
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
    biStream_t stream
);

} // namespace iluvatar
} // namespace flag_gems
