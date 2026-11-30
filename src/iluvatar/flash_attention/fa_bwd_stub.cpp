#include "fa_kernel.h"
#include "flag_gems/perf_trace.hpp"
#include <cstdio>
#include <unistd.h>

#if defined(FLAG_GEMS_ILUVATAR)
#include <bilu.h>
#endif

namespace flag_gems {
namespace iluvatar {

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
) {
    // FP16 stub，后续接入 dtype 分支
    uint64_t elem_size = 2;
    uint64_t bytes_dout = batch_size * num_heads_q * seq_len_q * head_dim * elem_size;
    uint64_t bytes_q = batch_size * num_heads_q * seq_len_q * head_dim * elem_size;
    uint64_t bytes_k = batch_size * num_heads_kv * seq_len_kv * head_dim * elem_size;
    uint64_t bytes_v = batch_size * num_heads_kv * seq_len_kv * head_dim * elem_size;
    uint64_t bytes_out = batch_size * num_heads_q * seq_len_q * head_dim * elem_size;
    uint64_t bytes_lse = softmax_lse ? (batch_size * num_heads_q * seq_len_q * 4ULL) : 0ULL;

    uint64_t bytes_dq = batch_size * num_heads_q * seq_len_q * head_dim * elem_size;
    uint64_t bytes_dk = batch_size * num_heads_kv * seq_len_kv * head_dim * elem_size;
    uint64_t bytes_dv = batch_size * num_heads_kv * seq_len_kv * head_dim * elem_size;

    uint64_t bytes_in  = bytes_dout + bytes_q + bytes_k + bytes_v + bytes_out + bytes_lse;
    uint64_t bytes_out_total = bytes_dq + bytes_dk + bytes_dv;

    FLAGGEMS_PERF_TRACE_RANGE_BW(
        "iluvatar_flash_attn_bwd",
        stream,
        batch_size,
        seq_len_q,
        seq_len_kv,
        bytes_in,
        bytes_out_total
    );

#if defined(FLAG_GEMS_ILUVATAR)
    // TODO: bilu flash attention backward kernel launch
#else
    // host stub 模拟反向延迟，反向通常比正向慢
    usleep(2200);
#endif
}

} // namespace iluvatar
} // namespace flag_gems
