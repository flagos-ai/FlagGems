#include "fa_kernel.h"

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
    biStream_t stream
) {
    // host stub, no computation
    (void)dout;
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)softmax_lse;
    (void)dq;
    (void)dk;
    (void)dv;
    (void)batch_size;
    (void)seq_len_q;
    (void)seq_len_kv;
    (void)head_dim;
    (void)num_heads_q;
    (void)num_heads_kv;
    (void)softmax_scale;
    (void)is_causal;
    (void)stream;
}

} // namespace iluvatar
} // namespace flag_gems
