#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_flash_mla(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    float softmax_scale, bool causal
) {
    TORCH_CHECK(q.device().type() == c10::kIluvatar);
    auto out = torch::empty_like(q);
    iluvatarLaunchFlashMLA(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        q.size(0), q.size(1), q.size(2), k.size(2),
        softmax_scale, causal, q.scalar_type()
    );
    return out;
}
