#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_mm_glu(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.device().type() == c10::kIluvatar);
    auto out = torch::empty({a.size(0), b.size(1)/2}, a.options());
    // Fused matmul + silu * gate, eliminate intermediate buffer
    iluvatarLaunchFusedMMGlu(a.data_ptr(), b.data_ptr(), out.data_ptr(),
        a.size(0), a.size(1), b.size(1), a.scalar_type());
    return out;
}
