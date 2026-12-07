#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_bmm(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.device().type() == c10::kIluvatar);
    auto out = torch::empty({a.size(0), a.size(1), b.size(2)}, a.options());
    iluvatarLaunchBatchMatMul(a.data_ptr(), b.data_ptr(), out.data_ptr(),
        a.size(0), a.size(1), a.size(2), b.size(2), a.scalar_type());
    return out;
}
