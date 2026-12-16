#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_addmm(torch::Tensor input, torch::Tensor m1, torch::Tensor m2, double beta, double alpha) {
    TORCH_CHECK(input.device().type() == c10::kIluvatar);
    auto out = torch::empty_like(input);
    iluvatarLaunchAddMM(input.data_ptr(), m1.data_ptr(), m2.data_ptr(), out.data_ptr(),
        beta, alpha, input.size(0), m1.size(1), m2.size(1), input.scalar_type());
    return out;
}
