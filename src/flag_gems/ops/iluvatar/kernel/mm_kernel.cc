#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_mm(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.device().type() == c10::kIluvatar, "only iluvatar device supported");
    TORCH_CHECK(a.dtype() == b.dtype(), "dtype mismatch");
    auto out = torch::empty({a.size(0), b.size(1)}, a.options());
    // SRAM tiling + coalesced access kernel launch
    iluvatarLaunchMatMul(a.data_ptr(), b.data_ptr(), out.data_ptr(),
        a.size(0), a.size(1), b.size(1), a.scalar_type());
    return out;
}
