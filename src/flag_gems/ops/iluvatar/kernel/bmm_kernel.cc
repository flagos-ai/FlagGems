#include "flag_gems/backend/iluvatar/kernel_api.h"
#include <torch/torch.h>

torch::Tensor bmm_kernel(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    IluvatarBMMImpl(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        a.size(0),
        a.size(1),
        a.size(2),
        b.size(2),
        a.scalar_type()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bmm_kernel", &bmm_kernel, "Iluvatar high-performance bmm kernel");
}
