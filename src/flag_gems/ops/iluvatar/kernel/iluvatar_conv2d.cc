#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_conv2d(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias_opt,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups
) {
    TORCH_CHECK(x.device().type() == c10::kIluvatar);
    auto bias = bias_opt.has_value() ? bias_opt.value() : torch::Tensor();
    auto out = torch::empty({
        x.size(0), w.size(0),
        (x.size(2) + 2*padding[0] - dilation[0]*(w.size(2)-1) -1)/stride[0] +1,
        (x.size(3) + 2*padding[1] - dilation[1]*(w.size(3)-1) -1)/stride[1] +1
    }, x.options());
    iluvatarLaunchConv2d(
        x.data_ptr(), w.data_ptr(), bias.defined() ? bias.data_ptr() : nullptr, out.data_ptr(),
        x.size(0), x.size(1), x.size(2), x.size(3),
        w.size(0), w.size(1), w.size(2), w.size(3),
        stride[0], stride[1], padding[0], padding[1], dilation[0], dilation[1], groups,
        x.scalar_type()
    );
    return out;
}
