#include <torch/extension.h>
#include "iluvatar_runtime.h"

torch::Tensor iluvatar_conv2d(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias_opt,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups
) {
    TORCH_CHECK(x.device().type() == c10::kIluvatar);
    auto bias = bias_opt.has_value() ? bias_opt.value() : torch::Tensor();
    int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    int64_t K = w.size(0), kh = w.size(2), kw = w.size(3);
    int64_t oh = (H + 2*padding[0] - dilation[0]*(kh-1) -1)/stride[0] + 1;
    int64_t ow = (W + 2*padding[1] - dilation[1]*(kw-1) -1)/stride[1] + 1;
    auto out = torch::empty({N, K, oh, ow}, x.options());
    iluvatarLaunchConv2d(
        x.data_ptr(), w.data_ptr(), bias.defined() ? bias.data_ptr() : nullptr, out.data_ptr(),
        N,C,H,W,K,kh,kw, stride[0],stride[1], padding[0],padding[1], dilation[0],dilation[1], groups,
        x.scalar_type()
    );
    return out;
}
