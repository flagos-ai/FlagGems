import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def conv2d(x: torch.Tensor, w: torch.Tensor, bias=None, stride=(1,1), padding=(0,0), dilation=(1,1), groups=1) -> torch.Tensor:
    if HAS_ILUVATAR and x.device.type == "iluvatar":
        try:
            out = torch.empty((x.shape[0], w.shape[0],
                (x.shape[2]+2*padding[0]-dilation[0]*(w.shape[2]-1)-1)//stride[0]+1,
                (x.shape[3]+2*padding[1]-dilation[1]*(w.shape[3]-1)-1)//stride[1]+1),
                device=x.device, dtype=x.dtype)
            _iluvatar_ops.conv2d(x, w, bias, stride, padding, dilation, out)
            return out
        except Exception:
            pass
    return torch.nn.functional.conv2d(x, w, bias, stride, padding, dilation, groups)
