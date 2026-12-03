import torch
from torch import nn
import torch.nn.functional as F

try:
    from .kernels.int8_matmul import w8a16_linear
except ImportError:
    w8a16_linear = None

def quantize_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

    abs_max = w.float().abs().amax(dim=1, keepdim=True)
    # int8 is -128 to 127, so we scale so that all numbers end up
    # between -127 and 127 to preserve symmetry, ultimatly each weight in the 
    # linear layers goes from being 16 bits to 8 bits, halving its memory, you still
    # need to allocate for the scale but still net memory saved
    scale = (abs_max / 127).clamp(min=1e-6)

    q = torch.round(w / scale).clamp(min=-127, max=127).to(torch.int8)

    return q, scale.squeeze(1)



def dequantize_per_row(q: torch.Tensor, scale: torch.Tensor,
                       dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:

    # convert from q back to a small errored version of the initial weight in bf16

    out = (q.float() * scale[:, None]).to(dtype=dtype)

    return out


class Int8Linear(nn.Module):

    def __init__(self, weight_q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None,
                 use_custom_kernel: bool = False):
        super().__init__()
        self.out_features, self.in_features = weight_q.shape
        self.use_custom_kernel = use_custom_kernel and w8a16_linear is not None
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)  # None is allowed

    @classmethod
    def from_linear(cls, linear: nn.Linear, use_custom_kernel: bool = False) -> "Int8Linear":
        weight_q, scale = quantize_per_row(linear.weight.data)
        bias = linear.bias.data if linear.bias is not None else None
        return cls(weight_q, scale, bias, use_custom_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fused path
        if self.use_custom_kernel and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            return w8a16_linear(x, self.weight_q, self.scale, self.bias)

        # reverse quantization (lossy) and keep bias as is and apply x
        w = dequantize_per_row(self.weight_q, self.scale, dtype=x.dtype)
        return F.linear(x, w, self.bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, use_custom_kernel={self.use_custom_kernel}")


# quantize the linear layers in the model
def quantize_model(model: nn.Module, use_custom_kernel: bool = False) -> None:
    
    for layer in model.model.layers:

        setattr(layer.self_attn, "q_proj", Int8Linear.from_linear(layer.self_attn.q_proj, use_custom_kernel))
        setattr(layer.self_attn, "k_proj", Int8Linear.from_linear(layer.self_attn.k_proj, use_custom_kernel))
        setattr(layer.self_attn, "v_proj", Int8Linear.from_linear(layer.self_attn.v_proj, use_custom_kernel))
        setattr(layer.self_attn, "o_proj", Int8Linear.from_linear(layer.self_attn.o_proj, use_custom_kernel))

        setattr(layer.mlp, "gate_proj", Int8Linear.from_linear(layer.mlp.gate_proj, use_custom_kernel))
        setattr(layer.mlp, "up_proj", Int8Linear.from_linear(layer.mlp.up_proj, use_custom_kernel))
        setattr(layer.mlp, "down_proj", Int8Linear.from_linear(layer.mlp.down_proj, use_custom_kernel))
    
    torch.cuda.empty_cache()
