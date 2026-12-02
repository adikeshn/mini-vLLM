import triton  # type: ignore
import triton.language as tl  # type: ignore
import torch


def rmsnorm_triton(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    x_shape = x.shape
    x = x.reshape(-1, x_shape[-1])

    if x.stride(-1) != 1:
        x = x.contiguous()

    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4

    rmsnorm_kernel[(n_rows,)](x, w, out, n_cols, eps, 
                             x.stride(0), out.stride(0), BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)

    return out.reshape(x_shape)

@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, output_ptr, n_cols, eps, 
                  x_stride, out_stride, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0)

    # offset to generate list of poointers
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    x = tl.load(x_ptr + row_idx * x_stride + offsets, mask=mask, other=0.0).to(tl.float32)

    # calculating rms, using rsqrt bc mult is faster than div
    variance = tl.sum(x * x, axis=0) / n_cols
    rms = tl.rsqrt(variance + eps)

    w = tl.load(w_ptr + offsets, mask=mask, other=0.0)
    out = (x * rms).to(output_ptr.dtype.element_ty) * w


    tl.store(output_ptr + row_idx * out_stride + offsets, 
             out, mask=mask)
