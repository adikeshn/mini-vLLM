import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


def _configs():
    return [
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bn, bk, w, s in [
            (64, 64, 4, 4), (64, 128, 4, 4), (128, 64, 4, 4), (128, 128, 8, 3),
            (32, 128, 4, 4), (64, 256, 4, 3), (256, 64, 8, 3),
        ]
    ]


@triton.autotune(configs=_configs(), key=["N", "K", "BLOCK_M"])
@triton.jit
def w8a16_kernel(x_ptr, w_ptr, scale_ptr, bias_ptr, y_ptr,
                 M, N, K,
                 stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn,
                 HAS_BIAS: tl.constexpr,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # one program computes one (BLOCK_M, BLOCK_N) tile of y
    pid_n = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0)
        acc = tl.dot(x, w.to(x.dtype), acc)          # change 1: int8 -> bf16 in registers
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    n_mask = offs_n < N
    scale = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc * scale[None, :]                        # change 2: per-row scale, once per output
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc = acc + bias[None, :].to(tl.float32)      # change 3: bias

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & n_mask[None, :])


def w8a16_linear(x: torch.Tensor, weight_q: torch.Tensor, scale: torch.Tensor,
                 bias: torch.Tensor | None = None) -> torch.Tensor:
    assert x.dtype in (torch.bfloat16, torch.float16), "kernel expects bf16/fp16 activations"
    assert weight_q.dtype == torch.int8 and scale.dtype == torch.float32

    x_shape = x.shape
    x = x.reshape(-1, x_shape[-1])
    M, K = x.shape
    N = weight_q.shape[0]
    assert weight_q.shape[1] == K

    y = torch.empty((M, N), device=x.device, dtype=x.dtype)

    BLOCK_M = min(max(16, triton.next_power_of_2(M)), 64)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, BLOCK_M))
    w8a16_kernel[grid](
        x, weight_q, scale, bias if bias is not None else scale, y,   # dummy ptr when no bias
        M, N, K,
        x.stride(0), x.stride(1), weight_q.stride(0), weight_q.stride(1), y.stride(0), y.stride(1),
        HAS_BIAS=bias is not None, BLOCK_M=BLOCK_M,
    )
    return y.reshape(*x_shape[:-1], N)
