# Final results

Qwen2.5-0.5B on one NVIDIA L4. Every request: ~128-token prompt, 128 output tokens, greedy. B clients in a closed loop, client inside the same container (no internet in TTFT). HF generate runs one static batch of B prompts instead.

## Headline numbers

- Triton kernels vs PyTorch attention at B=64: 10.3x throughput (113 -> 1160 tok/s)
- mini-vllm vs HF generate (static batch) at B=64: 0.4x throughput
- mini-vllm, Triton kernels reaches 15% of vLLM throughput at B=64 (1160 vs 7703 tok/s)
- mini-vllm, Triton kernels + int8 reaches 10% of vLLM throughput at B=64 (786 vs 7703 tok/s)
- int8 weights: model memory 1.00 -> 0.63 GB (-37%)
- int8 perplexity: 17.463 -> 17.510 (+0.3%) on WikiText-2
- Test suite on the real model and GPU: 104 passed, 1 warning in 168.37s (0:02:48)

## Throughput (output tokens/s)

| System | B=1 | B=4 | B=16 | B=64 |
|---|---|---|---|---|
| HF generate, static batch | 50 | 191 | 734 | 2735 |
| mini-vllm, PyTorch attention | 35 | 73 | 101 | 113 |
| mini-vllm, Triton kernels | 35 | 128 | 447 | 1160 |
| mini-vllm, Triton kernels + int8 | 25 | 91 | 347 | 786 |
| vLLM | 201 | 782 | 2798 | 7703 |

## Latency and memory

| System | TTFT p50 B=1 (ms) | ITL B=1 (ms) | TTFT p50 B=64 (ms) | TTFT p99 B=64 (ms) | ITL B=64 (ms) | Peak GPU memory B=64 (GB) |
|---|---|---|---|---|---|---|
| HF generate, static batch | 49 | 19.8 | 185 | 185 | 22.1 | 1.42 |
| mini-vllm, PyTorch attention | 27 | 28.3 | 418 | 565 | 567.1 | 2.01 |
| mini-vllm, Triton kernels | 36 | 28.5 | 533 | 727 | 50.6 | 2.01 |
| mini-vllm, Triton kernels + int8 | 47 | 39.3 | 796 | 930 | 75.5 | 1.65 |
| vLLM | 19 | 4.9 | 191 | 242 | 6.7 | n/a |

## Model quality and size

| System | WikiText-2 perplexity | Model memory (GB) | Greedy sample |
|---|---|---|---|
| mini-vllm, PyTorch attention | 17.462 | 1.00 | `The capital of France is Paris. It is the largest city in Europe and the third largest in the world` |
| mini-vllm, Triton kernels | 17.463 | 1.00 | `The capital of France is Paris. It is the largest city in Europe and the second largest in the world` |
| mini-vllm, Triton kernels + int8 | 17.510 | 0.63 | `The capital of France is Paris. It is the largest city in Europe and the second largest in the world` |

## W8A16 kernel vs bf16 F.linear

| Layers | N x K | M | bf16 (µs) | int8 kernel (µs) | Speedup |
|---|---|---|---|---|---|
| k_proj/v_proj | 128 x 896 | 1 | 9.9 | 9.4 | 1.05x |
| k_proj/v_proj | 128 x 896 | 16 | 13.9 | 9.0 | 1.55x |
| k_proj/v_proj | 128 x 896 | 64 | 13.0 | 11.3 | 1.15x |
| o_proj/q_proj | 896 x 896 | 1 | 21.6 | 12.4 | 1.74x |
| o_proj/q_proj | 896 x 896 | 16 | 20.8 | 13.1 | 1.59x |
| o_proj/q_proj | 896 x 896 | 64 | 22.8 | 14.5 | 1.57x |
| down_proj | 896 x 4864 | 1 | 56.6 | 35.3 | 1.61x |
| down_proj | 896 x 4864 | 16 | 64.4 | 36.3 | 1.77x |
| down_proj | 896 x 4864 | 64 | 63.0 | 41.3 | 1.53x |
| gate_proj/up_proj | 4864 x 896 | 1 | 60.7 | 34.3 | 1.77x |
| gate_proj/up_proj | 4864 x 896 | 16 | 56.2 | 34.2 | 1.64x |
| gate_proj/up_proj | 4864 x 896 | 64 | 60.8 | 37.6 | 1.62x |

vLLM version 0.34.0, default settings.
