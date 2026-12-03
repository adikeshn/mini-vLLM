# mini-vllm

A from-scratch LLM serving engine for Qwen2 models, in PyTorch and Triton. It has a hand-written forward pass,
a paged KV cache, continuous batching with preemption, custom Triton kernels, int8 weight quantization, and
an OpenAI-compatible streaming API deployed on Modal.

**Highlights** (Qwen2.5-0.5B on one NVIDIA L4)

- **10.3x throughput** at 64 concurrent requests from the Triton kernels (113 → 1,160 output tokens/s).
  Inter-token latency fell from 567 to 51 ms.
- **~25x lower per-sequence decode cost:** each extra sequence now adds 0.35 ms to a decode step, down from
  8.6 ms.
- **int8 weights:** 37% less model memory (1.00 → 0.63 GB) for a +0.3% change in WikiText-2 perplexity.
  The fused W8A16 Triton matmul runs 1.5–1.8x faster than bf16 cuBLAS on the main layer shapes.
- **104 tests pass on the real model and GPU,** including logit parity with Hugging Face and
  batched-equals-solo checks.

![mini-vllm architecture](figures/architecture.svg)

## Features

**Model**

- Qwen2 written by hand: RMSNorm, rotary embeddings, grouped-query attention (14 query heads, 2 KV heads),
  SwiGLU MLP.
- Loads the official safetensors checkpoint with strict key matching.

**Paged KV cache**

- One preallocated pool of 16-token blocks, shared by every request.
- Each sequence keeps a block table that maps its tokens to scattered physical blocks. Memory is taken as a
  sequence grows and returned the moment it finishes.

**Continuous batching**

- Each step either prefills newly admitted requests or decodes one token for every running sequence. All of
  them are packed into a single forward pass.
- Admission keeps a block reserve for decoding. If the pool still runs out, a sequence is preempted and
  recomputed later from its tokens.

**Triton kernels**

- _Paged attention (decode):_ one launch per layer for the whole batch. Each program handles one sequence
  and one KV head, together with the 7 query heads that share it. It reads K/V straight from the pool through
  the block table, with no gather copies, and uses an online softmax.
- _Fused RMSNorm:_ one kernel in place of about 7 PyTorch ops per norm. It computes in fp32 and casts to the
  output dtype.
- _W8A16 matmul:_ int8 weights are converted to bf16 inside the kernel, multiplied with `tl.dot`, then
  scaled once per output row. The kernel is autotuned per layer shape.
- Prefill uses PyTorch's `scaled_dot_product_attention`.

**int8 weight-only quantization**

- Every decoder linear layer (q, k, v, o, gate, up, down) is quantized at load time: symmetric int8 with one
  fp32 scale per output row. Activations stay in bf16.
- The embedding and tied `lm_head` stay in bf16.
- Turned on with `load_model(..., quantize=True)`.

**Batched step pipeline**

- Metadata (slot mapping, padded block tables, sequence lengths) is built for the whole batch, with one copy
  to the GPU per step.
- Sampling is batched: greedy rows take one `argmax`, and temperature and top-p rows are processed together.
  Requests with a seed keep their own generator, so they stay reproducible.
- There is one CPU↔GPU sync per step.

**Serving**

- The engine runs in a background thread. An inbox/outbox queue pair connects it to the API server, and a
  router thread hands each result back to the request waiting for it.
- OpenAI-compatible `POST /v1/completions` with SSE streaming and `stream_options.include_usage`, plus
  `/v1/models`, `/health` and `/stats` (peak GPU memory).
- Errors use the OpenAI error format.
- Deployed on Modal: one L4 container runs the server and engine together, takes many requests at once, and
  scales to zero when idle.

## Results

**Setup**

- Qwen2.5-0.5B in bf16 on one NVIDIA L4 (Modal).
- Every request has a ~128-token prompt and asks for 128 tokens, with greedy decoding.
- B clients each stream a request, then immediately send the next, so B requests are always in flight. The
  client runs in the same container as the server.

### Triton kernels vs PyTorch attention

| Concurrent requests (B) | Throughput, PyTorch (tok/s) | Throughput, Triton (tok/s) | Speedup |
| --- | --- | --- | --- |
| 1  | 35  | 35    | 1.0x  |
| 4  | 73  | 128   | 1.8x  |
| 16 | 101 | 447   | 4.4x  |
| 64 | 113 | 1,160 | 10.3x |



The inter-token latency is the time per decode step:

| | B = 1 | B = 64 |
| --- | --- | --- |
| PyTorch attention | 28.3 ms | 567 ms |
| Triton kernels | 28.5 ms | 50.6 ms |


### int8 weight-only quantization

| | bf16 | int8 | Change |
| --- | --- | --- | --- |
| Model memory | 1.00 GB | 0.63 GB | −37% |
| WikiText-2 perplexity (~65k tokens) | 17.463 | 17.510 | +0.3% |
| Greedy output for "The capital of France is" | " Paris. It is the largest city in Europe…" | identical | — |

**W8A16 kernel vs bf16 `F.linear` (cuBLAS).** Kernel time only

| Layers | Shape (N × K) | M = 1 | M = 16 | M = 64 |
| --- | --- | --- | --- | --- |
| gate_proj / up_proj | 4864 × 896 | 1.77x | 1.64x | 1.62x |
| down_proj | 896 × 4864 | 1.61x | 1.77x | 1.53x |
| q_proj / o_proj | 896 × 896 | 1.74x | 1.59x | 1.57x |
| k_proj / v_proj | 128 × 896 | 1.05x | 1.55x | 1.15x |

Decode is limited by memory bandwidth, so halving the weight bytes is where the kernel speedup comes.


## Quickstart

**Engine in Python**

```python
import torch
from transformers import AutoTokenizer
from minivllm import Config, Engine, download, load_model

model_dir = download()                                    # Qwen/Qwen2.5-0.5B
cfg = Config.from_json(f"{model_dir}/config.json")
model = load_model(model_dir, use_custom_kernels=True, dtype=torch.bfloat16, device="cuda",
                   quantize=False)                        # quantize=True for int8 weights
tokenizer = AutoTokenizer.from_pretrained(model_dir)

engine = Engine(cfg, tokenizer, model, num_blocks=2048)
engine.start()
seq_id = engine.submit("The capital of France is", max_new_tokens=50)
seq = engine.outbox.get()                                 # blocks until a request finishes
print(tokenizer.decode(seq.token_ids[seq.prompt_length:]))
engine.stop()
```

**Local server** (the app's lifespan starts and stops the engine)

```python
import uvicorn
from minivllm.server.app import create_app

uvicorn.run(create_app(engine, "Qwen2.5-0.5B"), host="0.0.0.0", port=8000)
```

**Deploy on Modal**

```bash
pip install -e ".[dev]"
modal setup                                   # once: log in
modal deploy deploy/modal_app.py              # prints the URL
```

Any OpenAI client works against the server:

```python
from openai import OpenAI
client = OpenAI(base_url="<url>/v1", api_key="unused")
print(client.completions.create(model="Qwen2.5-0.5B", prompt="The capital of France is",
                                max_tokens=20).choices[0].text)
```

**Benchmark a running server**

```bash
python tests/smoke_test.py <url>                         # endpoints, streaming, seeds, errors, batching
python tests/benchmark.py <url> --label "my run"         # throughput, TTFT, ITL, memory at B = 1, 4, 16, 64
```

**Reproduce every number in this README**

```bash
modal run deploy/final_eval.py        # tests, serving benchmarks, perplexity, memory, kernel timings
```

## Tests

```bash
MINIVLLM_TINY=1 pytest      # tiny random Qwen2 with a byte tokenizer, runs on CPU in seconds
pytest                      # real Qwen2.5-0.5B against Hugging Face (downloads ~1 GB, needs a GPU)
```

| File | What it checks |
| --- | --- |
| `test_parity.py` | Logits match Hugging Face in fp32, through prefill and the paged decode path, including block boundaries and block size 1 |
| `test_engine.py` | Batched output equals solo runs; staggered arrivals, preemption, streaming, seeded sampling, request limits, the engine thread |
| `test_server.py` | OpenAI response shapes, streaming, errors, concurrent requests, engine-crash handling |
| `test_kernels.py` | Paged attention and RMSNorm against the PyTorch path; the engine with kernels on vs off (GPU only) |
| `test_quant.py` | int8 round trip, `Int8Linear`, the quantized model vs bf16, and the W8A16 kernel (GPU only) |

## Layout

```
minivllm/
  model.py        Qwen2 forward pass (PyTorch path + Triton kernels)
  quant.py        int8 per-row quantization, Int8Linear, quantize_model
  kernels/
    paged_attention.py   decode attention over the paged KV pool
    rmsnorm.py           fused RMSNorm
    int8_matmul.py       fused W8A16 matmul
  cache.py        PagedKVPool (GPU blocks) and BlockManager (free list)
  metadata.py     batched slot mapping, block tables, positions
  sequence.py     Sequence (one request) and StreamEvent
  engine.py       scheduler, batching, preemption, sampling, engine thread
  loader.py       download and load the checkpoint (optionally quantized)
  config.py       Config read from config.json
  server/
    protocol.py   OpenAI request/response shapes
    app.py        FastAPI app, outbox router, streaming
deploy/
  modal_app.py    Modal deployment (one L4 container)
  final_eval.py   one-command evaluation behind every number in this README
tests/
  test_parity.py, test_engine.py, test_server.py, test_kernels.py, test_quant.py
  smoke_test.py   end-to-end checks against a live server
  benchmark.py    throughput / latency / memory benchmark
results/          benchmark JSON; final/ holds the results above
figures/          architecture diagram
```

