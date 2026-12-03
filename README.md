# mini-vllm

A from-scratch LLM serving engine for Qwen2 models, in PyTorch and Triton. It has a hand-written forward pass,
a paged KV cache, continuous batching with preemption, custom Triton kernels, and an OpenAI-compatible API
deployed on Modal.

**Headline:** on one L4 GPU, the Triton kernels and batched step pipeline raised throughput at 64 concurrent
requests from **60 to 637 tokens/s (10.5x)**. They also cut the per-sequence cost of each decode step from
about **16 ms to about 1 ms**.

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
- Prefill uses PyTorch's `scaled_dot_product_attention`.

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
- B clients each stream a request, then immediately send the next, so B requests are always in flight.
- Measured with `tests/benchmark.py`. Raw results are in `results/`.

| B   | Throughput (tok/s) | Speedup | Inter-token latency (ms) | TTFT p50 (ms) | Peak GPU memory (GB) |
| --- | ------------------ | ------- | ------------------------ | ------------- | -------------------- |
| 1   | 22 → 31            | 1.4x    | 40.3 → 26.6              | 747 → 731     | 1.42 → 1.42          |
| 4   | 42 → 111           | 2.6x    | 82.8 → 29.3              | 845 → 825     | 1.43 → 1.43          |
| 16  | 56 → 351           | 6.3x    | 276.6 → 37.9             | 1023 → 856    | 1.54 → 1.49          |
| 64  | 60 → 637           | 10.5x   | 1045.2 → 90.2            | 2464 → 1164   | 1.77 → 1.64          |

_v1 (left of each arrow):_ PyTorch attention with a Python loop over sequences.
_v2 (right of each arrow):_ Triton kernels plus the batched metadata and sampling.

**What the numbers show**

- **Step time.** Inter-token latency is the time per decode step, and it fits a simple model:
  - v1: step ≈ 40 ms + 16 ms × (B − 1)
  - v2: step ≈ 27 ms + 1 ms × (B − 1)

  In v1, every extra sequence added Python and kernel-launch overhead in each layer, so throughput levelled
  off at about 60 tok/s. In v2, adding sequences is nearly free.

## Quickstart

**Engine in Python**

```python
import torch
from transformers import AutoTokenizer
from minivllm import Config, Engine, download, load_model

model_dir = download()                                    # Qwen/Qwen2.5-0.5B
cfg = Config.from_json(f"{model_dir}/config.json")
model = load_model(model_dir, use_custom_kernels=True, dtype=torch.bfloat16, device="cuda")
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

**Check and benchmark a running server**

```bash
python tests/smoke_test.py <url>                         # endpoints, streaming, seeds, errors, batching
python tests/benchmark.py <url> --label "my run"         # throughput, TTFT, ITL, memory at B = 1, 4, 16, 64
```

## Tests

```bash
MINIVLLM_TINY=1 pytest      # tiny random Qwen2 with a byte tokenizer, runs on CPU in seconds
pytest                      # real Qwen2.5-0.5B against Hugging Face (downloads ~1 GB, needs a GPU)
```

- **Parity:** logits match Hugging Face in fp32, through both prefill and the paged decode path, including
  block boundaries and block size 1.
- **Engine:** batched output equals running each request alone, plus staggered arrivals, preemption,
  streaming, seeded sampling, request limits and the engine thread.
- **Server:** response shapes, streaming, errors, concurrent requests, and engine-crash handling.

The correctness tests run the PyTorch path in fp32. The Triton kernels need a CUDA GPU and are checked
against that path separately.

## Layout

```
minivllm/
  model.py        Qwen2 forward pass (PyTorch path + Triton kernels)
  kernels/
    paged_attention.py   decode attention over the paged KV pool
    rmsnorm.py           fused RMSNorm
  cache.py        PagedKVPool (GPU blocks) and BlockManager (free list)
  metadata.py     batched slot mapping, block tables, positions
  sequence.py     Sequence (one request) and StreamEvent
  engine.py       scheduler, batching, preemption, sampling, engine thread
  loader.py       download and load the checkpoint
  config.py       Config read from config.json
  server/
    protocol.py   OpenAI request/response shapes
    app.py        FastAPI app, outbox router, streaming
deploy/
  modal_app.py    Modal deployment (one L4 container)
tests/
  test_parity.py, test_engine.py, test_server.py
  smoke_test.py   end-to-end checks against a live server
  benchmark.py    throughput / latency / memory benchmark
results/          benchmark JSON (engine_v1, engine_v2)
docs/figures/     architecture diagram
```
