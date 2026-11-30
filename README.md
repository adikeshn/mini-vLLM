# mini-vllm

A from-scratch LLM serving engine for Qwen2 models, written in PyTorch: a hand-written forward pass,
a paged KV cache, and a continuous-batching scheduler with preemption, streaming and a background engine thread.

## How it works

- **Model** (`minivllm/model.py`): Qwen2 written by hand: RMSNorm, rotary embeddings, grouped-query attention,
  SwiGLU MLP. Loads the official safetensors checkpoint with strict key matching.
- **Paged KV cache** (`minivllm/cache.py`): one preallocated pool of 16-token blocks shared by every request.
  Each sequence holds a block table mapping its tokens to scattered physical blocks, so memory is taken only
  as a sequence grows and returned the moment it finishes.
- **Engine** (`minivllm/engine.py`): each step either prefills newly admitted requests or decodes one token for
  every running sequence, packed into a single forward pass. Admission keeps a small block reserve for decoding;
  when the pool still runs out, a sequence is preempted and later recomputed from its tokens.
- **Threading:** `start()` runs the step loop in a background thread. Callers `submit()` requests through an
  inbox queue and read results from an outbox queue (finished sequences, stream events, or an error).

## Quickstart

```python
import torch
from transformers import AutoTokenizer
from minivllm import Config, Engine, download, load_model

model_dir = download()                                    # Qwen/Qwen2.5-0.5B
cfg = Config.from_json(f"{model_dir}/config.json")
model = load_model(model_dir, dtype=torch.bfloat16, device="cuda")
tokenizer = AutoTokenizer.from_pretrained(model_dir)

engine = Engine(cfg, tokenizer, model, num_blocks=2048)
engine.start()
seq_id = engine.submit("The capital of France is", max_new_tokens=50)
seq = engine.outbox.get()                                 # blocks until a request finishes
print(tokenizer.decode(seq.token_ids[seq.prompt_length:]))
engine.stop()
```

## Layout

```
minivllm/
  config.py     Config read from config.json
  model.py      Qwen2 forward pass
  cache.py      PagedKVPool (GPU blocks) and BlockManager (free list)
  metadata.py   per-step slot mapping, block tables, positions
  sequence.py   Sequence (one request) and StreamEvent
  engine.py     scheduler, batching, preemption, sampling, engine thread
  loader.py     download and load the checkpoint
tests/
  test_parity.py  model and paged cache vs Hugging Face (prefill, decode, block edges, block size 1)
  test_engine.py  batched = solo, staggered arrivals, preemption, streaming, sampling, limits, thread
scripts/
  inspect_weights.py
```

## Tests

```bash
pip install -e ".[dev]"
MINIVLLM_TINY=1 pytest      # tiny random Qwen2, CPU, seconds, no download
pytest                      # real Qwen2.5-0.5B vs Hugging Face (downloads ~1 GB; GPU recommended)
```

All correctness tests run in fp32, where batched and solo runs must match token for token.
