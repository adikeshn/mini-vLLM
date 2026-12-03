"""Final evaluation: every number for the README and resume, in one Modal run.

    modal run deploy/final_eval.py                  # everything
    modal run deploy/final_eval.py --skip-vllm      # without the vLLM reference
    modal run deploy/final_eval.py --skip-hf        # without the Hugging Face baseline
    modal run deploy/final_eval.py --skip-tests     # without the pytest run

Run it from the repo root. Each system gets its own L4 GPU and they run in parallel. The benchmark client
runs inside the same container as the server, so TTFT has no internet round trip in it.

    tests         the full pytest suite on the real model and GPU (parity, engine, server, kernels, int8)
    hf            HF generate, static batch          naive baseline: one generate() call per batch
    pytorch       mini-vllm, PyTorch attention       use_custom_kernels=False, bf16
    triton        mini-vllm, Triton kernels          use_custom_kernels=True,  bf16
    triton_int8   mini-vllm, Triton kernels + int8   use_custom_kernels=True,  int8 weights
    vllm          vLLM                               reference engine, same model and GPU

For every mini-vllm variant it also measures WikiText-2 perplexity and model memory after loading. For the
int8 variant it times the W8A16 kernel against bf16 F.linear for every linear-layer shape.

Output: results/final/<system>.json and results/final/summary.md.
"""
import asyncio
import json
import math
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import modal
import torch

MODEL = "Qwen/Qwen2.5-0.5B"
MODEL_NAME = MODEL.split("/")[-1]
MODEL_DIR = f"/models/{MODEL_NAME}"
NUM_BLOCKS = 2048
GPU = "L4"

CONCURRENCY = [1, 4, 16, 64]
INPUT_LEN, OUTPUT_LEN = 128, 128            # same settings as every earlier benchmark run
PPL_CHUNK, PPL_CHUNKS = 512, 128            # 128 chunks x 512 tokens = ~65k tokens of WikiText-2

VARIANTS = {
    "pytorch": dict(label="mini-vllm, PyTorch attention", use_custom_kernels=False, quantize=False),
    "triton": dict(label="mini-vllm, Triton kernels", use_custom_kernels=True, quantize=False),
    "triton_int8": dict(label="mini-vllm, Triton kernels + int8", use_custom_kernels=True, quantize=True),
}
ORDER = ["hf", "pytorch", "triton", "triton_int8", "vllm"]

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "tests" / "benchmark.py"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "safetensors", "huggingface_hub", "transformers", "fastapi[standard]", "httpx", "datasets",
                 "pytest", "openai")
    .add_local_dir(REPO / "tests", "/root/tests")         # the test suite, and the exact benchmark.py used before
    .add_local_python_source("minivllm")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "httpx")
    .add_local_file(BENCH, "/root/tests/benchmark.py")
)
weights = modal.Volume.from_name("minivllm-weights", create_if_missing=True)
app = modal.App("mini-vllm-final-eval", image=image)


# ---------------------------------------------------------------------------------------------------------
# plain helpers (no Modal in here, so they can be run and tested locally)
# ---------------------------------------------------------------------------------------------------------

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def serve_in_background(asgi_app, port: int):
    """Run a uvicorn server on localhost in a background thread. Returns (server, thread)."""
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def run_serving_benchmark(bm, url: str, concurrency, input_len: int, output_len: int) -> list[dict]:
    """benchmark.py's own warm-up, levels and prompt seeds, so results match earlier runs."""
    async def go():
        model = await bm.wait_until_ready(url)
        await bm.run_level(url, model, 2, bm.make_prompts(4, input_len, seed=-1), 16)
        levels = []
        for b in concurrency:
            prompts = bm.make_prompts(max(16, 2 * b), input_len, seed=b)
            levels.append(asdict(await bm.run_level(url, model, b, prompts, output_len)))
            print(f"  B={b}: {levels[-1]['throughput']:.0f} tok/s", flush=True)
        return levels
    return asyncio.run(go())


def greedy_sample(url: str, prompt: str = "The capital of France is") -> str:
    import httpx
    r = httpx.post(f"{url}/v1/completions", timeout=300,
                   json={"model": MODEL_NAME, "prompt": prompt, "max_tokens": 16, "temperature": 0.0})
    r.raise_for_status()
    return r.json()["choices"][0]["text"]


@torch.inference_mode()
def perplexity(engine, token_ids: list[int], chunk: int, n_chunks: int) -> tuple[float, int]:
    """exp(mean next-token loss) over independent chunks, through the engine's own paged prefill path."""
    import torch.nn.functional as F

    from minivllm import Sequence, build_forward_metadata

    nll, count = 0.0, 0
    for c in range(n_chunks):
        ids = token_ids[c * chunk:(c + 1) * chunk]
        if len(ids) < 2:
            break
        seq = Sequence(list(ids), 1, 0.0, 1.0, None)
        seq.add_to_table(engine.manager.allocate(math.ceil(len(ids) / engine.pool.block_size)))
        try:
            meta = build_forward_metadata([seq], engine.pool.block_size, engine.device)
            x = torch.tensor([ids], dtype=torch.long, device=engine.device)
            logits = engine.model(x, meta, engine.pool, last_only=False)[0].float()
        finally:
            engine.manager.free(seq.block_table)
        targets = torch.tensor(ids[1:], dtype=torch.long, device=engine.device)
        nll += F.cross_entropy(logits[:-1], targets, reduction="sum").item()
        count += len(ids) - 1
    return math.exp(nll / count), count


def evaluate_engine(label, cfg, tokenizer, model, bm, *, ppl_ids, num_blocks=NUM_BLOCKS,
                    concurrency=CONCURRENCY, input_len=INPUT_LEN, output_len=OUTPUT_LEN,
                    ppl_chunk=PPL_CHUNK, ppl_chunks=PPL_CHUNKS, port=8000) -> dict:
    """Model memory, perplexity, a greedy sample and the serving benchmark for one loaded model."""
    from minivllm import Engine
    from minivllm.server.app import create_app

    result = {"label": label}
    if torch.cuda.is_available():
        result["model_memory_gb"] = torch.cuda.memory_allocated() / 1e9     # weights only: no pool yet

    engine = Engine(cfg, tokenizer, model, num_blocks, max_len=model.model.get_buffer("cos").shape[0])

    # perplexity runs before the engine thread starts, so nothing else touches the block pool
    t = time.time()
    result["perplexity"], result["perplexity_tokens"] = perplexity(engine, ppl_ids, ppl_chunk, ppl_chunks)
    print(f"  perplexity {result['perplexity']:.3f} on {result['perplexity_tokens']} tokens "
          f"({time.time() - t:.0f}s)", flush=True)

    server, thread = serve_in_background(create_app(engine, MODEL_NAME), port)   # lifespan starts the engine
    url = f"http://127.0.0.1:{port}"
    try:
        result["levels"] = run_serving_benchmark(bm, url, concurrency, input_len, output_len)
        result["greedy_sample"] = greedy_sample(url)
    finally:
        server.should_exit = True
        thread.join(timeout=60)
    return result


def int8_layers(model) -> dict:
    """One Int8Linear per distinct (out, in) shape, with the names of every layer that has that shape."""
    from minivllm.quant import Int8Linear
    shapes = {}
    for name, m in model.named_modules():
        if isinstance(m, Int8Linear):
            key = (m.out_features, m.in_features)
            names, first = shapes.get(key, (set(), m))
            names.add(name.split(".")[-1])
            shapes[key] = (names, first)
    return {k: ("/".join(sorted(n)), m) for k, (n, m) in shapes.items()}


@torch.inference_mode()
def warm_int8_kernels(model, ms=(1, 16, 32, 64, 512)):
    """Trigger Triton autotuning for every shape and BLOCK_M up front, not during the benchmark."""
    for (_, k), (_, m) in int8_layers(model).items():
        for M in ms:
            m(torch.randn(M, k, device="cuda", dtype=torch.bfloat16))
    sync()


@torch.inference_mode()
def matmul_bench(model, ms=(1, 16, 64)) -> list[dict]:
    """W8A16 kernel vs bf16 F.linear on the same weights, for every linear-layer shape in the model."""
    import torch.nn.functional as F
    from triton.testing import do_bench

    from minivllm.kernels.int8_matmul import w8a16_linear
    from minivllm.quant import dequantize_per_row

    rows = []
    for (n, k), (names, m) in sorted(int8_layers(model).items()):
        w = dequantize_per_row(m.weight_q, m.scale, dtype=torch.bfloat16)
        for M in ms:
            x = torch.randn(M, k, device="cuda", dtype=torch.bfloat16)
            bf16_us = do_bench(lambda: F.linear(x, w, m.bias)) * 1000
            int8_us = do_bench(lambda: w8a16_linear(x, m.weight_q, m.scale, m.bias)) * 1000
            rows.append(dict(layers=names, N=n, K=k, M=M, bf16_us=bf16_us, int8_us=int8_us,
                             speedup=bf16_us / int8_us))
    return rows


@torch.inference_mode()
def hf_static_batch(model, tokenizer, bm, concurrency=CONCURRENCY, input_len=INPUT_LEN,
                    output_len=OUTPUT_LEN) -> dict:
    """HF generate on a fixed batch of B prompts: TTFT = a 1-token generate, ITL from the full one."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def timed(prompts, new_tokens):
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        sync()
        start = time.perf_counter()
        model.generate(**enc, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                       pad_token_id=pad)
        sync()
        return time.perf_counter() - start

    timed(bm.make_prompts(2, input_len, seed=-1), 8)                     # warm-up
    levels = []
    for b in concurrency:
        prompts = bm.make_prompts(b, input_len, seed=b)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        ttft = timed(prompts, 1)
        total = timed(prompts, output_len)
        levels.append(dict(
            concurrency=b, seconds=total, throughput=b * output_len / total,
            ttft_p50_ms=ttft * 1000, ttft_p99_ms=ttft * 1000,
            itl_ms=(total - ttft) / (output_len - 1) * 1000,
            peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        ))
        print(f"  B={b}: {levels[-1]['throughput']:.0f} tok/s", flush=True)
    return {"label": "HF generate, static batch", "levels": levels}


# ---------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------

def _fmt(x, spec):
    return "n/a" if x is None else format(x, spec)


def summarize(results: dict) -> str:
    rows = [(k, results[k]) for k in ORDER if k in results]
    level = {k: {lv["concurrency"]: lv for lv in r["levels"]} for k, r in rows}
    bs = CONCURRENCY
    lo, hi = bs[0], bs[-1]

    def get(k, b, field):
        return level.get(k, {}).get(b, {}).get(field)

    out = ["# Final results", "",
           f"Qwen2.5-0.5B on one {results.get('_gpu', GPU)}. Every request: ~{INPUT_LEN}-token prompt, "
           f"{OUTPUT_LEN} output tokens, greedy. B clients in a closed loop, client inside the same "
           "container (no internet in TTFT). HF generate runs one static batch of B prompts instead.", ""]

    # headline numbers
    head = []
    tp = lambda k: get(k, hi, "throughput")
    if tp("triton") and tp("pytorch"):
        head.append(f"Triton kernels vs PyTorch attention at B={hi}: {tp('triton') / tp('pytorch'):.1f}x throughput "
                    f"({tp('pytorch'):.0f} -> {tp('triton'):.0f} tok/s)")
    if tp("triton") and tp("hf"):
        head.append(f"mini-vllm vs HF generate (static batch) at B={hi}: {tp('triton') / tp('hf'):.1f}x throughput")
    if tp("vllm"):
        for k in ("triton", "triton_int8"):
            if tp(k):
                head.append(f"{results[k]['label']} reaches {100 * tp(k) / tp('vllm'):.0f}% of vLLM throughput at B={hi} "
                            f"({tp(k):.0f} vs {tp('vllm'):.0f} tok/s)")
    if "triton" in results and "triton_int8" in results:
        a, b = results["triton"], results["triton_int8"]
        if a.get("model_memory_gb") and b.get("model_memory_gb"):
            head.append(f"int8 weights: model memory {a['model_memory_gb']:.2f} -> {b['model_memory_gb']:.2f} GB "
                        f"(-{100 * (1 - b['model_memory_gb'] / a['model_memory_gb']):.0f}%)")
        head.append(f"int8 perplexity: {a['perplexity']:.3f} -> {b['perplexity']:.3f} "
                    f"({100 * (b['perplexity'] / a['perplexity'] - 1):+.1f}%) on WikiText-2")
    if "tests" in results:
        t = results["tests"]
        head.append(f"Test suite on the real model and GPU: {t['summary']}" + ("" if t["passed"] else " (FAILURES)"))
    if head:
        out += ["## Headline numbers", ""] + [f"- {h}" for h in head] + [""]

    # throughput table
    out += ["## Throughput (output tokens/s)", "",
            "| System | " + " | ".join(f"B={b}" for b in bs) + " |",
            "|---|" + "---|" * len(bs)]
    for k, r in rows:
        out.append(f"| {r['label']} | " + " | ".join(_fmt(get(k, b, "throughput"), ".0f") for b in bs) + " |")

    # latency and memory
    out += ["", "## Latency and memory", "",
            f"| System | TTFT p50 B={lo} (ms) | ITL B={lo} (ms) | TTFT p50 B={hi} (ms) | TTFT p99 B={hi} (ms) "
            f"| ITL B={hi} (ms) | Peak GPU memory B={hi} (GB) |",
            "|---|---|---|---|---|---|---|"]
    for k, r in rows:
        out.append(f"| {r['label']} | {_fmt(get(k, lo, 'ttft_p50_ms'), '.0f')} | {_fmt(get(k, lo, 'itl_ms'), '.1f')} "
                   f"| {_fmt(get(k, hi, 'ttft_p50_ms'), '.0f')} | {_fmt(get(k, hi, 'ttft_p99_ms'), '.0f')} "
                   f"| {_fmt(get(k, hi, 'itl_ms'), '.1f')} | {_fmt(get(k, hi, 'peak_gpu_memory_gb'), '.2f')} |")

    # quality
    q = [(k, r) for k, r in rows if "perplexity" in r]
    if q:
        out += ["", "## Model quality and size", "",
                "| System | WikiText-2 perplexity | Model memory (GB) | Greedy sample |", "|---|---|---|---|"]
        for k, r in q:
            sample = r.get("greedy_sample", "").replace("|", "\\|").replace("\n", " ")
            out.append(f"| {r['label']} | {r['perplexity']:.3f} | {_fmt(r.get('model_memory_gb'), '.2f')} "
                       f"| `The capital of France is{sample}` |")

    # kernel microbenchmark
    mb = results.get("triton_int8", {}).get("matmul_bench")
    if mb:
        out += ["", "## W8A16 kernel vs bf16 F.linear", "",
                "| Layers | N x K | M | bf16 (µs) | int8 kernel (µs) | Speedup |", "|---|---|---|---|---|---|"]
        for row in mb:
            out.append(f"| {row['layers']} | {row['N']} x {row['K']} | {row['M']} | {row['bf16_us']:.1f} "
                       f"| {row['int8_us']:.1f} | {row['speedup']:.2f}x |")

    if "tests" in results and not results["tests"]["passed"]:
        out += ["", "## Test failures", "", "```", results["tests"]["output_tail"], "```"]

    if "vllm" in results and results["vllm"].get("vllm_version"):
        out += ["", f"vLLM version {results['vllm']['vllm_version']}, default settings."]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------------------------------------

def _ensure_weights():
    import os

    from huggingface_hub import snapshot_download
    if not os.path.exists(f"{MODEL_DIR}/model.safetensors"):
        snapshot_download(repo_id=MODEL, local_dir=MODEL_DIR)
        weights.commit()


@app.function(volumes={"/models": weights}, timeout=1800)
def prepare():
    _ensure_weights()


@app.function(gpu=GPU, volumes={"/models": weights}, timeout=3600)
def run_tests() -> dict:
    """The whole pytest suite against the real checkpoint on the GPU, so no test is skipped for lack of CUDA."""
    import os
    import subprocess

    env = dict(os.environ, MINIVLLM_MODEL_DIR=MODEL_DIR)
    proc = subprocess.run([sys.executable, "-m", "pytest", "/root/tests", "-q", "-rfE", "-p", "no:cacheprovider"],
                          cwd="/root", env=env, capture_output=True, text=True)
    lines = proc.stdout.strip().splitlines()
    print("\n".join(lines[-40:]), flush=True)
    return {"label": "pytest, real Qwen2.5-0.5B on GPU", "summary": lines[-1].strip("= ") if lines else "",
            "passed": proc.returncode == 0, "output_tail": "\n".join(lines[-60:]),
            "gpu": torch.cuda.get_device_name()}


@app.function(gpu=GPU, volumes={"/models": weights}, timeout=3600)
def run_variant(name: str) -> dict:
    sys.path.insert(0, "/root/tests")
    import benchmark as bm
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from minivllm import Config, load_model

    v = VARIANTS[name]
    print(f"[{name}] loading", flush=True)
    cfg = Config.from_json(f"{MODEL_DIR}/config.json")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = load_model(MODEL_DIR, use_custom_kernels=v["use_custom_kernels"], dtype=torch.bfloat16,
                       device="cuda", quantize=v["quantize"])
    if v["quantize"]:
        warm_int8_kernels(model)

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ppl_ids = tokenizer(text).input_ids[:PPL_CHUNK * PPL_CHUNKS]

    result = evaluate_engine(v["label"], cfg, tokenizer, model, bm, ppl_ids=ppl_ids)
    if v["quantize"]:
        result["matmul_bench"] = matmul_bench(model)
    result["gpu"] = torch.cuda.get_device_name()
    return result


@app.function(image=vllm_image, gpu=GPU, volumes={"/models": weights}, timeout=3600)
def run_vllm() -> dict:
    import subprocess
    from importlib.metadata import version

    sys.path.insert(0, "/root/tests")
    import benchmark as bm

    proc = subprocess.Popen(["vllm", "serve", MODEL_DIR, "--served-model-name", MODEL_NAME,
                             "--dtype", "bfloat16", "--max-model-len", "4096",
                             "--gpu-memory-utilization", "0.5", "--port", "8000"])
    url = "http://127.0.0.1:8000"
    try:
        levels = run_serving_benchmark(bm, url, CONCURRENCY, INPUT_LEN, OUTPUT_LEN)
        sample = greedy_sample(url)
    finally:
        proc.terminate()
        proc.wait(timeout=120)
    return {"label": "vLLM", "levels": levels, "greedy_sample": sample, "vllm_version": version("vllm")}


@app.function(gpu=GPU, volumes={"/models": weights}, timeout=3600)
def run_hf() -> dict:
    sys.path.insert(0, "/root/tests")
    import benchmark as bm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16).to("cuda").eval()
    return hf_static_batch(model, tokenizer, bm)


@app.local_entrypoint()
def main(skip_vllm: bool = False, skip_hf: bool = False, skip_tests: bool = False):
    prepare.remote()                                          # make sure the weights are in the volume once

    calls = {name: run_variant.spawn(name) for name in VARIANTS}
    if not skip_tests:
        calls["tests"] = run_tests.spawn()
    if not skip_hf:
        calls["hf"] = run_hf.spawn()
    if not skip_vllm:
        calls["vllm"] = run_vllm.spawn()

    out_dir = REPO / "results" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in [k for k in ORDER + ["tests"] if k in calls]:
        try:
            results[name] = calls[name].get()
        except (Exception, SystemExit) as e:                  # one failed system shouldn't lose the others
            print(f"{name} failed: {e!r}")
            continue
        (out_dir / f"{name}.json").write_text(json.dumps(results[name], indent=2))
        print(f"{name} done")

    gpus = {r.get("gpu") for r in results.values() if r.get("gpu")}
    if gpus:
        results["_gpu"] = gpus.pop()
    summary = summarize(results)
    (out_dir / "summary.md").write_text(summary)
    print("\n" + summary)
    print(f"saved {out_dir}")
