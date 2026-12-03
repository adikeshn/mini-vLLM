"""Benchmark an OpenAI-compatible completions server at several concurrency levels.

    python scripts/benchmark.py https://<your-app>.modal.run --label "engine, steps 3-4"
    python scripts/benchmark.py http://localhost:8000 --label vLLM --model Qwen/Qwen2.5-0.5B

For each concurrency B, B clients each send a request, stream it to the end, and immediately send the next,
until --num-requests have finished. All requests use the same fixed sizes (--input-len, --output-len)
so runs are comparable across systems.

Metrics per B:
    throughput    output tokens / wall time of the whole run
    TTFT          time to first token: request sent -> first token chunk arrives (p50 and p99)
    ITL           inter-token latency: (last chunk - first chunk) / (output tokens - 1), averaged over requests
    peak memory   peak GPU memory allocated on the server, from GET /stats (mini-vllm only; n/a elsewhere)

Results are printed as a table and saved to --out as JSON.
"""

# python3 tests/benchmark.py https://adikeshn--mini-vllm-server-serve.us-east.modal.run --label "engine, steps ?"

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

# common one-token English words, so a prompt of N words is roughly N tokens
WORDS = ("the of and to in is was for on that with as by at from it his an were are which this be or had "
         "not but first one their its new after they who also has two have time been all other more year "
         "would when city during there into world over three most work only school where some film can "
         "early under years state used both between after while known later such made back team well "
         "government number river area part since then before still high game music water family house "
         "day same small name long life power large last people second each during group system way").split()


@dataclass
class RequestResult:
    ok: bool
    ttft: float = 0.0               # seconds
    itl: float | None = None        # seconds per token after the first; None if only one token came back
    output_tokens: int = 0
    prompt_tokens: int = 0
    error: str = ""


@dataclass
class LevelResult:
    concurrency: int
    num_requests: int
    failed: int
    seconds: float
    throughput: float               # output tokens / s
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_ms: float
    peak_gpu_memory_gb: float | None
    mean_prompt_tokens: float
    mean_output_tokens: float
    errors: list[str] = field(default_factory=list)


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]."""
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def make_prompts(n: int, length: int, seed: int) -> list[str]:
    """n different prompts of ~length tokens. Every prompt is unique, so prefix caching (vLLM) can't help."""
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(length)) for _ in range(n)]


async def one_request(client: httpx.AsyncClient, url: str, model: str, prompt: str, output_len: int) -> RequestResult:
    body = {
        "model": model, "prompt": prompt, "max_tokens": output_len, "temperature": 0.0,
        "stream": True, "stream_options": {"include_usage": True},
        "ignore_eos": True,          # vLLM: always generate output_len tokens. mini-vllm ignores this field.
    }
    start = time.perf_counter()
    first = last = None
    usage = None
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=body) as r:
            if r.status_code != 200:
                return RequestResult(ok=False, error=f"HTTP {r.status_code}: {(await r.aread())[:200]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    return RequestResult(ok=False, error=str(event["error"])[:200])
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("choices"):         # a token arrived (text can be empty: EOS, or half a character)
                    now = time.perf_counter()
                    first = first or now
                    last = now
    except httpx.HTTPError as e:
        return RequestResult(ok=False, error=repr(e)[:200])

    if first is None or usage is None:
        return RequestResult(ok=False, error="stream had no tokens or no usage chunk")
    n = usage["completion_tokens"]
    return RequestResult(ok=True, ttft=first - start, itl=(last - first) / (n - 1) if n > 1 else None,
                         output_tokens=n, prompt_tokens=usage["prompt_tokens"])


async def get_stats(client: httpx.AsyncClient, url: str, reset: bool) -> float | None:
    """Peak GPU memory from mini-vllm's /stats, or None if the server doesn't have it (e.g. vLLM)."""
    try:
        r = await client.get(f"{url}/stats", params={"reset": str(reset).lower()})
        return r.json().get("peak_gpu_memory_gb") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


async def run_level(url: str, model: str, concurrency: int, prompts: list[str], output_len: int) -> LevelResult:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=httpx.Timeout(900.0), limits=limits) as client:
        await get_stats(client, url, reset=True)             # start a fresh peak-memory window

        queue = list(reversed(prompts))
        results: list[RequestResult] = []

        async def worker():
            while queue:                                     # no await between check and pop: safe on one loop
                results.append(await one_request(client, url, model, queue.pop(), output_len))

        start = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(concurrency)])
        seconds = time.perf_counter() - start

        peak = await get_stats(client, url, reset=False)

    good = [r for r in results if r.ok]
    if not good:
        raise SystemExit(f"B={concurrency}: every request failed, e.g. {results[0].error}")
    ttfts = [r.ttft * 1000 for r in good]
    itls = [r.itl * 1000 for r in good if r.itl is not None]
    return LevelResult(
        concurrency=concurrency,
        num_requests=len(results),
        failed=len(results) - len(good),
        seconds=seconds,
        throughput=sum(r.output_tokens for r in good) / seconds,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p99_ms=percentile(ttfts, 99),
        itl_ms=sum(itls) / len(itls) if itls else float("nan"),
        peak_gpu_memory_gb=peak,
        mean_prompt_tokens=sum(r.prompt_tokens for r in good) / len(good),
        mean_output_tokens=sum(r.output_tokens for r in good) / len(good),
        errors=[r.error for r in results if not r.ok][:5],
    )


async def wait_until_ready(url: str, timeout: float = 600):
    """Wait out a cold start, then return the served model name."""
    start = time.time()
    print(f"waiting for {url}/v1/models ...", flush=True)
    async with httpx.AsyncClient(timeout=60) as client:
        while time.time() - start < timeout:
            try:
                r = await client.get(f"{url}/v1/models")
                if r.status_code == 200:
                    try:
                        model = r.json()["data"][0]["id"]
                    except (ValueError, KeyError, IndexError):
                        print(f"  [{time.time() - start:.0f}s] got 200 but not an OpenAI /v1/models response; "
                              "is this the server URL (*.modal.run)?", flush=True)
                    else:
                        print(f"server ready after {time.time() - start:.0f}s, model {model}", flush=True)
                        return model
                else:
                    print(f"  [{time.time() - start:.0f}s] HTTP {r.status_code}, retrying", flush=True)
            except httpx.HTTPError as e:
                print(f"  [{time.time() - start:.0f}s] {type(e).__name__}, retrying", flush=True)
            await asyncio.sleep(3)
    raise SystemExit("server never became ready")


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="server root, e.g. https://<app>.modal.run")
    parser.add_argument("--label", default="run", help="row name in the table, e.g. 'engine, steps 3-4'")
    parser.add_argument("--model", default=None, help="model name to send (default: the one /v1/models lists)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--num-requests", type=int, default=None,
                        help="requests per level (default: max(16, 2*B), so every level runs at least two waves)")
    parser.add_argument("--input-len", type=int, default=128, help="approximate prompt length in tokens")
    parser.add_argument("--output-len", type=int, default=128, help="max_tokens for every request")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="JSON output path (default: results/<label>.json)")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    listed = await wait_until_ready(url)
    model = args.model or listed

    # warm-up: first requests pay one-time costs (CUDA init, allocator growth) that aren't part of steady state
    print("warming up ...", flush=True)
    await run_level(url, model, 2, make_prompts(4, args.input_len, seed=-1), 16)

    levels = []
    for b in args.concurrency:
        n = args.num_requests or max(16, 2 * b)
        print(f"B={b:<3} {n} requests x {args.output_len} tokens ...", end=" ", flush=True)
        result = await run_level(url, model, b, make_prompts(n, args.input_len, seed=args.seed + b), args.output_len)
        print(f"{result.seconds:.1f}s" + (f", {result.failed} failed: {result.errors[0]}" if result.failed else ""))
        levels.append(result)

    def mem(x):
        return f"{x:.2f}" if x is not None else "n/a"

    print(f"\n{args.label}   (prompt ~{levels[0].mean_prompt_tokens:.0f} tokens, "
          f"output ~{levels[0].mean_output_tokens:.0f} tokens)\n")
    print("| B | Throughput (output tok/s) | TTFT p50 / p99 (ms) | Inter-token latency (ms) | Peak GPU memory (GB) |")
    print("|---|---|---|---|---|")
    for r in levels:
        print(f"| {r.concurrency} | {r.throughput:.0f} | {r.ttft_p50_ms:.0f} / {r.ttft_p99_ms:.0f} "
              f"| {r.itl_ms:.1f} | {mem(r.peak_gpu_memory_gb)} |")

    out = Path(args.out or f"results/{args.label.replace(' ', '_').replace(',', '')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"label": args.label, "url": url, "model": model, "input_len": args.input_len,
                               "output_len": args.output_len, "levels": [asdict(r) for r in levels]}, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    asyncio.run(main())