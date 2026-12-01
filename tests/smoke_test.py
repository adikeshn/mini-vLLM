"""Smoke-test a running mini-vllm server over HTTP (local or deployed).

    python scripts/smoke_test.py https://<your-app>.modal.run
    python scripts/smoke_test.py http://localhost:8000

Checks the endpoints, greedy determinism, streaming, seeded sampling, error handling, client disconnects,
and that concurrent requests really get batched (throughput with 1 request at a time vs all at once).
"""
import argparse
import asyncio
import sys
import time

import httpx
from openai import AsyncOpenAI, BadRequestError, OpenAI

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
    "The three laws of thermodynamics are",
    "To make a cup of tea, first",
    "import numpy as np\n",
    "The main difference between a list and a tuple in Python is",
    "Q: What is 17 * 23?\nA:",
    "The French Revolution began in",
    "A haiku about autumn:\n",
    "SELECT name FROM users WHERE",
    "The best way to learn a new language is",
    "In machine learning, overfitting means",
    "Dear hiring manager,",
    "The speed of light is approximately",
    "My favorite thing about winter is",
]

failures = 0


def check(name: str, ok: bool, detail: str = ""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def wait_until_healthy(base: str, timeout: float = 600):
    """The first request after a cold start boots the container and loads the model, so allow a while."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = httpx.get(f"{base}/health", timeout=60)
            if r.status_code == 200:
                print(f"server healthy after {time.time() - start:.1f}s\n")
                return
        except httpx.HTTPError:
            pass
        time.sleep(3)
    sys.exit("server never became healthy")


def stream_text(client: OpenAI, model: str, prompt: str, **kwargs):
    """Returns (joined text, finish_reason, usage) from a streamed completion."""
    text, finish, usage = "", None, None
    for chunk in client.completions.create(model=model, prompt=prompt, stream=True, **kwargs):
        if chunk.usage:
            usage = chunk.usage
        for choice in chunk.choices:
            text += choice.text
            finish = choice.finish_reason or finish
    return text, finish, usage


async def run_concurrent(base: str, model: str, prompts: list[str], max_tokens: int):
    """Every prompt sent at once. Returns (texts, completion tokens, seconds)."""
    client = AsyncOpenAI(base_url=f"{base}/v1", api_key="unused", timeout=600)
    start = time.time()
    results = await asyncio.gather(*[
        client.completions.create(model=model, prompt=p, temperature=0, max_tokens=max_tokens) for p in prompts
    ])
    seconds = time.time() - start
    await client.close()
    return [r.choices[0].text for r in results], sum(r.usage.completion_tokens for r in results), seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="server root, e.g. https://<app>.modal.run")
    parser.add_argument("--max-tokens", type=int, default=64, help="tokens per request in the batching test")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    wait_until_healthy(base)
    client = OpenAI(base_url=f"{base}/v1", api_key="unused", timeout=600)

    # ---- endpoints ----
    models = [m.id for m in client.models.list().data]
    check("GET /v1/models lists one model", len(models) == 1, str(models))
    model = models[0]

    # ---- greedy ----
    def greedy(prompt, max_tokens=16):
        return client.completions.create(model=model, prompt=prompt, temperature=0, max_tokens=max_tokens)

    first, second = greedy(PROMPTS[0]), greedy(PROMPTS[0])
    print(f"      greedy output: {PROMPTS[0]!r} -> {first.choices[0].text!r}")
    check("greedy is deterministic", first.choices[0].text == second.choices[0].text)
    check("usage counts add up",
          first.usage.prompt_tokens + first.usage.completion_tokens == first.usage.total_tokens
          and first.usage.completion_tokens <= 16, str(first.usage))

    # ---- streaming ----
    text, finish, usage = stream_text(client, model, PROMPTS[0], temperature=0, max_tokens=16,
                                      stream_options={"include_usage": True})
    check("streamed text == non-streamed text", text == first.choices[0].text)
    check("stream ends with a finish_reason", finish in ("stop", "length"), str(finish))
    check("stream sends a usage chunk when asked", usage is not None and usage.total_tokens == first.usage.total_tokens)

    # ---- seeded sampling ----
    def sampled(seed):
        r = client.completions.create(model=model, prompt=PROMPTS[2], temperature=0.9, max_tokens=24, seed=seed)
        return r.choices[0].text

    check("same seed -> same sample", sampled(1234) == sampled(1234))
    check("different seed -> different sample", sampled(1234) != sampled(999))

    # ---- errors ----
    def rejected(**kwargs):
        try:
            client.completions.create(model=model, prompt="hi", **kwargs)
            return False
        except BadRequestError:
            return True

    check("n=2 is rejected with 400", rejected(n=2))
    check("max_tokens=0 is rejected with 400", rejected(max_tokens=0))
    check("a request longer than the context is rejected with 400", rejected(max_tokens=1_000_000))
    r = httpx.post(f"{base}/v1/completions", json={"model": model}, timeout=60)
    check("missing prompt -> 400 in OpenAI error shape", r.status_code == 400 and "error" in r.json(), r.text[:80])

    # ---- client disconnect ----
    stream = client.completions.create(model=model, prompt=PROMPTS[1], max_tokens=2000, stream=True)
    for i, _ in enumerate(stream):
        if i == 5:
            break
    stream.close()                                    # server should abort the sequence and free its blocks
    start = time.time()
    greedy(PROMPTS[3], max_tokens=8)
    check("server keeps serving after a client disconnects", True, f"next request took {time.time() - start:.2f}s")

    # ---- batching ----
    n, max_tokens = len(PROMPTS), args.max_tokens
    print(f"\n      batching test: {n} prompts x {max_tokens} tokens, greedy")

    start, solo_texts, solo_tokens = time.time(), [], 0
    for p in PROMPTS:                                 # one at a time: batch size is always 1
        r = greedy(p, max_tokens)
        solo_texts.append(r.choices[0].text)
        solo_tokens += r.usage.completion_tokens
    solo_seconds = time.time() - start

    batch_texts, batch_tokens, batch_seconds = asyncio.run(run_concurrent(base, model, PROMPTS, max_tokens))

    solo_tps, batch_tps = solo_tokens / solo_seconds, batch_tokens / batch_seconds
    matches = sum(a == b for a, b in zip(solo_texts, batch_texts))
    print(f"      one at a time : {solo_tokens} tokens in {solo_seconds:.1f}s = {solo_tps:.0f} tok/s")
    print(f"      all at once   : {batch_tokens} tokens in {batch_seconds:.1f}s = {batch_tps:.0f} tok/s")
    check("concurrent requests are batched (>1.5x throughput)", batch_tps > 1.5 * solo_tps,
          f"{batch_tps / solo_tps:.1f}x")
    # in bf16, a different batch size changes rounding slightly, so a few greedy outputs may drift late on;
    # exact batched == solo equality is what the fp32 pytest suite checks
    print(f"      batched == solo for {matches}/{n} prompts (bf16; small drift is expected)")

    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) failed'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
