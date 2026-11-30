"""Test helpers: queue requests by token ids, drive the engine step by step, compare token lists."""
import math

import torch

from minivllm import ForwardMetadata, Sequence, StreamEvent, build_attn_metadata


def add_ids(engine, ids, max_new_tokens, stream=False, temperature=0.0, top_p=1.0, seed=0):
    """Queue a request from token ids directly (skips tokenization and length checks).

    Like add_request_to_waiting, this touches engine.waiting directly: only for tests that call step() themselves.
    """
    generator = torch.Generator(device=engine.device)
    generator.manual_seed(seed)
    seq = Sequence(list(ids), max_new_tokens, temperature, top_p, generator, stream)
    engine.waiting.appendleft(seq)
    return seq


def collect(items, finished, events):
    for item in items:
        if isinstance(item, StreamEvent):
            events.append(item)
        else:
            finished[item.seq_id] = item.token_ids[item.prompt_length:]


@torch.inference_mode()
def step_n(engine, n, finished, events):
    for _ in range(n):
        collect(engine.step(), finished, events)


@torch.inference_mode()
def drain(engine, finished=None, events=None, max_steps=100_000):
    """Step until nothing is waiting or running. Returns ({seq_id: generated ids}, [stream events in order])."""
    finished = {} if finished is None else finished
    events = [] if events is None else events
    steps = 0
    while engine.waiting or engine.running:
        collect(engine.step(), finished, events)
        steps += 1
        assert steps < max_steps, "engine never finished: possible livelock"
    return finished, events


def solo(make_engine, ids, max_new_tokens, **kwargs):
    """Run one request alone through a fresh engine; the reference for every batched test."""
    engine_kwargs = {k: kwargs.pop(k) for k in ["eos_id"] if k in kwargs}
    engine = make_engine(**engine_kwargs)
    seq = add_ids(engine, ids, max_new_tokens, **kwargs)
    finished, events = drain(engine)
    if seq.stream:
        return [e.new_token for e in events]
    return finished[seq.seq_id]


@torch.inference_mode()
def paged_logits(engine, ids):
    """Logits at every position for one prompt, through the paged prefill path (blocks freed afterwards)."""
    seq = Sequence(list(ids), 1, 0.0, 1.0, None)
    seq.add_to_table(engine.manager.allocate(math.ceil(len(ids) / engine.pool.block_size)))
    try:
        meta = build_attn_metadata(seq, len(ids), engine.pool.block_size, engine.device)
        forward_meta = ForwardMetadata(
            batch_metadata=[meta],
            offsets=[0, len(ids)],
            positions=torch.arange(len(ids), device=engine.device),
            last_idx=[len(ids) - 1],
        )
        x = torch.tensor([ids], dtype=torch.long, device=engine.device)
        return engine.model(x, forward_meta, engine.pool, last_only=False)
    finally:
        engine.manager.free(seq.block_table)


@torch.inference_mode()
def hf_greedy(ref, ids, max_new_tokens, eos):
    x = torch.tensor([ids], dtype=torch.long, device=next(ref.parameters()).device)
    out = ref.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                       max_new_tokens=max_new_tokens, eos_token_id=eos, pad_token_id=eos)
    return out[0, len(ids):].tolist()


def first_diff(a, b):
    """Index of the first differing token, or None if identical."""
    m = min(len(a), len(b))
    i = next((i for i in range(m) if a[i] != b[i]), None)
    if i is None and len(a) == len(b):
        return None
    return i if i is not None else m


def assert_same(ours, expected, name, tokenizer):
    i = first_diff(ours, expected)
    assert i is None, (f"{name}: first difference at new token {i}\n"
                       f"  ours:     {tokenizer.decode(ours[max(0, i - 5):i + 5])!r}\n"
                       f"  expected: {tokenizer.decode(expected[max(0, i - 5):i + 5])!r}")


def assert_no_leak(engine, where=""):
    """Every block is back in the free list exactly once (catches leaks and double frees)."""
    q = list(engine.manager.block_queue)
    n = engine.pool.num_blocks
    assert engine.manager.num_free() == n, f"leak after {where}: {engine.manager.num_free()}/{n} free"
    assert len(q) == n and len(set(q)) == n, f"duplicate or missing blocks after {where}"
