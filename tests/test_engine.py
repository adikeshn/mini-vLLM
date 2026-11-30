"""Step 4: continuous batching, preemption, streaming, request limits and the engine thread.

The reference for every batched run is the same request run alone: batching must never change a
sequence's output.
"""
import math
import queue

import pytest
from helpers import add_ids, assert_no_leak, assert_same, drain, solo, step_n

from minivllm import RequestTooLongError, Sequence, StreamEvent

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
    "Q: What is 17 * 23?\nA:",
    "Hello",
    "x",
    "SELECT name FROM users WHERE",
    "The following is a long sentence meant to test attention over more tokens, " * 3,
]
NEW = 40
NO_EOS = -1  # an id the model can never produce, so every sequence runs to max_new_tokens


def ids_of(tokenizer, text):
    return tokenizer(text).input_ids


def test_batched_matches_solo(make_engine, tokenizer):
    engine = make_engine()
    seqs = [add_ids(engine, ids_of(tokenizer, t), NEW) for t in PROMPTS]
    finished, _ = drain(engine)
    for t, seq in zip(PROMPTS, seqs):
        assert_same(finished[seq.seq_id], solo(make_engine, ids_of(tokenizer, t), NEW), t[:24], tokenizer)
    assert_no_leak(engine, "batched")


def test_staggered_arrivals_match_solo(make_engine, tokenizer):
    """New prompts arrive while others are mid-generation, so prefills interleave with decodes."""
    engine = make_engine()
    finished, events, seqs = {}, [], []
    for group, steps in [(PROMPTS[:3], 2), (PROMPTS[3:6], 5), (PROMPTS[6:], 0)]:
        seqs += [(t, add_ids(engine, ids_of(tokenizer, t), NEW)) for t in group]
        step_n(engine, steps, finished, events)
    drain(engine, finished, events)
    for t, seq in seqs:
        assert_same(finished[seq.seq_id], solo(make_engine, ids_of(tokenizer, t), NEW), t[:24], tokenizer)
    assert_no_leak(engine, "staggered")


def test_preemption_matches_solo(make_engine, tokenizer):
    """A pool too small for every sequence at full length forces preemption; outputs must not change."""
    prompts = PROMPTS[:6]
    block_size = 16
    per_seq = max(math.ceil((len(ids_of(tokenizer, t)) + NEW) / block_size) for t in prompts)
    num_blocks = 2 * per_seq + 2          # any one sequence always fits; all six together never do
    assert len(prompts) * per_seq > num_blocks

    engine = make_engine(num_blocks=num_blocks, eos_id=NO_EOS)
    frees = []
    real_free = engine.manager.free
    engine.manager.free = lambda ids: (frees.append(list(ids)), real_free(ids))[1]

    seqs = [add_ids(engine, ids_of(tokenizer, t), NEW) for t in prompts]
    finished, _ = drain(engine)

    nonempty_frees = sum(1 for f in frees if f)
    assert nonempty_frees > len(prompts), "pool never ran out: preemption was not exercised"
    for t, seq in zip(prompts, seqs):
        expected = solo(make_engine, ids_of(tokenizer, t), NEW, eos_id=NO_EOS)
        assert len(finished[seq.seq_id]) == NEW
        assert_same(finished[seq.seq_id], expected, t[:24], tokenizer)
    assert_no_leak(engine, "preemption")


def test_streaming_matches_non_streaming(make_engine, tokenizer):
    """Streaming and non-streaming copies of the same prompts, in one batch, produce the same tokens."""
    engine = make_engine()
    pairs = [(add_ids(engine, ids_of(tokenizer, t), NEW, stream=True),
              add_ids(engine, ids_of(tokenizer, t), NEW)) for t in PROMPTS[:4]]
    finished, events = drain(engine)

    for streamed, plain in pairs:
        mine = [e for e in events if e.seq_id == streamed.seq_id]
        assert mine, "no stream events"
        assert all(not e.finished for e in mine[:-1]) and mine[-1].finished, "finished flag must be on the last event only"
        assert streamed.seq_id not in finished, "streaming sequences report through events only"
        assert [e.new_token for e in mine] == finished[plain.seq_id]
    assert_no_leak(engine, "streaming")


def test_sampling_is_reproducible_and_batch_independent(make_engine, tokenizer):
    """Each request has its own seeded generator, so its samples don't depend on what else is in the batch."""
    kwargs = dict(temperature=0.8, top_p=0.9, seed=123)
    target = ids_of(tokenizer, PROMPTS[0])
    alone_1 = solo(make_engine, target, NEW, **kwargs)
    alone_2 = solo(make_engine, target, NEW, **kwargs)
    assert alone_1 == alone_2

    engine = make_engine()
    seq = add_ids(engine, target, NEW, **kwargs)
    for t in PROMPTS[1:5]:
        add_ids(engine, ids_of(tokenizer, t), NEW, temperature=1.0, seed=7)
    finished, _ = drain(engine)
    assert_same(finished[seq.seq_id], alone_1, "sampled in a batch", tokenizer)


def test_request_limits(make_engine):
    engine = make_engine(num_blocks=8)
    usable = engine.pool.num_blocks - math.ceil(engine.pool.num_blocks * engine.decode_reserved)
    with pytest.raises(RequestTooLongError):
        engine.submit("Hello", max_new_tokens=usable * engine.pool.block_size)
    assert issubclass(RequestTooLongError, ValueError)

    short = make_engine(max_len=8)
    with pytest.raises(RequestTooLongError):
        short.submit("The capital of France is a city called Paris", max_new_tokens=1)

    seq_id = engine.submit("Hello", max_new_tokens=4)
    assert isinstance(seq_id, int)
    assert engine.inbox.qsize() == 1 and not engine.waiting, "submit must go through the inbox only"


def test_sequence_ids_are_unique():
    ids = {Sequence([1], 1, 0.0, 1.0, None).seq_id for _ in range(1000)}
    assert len(ids) == 1000


def _read_until(outbox, wanted_ids, timeout=300):
    results = {}
    while wanted_ids - results.keys():
        item = outbox.get(timeout=timeout)
        assert not isinstance(item, Exception), f"engine crashed: {item!r}"
        assert item is not None, "engine stopped early"
        if isinstance(item, StreamEvent):
            continue
        results[item.seq_id] = item.token_ids[item.prompt_length:]
    return results


def test_engine_thread_end_to_end(make_engine, tokenizer):
    engine = make_engine()
    assert engine.start() is True
    assert engine.start() is False, "a second start must not launch another thread"

    seq_ids = {engine.submit(t, max_new_tokens=NEW): t for t in PROMPTS[:5]}
    results = _read_until(engine.outbox, set(seq_ids))

    assert engine.stop() is True
    assert engine.outbox.get(timeout=10) is None, "stop must end with the None sentinel"
    assert engine.stop() is False, "stopping twice must not hang"

    for seq_id, t in seq_ids.items():
        assert_same(results[seq_id], solo(make_engine, ids_of(tokenizer, t), NEW), t[:24], tokenizer)
    assert_no_leak(engine, "thread")


def test_engine_thread_reports_crash(make_engine):
    engine = make_engine()

    def boom():
        raise RuntimeError("boom")

    engine.step = boom
    engine.start()
    engine.submit("Hello", max_new_tokens=4)

    item = engine.outbox.get(timeout=30)
    assert isinstance(item, RuntimeError) and str(item) == "boom"
    assert engine.outbox.get(timeout=30) is None
    engine.thread.join(timeout=30)
    assert engine.stop_flag.is_set(), "a crashed engine must mark itself stopped"

    with pytest.raises(queue.Empty):
        engine.outbox.get_nowait()
