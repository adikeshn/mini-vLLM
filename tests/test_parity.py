"""Steps 1–3: the engine's model and paged KV cache reproduce Hugging Face's Qwen2 exactly (fp32)."""
import pytest
import torch
from conftest import DEVICE, EOS
from helpers import add_ids, assert_no_leak, assert_same, drain, hf_greedy, paged_logits

from minivllm import BlockManager, PagedKVPool

ATOL = 1e-3

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
    "Q: What is 17 * 23?\nA:",
    "Purdue University is located in",
    "SELECT name FROM users WHERE",
    "1, 1, 2, 3, 5, 8,",
    "Hello",
    "x",
    "The following is a long sentence meant to test attention over more tokens, " * 5,
]
LONG_TEXT = ("Paged attention stores the key and value cache in fixed size blocks, "
             "so memory is allocated on demand instead of reserved up front for the maximum length. ") * 3


@pytest.mark.parametrize("text", PROMPTS, ids=lambda t: t[:24])
def test_prefill_logits_match_hf(make_engine, ref, tokenizer, text):
    engine = make_engine()
    ids = tokenizer(text).input_ids
    ours = paged_logits(engine, ids)
    with torch.inference_mode():
        expected = ref(torch.tensor([ids], device=DEVICE)).logits
    diff = (ours - expected).abs().max().item()
    assert diff < ATOL, f"max logit diff {diff:.2e}"
    assert torch.equal(ours.argmax(-1), expected.argmax(-1))
    assert_no_leak(engine, "prefill")


@pytest.mark.parametrize("text", PROMPTS, ids=lambda t: t[:24])
def test_greedy_decode_matches_hf(make_engine, ref, tokenizer, text):
    engine = make_engine()
    ids = tokenizer(text).input_ids
    seq = add_ids(engine, ids, 60)
    finished, _ = drain(engine)
    assert_same(finished[seq.seq_id], hf_greedy(ref, ids, 60, EOS), text[:24], tokenizer)
    assert_no_leak(engine, "decode")


@pytest.mark.parametrize("length", [1, 15, 16, 17, 31, 32, 33])
def test_block_boundaries(make_engine, ref, tokenizer, length):
    base = tokenizer(LONG_TEXT).input_ids
    assert len(base) >= 33
    ids = base[:length]
    engine = make_engine()
    seq = add_ids(engine, ids, 40)
    finished, _ = drain(engine)
    assert_same(finished[seq.seq_id], hf_greedy(ref, ids, 40, EOS), f"prompt len {length}", tokenizer)
    assert_no_leak(engine, f"prompt len {length}")


@pytest.mark.parametrize("text", PROMPTS[:3], ids=lambda t: t[:24])
def test_block_size_one(make_engine, cfg, ref, tokenizer, text):
    """Every token in its own randomly placed block: the harshest test of block-table indexing."""
    engine = make_engine()
    engine.pool = PagedKVPool(cfg, engine.device, engine.dtype, num_blocks=512, block_size=1)
    engine.manager = BlockManager(engine.pool.num_blocks)
    ids = tokenizer(text).input_ids
    seq = add_ids(engine, ids, 40)
    finished, _ = drain(engine)
    assert_same(finished[seq.seq_id], hf_greedy(ref, ids, 40, EOS), text[:24], tokenizer)
    assert_no_leak(engine, "block size 1")
