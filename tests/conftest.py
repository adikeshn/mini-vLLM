"""Shared fixtures for the test suite.

Default mode: the real Qwen2.5-0.5B (downloaded on first run), compared against Hugging Face's own
implementation. Runs on GPU if one is available, otherwise CPU (slow but works).

MINIVLLM_TINY=1: a tiny, randomly initialised Qwen2 built in-process, with a byte-level stand-in tokenizer.
No download, runs on CPU in seconds. Use it for quick checks and CI.

Correctness tests run in fp32 so that exact token-by-token comparisons are meaningful.
"""
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from minivllm import Config, Engine, download, load_model

TINY = os.environ.get("MINIVLLM_TINY") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 0 if TINY else 151643


class ByteTokenizer:
    """Stand-in tokenizer for the tiny model: one token per UTF-8 byte, ids 1..256 (0 is reserved for EOS)."""

    class _Out:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text, return_tensors=None):
        ids = [b + 1 for b in text.encode()]
        return self._Out(torch.tensor([ids]) if return_tensors == "pt" else ids)

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens:
            ids = [i for i in ids if i != EOS]
        return bytes((i - 1) % 256 for i in ids).decode(errors="replace")


def _build_tiny(out_dir: Path):
    """Random tiny Qwen2 from transformers, saved in the same layout as a real checkpoint. Returns the HF model."""
    from transformers import Qwen2Config
    from transformers import Qwen2ForCausalLM as HFQwen2

    hf_cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         rope_theta=1_000_000.0, rms_norm_eps=1e-6, tie_word_embeddings=True,
                         initializer_range=0.3)  # large weights: outputs depend strongly on context
    hf_cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    ref = HFQwen2(hf_cfg).float().eval()
    with torch.no_grad():  # make biases and norm weights non-trivial so every parameter is really checked
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.3)

    rope_theta = getattr(hf_cfg, "rope_theta", None)
    if rope_theta is None:  # newer transformers keep it under rope_parameters
        rope_theta = hf_cfg.rope_parameters["rope_theta"]
    config = {k: getattr(hf_cfg, k) for k in [
        "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "rms_norm_eps", "max_position_embeddings", "tie_word_embeddings"]}
    config["rope_theta"] = rope_theta
    (out_dir / "config.json").write_text(json.dumps(config))

    weights = {k: v.detach().clone().contiguous() for k, v in ref.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, str(out_dir / "model.safetensors"))
    return ref


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """(model_dir, reference HF model in fp32 on DEVICE)."""
    if TINY:
        model_dir = tmp_path_factory.mktemp("tiny_qwen2")
        ref = _build_tiny(model_dir)
        return str(model_dir), ref.to(DEVICE)

    from transformers import AutoModelForCausalLM
    model_dir = os.environ.get("MINIVLLM_MODEL_DIR") or download()
    ref = AutoModelForCausalLM.from_pretrained(model_dir, attn_implementation="eager")
    return model_dir, ref.float().to(DEVICE).eval()


@pytest.fixture(scope="session")
def ref(checkpoint):
    return checkpoint[1]


@pytest.fixture(scope="session")
def cfg(checkpoint):
    return Config.from_json(f"{checkpoint[0]}/config.json")


@pytest.fixture(scope="session")
def model(checkpoint):
    return load_model(checkpoint[0], use_custom_kernels=False, dtype=torch.float32, device=DEVICE)


@pytest.fixture(scope="session")
def tokenizer(checkpoint):
    if TINY:
        return ByteTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(checkpoint[0])


@pytest.fixture
def make_engine(cfg, tokenizer, model):
    """Build a fresh engine (fresh pool) per call: make_engine(num_blocks=..., eos_id=..., ...)."""
    engines = []

    def make(num_blocks=256, eos_id=EOS, **kwargs):
        engine = Engine(cfg, tokenizer, model, num_blocks, eos_id=eos_id, **kwargs)
        engines.append(engine)
        return engine

    yield make
    for engine in engines:  # never leave a background thread running after a test
        engine.stop()
