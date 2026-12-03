"""Triton kernels against the PyTorch path. GPU only: every test skips without CUDA.

The parity suite checks the PyTorch path against Hugging Face in fp32. These tests check each kernel against
that PyTorch path, in the dtypes the kernels actually serve in. The int8 matmul kernel is tested in
test_quant.py.
"""
import math
import random

import pytest
import torch
from conftest import EOS
from helpers import add_ids, drain

from minivllm import Engine, load_model
from minivllm.model import RMSNorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a CUDA GPU")
DEV = "cuda"


def rel_err(ours, ref):
    return ((ours.float() - ref.float()).norm() / ref.float().norm()).item()


# ---- fused RMSNorm ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)], ids=["fp32", "bf16"])
@pytest.mark.parametrize("shape", [(1, 896), (37, 896), (3, 5, 896)], ids=str)
def test_rmsnorm_matches_torch(shape, dtype, tol):
    from minivllm.kernels.rmsnorm import rmsnorm_triton

    torch.manual_seed(0)
    norm = RMSNorm(896, 1e-6, use_custom_kernel=False).to(DEV, dtype)
    norm.weight.data.normal_(1.0, 0.1)
    x = torch.randn(*shape, device=DEV, dtype=dtype) * 3

    ours = rmsnorm_triton(x, norm.weight, eps=1e-6)
    assert ours.shape == x.shape and ours.dtype == dtype
    assert rel_err(ours, norm.forward_torch(x)) < tol


def test_rmsnorm_strided_input():
    from minivllm.kernels.rmsnorm import rmsnorm_triton

    torch.manual_seed(0)
    norm = RMSNorm(896, 1e-6, use_custom_kernel=False).to(DEV, torch.float32)
    x = torch.randn(4, 7, 896, device=DEV)[:, -1:]          # a view: rows are 7 * 896 elements apart
    assert not x.is_contiguous()
    assert rel_err(rmsnorm_triton(x, norm.weight, eps=1e-6), norm.forward_torch(x)) < 1e-5


# ---- paged attention (decode) ----------------------------------------------------------------------------

def reference_attention(q, k_pool, v_pool, tables, lens):
    """Plain softmax attention for one query token per sequence, gathering each sequence's blocks."""
    n_rep = q.shape[1] // k_pool.shape[2]
    out = []
    for i, (table, length) in enumerate(zip(tables, lens)):
        k = k_pool[table].flatten(0, 1)[:length].transpose(0, 1).float()     # (n_kv, L, D)
        v = v_pool[table].flatten(0, 1)[:length].transpose(0, 1).float()
        k, v = k.repeat_interleave(n_rep, 0), v.repeat_interleave(n_rep, 0)  # (n_heads, L, D)
        scores = torch.einsum("hd,hld->hl", q[i].float(), k) / math.sqrt(q.shape[-1])
        out.append(torch.einsum("hl,hld->hd", scores.softmax(-1), v))
    return torch.stack(out)


@pytest.mark.parametrize("lens", [[1], [15, 16, 17], [1, 33, 100, 257], [64] * 32], ids=str)
def test_paged_attention_matches_reference(lens):
    from minivllm.kernels.paged_attention import paged_attention

    torch.manual_seed(0)
    rng = random.Random(0)
    num_blocks, block_size, n_kv, n_heads, head_dim = 512, 16, 2, 14, 64       # Qwen2.5-0.5B's shapes
    k_pool = torch.randn(num_blocks, block_size, n_kv, head_dim, device=DEV, dtype=torch.bfloat16)
    v_pool = torch.randn(num_blocks, block_size, n_kv, head_dim, device=DEV, dtype=torch.bfloat16)

    free = list(range(num_blocks))
    rng.shuffle(free)                                                  # scattered, out-of-order blocks
    tables = [[free.pop() for _ in range(math.ceil(n / block_size))] for n in lens]
    block_table = torch.full((len(lens), max(map(len, tables))), -1, dtype=torch.long, device=DEV)
    for i, table in enumerate(tables):
        block_table[i, :len(table)] = torch.tensor(table)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=DEV)
    q = torch.randn(len(lens), n_heads, head_dim, device=DEV, dtype=torch.bfloat16)

    ours = paged_attention(q, k_pool, v_pool, block_table, seq_lens)
    assert ours.shape == q.shape and ours.dtype == q.dtype
    assert rel_err(ours, reference_attention(q, k_pool, v_pool, tables, lens)) < 1e-2


# ---- whole engine ----------------------------------------------------------------------------------------

PROMPTS = ["The capital of France is", "def fibonacci(n):", "Q: What is 17 * 23?\nA:", "Once upon a time,"]


def test_engine_with_kernels_matches_torch_path(checkpoint, cfg, tokenizer):
    """Batched greedy decoding in bf16, kernels on vs off.

    The two paths round differently in bf16, so a near-tie can flip a token late in a sequence. The first
    tokens must agree exactly, and most of each sequence should.
    """
    outputs = {}
    for use_kernels in (False, True):
        model = load_model(checkpoint[0], use_custom_kernels=use_kernels, dtype=torch.bfloat16, device=DEV)
        engine = Engine(cfg, tokenizer, model, 256, eos_id=EOS)
        seqs = [add_ids(engine, tokenizer(p).input_ids, 24) for p in PROMPTS]
        finished, _ = drain(engine)
        outputs[use_kernels] = [finished[s.seq_id] for s in seqs]

    for ref, ours in zip(outputs[False], outputs[True]):
        same_prefix = next((i for i, (a, b) in enumerate(zip(ref, ours)) if a != b), min(len(ref), len(ours)))
        assert same_prefix >= 4, f"diverged at token {same_prefix}: {ref[:8]} vs {ours[:8]}"
