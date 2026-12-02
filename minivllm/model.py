import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels.rmsnorm import rmsnorm_triton
from .kernels.paged_attention import paged_attention
from .cache import PagedKVPool
from .config import Config
from .metadata import ForwardMetadata


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, use_custom_kernel: bool):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_custom_kernel = use_custom_kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if self.use_custom_kernel:
            return rmsnorm_triton(x, self.weight, eps=self.eps)

        return self.forward_torch(x)
    
    def forward_torch(self, x: torch.Tensor):
        # converting to fp32 for more precision, then converting back to bfloat for speed/memory saving
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        
        rms = torch.sqrt(torch.mean(x_fp32 ** 2, dim=-1, keepdim=True) + self.eps)
        x_normed = (x_fp32 / rms).to(orig_dtype)
        
        return x_normed * self.weight

def precompute_rope(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin), each shape (max_len, head_dim), in the rotate-half layout."""
    # 1. Inverse frequencies for half the head dimensions: shape (head_dim // 2,)
    half_dim = head_dim // 2
    freq_indices = torch.arange(0, half_dim, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (freq_indices * 2.0 / head_dim))

    # 2. Position indices: shape (max_len,)
    positions = torch.arange(max_len, dtype=torch.float32)

    # 3. Outer product gives angles for every (position, frequency): shape (max_len, head_dim // 2)
    angles = torch.outer(positions, inv_freq)

    # 4. Duplicate angles side-by-side to match rotate-half layout: shape (max_len, head_dim)
    emb = torch.cat([angles, angles], dim=-1)

    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dim into halves [x1, x2] and return [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """q: (B, n_heads, T, D), k: (B, n_kv_heads, T, D). Return rotated (q, k)."""
    seq_len = q.shape[2]

    # Slice to current sequence length T and add (B, heads) broadcast dims -> (1, 1, T, D)
    cos_slice = cos[:seq_len, :].unsqueeze(0).unsqueeze(0).to(dtype=q.dtype, device=q.device)
    sin_slice = sin[:seq_len, :].unsqueeze(0).unsqueeze(0).to(dtype=q.dtype, device=q.device)

    q_rotated = (q * cos_slice) + (rotate_half(q) * sin_slice)
    k_rotated = (k * cos_slice) + (rotate_half(k) * sin_slice)

    return q_rotated, k_rotated

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    #broadcast k and v vectors to the total q heads by repeating
    B, n_kv_heads, T, D = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(B, n_kv_heads, n_rep, T, D)
        .reshape(B, n_kv_heads * n_rep, T, D)
    )

class Attention(nn.Module):
    def __init__(self, cfg: Config, use_custom_kernel: bool):
        super().__init__()
        self.cfg = cfg
        self.use_custom_kernel = use_custom_kernel
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.hidden_size // self.num_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                meta: ForwardMetadata, pool: PagedKVPool, layer_i: int) -> torch.Tensor:

        B, T, H = x.shape

        # split heads (B, n_heads, T, D)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        #flatten the blocks dimension at the specific layer for each indexing
        flat_k = pool.k_pool[layer_i].view(-1, self.num_kv_heads, self.head_dim)
        flat_v = pool.v_pool[layer_i].view(-1, self.num_kv_heads, self.head_dim)

        is_decode = T == len(meta.batch_metadata)   
        # decode with the custom kernel: batched cache write + one paged attention launch
        if is_decode and self.use_custom_kernel:

            flat_k[meta.slot_mapping] = k[0].transpose(0, 1)
            flat_v[meta.slot_mapping] = v[0].transpose(0, 1)

            attn_out = paged_attention(q[0].transpose(0, 1),             # (num_seqs, n_heads, D)
                                       pool.k_pool[layer_i],
                                       pool.v_pool[layer_i],
                                       meta.block_table,
                                       meta.seq_len)
            return self.o_proj(attn_out.reshape(B, T, H))

        full_attn_output = torch.zeros_like(x)

        for index, attn_metadata in enumerate(meta.batch_metadata):

            off_s, off_e = meta.offsets[index], meta.offsets[index + 1]

            # adding new tokens to the cache
            flat_k[attn_metadata.slot_mapping] = k[0].transpose(0, 1)[off_s:off_e]
            flat_v[attn_metadata.slot_mapping] = v[0].transpose(0, 1)[off_s:off_e]

            if not is_decode:
                # prefill starts at position 0, so the fresh k/v are the whole sequence
                q_s = q[:, :, off_s:off_e, :]                                 # (1, n_heads, S, D)
                k_s = k[:, :, off_s:off_e, :]                                 # (1, n_kv, S, D)
                v_s = v[:, :, off_s:off_e, :]

                attn_output = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True)

            else:
                # old decode path: gather this sequence's blocks from the pool
                k_attn = pool.k_pool[layer_i][attn_metadata.block_table]            # (n_blocks, bs, n_kv, D)
                v_attn = pool.v_pool[layer_i][attn_metadata.block_table]

                # flattening then selecting full sequence
                k_attn = k_attn.reshape(-1, self.num_kv_heads, self.head_dim)[:attn_metadata.seq_len] # (S, n_kv, D)
                v_attn = v_attn.reshape(-1, self.num_kv_heads, self.head_dim)[:attn_metadata.seq_len]

                k_attn = k_attn.transpose(0, 1).unsqueeze(0)                    # (1, n_kv, S, D)
                v_attn = v_attn.transpose(0, 1).unsqueeze(0)

                # Repeat KV heads
                k_attn = repeat_kv(k_attn, self.n_rep)
                v_attn = repeat_kv(v_attn, self.n_rep)

                S = attn_metadata.seq_len                                   # total keys cached + new
                q_attn = q[0, :, off_s:off_e, :]

                scores = (q_attn @ k_attn.transpose(-2, -1)) / math.sqrt(self.head_dim)
                causal_mask = torch.triu(torch.ones((off_e - off_s, S), device=x.device, dtype=torch.bool), diagonal=attn_metadata.start + 1)
                scores = scores.masked_fill(causal_mask, float("-inf"))
                attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
                attn_output = attn_weights @ v_attn  # (B, num_heads, T, D)

            attn_output = attn_output.transpose(1, 2).reshape(B, off_e - off_s, H) # (B, T, H)

            full_attn_output[0, off_s:off_e, :] = attn_output

        return self.o_proj(full_attn_output)

class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.silu(self.gate_proj(x)) * self.up_proj(x))

class DecoderLayer(nn.Module):
    def __init__(self, cfg: Config, layer_i: int, use_custom_kernel: bool):
        # input_layernorm, self_attn, post_attention_layernorm, mlp.
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, 
                                       use_custom_kernel=use_custom_kernel)
        self.self_attn = Attention(cfg, use_custom_kernel)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, 
                                                use_custom_kernel=use_custom_kernel)
        self.mlp = MLP(cfg)
        self.layer_i = layer_i

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                meta: ForwardMetadata, pool: PagedKVPool) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, meta, pool, self.layer_i)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

class Qwen2Model(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, cfg: Config, use_custom_kernel: bool, max_len: int = 2048):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i, use_custom_kernel) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, 
                            use_custom_kernel=use_custom_kernel)

        cos, sin = precompute_rope(cfg.head_dim, max_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor, meta: ForwardMetadata,
                pool: PagedKVPool, return_hidden: bool = False):
        cos, sin = self.cos[meta.positions], self.sin[meta.positions]   # cos and sin for RoPE embedding

        x = self.embed_tokens(input_ids)
        hidden = [x]
        for layer in self.layers:
            x = layer(x, cos, sin, meta, pool)
            hidden.append(x)

        x = self.norm(x)

        return (x, hidden) if return_hidden else x


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg: Config, use_custom_kernel: bool, max_len: int = 2048):
        super().__init__()
        self.model = Qwen2Model(cfg, use_custom_kernel, max_len)


    def forward(self, input_ids: torch.Tensor, meta: ForwardMetadata, pool: PagedKVPool,
                return_hidden: bool = False, last_only: bool = True):

        out = self.model(input_ids, meta, pool, return_hidden)

        if return_hidden:
            x, i = out
        else:
            x = out
        # (B, T, H)
        if last_only:
            x = x[:, meta.last_idx]
        logits = x @ self.model.embed_tokens.weight.T
        return (logits, i) if return_hidden else logits
