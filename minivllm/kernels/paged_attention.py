import triton  # type: ignore
import triton.language as tl  # type: ignore
import torch
import math



def paged_attention(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
                    block_table: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    # q: (num_seqs, num_heads, D)   
    # k/v_pool: (num_blocks, block_size, num_kv_heads, D)   
    # block_table: (num_seqs, max_blocks)
    # seq_lens: (num_seqs,) includes new token

    num_seqs, num_heads, head_dim = q.shape
    block_size, num_kv_heads = k_pool.shape[1], k_pool.shape[2]
    n_rep = num_heads // num_kv_heads

    q = q.contiguous()
    out = torch.empty_like(q)

    grid = (num_seqs, num_kv_heads)
    paged_attention_kernel[grid](
        q, k_pool, v_pool, block_table, seq_lens, out,
        1.0 / math.sqrt(head_dim),
        q.stride(0), q.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        block_table.stride(0),
        n_rep,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        Q_ROWS=max(16, triton.next_power_of_2(n_rep)),
        TILE_T=32,
        num_warps=4,
        num_stages=2,
    )
    return out

@triton.jit
def paged_attention_kernel(  
    q_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, seq_lens_ptr, out_ptr,
    scale,
    stride_q_s, stride_q_h,
    stride_kb, stride_kt, stride_kh,
    stride_bt_s,
    n_rep,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_ROWS: tl.constexpr,
    TILE_T: tl.constexpr,
):
    seq = tl.program_id(0)
    kv_h = tl.program_id(1)

    # seq_len and block_table row
    seq_len = tl.load(seq_lens_ptr + seq)
    bt_row = block_table_ptr + seq * stride_bt_s

    # Q for this KV head's group of query heads -> (Q_ROWS, HEAD_DIM)
    offs_r = tl.arange(0, Q_ROWS)
    offs_d = tl.arange(0, HEAD_DIM)
    q_heads = kv_h * n_rep + offs_r
    q_mask = offs_r < n_rep
    q_ptrs = q_ptr + seq * stride_q_s + q_heads[:, None] * stride_q_h + offs_d[None, :]
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    # running softmax state
    m = tl.full((Q_ROWS,), float("-inf"), dtype=tl.float32)
    l = tl.zeros((Q_ROWS,), dtype=tl.float32)
    acc = tl.zeros((Q_ROWS, HEAD_DIM), dtype=tl.float32)

    # stream over the cached tokens
    for start in range(0, seq_len, TILE_T):
        offs_t = start + tl.arange(0, TILE_T)
        t_mask = offs_t < seq_len
        phys = tl.load(bt_row + offs_t // BLOCK_SIZE, mask=t_mask, other=0)

        kv_off = (phys[:, None].to(tl.int64) * stride_kb + 
                  (offs_t % BLOCK_SIZE)[:, None] * stride_kt + 
                  kv_h * stride_kh
                  + offs_d[None, :])
        k = tl.load(k_pool_ptr + kv_off, mask=t_mask[:, None], other=0.0)
        v = tl.load(v_pool_ptr + kv_off, mask=t_mask[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(k)) * scale                  # (Q_ROWS, TILE_T)
        scores = tl.where(t_mask[None, :], scores, float("-inf"))

        m_new = tl.maximum(m, tl.max(scores, 1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(scores - m_new[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    # normalize and store only the real query heads
    out = acc / l[:, None]
    out_ptrs = out_ptr + seq * stride_q_s + q_heads[:, None] * stride_q_h + offs_d[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_mask[:, None])