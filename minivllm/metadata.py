from dataclasses import dataclass

import torch


@dataclass
class AttnMetadata:
    slot_mapping: torch.Tensor   # (T,) long, GPU, flat pool slot for each new token
    block_table: torch.Tensor    # (n_blocks,) long, GPU, sequence's blocks in order
    start: int                   # position of the first new token
    seq_len: int                # start + T

@dataclass
class ForwardMetadata:
    batch_metadata: list[AttnMetadata] # list of attention metadata per sequence in batch
    offsets: list[int] # offsets showing which position correspond to which sequence in batch
    positions: torch.Tensor # Position per token relative to its sequence (used in RoPE)
    last_idx: list[int] # every sequence last position in stacked sequence
    seq_len: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor




def build_attn_metadata(seq, T: int, block_size: int, device) -> AttnMetadata:
    # Called only after the engine has made sure seq.block_table has enough blocks for start + T tokens
    start = seq.num_cached
    seq_len = start + T

    slots = []
    for pos in range(start, seq_len):
        block = seq.block_table[pos // block_size]       # physical block for this position
        slots.append(block * block_size + pos % block_size)

    return AttnMetadata(
        slot_mapping=torch.tensor(slots, dtype=torch.long, device=device),
        block_table=torch.tensor(seq.block_table, dtype=torch.long, device=device),
        start=start,
        seq_len=seq_len,
    )
