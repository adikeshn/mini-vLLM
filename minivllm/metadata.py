from dataclasses import dataclass

import torch


@dataclass
class AttnMetadata:
    start: int                   # position of the first new token
    seq_len: int                 # start + T

@dataclass
class ForwardMetadata:
    batch_metadata: list[AttnMetadata] # list of attention metadata per sequence in batch
    offsets: list[int] # offsets showing which position correspond to which sequence in batch
    positions: torch.Tensor # Position per token relative to its sequence (used in RoPE)
    last_idx: list[int] # every sequence last position in stacked sequence
    seq_len: torch.Tensor        # (num_seqs,) int32, GPU
    block_table: torch.Tensor    # (num_seqs, max_blocks) long, GPU, padded with -1
    slot_mapping: torch.Tensor   # (total new tokens,) long, GPU, flat pool slot for each new token


def build_forward_metadata(seqs, block_size: int, device) -> ForwardMetadata:
    # Called only after the engine has made sure every seq.block_table has enough blocks for its new tokens
    batch_metadata, offsets, last_idx = [], [0], []
    positions, slots, seq_lens, block_rows = [], [], [], []
    max_blocks = max((len(seq.block_table) for seq in seqs), default=0)

    for seq in seqs:
        start = seq.num_cached
        seq_len = len(seq.token_ids)

        batch_metadata.append(AttnMetadata(start=start, seq_len=seq_len))
        positions.extend(range(start, seq_len))
        slots.extend(seq.block_table[pos // block_size] * block_size + pos % block_size
                     for pos in range(start, seq_len))
        seq_lens.append(seq_len)
        block_rows.append(seq.block_table + [-1] * (max_blocks - len(seq.block_table)))

        offsets.append(offsets[-1] + seq_len - start)
        last_idx.append(offsets[-1] - 1)

    return ForwardMetadata(
        batch_metadata=batch_metadata,
        offsets=offsets,
        positions=torch.tensor(positions, dtype=torch.long, device=device),
        last_idx=last_idx,
        seq_len=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        block_table=torch.tensor(block_rows, dtype=torch.long, device=device),
        slot_mapping=torch.tensor(slots, dtype=torch.long, device=device),
    )
