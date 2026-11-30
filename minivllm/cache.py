import random
from collections import deque

import torch


class OutOfBlockError(Exception):
    pass

class PagedKVPool:
    def __init__(self, cfg, device, dtype,
                 num_blocks: int = 20, block_size: int = 16):

        shape = (cfg.num_hidden_layers, num_blocks,
                 block_size, cfg.num_key_value_heads, cfg.head_dim)
        self.num_blocks = num_blocks
        self.block_size = block_size

        self.k_pool = torch.zeros(shape, device=device, dtype=dtype)
        self.v_pool = torch.zeros(shape, device=device, dtype=dtype)

class BlockManager:
    def __init__(self, num_blocks):

        self.num_blocks = num_blocks
        self.free_blocks = num_blocks

        # Create block queue for fetching and freeing blocks
        ids = list(range(num_blocks))
        random.shuffle(ids)
        self.block_queue = deque(ids)

    def allocate(self, num_allocated_blocks):
        block_ids = []

        if self.free_blocks < num_allocated_blocks:
            raise OutOfBlockError("Out of Blocks")

        for i in range(num_allocated_blocks):
            block_ids.append(self.block_queue.pop())

        self.free_blocks -= num_allocated_blocks
        return block_ids

    def num_free(self):
        return self.free_blocks

    def free(self, blocks_ids):

        for id in blocks_ids:
            self.block_queue.appendleft(id)
            self.free_blocks += 1
