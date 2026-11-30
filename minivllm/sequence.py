import itertools

import torch


class Sequence:

    # threadsafe id counter
    next_id = itertools.count()

    def __init__(self, token_ids, max_new_tokens: int, temperature,
                 top_p: float, generator: torch.Generator, stream=False):

        self.seq_id = next(Sequence.next_id)
        self.prompt_length = len(token_ids)
        self.token_ids = token_ids
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.block_table = []
        self.generator = generator
        self.num_cached = 0
        self.finished = False

        self.stream = stream

    def add_to_table(self, allocated_blocks):
        for block in allocated_blocks:
            self.block_table.append(block)


class StreamEvent:
    def __init__(self, seq_id, new_token, finished):
        self.seq_id = seq_id
        self.new_token = new_token
        self.finished = finished
