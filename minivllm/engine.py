import math
import queue
import threading
from collections import deque
from torch.nn.utils.rnn import pad_sequence

import torch

from .cache import BlockManager, OutOfBlockError, PagedKVPool
from .config import Config
from .metadata import ForwardMetadata, build_attn_metadata
from .sequence import Sequence, StreamEvent


class RequestTooLongError(ValueError):
    #prompt + max_new_tokens exceeds the usable KV pool, or the prompt exceeds max_len.
    pass


class Engine:
    def __init__(self, cfg: Config, tokenizer, model, num_blocks,
                 max_len=2048, decode_reserved=0.07, eos_id=151643):

        self.model = model
        p = next(model.parameters())
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.eos_id = eos_id
        self.device = p.device
        self.dtype = p.dtype
        self.decode_reserved = decode_reserved
        self.pool = PagedKVPool(self.cfg, self.device, self.dtype, num_blocks=num_blocks)
        self.manager = BlockManager(self.pool.num_blocks)
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        self.stop_flag = threading.Event()
        self.stop_flag.set()
        self.waiting = deque()
        self.max_len = max_len
        self.running = []

    #returns true on successful start
    def start(self):
        if self.stop_flag.is_set():
            self.stop_flag.clear()
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            return True
        return False

    #returns True once loop fully finishes
    def stop(self):
        if not self.stop_flag.is_set():
            self.stop_flag.set()
            self.thread.join()
            return True
        return False


    def _loop(self):
        try:
            with torch.inference_mode():
                while not self.stop_flag.is_set():

                    while not self.inbox.empty():                 # take in new requests
                        self.waiting.appendleft(self.inbox.get())

                    if not (self.waiting or self.running):
                        try:                                      # idle step to prevent busy-waiting
                            self.waiting.appendleft(self.inbox.get(timeout=0.1))
                        except queue.Empty:
                            continue

                    for seq in self.step():
                        self.outbox.put(seq)
        except Exception as e:
            self.outbox.put(e)
        finally:
            self.outbox.put(None)
            self.stop_flag.set()



    def run_batch(self, seq_list):

        token_list = []
        metadata_list = []
        last_idx = []
        offset = []
        relative_positions = []

        # array storing the sequences with enough blocks, this is here to fix
        # deadlocks caused by an OutOfBlock error caused during decode
        still_running = []

        running_start = 0

        for index, seq in enumerate(seq_list):

            needed = math.ceil((seq.num_cached + 1) / self.pool.block_size)
            preempted = False

            while len(seq.block_table) < needed:
                try:
                    seq.add_to_table(self.manager.allocate(1))
                except OutOfBlockError as e:
                    # Error that checks for preemption during decode

                    self.manager.free(seq.block_table)
                    seq.num_cached = 0
                    seq.block_table.clear()
                    self.waiting.append(seq)
                    preempted = True
                    break

            if preempted:
                continue

            still_running.append(seq)
            next_ids = seq.token_ids[seq.num_cached:]
            token_length = len(next_ids)
            token_list += next_ids
            last_idx.append(len(token_list) - 1)
            relative_positions.extend(list(range(seq.num_cached, seq.num_cached + len(next_ids))))

            metadata_list.append(build_attn_metadata(seq, token_length, self.pool.block_size, self.device))

            offset.append(running_start)
            running_start += token_length

        offset.append(running_start)

        #place token sequences in the batch one after another
        positions = torch.tensor(relative_positions, dtype=torch.long, device=self.device)

        stacked_tokens = torch.tensor(token_list, dtype=torch.long, device=self.device)
        stacked_tokens = stacked_tokens.unsqueeze(0)


        metadata = ForwardMetadata(
            batch_metadata = metadata_list,
            offsets=offset,
            last_idx=last_idx,
            positions=positions,
            slot_mapping = torch.cat([m.slot_mapping for m in metadata_list]),             # all new tokens, packed order
            seq_len = torch.tensor([m.seq_len for m in metadata_list], dtype=torch.int32, device=self.device),
            block_table = pad_sequence([m.block_table for m in metadata_list],
                                            batch_first=True, padding_value=-1).to(torch.int32)
            )

        logits = self.model(stacked_tokens, metadata, self.pool, last_only=True)
        return logits, offset, still_running


    def update_engine_state(self, seq_list, logits, offset):
        returned, running = [], []
        for index, seq in enumerate(seq_list):

            off_s, off_e = offset[index], offset[index + 1]
            next_id = self.sample(seq.generator, logits[:, index:index+1, :], seq.temperature, seq.top_p).item()
            seq.num_cached += off_e - off_s
            seq.token_ids.append(next_id)

            if next_id == self.eos_id or len(seq.token_ids) - seq.prompt_length >= seq.max_new_tokens or len(seq.token_ids) >= self.max_len:

                self.manager.free(seq.block_table)
                seq.block_table.clear()
                seq.finished = True

                if not seq.stream:
                    returned.append(seq)

            # stream each new token if stream indicator is true
            if seq.stream:
                returned.append(StreamEvent(seq.seq_id, next_id, seq.finished))

            if not seq.finished:
                running.append(seq)

        return returned, running


    def step(self):

        admitted = self.scheduler()

        if len(admitted) > 0:

            logits, offset, still_running = self.run_batch(admitted)
            admitted = still_running
            returned, running = self.update_engine_state(admitted, logits, offset)
            self.running.extend(running)

            return returned

        elif len(self.running) > 0:

            logits, offset, still_running = self.run_batch(self.running)
            self.running = still_running
            returned, running = self.update_engine_state(self.running, logits, offset)
            self.running = running

            return returned

        return []

    def sample(self, generator, logits, temperature=0.0, top_p=1.0):
        logits = logits[:, -1].float()
        if temperature == 0:
            return logits.argmax(-1, keepdim=True)

        probs = torch.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sorted_p, idx = probs.sort(dim=-1, descending=True)
            cum = sorted_p.cumsum(-1)
            sorted_p[cum - sorted_p > top_p] = 0.0

            probs = torch.zeros_like(probs).scatter(-1, idx, sorted_p)

        return torch.multinomial(probs, 1, generator=generator)

    def make_sequence(self, prompt, temperature=0.0, top_p=1.0, max_new_tokens=200, seed=None, stream=False):

        # convert prompt string into token ids (a plain list; the step packs them into a GPU tensor later)
        ids = self.tokenizer(prompt).input_ids
        need = math.ceil(len(ids) / self.pool.block_size)

        if (need + math.ceil(max_new_tokens / self.pool.block_size) >= self.manager.num_blocks - math.ceil(self.manager.num_blocks * self.decode_reserved)
          or len(ids) >= self.max_len):

            raise RequestTooLongError("prompt too large")

        generator = torch.Generator(device=self.device)

        if seed is not None:
            generator.manual_seed(seed)
        else:
            generator.seed()

        #create sequence
        return Sequence(ids, max_new_tokens, temperature, top_p, generator, stream)


    # helper function in case we want to add a sequence directly to waiting queue without being in inbox (only for tests directly calling step to prevent race conditions)
    def add_request_to_waiting(self, prompt, temperature=0.0, top_p=1.0, max_new_tokens=200, seed=None, stream=False):

        #create sequence
        sequence = self.make_sequence(prompt, temperature, top_p, max_new_tokens, seed, stream)

        self.waiting.appendleft(sequence)

    # public, thread-safe entry point
    def submit(self, prompt, temperature=0.0, top_p=1.0, max_new_tokens=200, seed=None, stream=False):

        sequence = self.make_sequence(prompt, temperature, top_p, max_new_tokens, seed, stream)

        self.inbox.put(sequence)

        return sequence.seq_id

    def scheduler(self):

        prefill = []

        while self.waiting:

            seq = self.waiting[-1]
            need = math.ceil(len(seq.token_ids) / self.pool.block_size)

            #ensures at least 7% of KV Pool blocks saved for decode
            if need > self.manager.num_free() or self.manager.num_free() - need <= math.ceil(self.manager.num_blocks * self.decode_reserved):
                break

            seq.add_to_table(self.manager.allocate(need))
            prefill.append(self.waiting.pop())

        return prefill
