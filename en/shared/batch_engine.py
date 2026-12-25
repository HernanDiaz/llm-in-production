"""Engines that serve several customers at once, with the same interface as Engine
(generate and stream), to put them behind the same server.

BatchedEngine groups the requests that are waiting and generates them together, in a
batch, with a generation loop written by hand: that shows what an inference server does
inside. A batch starts and ends as a whole: whatever arrives in the meantime waits for
the next one.

ContinuousEngine uses the continuous batching of transformers: at every generation step
new requests can come in and finished ones can leave, as in vLLM.
"""
import queue
import threading

import torch
from transformers import ContinuousBatchingConfig, DynamicCache, GenerationConfig

from engine import Engine


def end_of(net):
    """The tokens that mark the end of an answer."""
    end = net.generation_config.eos_token_id
    return set(end) if isinstance(end, list) else {end}


class Request:
    """What the engine needs from a request and the queue through which it returns its
    tokens, one by one; None marks the end."""

    def __init__(self, ids, max_tokens):
        self.ids, self.max_tokens = ids, max_tokens
        self.queue = queue.Queue()


class BatchEngine(Engine):
    """What the two have in common: receiving requests and returning the text as the
    tokens arrive. The subclasses decide how they are generated (_tokens)."""

    def _tokens(self, messages, tools, max_tokens):
        """The tokens of the answer as they come out (a generator)."""
        raise NotImplementedError

    def stream(self, messages, tools=None, max_tokens=300, temperature=0.0):
        """Chunks of text as they come out; at the end, (input tokens, output tokens).
        It always generates greedily, as the assistant asks."""
        n_input, output, text = 0, [], ""
        for n_input, token in self._tokens(messages, tools, max_tokens):
            output.append(token)
            new = self.tok.decode(output, skip_special_tokens=True)
            if new.endswith("\ufffd"):       # half a character: wait for the rest
                continue
            if len(new) > len(text):
                yield new[len(text):]
                text = new
        return n_input, len(output)

    def generate(self, messages, tools=None, max_tokens=300, temperature=0.0):
        n_input, output = 0, []
        for n_input, token in self._tokens(messages, tools, max_tokens):
            output.append(token)
        text = self.tok.decode(output, skip_special_tokens=True).strip()
        return text, n_input, len(output)

    def _ids(self, messages, tools):
        return self._input(messages, tools)["input_ids"][0].tolist()


class BatchedEngine(BatchEngine):
    """A worker thread takes all the requests that are waiting (up to “maximum”) and
    generates them together. Those that arrive meanwhile wait for the batch to end."""

    def __init__(self, name=None, maximum=16, bits=16):
        super().__init__(name, bits)
        self.maximum, self.pending = maximum, queue.Queue()
        self.end = end_of(self.net)
        threading.Thread(target=self._work, daemon=True).start()

    def _tokens(self, messages, tools, max_tokens):
        p = Request(self._ids(messages, tools), max_tokens)
        self.pending.put(p)
        while (token := p.queue.get()) is not None:
            yield len(p.ids), token

    def _work(self):
        while True:
            batch = [self.pending.get()]             # waits until there is one
            while len(batch) < self.maximum and not self.pending.empty():
                batch.append(self.pending.get())
            with torch.no_grad():
                self._generate_batch(batch)

    def _generate_batch(self, batch):
        """Greedy generation of a batch, step by step, with the key-value cache.
        The inputs are padded on the left so that they all end at the same point."""
        length = max(len(p.ids) for p in batch)
        padding = self.tok.pad_token_id or 0
        ids = torch.tensor([[padding] * (length - len(p.ids)) + p.ids for p in batch],
                           device=self.net.device)
        mask = torch.tensor([[0] * (length - len(p.ids)) + [1] * len(p.ids)
                             for p in batch], device=self.net.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        cache = DynamicCache()
        active = list(range(len(batch)))
        written = [0] * len(batch)
        while active:
            output = self.net(input_ids=ids, attention_mask=mask,
                              position_ids=positions, past_key_values=cache,
                              use_cache=True, logits_to_keep=1)  # only the last one
            following = output.logits[:, -1].argmax(-1)
            for i in list(active):
                token = int(following[i])
                if token in self.end:
                    batch[i].queue.put(None)
                    active.remove(i)
                    continue
                batch[i].queue.put(token)
                written[i] += 1
                if written[i] == batch[i].max_tokens:
                    batch[i].queue.put(None)
                    active.remove(i)
            # One more step for all, finished ones too: the batch moves together.
            ids = following[:, None]
            mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
            positions = positions[:, -1:] + 1


class ContinuousEngine(BatchEngine):
    """Continuous batching with the transformers manager: every request comes in as
    soon as there is room and leaves as soon as it ends, without waiting for others."""

    def __init__(self, name=None, memory=0.5, share_prefixes=False, bits=16):
        """memory: fraction of the GPU's free memory for the cache and calculations.
        share_prefixes: reuse the cache of repeated beginnings (seen in
        chapter 5). bits: 16, 8 or 4 (chapter 4)."""
        super().__init__(name, bits)
        self.end = end_of(self.net)
        generation = GenerationConfig(do_sample=False, max_new_tokens=300,
                                      eos_token_id=list(self.end),
                                      pad_token_id=self.tok.pad_token_id)
        batching = ContinuousBatchingConfig(max_memory_percent=memory,
                                            allow_block_sharing=share_prefixes)
        self.manager = self.net.init_continuous_batching(
            generation_config=generation, continuous_batching_config=batching)
        self.manager.start()

    def close(self):
        self.manager.stop(block=True)

    def _tokens(self, messages, tools, max_tokens):
        ids = self._ids(messages, tools)
        request = self.manager.add_request(ids, max_new_tokens=max_tokens,
                                           streaming=True)
        seen = 0
        for result in self.manager.request_id_iter(request):
            for token in result.generated_tokens[seen:]:
                if token not in self.end:
                    yield len(ids), token
            seen = len(result.generated_tokens)


class DispatchedEngine(ContinuousEngine):
    """ContinuousEngine with a dispatcher (chapter 7). In ContinuousEngine, every
    request looks for its results in the manager's common queue and puts back those of
    the others: with dozens of requests at once, they all go round the same queue, and
    the results of a request nobody is waiting for any more keep going round forever.
    Here a single thread collects all the results and hands each request its own;
    if the customer leaves, the request is canceled and its leftovers thrown away."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.queues, self.queues_lock, self.number = {}, threading.Lock(), 0
        threading.Thread(target=self._dispatch, daemon=True).start()

    def _dispatch(self):
        for result in self.manager:
            with self.queues_lock:
                destination = self.queues.get(result.request_id)
            if destination is not None:
                destination.put(result)

    def _tokens(self, messages, tools, max_tokens):
        ids = self._ids(messages, tools)
        results = queue.Queue()
        with self.queues_lock:
            self.number += 1
            identifier = f"r{self.number}"
            self.queues[identifier] = results
        self.manager.add_request(ids, request_id=identifier,
                                 max_new_tokens=max_tokens, streaming=True)
        seen, finished = 0, False
        try:
            while not finished:
                try:
                    result = results.get(timeout=1)
                except queue.Empty:
                    if not self.manager.is_running():
                        raise RuntimeError("The batching manager has stopped.")
                    continue
                for token in result.generated_tokens[seen:]:
                    if token not in self.end:
                        yield len(ids), token
                seen = len(result.generated_tokens)
                finished = result.is_finished()
        finally:
            with self.queues_lock:
                del self.queues[identifier]
            if not finished:
                self.manager.cancel_request(identifier)
