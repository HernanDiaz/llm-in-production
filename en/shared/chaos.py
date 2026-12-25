"""Failures injected on purpose (chapter 11).

ChaoticEngine wraps an engine and, in some requests, hangs, fails for lack of
memory or returns a cut-off output. ChaoticStore is the store with the stock
system down during a stretch of time.

The failures are not random on each run: they depend on the content of the request and
on how many times it has already been made. That way two versions of the assistant that
make the same requests meet the same failures, and a retry may have better luck.
"""
import hashlib
import json
import random
import threading
import time
from collections import Counter

import assistant as a

HANG = 60             # seconds that a hung request takes


class OutOfMemory(RuntimeError):
    """What torch.cuda.OutOfMemoryError would raise: the server answers with a 500."""


class Luck:
    """A number between 0 and 1 for each request, the same on every run: it depends
    on the content and on how many times it has been seen."""

    def __init__(self, seed=0):
        self.seed, self.seen, self.lock = seed, Counter(), threading.Lock()

    def __call__(self, *content):
        key = json.dumps(content, ensure_ascii=False, sort_keys=True)
        with self.lock:
            time_seen = self.seen[key]
            self.seen[key] += 1
        digest = hashlib.sha256(f"{self.seed}|{time_seen}|{key}".encode()).hexdigest()
        return random.Random(digest).random()


class ChaoticEngine:
    """An engine that sometimes fails. The proportions are per request."""

    def __init__(self, engine, hang=0.08, memory=0.05, cut=0.05, seed=0):
        self.engine, self.seed = engine, seed
        self.reset(hang, memory, cut)

    def reset(self, hang=0.08, memory=0.05, cut=0.05):
        """Starts again, so that another version meets the same failures."""
        self.hang, self.memory, self.cut = hang, memory, cut
        self.luck, self.failures = Luck(self.seed), Counter()

    def __getattr__(self, name):          # the rest (name, close...) is the engine's
        return getattr(self.engine, name)

    def generate(self, messages, tools=None, max_tokens=300, temperature=0.0):
        x = self.luck(messages, tools, max_tokens)
        if x < self.hang:
            self.failures["hung"] += 1
            time.sleep(HANG)
        elif x < self.hang + self.memory:
            self.failures["out of memory"] += 1
            raise OutOfMemory("CUDA out of memory (injected)")
        text, n_input, n_output = self.engine.generate(messages, tools,
                                                       max_tokens, temperature)
        if x > 1 - self.cut:
            self.failures["cut off"] += 1
            text = text[:len(text) // 2]
            n_output //= 2
        return text, n_input, n_output


class ChaoticStore(a.Store):
    """The stock system stops responding between seconds since and until, counted
    from reset(): each call waits WAIT seconds and fails."""
    WAIT = 5

    def __init__(self, since=180, until=480):
        super().__init__()
        self.since, self.until = since, until
        self.reset()

    def reset(self, down=True):
        self.start, self.down, self.failures = time.monotonic(), down, 0

    def stock(self, product, size=None):
        now = time.monotonic() - self.start
        if self.down and self.since <= now < self.until:
            self.failures += 1
            time.sleep(self.WAIT)
            raise TimeoutError("the stock system is not responding")
        return super().stock(product, size)
