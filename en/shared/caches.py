"""Answer caches for the assistant (chapter 5).

A cache stores the answer to a message and returns it if another “equal” one arrives.
What changes from one cache to another is what counts as equal:
- ExactCache: the same text, ignoring capitals, accents and punctuation.
- SemanticCache: a text with a similar meaning, according to the searcher's
  embeddings (cosine similarity above a threshold).
- FactCache: similar in meaning and with the same facts: order numbers,
  references, amounts and proper names. Two nearly identical questions about
  different orders do not share an answer.
"""
import re
import threading

import numpy as np

from assistant import DONT_KNOW, Assistant, strip_accents


def normalize(message):
    """The message without capitals, accents, punctuation or extra spaces."""
    return " ".join(re.findall(r"\w+", strip_accents(message)))


def facts_in(message):
    """What tells a query from a similar one: codes (NC-10871, UR-5150), numbers and
    capitalized words that do not start the sentence (Denver, City), except “I”."""
    words = re.findall(r"[\w-]+", message)[1:]
    return frozenset(w.upper() for w in words if w != "I"
                     and (any(c.isdigit() for c in w) or w[0].isupper()))


class ExactCache:
    def __init__(self):
        self.stored, self.lock = {}, threading.Lock()

    def search(self, message):
        with self.lock:
            return self.stored.get(normalize(message))

    def save(self, message, answer):
        with self.lock:
            self.stored[normalize(message)] = (message, answer)


class SemanticCache:
    """threshold: minimum similarity (0 to 1) to accept a stored answer."""

    def __init__(self, embeddings, threshold=0.95):
        self.embeddings, self.threshold = embeddings, threshold
        self.vectors, self.stored = [], []
        self.lock = threading.Lock()

    def _vector(self, message):
        vectors = self.embeddings.encode(["query: " + message],
                                         normalize_embeddings=True)
        return vectors[0]

    def _similar(self, message):
        """The stored ones by similarity, most similar first, with their similarity."""
        if not self.vectors:
            return []
        similarities = np.array(self.vectors) @ self._vector(message)
        order = np.argsort(-similarities)
        return [(similarities[i], self.stored[i]) for i in order
                if similarities[i] >= self.threshold]

    def search(self, message):
        with self.lock:
            similar = self._similar(message)
        return similar[0][1] if similar else None

    def save(self, message, answer):
        v = self._vector(message)
        with self.lock:
            self.vectors.append(v)
            self.stored.append((message, answer))


class FactCache(SemanticCache):
    """Like the semantic one, but a stored answer is valid only with the same facts."""

    def search(self, message):
        facts = facts_in(message)
        with self.lock:
            for _, (stored, answer) in self._similar(message):
                if facts_in(stored) == facts:
                    return stored, answer
        return None


class CachedAssistant(Assistant):
    """The assistant with a cache in front. If the cache has the answer, it delivers it
    without calling the model; if not, it answers as usual and stores it. Rejected
    answers and those that say it does not know are not stored."""

    cache = None          # set in the subclass or from outside

    def respond(self, message):
        found = self.cache.search(message) if self.cache else None
        if found:
            stored, answer = found
            self.calls = []
            self._deliver(answer)
            return answer, {"path": "cache", "incoming_message": message,
                            "from_cache": stored, "calls": []}
        answer, log = super().respond(message)
        if (self.cache and log.get("path") in ("documents", "tools")
                and not log.get("block") and answer != DONT_KNOW):
            self.cache.save(message, answer)
        return answer, log
