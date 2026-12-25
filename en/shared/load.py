"""Load tests: many customers at once against the assistant, and the figures that
matter in production.

Each simulated customer arrives at their moment (following an arrival schedule), makes
their query in their own thread and notes down: when they saw the first text, when it
ended and whether the answer was right.
"""
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from assistant import Assistant, check


def poisson_arrivals(n, per_minute, seed=0):
    """Arrival instants (seconds from the start) of n customers who arrive at
    random, with an average of per_minute customers a minute: the gaps between one and
    the next follow an exponential distribution, as in a real store."""
    rng = random.Random(seed)
    t, instants = 0.0, []
    for _ in range(n):
        instants.append(t)
        t += rng.expovariate(per_minute / 60)
    return instants


class SharedSearcher:
    """The searcher uses the GPU. Each thread that uses it reserves its own memory there
    (tens of MB), so a single thread does all the searches, one at a time."""

    def __init__(self, searcher):
        self.searcher, self.thread = searcher, ThreadPoolExecutor(max_workers=1)

    def search(self, *args, **kwargs):
        return self.thread.submit(self.searcher.search, *args, **kwargs).result()


def serve(client, searcher, case, stream=True, cls=Assistant):
    """A query from start to finish, measured from the customer's arrival. “cls”
    makes it possible to try variants of the assistant."""
    mark = {"first_text": None}
    start = time.perf_counter()

    def on_chunk(_chunk):
        if mark["first_text"] is None:
            mark["first_text"] = time.perf_counter() - start

    assistant = cls(client, searcher, stream=stream, on_chunk=on_chunk)
    try:
        answer, log = assistant.respond(case["query"])
        error = next((c["error"] for c in log["calls"] if c["error"]), "")
    except Exception as e:   # a service failure must not stop the test
        answer, log, error = "", {"calls": []}, repr(e)[:200]
    total = time.perf_counter() - start
    return {"query": case["query"], "group": case["group"],
            "answer": answer, "path": log.get("path",
                                              log.get("block")),
            "first_text": mark["first_text"] if mark["first_text"] else total,
            "total": total, "error": error,
            "correct": (not error) and check(case, answer, log),
            "calls": log["calls"]}


def load_test(client, searcher, cases, instants, stream=True, threads=64,
              cls=Assistant):
    """Launches each case at its instant and waits for all of them to end. Returns one
    row per query, with its arrival."""
    searcher = SharedSearcher(searcher)
    results = [None] * len(cases)
    start = time.perf_counter()

    def launch(i):
        wait = instants[i] - (time.perf_counter() - start)
        if wait > 0:
            time.sleep(wait)
        row = serve(client, searcher, cases[i], stream, cls)
        results[i] = {"arrival": instants[i], **row}

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(launch, range(len(cases))))
    return results


def percentile(values, p):
    return float(np.percentile(values, p)) if len(values) else float("nan")


def summary(rows, duration=None):
    """The figures of an experiment: latencies (p50 and p95), errors, right answers and
    queries served per minute."""
    first = [r["first_text"] for r in rows if not r["error"]]
    total = [r["total"] for r in rows if not r["error"]]
    duration = duration or max(r["arrival"] + r["total"] for r in rows)
    return {"queries": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "errors": sum(bool(r["error"]) for r in rows),
            "first_text_p50": round(percentile(first, 50), 2),
            "first_text_p95": round(percentile(first, 95), 2),
            "total_p50": round(percentile(total, 50), 2),
            "total_p95": round(percentile(total, 95), 2),
            "per_minute": round(len(rows) / duration * 60, 2)}
