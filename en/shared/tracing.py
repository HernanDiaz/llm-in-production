"""Traces (chapter 8): what happened inside every query, step by step.

It follows the OpenTelemetry model. Each query is a trace, made of spans:
one for the whole query and, inside it, one for each search, each call to the
model and each tool. Every span has a name, a start, an end, a status
and some attributes (whatever matters about that step), and knows its parent span. The
spans are stored in a SQLite table, which the metrics and the alerts come from.
"""
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager

from assistant import DONT_KNOW, REFUSAL, Assistant


class Storage:
    """The spans, in a SQLite table."""

    def __init__(self, file=":memory:"):
        self.db = sqlite3.connect(file, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS spans (trace TEXT, span TEXT, "
                        "parent TEXT, name TEXT, start_time REAL, "
                        "end_time REAL, status TEXT, attributes TEXT)")

    def save(self, s):
        with self.lock:
            self.db.execute("INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (s["trace"], s["span"], s["parent"], s["name"],
                             s["start_time"], s["end_time"], s["status"],
                             json.dumps(s["attributes"], ensure_ascii=False)))
            self.db.commit()

    def read(self, sql, *parameters):
        with self.lock:
            return self.db.execute(sql, parameters).fetchall()


class Tracer:
    """Opens spans with “with tracer.span(name) as attributes:”. The span that
    is opened inside another one, in the same thread, is its child."""

    def __init__(self, storage):
        self.storage, self.local = storage, threading.local()

    @contextmanager
    def span(self, name, **attributes):
        parent = getattr(self.local, "current", None)
        s = {"trace": parent["trace"] if parent else uuid.uuid4().hex,
             "span": uuid.uuid4().hex[:16], "parent": parent and parent["span"],
             "name": name, "start_time": time.time(), "status": "ok",
             "attributes": dict(attributes)}
        self.local.current = s
        try:
            yield s["attributes"]
        except Exception as e:
            s["status"], s["attributes"]["exception"] = "error", repr(e)[:200]
            raise
        finally:
            s["end_time"] = time.time()
            self.local.current = parent
            self.storage.save(s)


class TracedSearcher:
    """The searcher, with one span per search: how many documents, how many empty."""

    def __init__(self, searcher, tracer):
        self.searcher, self.tracer = searcher, tracer

    def search(self, query, *args, **kwargs):
        with self.tracer.span("search") as attributes:
            documents = self.searcher.search(query, *args, **kwargs)
            attributes["documents"] = len(documents)
            attributes["empty"] = sum(not d.strip() for d in documents)
            return documents


class TracedStore:
    """The store's tools, with one span per use and its error, if there is one."""

    def __init__(self, store, tracer):
        self.store, self.tracer = store, tracer

    def use(self, name, arguments):
        with self.tracer.span("tool." + name,
                              arguments=arguments) as attributes:
            result = self.store.use(name, arguments)
            if "error" in result:
                attributes["error"] = result["error"]
            return result


class TracedAssistant(Assistant):
    """The assistant with traces: one span per query and one for each call to the
    model, search and tool. Without touching a line of the assistant."""

    tracer = None            # set in the subclass or from outside

    def __init__(self, client, searcher, store=None, **kwargs):
        super().__init__(client, TracedSearcher(searcher, self.tracer), **kwargs)
        self.store = TracedStore(self.store if store is None else store,
                                 self.tracer)

    def respond(self, message):
        with self.tracer.span("query", message=message) as attributes:
            answer, log = super().respond(message)
            attributes.update(path=log.get("path"),
                              block=log.get("block"),
                              dont_know=answer.startswith(DONT_KNOW[:25]),
                              refusal=answer == REFUSAL,
                              answer=answer[:300])
            return answer, log

    def _model(self, step, messages, tools=None, max_tokens=200, final=False):
        with self.tracer.span("model." + step) as attributes:
            r = super()._model(step, messages, tools, max_tokens, final)
            attributes.update(input_tokens=r.measurement.input_tokens,
                              output_tokens=r.measurement.output_tokens,
                              first_token=round(r.measurement.first_token, 3),
                              error=r.measurement.error, text=r.text[:100],
                              tools=[c["name"] for c in r.calls])
            return r
