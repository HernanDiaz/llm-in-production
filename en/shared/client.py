"""The client: talks to any service compatible with the OpenAI API (our own
server, vLLM, Groq...) and measures every request.

Every reply comes with its measurement: time to the first token (what the customer
waits before seeing anything), total time and tokens. They are the figures of this book.
"""
import json
import time
from dataclasses import dataclass, field

import httpx

LOCAL = "http://127.0.0.1:8000/v1"
GROQ = "https://api.groq.com/openai/v1"


@dataclass
class Measurement:
    """What a request has cost."""
    first_token: float = 0.0    # seconds to the first chunk of text
    total: float = 0.0          # seconds to the end
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""
    wait: float = 0.0           # seconds waiting because of the platform's limit

    @property
    def tokens_per_second(self):
        writing = self.total - self.first_token
        return self.output_tokens / writing if writing > 0 else 0.0


@dataclass
class Reply:
    text: str
    calls: list = field(default_factory=list)   # [{"name", "arguments"}]
    measurement: Measurement = field(default_factory=Measurement)


class Client:
    """A service and a model. With key=None no key header is sent (our own
    server does not ask for one). “extra” holds options of the service that are
    added to every request; for example, {"reasoning_effort": "none"} so that a
    reasoning model answers directly. A reasoning model spends tokens before
    writing the answer: min_tokens leaves it room even if the application
    asks, for example, for 3 tokens for a classification."""

    def __init__(self, url=LOCAL, model="local", key=None, timeout=300, extra=None,
                 min_tokens=0):
        self.url, self.model, self.key = url.rstrip("/"), model, key
        self.extra, self.min_tokens = extra or {}, min_tokens
        self.http = httpx.Client(timeout=timeout)

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def _body(self, messages, tools, max_tokens, temperature, stream):
        body = {"model": self.model, "messages": messages,
                "max_tokens": max(max_tokens, self.min_tokens),
                "temperature": temperature, **self.extra}
        if tools:
            body["tools"] = tools
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        return body

    @staticmethod
    def _wait(r, attempt, measurement):
        """On a 429 (limit of requests or tokens per minute), waits for what the
        platform says in “retry-after” and returns True to retry. If the wait
        is long (the day's quota) or it has retried many times, it gives up."""
        if r.status_code != 429 or attempt >= 8:
            return False
        seconds = float(r.headers.get("retry-after", 10))
        if seconds > 120:
            return False
        measurement.wait += seconds
        time.sleep(seconds)
        return True

    def chat(self, messages, tools=None, max_tokens=300, temperature=0.0,
             timeout=None):
        """The whole reply. The first token arrives together with all the rest.
        “timeout” changes the client's timeout for this request only."""
        start, measurement = time.perf_counter(), Measurement()
        for attempt in range(9):
            r = self.http.post(f"{self.url}/chat/completions",
                               headers=self._headers(),
                               json=self._body(messages, tools, max_tokens,
                                               temperature, False),
                               timeout=timeout or httpx.USE_CLIENT_DEFAULT)
            if not self._wait(r, attempt, measurement):
                break
        total = time.perf_counter() - start
        if r.status_code != 200:
            measurement.first_token = measurement.total = total
            measurement.error = str(r.status_code)
            return Reply("", measurement=measurement)
        data = r.json()
        message = data["choices"][0]["message"]
        calls = []
        for c in message.get("tool_calls") or []:
            try:
                arguments = json.loads(c["function"]["arguments"] or "{}")
            except ValueError:
                arguments = {}
            calls.append({"name": c["function"]["name"], "arguments": arguments})
        usage = data.get("usage") or {}
        measurement.first_token = measurement.total = total
        measurement.input_tokens = usage.get("prompt_tokens", 0)
        measurement.output_tokens = usage.get("completion_tokens", 0)
        return Reply(message.get("content") or "", calls, measurement)

    def stream(self, messages, max_tokens=300, temperature=0.0, on_chunk=None):
        """Reply in streaming. on_chunk(chunk), if given, is called with every
        chunk as it arrives (to show it to the customer)."""
        start = time.perf_counter()
        measurement, text = Measurement(), ""
        for attempt in range(9):
            with self.http.stream("POST", f"{self.url}/chat/completions",
                                  headers=self._headers(),
                                  json=self._body(messages, None, max_tokens,
                                                  temperature, True)) as r:
                if self._wait(r, attempt, measurement):
                    continue
                text = self._read_stream(r, start, measurement, on_chunk)
                break
        measurement.total = time.perf_counter() - start
        return Reply(text.strip(), measurement=measurement)

    @staticmethod
    def _read_stream(r, start, measurement, on_chunk):
        """Reads the “data: {...}” events and returns the full text."""
        if r.status_code != 200:
            measurement.error = str(r.status_code)
            return ""
        text = ""
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            # Groq sends the tokens used inside “x_groq”.
            usage = event.get("usage") or (event.get("x_groq") or {}).get("usage")
            if usage:
                measurement.input_tokens = usage.get("prompt_tokens", 0)
                measurement.output_tokens = usage.get("completion_tokens", 0)
            for choice in event.get("choices") or []:
                chunk = (choice.get("delta") or {}).get("content")
                if chunk:
                    if not text:
                        measurement.first_token = time.perf_counter() - start
                    text += chunk
                    if on_chunk:
                        on_chunk(chunk)
        return text
