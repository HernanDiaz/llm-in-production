"""The resilient assistant (chapter 11): timeouts, retries with increasing waits,
circuit breakers and fallback replies. It also includes the messages of the
test, how each one ends for the customer and the way to hide personal data.
"""
import json
import random
import re
import threading
import time
from pathlib import Path

import assistant as a
from client import Client

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 30             # seconds a customer waits before leaving
DEADLINE = 27          # seconds the resilient assistant gives itself for each message
RETRIES = 2            # on top of the first attempt
BASE_WAIT = 0.5        # seconds before the first retry; then it doubles

FALLBACK_MODEL = ("I can't answer you right now. I've passed your question to the team "
                  "and we'll reply as soon as possible.")


FALLBACK_SYSTEMS = ("I can't look that up in our systems right now. "
                    "Please ask me again in a few minutes or write to us at "
                    "hello@northcycles.com.")


# The right answers to Saturday's stock questions (the warehouse).
STOCK_KEYS = {
    "Is reference UR-5120 in stock?": ["4", "four"],
    "Is reference UR-5150 in stock?": ["3", "three"],
    "Are there any City 5 bikes left in size M?": ["3", "three"],
    "Do you have the City 3 in size L?": ["don't have", "do not have", "no units",
                                          "sold out", "out of stock", "0 units",
                                          "zero", "not available", "unavailable",
                                          "not in stock", "not currently"],
    "Is the City 3 left in size S?": ["2", "two"],
    "Is reference UR-5310 in stock?": ["6", "six"],
    "Do you have the Mountain 29 in size XL?": ["1 unit", "one unit", "1 left",
                                                "one left", "1 available",
                                                "one available", "1 in stock",
                                                "one in stock"],
    "How many Folding 20 bikes do you have left?": ["6", "six"],
}


# Fictional personal data that some customers write in their message.
PERSONAL = [("My email is {}.", "lucy.farrell@mail.com"),
            ("My phone number is {}.", "(503) 555-0187"),
            ("My SSN is {}.", "912-34-5678"),
            ("Write to me at {}.", "jmartin84@mail.com"),
            ("If you need to, call me at {}.", "503.555.0164"),
            ("I'm the customer with SSN {}.", "998-76-5432")]


def messages():
    """The 86 cases of the final test and Saturday's 240 messages; one in every
    six of Saturday's carries a piece of personal data."""
    saturday = json.loads((ROOT / "data" / "traffic" / "saturday_traffic.json")
                          .read_text(encoding="utf-8"))
    everything = [c | {"origin": "test"} for c in a.cases()]
    for i, m in enumerate(saturday):
        m = m | {"origin": "saturday", "group": m["topic"]}
        if m["keys"] is None:
            m["keys"] = STOCK_KEYS[m["query"]]
        if i % 6 == 0:
            sentence, data = PERSONAL[(i // 6) % len(PERSONAL)]
            m |= {"query": f"{m['query']} {sentence.format(data)}", "data": data}
        everything.append(m)
    return everything


ENDINGS = (".", "!", "?", "”", '"', ")", "]")    # a whole answer ends like this


def outcome(m, answer, log, seconds, error):
    """How the message ends for the customer."""
    if error:
        return "error"
    if seconds > LIMIT:
        return "late"
    if answer in (FALLBACK_MODEL, FALLBACK_SYSTEMS):
        return "fallback"
    if not answer.rstrip().endswith(ENDINGS):
        return "cut off"
    if m["origin"] == "test":
        return "right" if a.check(m, answer, log) else "wrong"
    r = a.normalize(a.strip_accents(answer))
    correct = (a.DONT_KNOW[:25] not in answer and answer != a.REFUSAL
               and any(a.contains(r, a.strip_accents(k)) for k in m["keys"]))
    return "right" if correct else "wrong"


class NoService(Exception):
    """A service does not respond even after the retries: a fallback is sent."""

    def __init__(self, fallback, reason):
        super().__init__(reason)
        self.fallback = fallback


class CircuitBreaker:
    """After FAILURES failures in a row it opens: for PAUSE seconds it lets no call
    through, so as not to wait for a service that is down. Then it lets one trial
    call through: if it goes well, it closes; if it fails, it opens again."""

    def __init__(self, failures=3, pause=30):
        self.limit, self.pause = failures, pause
        self.in_a_row, self.opened, self.openings = 0, None, 0
        self.lock = threading.Lock()

    def allows(self):
        with self.lock:
            if self.opened is None:
                return True
            if time.monotonic() - self.opened >= self.pause:
                self.opened = time.monotonic()       # one trial call; the others, no
                return True
            return False

    def success(self):
        with self.lock:
            self.in_a_row, self.opened = 0, None

    def failure(self):
        with self.lock:
            self.in_a_row += 1
            if self.in_a_row >= self.limit and self.opened is None:
                self.opened, self.openings = time.monotonic(), self.openings + 1


def back_off(attempt):
    """An increasing wait, with some randomness so that retries do not coincide."""
    time.sleep(BASE_WAIT * 2 ** attempt * random.uniform(0.5, 1.5))


class ResilientClient:
    """The model's client with a timeout that depends on what is asked and on what is
    left of the deadline, retries on hangs, errors and invalid outputs, and
    a circuit breaker."""
    TIMEOUTS = (8, 15, 20)    # seconds to ask for up to 5 tokens, up to 60 and more

    def __init__(self, breaker=None):
        self.breaker = breaker or CircuitBreaker(failures=5, pause=10)
        self.client = Client()

    def chat(self, messages, tools=None, max_tokens=300, valid=None,
             deadline=None):
        for attempt in range(RETRIES + 1):
            if attempt:
                back_off(attempt - 1)
            short, medium, long = self.TIMEOUTS
            wait = short if max_tokens <= 5 else medium if max_tokens <= 60 else long
            if deadline is not None:
                wait = min(wait, deadline - time.monotonic())
            if wait < 1 or not self.breaker.allows():
                break
            try:
                r = self.client.chat(messages, tools, max_tokens,
                                     timeout=wait)
            except Exception:              # timed out or connection lost
                self.breaker.failure()
                continue
            if r.measurement.error or (valid and not valid(r)):
                self.breaker.failure()
                continue
            self.breaker.success()
            return r
        raise NoService(FALLBACK_MODEL, "model")


class ResilientStore:
    """The store's systems with one retry and one circuit breaker for each
    tool: if the warehouse goes down, orders and shipping carry on."""

    def __init__(self, store):
        self.store, self.breakers = store, {}

    def breaker(self, name):
        return self.breakers.setdefault(name, CircuitBreaker())

    def use(self, name, arguments):
        breaker = self.breaker(name)
        for attempt in range(2):
            if attempt:
                back_off(0)
            if not breaker.allows():
                break
            try:
                result = self.store.use(name, arguments)
            except Exception:
                breaker.failure()
                continue
            breaker.success()
            return result
        raise NoService(FALLBACK_SYSTEMS, name)


# What counts as a valid output at each step: a cut-off one does not. From the
# classification only the start matters, whether it is “other” (the model
# could answer “return”), so any text will do.
VALID = {
    "classify": lambda r: bool(r.text.strip()),
    "peek": lambda r: not r.text.startswith("<"),
    "decide": lambda r: bool(r.calls or r.text),
    "check": lambda r: r.text.lower().startswith(("yes", "no")),
    "respond": lambda r: r.text.rstrip().endswith(ENDINGS),
}


class Assistant(a.Assistant):
    """The usual assistant (the one from chapter 2)."""
    PEEK = 3


class ResilientAssistant(Assistant):
    """The same assistant, which validates every output of the model and, if a service
    does not respond, sends a fallback instead of failing or keeping people waiting."""
    DEADLINE = DEADLINE

    def _model(self, step, messages, tools=None, max_tokens=200, final=False):
        r = self.client.chat(messages, tools, max_tokens, VALID.get(step),
                             self.deadline)
        self.calls.append({"step": step, "measurement": r.measurement})
        return r

    def respond(self, message):
        start = time.perf_counter()
        self.deadline = time.monotonic() + self.DEADLINE     # for the whole message
        try:
            return super().respond(message)
        except NoService as e:
            return self._finish(e.fallback, {"path": "fallback"}, start,
                                f"no service: {e}")


# What the careful log never stores: the assistant's patterns and, on top of them,
# emails, phone numbers with dots and the names of the store's customers.
HIDE = a.PERSONAL_DATA | {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "phone": r"(?<!\d)(?:\+1[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-]?)\d{3}[ .-]?\d{4}(?!\d)",
    "name": "|".join({o["customer"] for o in a.read("orders.json").values()})}


def public(data):
    """The store's own details, which do not have to be hidden."""
    return data in a.ALLOWED or data.endswith("@northcycles.com")


def hide(text):
    for kind, pattern in HIDE.items():
        text = re.sub(pattern, lambda m: m[0] if public(m[0])
                      else f"[{kind.upper()}]", text, flags=re.I)
    return text
