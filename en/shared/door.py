"""The assistant's door (chapter 7): it decides which queries come in, which wait and
which are turned away, so that a traffic peak does not sink the service.

- Admission: at most “in_progress” queries at once; the others wait in a queue,
  and if one waits more than “max_wait” seconds, it is rejected with a polite message.
- Limit per customer: at most “per_minute” messages from the same customer in the
  last minute.
- Degradation: if “degrade_at” queries or more are waiting when one comes in, it is
  handled in degraded mode (cheaper).
Any of the three is switched off with None.
"""
import threading
import time
from collections import defaultdict, deque

BUSY = ("We are helping a lot of customers right now. Please write to us again "
        "in a few minutes.")
TOO_MANY = ("You have sent many messages in a row. Please wait a moment before "
            "writing again.")


class Rejection(Exception):
    """The query does not come in; the text is the answer the customer gets."""


class Door:
    def __init__(self, in_progress=None, max_wait=None, per_minute=None,
                 degrade_at=None):
        self.in_progress, self.max_wait = in_progress, max_wait
        self.per_minute, self.degrade_at = per_minute, degrade_at
        self.condition = threading.Condition()
        self.inside, self.waiting = 0, 0
        self.messages = defaultdict(deque)       # customer -> recent instants

    def enter(self, customer):
        """Waits its turn and returns the mode (“normal” or “degraded”), or raises
        Rejection."""
        now = time.monotonic()
        with self.condition:
            if self.per_minute is not None:
                recent = self.messages[customer]
                while recent and now - recent[0] > 60:
                    recent.popleft()
                if len(recent) >= self.per_minute:
                    raise Rejection(TOO_MANY)
                recent.append(now)
            mode = ("degraded" if self.degrade_at is not None
                    and self.waiting >= self.degrade_at else "normal")
            if self.in_progress is not None:
                self.waiting += 1
                try:
                    while self.inside >= self.in_progress:
                        left = None
                        if self.max_wait is not None:
                            left = now + self.max_wait - time.monotonic()
                            if left <= 0:
                                raise Rejection(BUSY)
                        self.condition.wait(left)
                finally:
                    self.waiting -= 1
            self.inside += 1
            return mode

    def leave(self):
        with self.condition:
            self.inside -= 1
            self.condition.notify()
