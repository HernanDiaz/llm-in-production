"""The gateway: a platform's model, with the precautions that a service that is
not ours calls for.

The application uses it like any other client (it has the same chat method), but
the gateway keeps count of the calls spent and does not go over the quota, sets a
deadline for every request and turns network failures into an empty reply with its
error. Whoever uses it sees the error and carries on with our own model: the platform
can improve the answers, but it cannot leave the store without service.
"""
from collections import Counter

import httpx

from client import Measurement, Reply


class Gateway:
    """“quota” is the number of calls it is allowed to spend (those of the free
    tier, or those we are willing to pay for) and “deadline”, the seconds it
    waits for each request. 429s with a short wait are already retried by the
    client, which waits for as long as the platform asks."""

    def __init__(self, client, quota=100, deadline=30):
        self.client, self.quota, self.deadline = client, quota, deadline
        self.used, self.errors = 0, Counter()

    def chat(self, messages, tools=None, max_tokens=300, temperature=0.0):
        if self.used >= self.quota:
            return self._failure("quota used up")
        self.used += 1
        try:
            r = self.client.chat(messages, tools, max_tokens, temperature,
                                 timeout=self.deadline)
        except httpx.HTTPError as e:     # no connection, deadline passed...
            return self._failure(type(e).__name__)
        if r.measurement.error:          # long 429, 500, 503...
            self.errors[r.measurement.error] += 1
        return r

    def _failure(self, reason):
        self.errors[reason] += 1
        return Reply("", measurement=Measurement(error=reason))
