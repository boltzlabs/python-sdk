"""Exceptions, separated by what the caller can do about them.

The distinction that matters to a caller is retry-or-not. A request the server
refused will be refused again in a second; one that failed because no machine
was free may not. The control plane draws that line in its status codes and this
mirrors it, so a caller can write ``except CapacityError: sleep and retry`` and
mean it.
"""

__all__ = [
    "BoltzLabsError",
    "TransportError",
    "APIError",
    "AuthError",
    "NotFoundError",
    "QuotaError",
    "CapacityError",
    "PayloadTooLargeError",
    "SupersededError",
]


class BoltzLabsError(Exception):
    """Base for everything this package raises."""


class TransportError(BoltzLabsError):
    """The request never got an HTTP answer — DNS, connect, timeout, reset."""


class APIError(BoltzLabsError):
    """The server answered with an error status."""

    def __init__(self, status, message, body=None):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.body = body


class AuthError(APIError):
    """401/403 — the API key is missing, wrong, or not allowed here."""


class NotFoundError(APIError):
    """404 — no such resource, or not yours. The control plane does not
    distinguish the two on purpose: telling a caller that someone else's id
    exists is itself a leak."""


class QuotaError(APIError):
    """409 — the account's environment limit is in the way."""


class CapacityError(APIError):
    """503 — no worker could take this. Retryable, unlike everything else."""


class PayloadTooLargeError(APIError):
    """413 — the upload is over the limit."""


class SupersededError(APIError):
    """409 with code "superseded" — a newer execute() with the same
    ``supersede_key`` replaced this one. Not a failure: the newer run is the
    one whose result matters. Nothing was billed for this one."""


def from_status(status, message, body=None):
    """Map an HTTP status onto the class a caller would branch on."""
    if status == 409 and isinstance(body, dict) and body.get("code") == "superseded":
        return SupersededError(status, message, body)
    cls = {
        401: AuthError,
        403: AuthError,
        404: NotFoundError,
        409: QuotaError,
        413: PayloadTooLargeError,
        502: CapacityError,
        503: CapacityError,
        504: CapacityError,
    }.get(status, APIError)
    return cls(status, message, body)
