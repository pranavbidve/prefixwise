"""HTTP requests that never follow a redirect.

Python's default opener follows 301/302/303/307/308 and copies every header to the new address except
Content-Length and Content-Type, so an `Authorization`, `x-api-key` or `api-key` would go to whatever host
the redirect names (and a POST would turn into a GET). Every request Prefixwise sends with credentials (to
the upstream, an engine, the collector or a ClickHouse sink) goes through `urlopen` here instead: a
redirect is an `HTTPError` with its 3xx status, and the request goes nowhere else.
"""

from __future__ import annotations

import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)


# Otherwise the default handlers, so HTTP(S)_PROXY and NO_PROXY apply as they do with urllib.request.urlopen
_OPENER = urllib.request.build_opener(NoRedirect())


def urlopen(req, timeout: float):
    """urllib.request.urlopen(req, timeout=timeout), but a redirect raises HTTPError (its 3xx status)."""
    return _OPENER.open(req, timeout=timeout)


def redirect_note(exc: urllib.error.HTTPError) -> str | None:
    """For a redirect, what to tell the caller; None for any other status."""
    if not 300 <= exc.code < 400:
        return None
    where = exc.headers.get("Location") if exc.headers else None
    to = f" to {where}" if where else ""
    return (f"the upstream answered {exc.code} (a redirect{to}). Prefixwise does not follow redirects, so the "
            "request and its credentials are not sent to another address: set the upstream URL to the address "
            "it should be sent to")
