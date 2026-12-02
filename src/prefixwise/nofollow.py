"""HTTP requests that never follow a redirect.

Python's default opener follows 301, 302, 303, 307 and 308 on a GET, and 301, 302 and 303 on a POST (sent
on as a GET without its body), and copies every header to the new address except Content-Length and
Content-Type. So an `Authorization`, `x-api-key` or `api-key` would go to whatever host the redirect names.
The requests Prefixwise sends with credentials (to the upstream, an engine, the collector or a ClickHouse
sink) go through `urlopen` here instead: a redirect raises `Redirected`, and the request goes nowhere else.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.request


class Redirected(urllib.error.HTTPError):
    """A redirect that was not followed (one of the codes urllib would have followed)."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    # Python 3.10 does not handle 308 (3.11 does): refuse it there too, so every version says the same
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Redirected(req.full_url, code, msg, headers, fp)


_opener = None
_lock = threading.Lock()


def _get_opener():
    # Built on first use, as urllib.request.urlopen's own opener is, so the environment (HTTP(S)_PROXY,
    # SSL_CERT_FILE) is read at the same moment. Otherwise the default handlers, as there.
    global _opener
    if _opener is None:
        with _lock:
            if _opener is None:
                _opener = urllib.request.build_opener(NoRedirect())
    return _opener


def urlopen(req, timeout: float):
    """urllib.request.urlopen(req, timeout=timeout), but a redirect raises Redirected (its 3xx status)."""
    return _get_opener().open(req, timeout=timeout)


def redirect_note(exc: urllib.error.HTTPError) -> str | None:
    """For a redirect that was refused, what to tell the caller; None for any other error (a 304 included)."""
    if not isinstance(exc, Redirected):
        return None
    where = exc.headers.get("Location") if exc.headers else None
    to = f" to {where}" if where else ""
    return (f"the upstream answered {exc.code} (a redirect{to}). Prefixwise does not follow redirects, so the "
            "request and its credentials are not sent to another address: set the upstream URL to the address "
            "it should be sent to")
