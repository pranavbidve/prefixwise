"""Prefixwise inside your own code: no proxy, no base URL to change.

    from openai import OpenAI
    import prefixwise

    client = prefixwise.wrap(OpenAI())           # or Anthropic(), AsyncOpenAI(), AsyncAnthropic()
    with prefixwise.session("fix-bug-42"):       # optional: group turns, as X-Prefixwise-Session-Id does
        client.chat.completions.create(...)      # unchanged; Prefixwise records why the cache missed

Each completed call is classified and recorded exactly as the proxy would (same causes,
sub-reasons, prices, ledger), from the request the SDK sent and the response it got.
Nothing is sent anywhere and nothing is changed: the call and its return value are the
SDK's own. Recording can never break a call: a failure is reported once and ignored.

Streamed calls are recorded too: `create(..., stream=True)` and the SDKs' `.stream()`
helpers, sync and async. The stream the caller iterates is the SDK's own, item for item;
usage is read from its events as they pass, and the call is recorded once, when the
stream ends. A stream closed or cancelled before its end is a failure row
(`client_disconnected`), as the proxy records a client that hangs up: its usage is partial at
best; one the server or the network breaks is `upstream_dropped`. A stream dropped without
being closed or read to its end is not recorded (recording from the garbage collector could block
on the ledger). One edge: a helper's stream closed by another task while it is being read, and
which the server then ends cleanly, is recorded as ended, with what was read. `with_raw_response` and
`with_streaming_response` streams are passed through untouched and unrecorded. On OpenAI Chat
Completions, usage is only streamed when `stream_options.include_usage` is set; when the
caller has not set it, Prefixwise asks for it and keeps the extra usage-only chunk out of
the caller's stream, so the caller sees exactly the chunks it asked for. The session is
the one current when the call was made, wherever the stream is consumed.

`Recorder` is the same machinery for any integration that has the request and the
response in hand (the LiteLLM callback uses it).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import sys
import time

from . import __version__
from .ledger import LedgerEntry
from .proxy import OWNER_HEADERS
from .records import valid_edge

_session: contextvars.ContextVar[str | None] = contextvars.ContextVar("prefixwise_session", default=None)
_task: contextvars.ContextVar[str | None] = contextvars.ContextVar("prefixwise_task", default=None)


@contextlib.contextmanager
def session(session_id: str, task_id: str | None = None):
    """Calls inside this block belong to one session (and task, for tokens per successful task)."""
    s, t = _session.set(str(session_id)), _task.set(task_id)
    try:
        yield
    finally:
        _session.reset(s)
        _task.reset(t)


class Recorder:
    """Classify and record a request and its response, without forwarding anything."""

    def __init__(self, ledger_path: str | None = None, *, agent_id: str = "sdk"):
        from .proxy import PrefixwiseProxy

        path = ledger_path or os.environ.get("PREFIXWISE_LEDGER_PATH") or "prefixwise.db"
        # No fixes: the request recorded must be the request that was sent. No engine join
        # (PREFIXWISE_ENGINE / KV_EVENTS describe a proxy's upstream, not this process's calls).
        self.proxy = PrefixwiseProxy(ledger_path=path, mock=True, fixes=(), engine="", kv_events="")
        self.proxy.edge = f"prefixwise-wrap/{__version__}"  # wrap, or this Recorder used directly (GLOSSARY.md: Edge)
        self.agent_id = agent_id
        self._warned = False
        if getattr(self.proxy.collector, "remote", False):
            import atexit
            atexit.register(self.close)  # a script's last records must reach the collector

    def close(self, timeout: float = 5.0) -> None:
        """Send records still queued for a remote collector (PREFIXWISE_COLLECTOR); a no-op otherwise."""
        self.proxy.close(timeout)

    @property
    def ledger(self):
        return self.proxy.ledger

    def record(self, provider: str, request: dict, response: dict, *, api: str = "chat",
               session_id: str | None = None, agent_id: str | None = None, task_id: str | None = None,
               latency_ms: float | None = None, session_is_user: bool = False,
               genai_provider: str | None = None, ended_at: float | None = None,
               vertex_location: str | None = None, azure_deployment: str | None = None,
               stream: bool | None = None, cache_markers_from: str | None = None,
               gateway_note: str | None = None, owner: dict | None = None,
               edge: str | None = None) -> LedgerEntry | None:
        """provider: "anthropic", "openai" (any OpenAI-compatible server) or "gemini" (Gemini's
        generateContent, with the model in the body's `model` and the response as Google sends it):
        whose caching rules apply; api: "chat", "responses" (OpenAI Responses), "chat" for Anthropic
        Messages, or "generate_content" for Gemini.
        session_is_user: session_id is an end-user id, not a conversation id (kept out of
        OpenTelemetry's gen_ai.conversation.id). genai_provider: the actual provider for
        OpenTelemetry (e.g. "aws.bedrock"). ended_at: unix time the response completed, when the
        call is recorded later than that (LiteLLM runs callbacks on a pool, after the fact); the
        send time is then ended_at - latency. vertex_location: the Google Cloud location the call
        went to (global, us, eu, us-east5), which sets its price on Google Cloud. azure_deployment:
        the Azure deployment the call went to ("" when not known): priced in the zone
        PREFIXWISE_AZURE_DEPLOYMENTS declares for it. stream: whether the call was streamed, where
        the request body does not say so (Gemini streams by its URL, not by a body field); by default
        the body's `stream`. cache_markers_from: who placed the request's cache markers, when not the caller
        ("litellm": LiteLLM's cache_control_injection_points). gateway_note: added to the evidence when the verdict
        is on an unchanged prompt that was written to the cache again, and only when the verdict is made in this
        process (not by a remote collector, PREFIXWISE_COLLECTOR). owner: the request's {"team", "org", "project"}
        (GLOSSARY.md: Owner), each kept only when it is a plain label. edge: the edge to record the row as, when it is
        not this Recorder's own (the LiteLLM callback: litellm/<version>). Returns the row, or None if recording failed
        (it never raises)."""
        ctx = None
        try:
            ctx = self.proxy.prepare(provider, _plain(request), self._headers(session_id, agent_id, task_id, owner),
                                     api=api)
            if valid_edge(edge):  # (a name that is not one is not recorded: the Recorder's own stands)
                ctx["edge"] = edge
            if vertex_location:
                from .pricing import vertex_location as _location
                ctx["vertex_location"] = _location(vertex_location)
            if azure_deployment is not None:
                ctx.update(self.proxy.azure_pricing(azure_deployment or None, provider,
                                                    (request or {}).get("model")))
            ctx["session_is_user"] = bool(session_is_user) or bool(ctx.get("session_is_user"))
            if stream is not None:
                ctx["stream"] = bool(stream)
            if cache_markers_from:
                ctx["cache_markers_from"] = str(cache_markers_from)
            if gateway_note:
                ctx["gateway_note"] = str(gateway_note)
            if genai_provider:
                ctx["genai_provider"] = genai_provider
            if ended_at is not None:
                ctx["span_end"] = ended_at
            if latency_ms is not None:  # the call is already over: it was sent latency_ms before it ended
                ctx["span_start"] = (ended_at if ended_at is not None else time.time()) - latency_ms / 1000
            elif ended_at is not None:
                # When it was sent is not known, only that it was not after it ended (prepare()
                # stamped it now, which is later): the end time stands in.
                ctx["span_start"] = ended_at
            if ctx.get("span_start") is not None and ctx.get("facts") is not None:
                ctx["facts"].sent_at = ctx["span_start"]  # sub-reasons time the age from the send too
            self.proxy.response_started(ctx)
            ctx["upstream_ms"] = latency_ms if latency_ms is not None else 0.0
            _, entry = self.proxy.finalize(ctx, 200, _plain(response))
            return entry
        except Exception as exc:  # never break the caller's request
            if not self._warned:
                self._warned = True
                print(f"prefixwise: could not record a call ({type(exc).__name__}: {exc}); "
                      "the call itself was unaffected", file=sys.stderr)
            if ctx is not None:
                try:  # still a row, so error rates and every other rate stay honest
                    self.proxy.record_failure(ctx, 200, error="not_recorded")
                except Exception:  # noqa: BLE001
                    pass
            return None

    def _headers(self, session_id, agent_id, task_id, owner: dict | None = None) -> dict:
        headers = {"x-prefixwise-agent-id": agent_id or self.agent_id}
        for name, header in OWNER_HEADERS.items():  # read and checked where every edge's are: proxy.owner_of
            if (owner or {}).get(name) is not None:
                headers[header] = owner[name]
        sid = session_id or _session.get()
        tid = task_id or _task.get()
        if sid:
            headers["x-prefixwise-session-id"] = str(sid)
        if tid:
            headers["x-prefixwise-task-id"] = str(tid)
        return headers

    def record_failure(self, provider: str, request: dict, *, status: int, error: str, api: str = "chat",
                       session_id: str | None = None, agent_id: str | None = None,
                       task_id: str | None = None, latency_ms: float | None = None,
                       owner: dict | None = None, edge: str | None = None) -> None:
        """A call that gave no verdict (a stream closed or broken before its end) is a row too,
        as in the proxy, so error rates exist and every other rate has an honest denominator.
        Never raises."""
        try:
            ctx = self.proxy.prepare(provider, _plain(request), self._headers(session_id, agent_id, task_id, owner),
                                     api=api)
            if valid_edge(edge):  # (a name that is not one is not recorded: the Recorder's own stands)
                ctx["edge"] = edge
            if latency_ms is not None:
                ctx["span_start"] = time.time() - latency_ms / 1000
                ctx["upstream_ms"] = latency_ms
            self.proxy.record_failure(ctx, status, error=error)
        except Exception as exc:  # noqa: BLE001 - never break the caller's stream
            if not self._warned:
                self._warned = True
                print(f"prefixwise: could not record a call ({type(exc).__name__}: {exc}); "
                      "the call itself was unaffected", file=sys.stderr)


_DROP = object()


def _plain(value):
    """JSON-shaped copy of a request or response: SDK objects (messages from an earlier response,
    content blocks) as the dicts the SDK sent; NotGiven / Omit and other non-JSON values dropped."""
    if isinstance(value, dict):
        return {str(k): v for k, v in ((k, _plain(x)) for k, x in value.items()) if v is not _DROP}
    if isinstance(value, (list, tuple)):
        return [v for v in (_plain(x) for x in value) if v is not _DROP]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if type(value).__name__ in ("NotGiven", "Omit"):
        return _DROP
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _plain(dump(mode="json", exclude_none=True))
        except TypeError:
            return _plain(dump())
    return _DROP


_SDK_ONLY = ("extra_headers", "extra_query", "extra_body", "timeout")


def _request_body(kwargs: dict) -> dict:
    """What the SDK puts on the wire: its own options removed, extra_body merged in."""
    body = {k: v for k, v in kwargs.items() if k not in _SDK_ONLY}
    if isinstance(kwargs.get("extra_body"), dict):
        body.update(kwargs["extra_body"])
    return body


_default: Recorder | None = None


def default_recorder() -> Recorder:
    global _default
    if _default is None:
        _default = Recorder()
    return _default


def _as_dict(obj) -> dict | None:
    if isinstance(obj, dict):
        return obj
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", exclude_none=True)
        except TypeError:
            return dump()
    return None


class _Tap:
    """Reads one streamed call's events as they pass and records the call once, when it ends.
    Reading never raises: a Prefixwise bug leaves the caller's stream as it was, unrecorded."""

    _EVENTS = {"anthropic": ("message_start", "message_delta", "message_stop"),
               "responses": ("response.created", "response.completed", "response.incomplete", "response.failed")}
    _CONTENT = ("content_block_start", "content_block_delta", "content_block_stop")

    def __init__(self, call: "_Call", injected: bool):
        from .proxy import StreamAccumulator

        self.call = call
        self.kind = "anthropic" if call.provider == "anthropic" else call.api
        # A message thread's reply is part of the thread's conversation (prefixwise.threads): its
        # content events are read too, for that call only.
        thread = call.provider == "anthropic" and isinstance(call.request.get("thread"), dict)
        self.events = self._EVENTS.get(self.kind, ()) + (self._CONTENT if thread else ())
        self.acc = StreamAccumulator(call.provider, suppress_usage_chunk=injected, api=call.api, keep_content=thread)
        self.finished = False
        self.broken = False

    def see(self, item) -> bool:
        """True if the item goes on to the caller (only an usage chunk Prefixwise asked for does not)."""
        if self.broken or self.finished:
            return True
        try:
            if self.kind == "chat":
                event = {"id": getattr(item, "id", None), "model": getattr(item, "model", None),
                         "choices": getattr(item, "choices", None) or []}
                usage = getattr(item, "usage", None)
                if usage is not None:
                    event["usage"] = _as_dict(usage)
                for key in ("prompt_cache_diagnostics", "diagnostics"):
                    extra = (getattr(item, "model_extra", None) or {}).get(key)
                    if isinstance(extra, dict):
                        event[key] = extra
                return self.acc.feed_event(event)
            if getattr(item, "type", None) in self.events:
                self.acc.feed_event(_as_dict(item))
        except Exception:  # noqa: BLE001 - an event we cannot read: this call goes unrecorded
            self.broken = True
        return True

    def stopped(self, exc: BaseException) -> None:
        """The stream raised: the server or the network broke it (an Exception), or the caller
        stopped it (cancelled, interrupted, generator closed)."""
        self.end(False, "upstream_dropped" if isinstance(exc, Exception) else "client_disconnected")

    def end(self, completed: bool, error: str = "client_disconnected") -> None:
        """Record the call: completed, from what was read; otherwise as a failure row."""
        if self.finished:
            return
        self.finished = True
        if self.broken:
            return
        try:
            if completed:
                self.call.record(self.acc.payload)
            else:
                self.call.fail(499 if error == "client_disconnected" else 502, error)
        except Exception:  # noqa: BLE001 - recording never breaks the caller's stream
            pass


class _Call:
    """One call's request and context, taken when it was made (the session is the one current
    then, wherever its stream is consumed)."""

    def __init__(self, recorder: Recorder, provider: str, api: str, request: dict, agent_id: str | None,
                 location: str | None = None, azure: dict | None = None, owner: dict | None = None):
        self.recorder, self.provider, self.api, self.agent_id = recorder, provider, api, agent_id
        self.owner = owner  # the X-Prefixwise-Team, -Org and -Project headers of the call (_take_owner)
        self.request = request
        self.location = location  # Google Cloud: the client's region
        self.azure = azure  # Azure: the client's deployment, if it is fixed
        self.session_id, self.task_id = _session.get(), _task.get()
        self.started = time.perf_counter()

    def _ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    def record(self, payload: dict) -> None:
        self.recorder.record(self.provider, self.request, payload, api=self.api, agent_id=self.agent_id,
                             session_id=self.session_id, task_id=self.task_id, latency_ms=self._ms(),
                             vertex_location=self.location, owner=self.owner, **_azure_kw(self.azure, self.request))

    def fail(self, status: int, error: str) -> None:
        self.recorder.record_failure(self.provider, self.request, status=status, error=error, api=self.api,
                                     agent_id=self.agent_id, session_id=self.session_id,
                                     task_id=self.task_id, latency_ms=self._ms(), owner=self.owner)


class _Proxy:
    """Stands in for an SDK object: unknown attributes go to it, and isinstance sees its class."""

    def __init__(self, inner):
        object.__setattr__(self, "_pw_inner", inner)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_pw_inner"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_pw_inner"), name, value)

    @property
    def __class__(self):  # isinstance(stream, openai.Stream) still holds
        return type(object.__getattribute__(self, "_pw_inner"))

    def __repr__(self):
        return repr(object.__getattribute__(self, "_pw_inner"))


class _StreamTap(_Proxy):
    """The SDK's Stream, item for item; the call is recorded when it ends."""

    def __init__(self, inner, tap: _Tap):
        super().__init__(inner)
        object.__setattr__(self, "_pw_tap", tap)

    def __iter__(self):
        return self

    def __next__(self):
        inner, tap = object.__getattribute__(self, "_pw_inner"), object.__getattribute__(self, "_pw_tap")
        while True:
            try:
                item = next(inner)
            except StopIteration:
                tap.end(True)
                raise
            except BaseException as exc:
                tap.stopped(exc)
                raise
            if tap.see(item):
                return item

    def __enter__(self):
        object.__getattribute__(self, "_pw_inner").__enter__()
        return self

    def __exit__(self, *exc):
        try:
            return object.__getattribute__(self, "_pw_inner").__exit__(*exc)
        finally:
            object.__getattribute__(self, "_pw_tap").end(False)

    def close(self):
        try:
            return object.__getattribute__(self, "_pw_inner").close()
        finally:
            object.__getattribute__(self, "_pw_tap").end(False)


class _AsyncStreamTap(_Proxy):
    """The SDK's AsyncStream, item for item; the call is recorded when it ends."""

    def __init__(self, inner, tap: _Tap):
        super().__init__(inner)
        object.__setattr__(self, "_pw_tap", tap)

    def __aiter__(self):
        return self

    async def __anext__(self):
        inner, tap = object.__getattribute__(self, "_pw_inner"), object.__getattribute__(self, "_pw_tap")
        while True:
            try:
                item = await inner.__anext__()
            except StopAsyncIteration:
                tap.end(True)
                raise
            except BaseException as exc:
                tap.stopped(exc)
                raise
            if tap.see(item):
                return item

    async def __aenter__(self):
        await object.__getattribute__(self, "_pw_inner").__aenter__()
        return self

    async def __aexit__(self, *exc):
        try:
            return await object.__getattribute__(self, "_pw_inner").__aexit__(*exc)
        finally:
            object.__getattribute__(self, "_pw_tap").end(False)

    async def close(self):
        try:
            return await object.__getattribute__(self, "_pw_inner").close()
        finally:
            object.__getattribute__(self, "_pw_tap").end(False)

    async def aclose(self):
        await self.close()


def _is_stream(obj, name: str) -> bool:
    cls = type(obj)
    return cls.__name__ == name and cls.__module__.split(".")[0] in ("openai", "anthropic")


def _ask_for_usage(kwargs: dict) -> tuple[dict, bool]:
    """OpenAI Chat Completions streams usage only when asked: ask, unless the caller decided.
    A copy of stream_options is sent; the caller's dict is never changed."""
    opts = kwargs.get("stream_options")
    if isinstance(opts, dict) and "include_usage" in opts:
        return kwargs, False
    extra = kwargs.get("extra_body")
    if isinstance(extra, dict) and "stream_options" in extra:  # sent over ours: the caller's choice
        return kwargs, False
    base = opts if isinstance(opts, dict) else {}
    return {**kwargs, "stream_options": {**base, "include_usage": True}}, True


def _refused_usage(exc: Exception, kwargs: dict) -> bool:
    """A server that rejects stream_options (some OpenAI-compatible ones do): 400 naming it. Retried
    only when the caller sent none, so the retry is the caller's own request and can succeed."""
    return (getattr(exc, "status_code", None) in (400, 422) and "stream_options" in str(exc)
            and not isinstance(kwargs.get("stream_options"), dict))


def _take_owner(kwargs: dict) -> tuple[dict, dict | None]:
    """The call's arguments without the X-Prefixwise-Team, -Org and -Project headers in its extra_headers, and the
    owner they name (None when they name none). Those headers are Prefixwise's, so the provider is not sent them."""
    headers = kwargs.get("extra_headers")
    if not isinstance(headers, dict):
        return kwargs, None
    owner_headers = set(OWNER_HEADERS.values())
    found = {str(k).lower(): v for k, v in headers.items() if str(k).lower() in owner_headers}
    if not found:
        return kwargs, None
    rest = {k: v for k, v in headers.items() if str(k).lower() not in owner_headers}
    owner = {name: found.get(header) for name, header in OWNER_HEADERS.items()}
    return {**kwargs, "extra_headers": rest}, owner


def _raw(kwargs: dict) -> bool:
    """with_raw_response / with_streaming_response: the caller reads the HTTP response itself."""
    headers = kwargs.get("extra_headers")
    return isinstance(headers, dict) and any(str(k).lower() == "x-stainless-raw-response" for k in headers)


def _azure_kw(azure: dict | None, request: dict | None) -> dict:
    """Recorder.record's azure_deployment for a call from an Azure client: the client's own deployment
    when it is fixed (AzureOpenAI(azure_deployment=...) on Chat Completions), else the body's `model`,
    which is the deployment's name on Azure. {} for any other client."""
    if azure is None:
        return {}
    model = (request or {}).get("model")
    return {"azure_deployment": azure.get("deployment") or (str(model) if model else "")}


def _patch(resource, name: str, provider: str, api: str, recorder: Recorder, agent_id: str | None,
           location: str | None = None, azure: dict | None = None) -> None:
    original = getattr(resource, name, None)
    if original is None or getattr(original, "_prefixwise", False):
        return
    refused = []  # this server rejected stream_options once: never ask it again

    def note(kwargs, result, started, owner=None):
        try:
            payload = _as_dict(result)
            if payload is None and type(result).__name__ == "LegacyAPIResponse":
                payload = _as_dict(result.parse())  # with_raw_response: parsed once, cached for the caller
        except Exception:  # noqa: BLE001 - a response we cannot read is simply not recorded
            payload = None
        if payload is not None:
            request = _request_body(kwargs)
            recorder.record(provider, request, payload, api=api, agent_id=agent_id,
                            latency_ms=(time.perf_counter() - started) * 1000, vertex_location=location,
                            owner=owner, **_azure_kw(azure, request))

    def tapped(result, call, injected):
        try:
            if _is_stream(result, "Stream"):
                return _StreamTap(result, _Tap(call, injected))
            if _is_stream(result, "AsyncStream"):
                return _AsyncStreamTap(result, _Tap(call, injected))
        except Exception:  # noqa: BLE001 - not wrapped: the caller gets the SDK's own stream
            pass
        return result  # with_raw_response and other shapes: passed through, unrecorded

    def sent(kwargs):
        """The call's arguments as sent, and whether Prefixwise asked for usage."""
        # (Azure's clients too, whatever their api-version: the retry without a refused field makes
        # asking safe, as on any server; the proxy, which has no such caller, asks only where Azure
        # documents the field.)
        if kwargs.get("stream") is True and provider == "openai" and api == "chat" and not refused:
            return _ask_for_usage(kwargs)
        return kwargs, False

    async def finish(awaitable, kwargs, started, owner):
        result = await awaitable
        note(kwargs, result, started, owner)
        return result

    # Async SDK methods are often plain functions that return a coroutine (both SDKs
    # decorate `create`), so look at what the call returns, not at how it is declared.
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        kwargs, owner = _take_owner(kwargs)
        if kwargs.get("stream") is True and _raw(kwargs):
            return original(*args, **kwargs)  # the caller reads the raw stream: untouched, unrecorded
        if kwargs.get("stream") is True:
            call = _Call(recorder, provider, api, _request_body(kwargs), agent_id, location, azure, owner)
            out, injected = sent(kwargs)
            try:
                result = original(*args, **out)
            except Exception as exc:
                if not injected or not _refused_usage(exc, kwargs):
                    raise
                refused.append(True)
                out, injected = kwargs, False
                result = original(*args, **out)
            if inspect.isawaitable(result):
                return _await_stream(result, kwargs, call, injected, original, args, refused, tapped)
            return tapped(result, call, injected)
        result = original(*args, **kwargs)
        if inspect.isawaitable(result):
            return finish(result, kwargs, started, owner)
        note(kwargs, result, started, owner)
        return result
    wrapper._prefixwise = True
    setattr(resource, name, wrapper)


async def _await_stream(awaitable, kwargs, call, injected, original, args, refused, tapped):
    try:
        result = await awaitable
    except Exception as exc:
        if not injected or not _refused_usage(exc, kwargs):
            raise
        refused.append(True)
        injected = False
        result = await original(*args, **kwargs)
    return tapped(result, call, injected)


class _ManagerTap(_Proxy):
    """Anthropic's messages.stream(): a context manager around a MessageStream. The call is
    recorded on exit from the final message the stream accumulated: as completed when the
    message got its stop reason, otherwise (left early) as a failure row."""

    def __init__(self, inner, call: _Call):
        super().__init__(inner)
        object.__setattr__(self, "_pw_call", call)
        object.__setattr__(self, "_pw_stream", None)

    def __enter__(self):
        stream = object.__getattribute__(self, "_pw_inner").__enter__()
        object.__setattr__(self, "_pw_stream", stream)
        return stream

    def __exit__(self, *exc):
        try:
            return object.__getattribute__(self, "_pw_inner").__exit__(*exc)
        finally:
            _record_snapshot(object.__getattribute__(self, "_pw_call"), object.__getattribute__(self, "_pw_stream"),
                             exc[1] if len(exc) > 1 else None)

    async def __aenter__(self):
        stream = await object.__getattribute__(self, "_pw_inner").__aenter__()
        object.__setattr__(self, "_pw_stream", stream)
        return stream

    async def __aexit__(self, *exc):
        try:
            return await object.__getattribute__(self, "_pw_inner").__aexit__(*exc)
        finally:
            _record_snapshot(object.__getattribute__(self, "_pw_call"), object.__getattribute__(self, "_pw_stream"),
                             exc[1] if len(exc) > 1 else None)


def _from_the_stream(exc) -> bool:
    """An error the SDK or its HTTP client raised (an error event mid-stream, a dropped connection),
    not one from the caller's own code in the `with` block, nor a cancellation."""
    return isinstance(exc, Exception) and type(exc).__module__.split(".")[0] in ("anthropic", "httpx", "httpx2", "httpcore")


def _record_snapshot(call: _Call, stream, exc=None) -> None:
    if stream is None:  # the request itself failed: the SDK raised it to the caller
        return
    try:
        try:
            snapshot = stream.current_message_snapshot
        except Exception:  # noqa: BLE001 - no message_start was read
            snapshot = None
        payload = _as_dict(snapshot) if snapshot is not None else None
        if payload and payload.get("stop_reason"):
            call.record(payload)
        elif _from_the_stream(exc):
            call.fail(502, "upstream_dropped")
        else:
            call.fail(499, "client_disconnected")
    except Exception:  # noqa: BLE001 - recording never breaks the caller's stream
        pass


class _HelperTap(_Proxy):
    """OpenAI's chat.completions.stream() and responses.stream(): their request goes through the
    patched create, so the stream is recorded there; but their streams close through the HTTP
    response, never through ours, so a stream left before its end is ended here, on exit from the
    `with` block (a no-op when it ran to its end)."""

    def __init__(self, inner):
        super().__init__(inner)
        object.__setattr__(self, "_pw_stream", None)

    def __enter__(self):
        stream = object.__getattribute__(self, "_pw_inner").__enter__()
        object.__setattr__(self, "_pw_stream", stream)
        return stream

    def __exit__(self, *exc):
        try:
            return object.__getattribute__(self, "_pw_inner").__exit__(*exc)
        finally:
            _left(object.__getattribute__(self, "_pw_stream"))

    async def __aenter__(self):
        stream = await object.__getattribute__(self, "_pw_inner").__aenter__()
        object.__setattr__(self, "_pw_stream", stream)
        return stream

    async def __aexit__(self, *exc):
        try:
            return await object.__getattribute__(self, "_pw_inner").__aexit__(*exc)
        finally:
            _left(object.__getattribute__(self, "_pw_stream"))


def _left(stream) -> None:
    """End the tap of the raw stream a helper's stream reads (a failure row, unless it ended)."""
    try:
        raw = getattr(stream, "_raw_stream", None)
        if type(raw) in (_StreamTap, _AsyncStreamTap):  # type(): isinstance would see the SDK's class
            object.__getattribute__(raw, "_pw_tap").end(False)
    except Exception:  # noqa: BLE001 - recording never breaks the caller
        pass


def _patch_helper(resource) -> None:
    original = getattr(resource, "stream", None)
    if original is None or getattr(original, "_prefixwise", False):
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        manager = original(*args, **kwargs)
        try:
            return _HelperTap(manager)
        except Exception:  # noqa: BLE001
            return manager
    wrapper._prefixwise = True
    setattr(resource, "stream", wrapper)


def _patch_stream_helper(resource, provider: str, recorder: Recorder, agent_id: str | None,
                         location: str | None = None, azure: dict | None = None) -> None:
    original = getattr(resource, "stream", None)
    if original is None or getattr(original, "_prefixwise", False):
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        kwargs, owner = _take_owner(kwargs)
        manager = original(*args, **kwargs)
        try:
            return _ManagerTap(manager, _Call(recorder, provider, "chat", _request_body({**kwargs, "stream": True}),
                                              agent_id, location, azure, owner))
        except Exception:  # noqa: BLE001 - not wrapped: the caller gets the SDK's own manager
            return manager
    wrapper._prefixwise = True
    setattr(resource, "stream", wrapper)


def _vertex_region(client) -> str | None:
    """AnthropicVertex / AsyncAnthropicVertex: the region its calls go to (global, us, eu, us-east5),
    which the SDK puts in every request's URL and which sets the price on Google Cloud. None for any
    other client."""
    if type(client).__name__ not in ("AnthropicVertex", "AsyncAnthropicVertex"):
        return None
    region = getattr(client, "region", None)
    return region if isinstance(region, str) else None


def _azure_client(client) -> dict | None:
    """An Azure client: openai's AzureOpenAI / AsyncAzureOpenAI, anthropic's AnthropicFoundry /
    AsyncAnthropicFoundry (Claude in Microsoft Foundry), or a plain OpenAI / Anthropic client whose
    base URL is an Azure resource (Azure OpenAI's v1 API is used with the plain OpenAI client).
    {"deployment": the client's azure_deployment, or None}; None for any other client."""
    from .engines import azure_host
    name = type(client).__name__
    try:
        base = str(getattr(client, "base_url", "") or "")
    except Exception:  # noqa: BLE001 - a client we cannot read is not taken for Azure's
        base = ""
    if name not in ("AzureOpenAI", "AsyncAzureOpenAI", "AnthropicFoundry", "AsyncAnthropicFoundry") \
            and not azure_host(base):
        return None
    deployment = getattr(client, "_azure_deployment", None)
    return {"deployment": deployment if isinstance(deployment, str) and deployment else None}


def wrap(client, *, recorder: Recorder | None = None, agent_id: str | None = None):
    """Record every call the client makes, streamed or not. Returns the same client.

    Anthropic / AsyncAnthropic: messages.create and beta.messages.create (stream=True too), and
    messages.stream / beta.messages.stream. OpenAI / AsyncOpenAI (and OpenAI-compatible servers
    through the openai SDK): chat.completions.create / .parse and responses.create / .parse
    (stream=True too), and chat.completions.stream and responses.stream, which call create;
    `with_raw_response` calls too. Not recorded: with_streaming_response, and a streamed call
    made through with_raw_response. AnthropicVertex / AsyncAnthropicVertex (Claude on Google Cloud)
    the same way, each call priced in the client's region (global, a multi-region, or a region).
    AzureOpenAI / AsyncAzureOpenAI and AnthropicFoundry / AsyncAnthropicFoundry (and a plain client
    whose base URL is an Azure resource) the same way, each call priced in the zone
    PREFIXWISE_AZURE_DEPLOYMENTS declares for its deployment (the client's azure_deployment on Chat
    Completions, else the call's model).

    boto3.client("bedrock-runtime"): converse and invoke_model calls to Claude, and their
    streams (prefixwise.bedrock)."""
    module = type(client).__module__.split(".")[0]
    service = getattr(getattr(getattr(client, "meta", None), "service_model", None), "service_name", None)
    if service == "bedrock-runtime":  # boto3.client("bedrock-runtime"): Claude on Amazon Bedrock
        from .bedrock import wrap_bedrock  # (imported only here: it needs botocore)
        return wrap_bedrock(client, recorder or default_recorder(), agent_id)
    if module not in ("anthropic", "openai"):
        raise TypeError("prefixwise.wrap: expected an Anthropic, OpenAI or Bedrock runtime client, "
                        f"got {type(client).__name__}")
    recorder = recorder or default_recorder()
    azure = _azure_client(client)
    if module == "anthropic":
        location = _vertex_region(client)
        _patch(client.messages, "create", "anthropic", "chat", recorder, agent_id, location, azure)
        _patch_stream_helper(client.messages, "anthropic", recorder, agent_id, location, azure)
        beta = getattr(getattr(client, "beta", None), "messages", None)
        if beta is not None:
            _patch(beta, "create", "anthropic", "chat", recorder, agent_id, location, azure)
            _patch_stream_helper(beta, "anthropic", recorder, agent_id, location, azure)
    elif module == "openai":
        for name in ("create", "parse"):
            _patch(client.chat.completions, name, "openai", "chat", recorder, agent_id, azure=azure)
        _patch_helper(client.chat.completions)
        if getattr(client, "responses", None) is not None:
            # AzureOpenAI sends Responses to /openai/responses, whatever its azure_deployment: the body's
            # model names the deployment there.
            for name in ("create", "parse"):
                _patch(client.responses, name, "openai", "responses", recorder, agent_id,
                       azure=None if azure is None else {**azure, "deployment": None})
            _patch_helper(client.responses)
    return client
