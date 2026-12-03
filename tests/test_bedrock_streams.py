"""Bedrock's two streaming calls, recorded from boto3 (#196). The service's answer is real AWS event-stream
bytes, put in at the HTTP layer, so botocore's own parser produces every event: no AWS account, no network.
The event shapes are the service's published model; what the live service sends is not checked here."""

import binascii
import copy
import json
import struct

import pytest

boto3 = pytest.importorskip("boto3")
from botocore.awsrequest import AWSResponse  # noqa: E402
from botocore.eventstream import EventStream  # noqa: E402
from botocore.exceptions import EventStreamError  # noqa: E402

import prefixwise  # noqa: E402
from prefixwise.sdk import Recorder  # noqa: E402
from test_bedrock import A1, MODEL, SYS, U1, U2, client, rows, usage  # noqa: E402

PROFILE = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
ROUTER = "arn:aws:bedrock:us-east-1:123456789012:default-prompt-router/anthropic.claude:1"


def message(kind, payload, message_type="event"):
    def header(name, value):
        return bytes([len(name)]) + name.encode() + b"\x07" + struct.pack("!H", len(value)) + value.encode()
    headers = (header(":exception-type" if message_type == "exception" else ":event-type", kind)
               + header(":content-type", "application/json") + header(":message-type", message_type))
    body = json.dumps(payload).encode()
    prelude = struct.pack("!II", 16 + len(headers) + len(body), len(headers))
    data = prelude + struct.pack("!I", binascii.crc32(prelude)) + headers + body
    return data + struct.pack("!I", binascii.crc32(data))


class Raw:
    """The HTTP body: pieces of bytes, or an exception to raise."""

    def __init__(self, pieces):
        self.pieces, self.closed = pieces, False

    def stream(self, *a, **kw):
        for piece in self.pieces:
            if isinstance(piece, BaseException):
                raise piece
            yield piece

    def close(self):
        self.closed = True


def serve(c, *answers):
    """Each call gets the next answer (a list of pieces). Returns the raw bodies served."""
    left, served = list(answers), []

    def send(request, **kw):
        served.append(Raw(left.pop(0)))
        return AWSResponse(request.url, 200, {"content-type": "application/vnd.amazon.eventstream",
                                              "x-amzn-requestid": f"req-{len(served)}"}, served[-1])
    c.meta.events.register("before-send.bedrock-runtime", send)
    return served


def converse_events(u, trace=None):
    meta = {"usage": u, "metrics": {"latencyMs": 5}, **({"trace": trace} if trace else {})}
    return [message("messageStart", {"role": "assistant"}),
            message("contentBlockDelta", {"delta": {"text": "ok"}, "contentBlockIndex": 0}),
            message("contentBlockStop", {"contentBlockIndex": 0}),
            message("messageStop", {"stopReason": "end_turn"}), message("metadata", meta)]


def chunk(event):
    return message("chunk", {"bytes": binascii.b2a_base64(json.dumps(event).encode()).decode().strip()})


def invoke_events(model="claude-sonnet-4-5-20250929", read=0, write=3000, mid="msg_1"):
    return [chunk({"type": "message_start", "message": {"id": mid, "model": model, "usage": {
                "input_tokens": 20, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                "output_tokens": 1}}}),
            chunk({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
            chunk({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}),
            chunk({"type": "message_stop"})]


BODY = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}],
        "system": [{"type": "text", "text": "You are careful. " * 300, "cache_control": {"type": "ephemeral"}}]}


def wrapped(*answers):
    rec, c = Recorder(":memory:"), client()
    served = serve(c, *answers)
    return rec, prefixwise.wrap(c, recorder=rec), served


def open_stream(c, kind, model=MODEL):
    if kind == "converse":
        return c.converse_stream(modelId=model, system=SYS, messages=[U1])["stream"]
    return c.invoke_model_with_response_stream(modelId=model, body=json.dumps(BODY))["body"]


def events_of(kind):
    return converse_events(usage(fresh=20, read=0, write=3000)) if kind == "converse" else invoke_events()


def stream_flags(rec):
    with rec.ledger.reader() as conn:
        return [r[0] for r in conn.execute("SELECT stream FROM entries ORDER BY id")]


KINDS = pytest.mark.parametrize("kind", ["converse", "invoke"])


def test_converse_stream_is_recorded_and_judged_turn_by_turn():
    rec, c, _ = wrapped(converse_events(usage(fresh=20, read=0, write=3000)),
                        converse_events(usage(fresh=30, read=3000, write=0)))
    with prefixwise.session("s", task_id="t"):
        for messages in ([U1], [U1, A1, U2]):
            list(c.converse_stream(modelId=MODEL, system=SYS, messages=messages)["stream"])
    assert [r[:8] for r in rows(rec)] == [("anthropic", MODEL, "s", "t", "first_write", 3020, 0, 3000),
                                          ("anthropic", MODEL, "s", "t", "none", 3030, 3000, 0)]
    assert all(r[8] > 0 for r in rows(rec)) and stream_flags(rec) == [1, 1]


def test_invoke_stream_is_recorded_and_judged_turn_by_turn():
    rec, c, _ = wrapped(invoke_events(), invoke_events(read=3000, write=0, mid="msg_2"))
    nxt = {**BODY, "messages": [*BODY["messages"], {"role": "assistant", "content": "ok"},
                                {"role": "user", "content": "more"}]}
    with prefixwise.session("s"):
        for body in (BODY, nxt):
            list(c.invoke_model_with_response_stream(modelId=MODEL, body=json.dumps(body))["body"])
    assert [r[4:8] for r in rows(rec)] == [("first_write", 3020, 0, 3000), ("none", 3020, 3000, 0)]
    assert all(r[8] > 0 for r in rows(rec)) and stream_flags(rec) == [1, 1]


def test_a_streamed_call_and_a_plain_one_are_turns_of_one_conversation():
    from prefixwise.bedrock import converse_request, converse_response
    rec, c, _ = wrapped(converse_events(usage(fresh=30, read=3000, write=0)))
    with prefixwise.session("s"):
        first = {"modelId": MODEL, "system": SYS, "messages": [U1]}
        rec.record("anthropic", converse_request(first), converse_response(
            {"usage": usage(fresh=20, read=0, write=3000)}, MODEL))
        list(c.converse_stream(modelId=MODEL, system=SYS, messages=[U1, A1, U2])["stream"])
    assert [r[4] for r in rows(rec)] == ["first_write", "none"]


@KINDS
def test_every_event_reaches_the_caller_as_the_sdk_gave_it(kind):
    plain = client()
    serve(plain, events_of(kind))
    _, c, _ = wrapped(events_of(kind))
    stream = open_stream(c, kind)
    assert isinstance(stream, EventStream)
    assert list(stream) == list(open_stream(plain, kind))


@KINDS
def test_events_split_across_network_reads(kind):
    data = b"".join(events_of(kind))
    rec, c, _ = wrapped([data[i:i + 7] for i in range(0, len(data), 7)])
    list(open_stream(c, kind))
    assert [r[4] for r in rows(rec)] == ["first_write"]


@KINDS
def test_recorded_once_when_the_last_event_passes_whatever_follows(kind):
    rec, c, served = wrapped(events_of(kind))
    stream = open_stream(c, kind)
    for i, _ in enumerate(stream):
        assert len(rows(rec)) == (i == len(events_of(kind)) - 1)  # before the caller has even left its loop
    list(stream)
    stream.close()
    assert served[0].closed and [r[4] for r in rows(rec)] == ["first_write"]


@KINDS
def test_stopping_and_reading_on_is_one_call(kind):
    rec, c, _ = wrapped(events_of(kind))
    stream = open_stream(c, kind)
    for _ in stream:
        break
    assert rows(rec) == []
    assert len(list(stream)) == len(events_of(kind)) - 1
    assert [r[4] for r in rows(rec)] == ["first_write"]


@KINDS
def test_a_stream_closed_early_is_a_failure_row(kind):
    rec, c, _ = wrapped(events_of(kind))
    stream = open_stream(c, kind)
    next(iter(stream))
    stream.close()
    stream.close()
    assert [r[9] for r in rows(rec)] == ["client_disconnected"] and stream_flags(rec) == [1]


@KINDS
def test_a_stream_that_just_ends_is_upstream_dropped(kind):
    rec, c, _ = wrapped(events_of(kind)[:2])
    assert len(list(open_stream(c, kind))) == 2
    assert [r[9] for r in rows(rec)] == ["upstream_dropped"]


@KINDS
@pytest.mark.parametrize("exc, error", [(ConnectionResetError("reset"), "upstream_dropped"),
                                        (KeyboardInterrupt(), "client_disconnected")])
def test_a_read_that_raises_raises_for_the_caller(kind, exc, error):
    rec, c, _ = wrapped([events_of(kind)[0], exc])
    with pytest.raises(type(exc)):
        list(open_stream(c, kind))
    assert [r[9] for r in rows(rec)] == [error]


@KINDS
def test_an_exception_event_is_botocores_error_for_the_caller(kind):
    rec, c, _ = wrapped([events_of(kind)[0], message("throttlingException", {"message": "slow down"}, "exception")])
    with pytest.raises(EventStreamError, match="slow down"):
        list(open_stream(c, kind))
    assert [r[9] for r in rows(rec)] == ["upstream_dropped"]


def test_an_error_event_inside_an_invoke_stream_is_named():
    rec, c, _ = wrapped([invoke_events()[0], chunk({"type": "error", "error": {"type": "overloaded_error"}})])
    list(open_stream(c, "invoke"))
    assert [r[9] for r in rows(rec)] == ["overloaded_error"]


def test_an_invoke_answer_that_is_whole_without_message_stop_is_recorded():
    rec, c, _ = wrapped(invoke_events()[:-1])
    list(open_stream(c, "invoke"))
    assert [(r[4], r[9]) for r in rows(rec)] == [("first_write", None)]


@KINDS
def test_the_call_keeps_its_session_and_its_request(kind):
    """Read outside the session block, after the caller changed its message list."""
    rec, c, _ = wrapped(events_of(kind), events_of(kind))
    for _ in range(2):
        messages = copy.deepcopy([U1])
        with prefixwise.session("mine", task_id="t"):
            if kind == "converse":
                stream = c.converse_stream(modelId=MODEL, system=SYS, messages=messages)["stream"]
            else:
                stream = open_stream(c, kind)
        messages[0]["content"][0]["text"] = "something else"
        list(stream)
    assert [r[2:4] for r in rows(rec)] == [("mine", "t")] * 2
    assert rows(rec)[1][4] not in ("history_rewrite", "conversation_reset")


@pytest.mark.parametrize("kind, model", [("converse", "amazon.nova-pro-v1:0"), ("converse", PROFILE)])
def test_other_models_and_profiles_keep_botocores_own_stream(kind, model):
    rec, c, _ = wrapped(events_of(kind))
    stream = open_stream(c, kind, model)
    assert type(stream) is EventStream and len(list(stream)) == 5
    assert rows(rec) == []


def test_invoke_bodies_that_are_not_read_keep_botocores_own_stream():
    import io
    rec, c, _ = wrapped(*[invoke_events()] * 3)
    provisioned = "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/abc"
    for model, body in ((MODEL, io.BytesIO(json.dumps(BODY).encode())), (provisioned, json.dumps(BODY)),
                        (MODEL, '{"messages": []}')):
        stream = c.invoke_model_with_response_stream(modelId=model, body=body)["body"]
        assert type(stream) is EventStream
    assert rows(rec) == []


def test_a_prompt_router_is_judged_by_the_model_in_the_streams_metadata():
    ran = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    rec, c, _ = wrapped(*[converse_events(usage(write=3000), {"promptRouter": {"invokedModelId": m}})
                          for m in (ran, "amazon.nova-pro-v1:0")])
    for _ in range(2):
        list(open_stream(c, "converse", ROUTER))
    assert [r[1] for r in rows(rec)] == [ran]


def test_an_invoke_stream_under_a_profile_is_judged_by_the_model_it_names():
    rec, c, _ = wrapped(invoke_events(), invoke_events(model="nova"), invoke_events()[:1])
    for _ in range(3):  # Claude; not Claude; and a cut stream whose model was never established
        list(open_stream(c, "invoke", PROFILE))
    assert [(r[1], r[9]) for r in rows(rec)] == [("claude-sonnet-4-5-20250929", None)]


def test_a_one_hour_write_on_a_stream_is_split_by_what_the_request_asked():
    rec, c, _ = wrapped(converse_events(usage(fresh=0, read=0, write=3000)))
    one_hour = [SYS[0], {"cachePoint": {"type": "default", "ttl": "1h"}}]
    list(c.converse_stream(modelId=MODEL, system=one_hour, messages=[U1])["stream"])
    from prefixwise.pricing import PriceTable
    rates = PriceTable.load("").rates_for(MODEL)
    assert rows(rec)[0][8] == pytest.approx((3000 * rates["cache_write_1h"] + 10 * rates["output"]) / 1e6)


@KINDS
def test_recording_cannot_break_the_stream(kind, monkeypatch, capsys):
    rec, c, _ = wrapped(events_of(kind), events_of(kind))
    monkeypatch.setattr("prefixwise.bedrock._EventTap._who", lambda self: 1 / 0)
    for _ in range(2):
        assert len(list(open_stream(c, kind))) == len(events_of(kind))
    assert capsys.readouterr().err.count("could not record a Bedrock call") == 1


@KINDS
def test_a_request_that_cannot_be_read_leaves_the_stream_and_a_row(kind, monkeypatch):
    rec, c, _ = wrapped(events_of(kind))
    monkeypatch.setattr("prefixwise.bedrock._EventTap.__init__", lambda self, *a: 1 / 0)
    stream = open_stream(c, kind)
    assert type(stream) is EventStream and len(list(stream)) == len(events_of(kind))
    assert [r[9] for r in rows(rec)] == ["not_recorded"]


def test_a_stream_whose_usage_is_missing_is_a_not_recorded_row():
    rec, c, _ = wrapped(converse_events(None))
    list(open_stream(c, "converse"))
    assert [r[9] for r in rows(rec)] == ["not_recorded"]


def test_wrapping_twice_records_once():
    rec, c, _ = wrapped(events_of("converse"))
    prefixwise.wrap(c, recorder=rec)
    list(open_stream(c, "converse"))
    assert len(rows(rec)) == 1


def test_a_call_that_raises_is_not_recorded():
    rec, c = Recorder(":memory:"), client()
    c.meta.events.register("before-send.bedrock-runtime", lambda request, **kw: AWSResponse(
        request.url, 403, {"x-amzn-errortype": "AccessDeniedException"}, type("R", (), {
            "stream": lambda self, *a, **k: iter([b'{"message": "no"}'])})()))
    prefixwise.wrap(c, recorder=rec)
    for kind in ("converse", "invoke"):
        with pytest.raises(c.exceptions.AccessDeniedException):
            open_stream(c, kind)
    assert rows(rec) == []


def whole_answer():
    """Every event up to the one with the stop_reason and the usage; message_stop has not come."""
    return invoke_events()[:3]


def test_an_invoke_stream_closed_after_its_whole_answer_is_recorded():
    """The answer was billed, its cache write too (review of #250)."""
    rec, c, _ = wrapped(invoke_events())
    stream = open_stream(c, "invoke")
    for _, _event in zip(range(3), stream):
        assert rows(rec) == []
    stream.close()
    stream.close()
    assert [(r[4], r[7], r[9]) for r in rows(rec)] == [("first_write", 3000, None)] and rows(rec)[0][8] > 0


@pytest.mark.parametrize("exc", [ConnectionResetError("reset"), KeyboardInterrupt()])
def test_an_invoke_stream_cut_after_its_whole_answer_is_recorded(exc):
    rec, c, _ = wrapped([*whole_answer(), exc])
    with pytest.raises(type(exc)):  # still the caller's error
        list(open_stream(c, "invoke"))
    assert [(r[4], r[7], r[9]) for r in rows(rec)] == [("first_write", 3000, None)] and rows(rec)[0][8] > 0


def test_an_answer_without_its_stop_reason_is_still_a_failure():
    rec, c, _ = wrapped(invoke_events(), [*invoke_events()[:2], ConnectionResetError("reset")])
    stream = open_stream(c, "invoke")
    for _, _event in zip(range(2), stream):
        pass
    stream.close()
    with pytest.raises(ConnectionResetError):
        list(open_stream(c, "invoke"))
    assert [r[9] for r in rows(rec)] == ["client_disconnected", "upstream_dropped"]


def test_a_whole_answer_of_another_model_is_not_recorded_when_closed():
    rec, c, _ = wrapped(invoke_events(model="nova"))
    stream = open_stream(c, "invoke", PROFILE)
    for _, _event in zip(range(3), stream):
        pass
    stream.close()
    assert rows(rec) == []


def test_a_converse_stream_left_at_message_stop_has_no_usage_to_record():
    """Usage comes only in `metadata`, after messageStop."""
    rec, c, _ = wrapped(*[converse_events(usage(write=3000))] * 2)
    for close in (False, True):
        stream = open_stream(c, "converse")
        for event in stream:
            if "messageStop" in event:
                break
        if close:
            stream.close()
    assert [r[9] for r in rows(rec)] == ["client_disconnected"]


@KINDS
def test_a_recorder_that_raises_leaves_a_row(kind, monkeypatch):
    rec, c, _ = wrapped(events_of(kind))
    monkeypatch.setattr(rec, "record", lambda *a, **kw: 1 / 0)
    assert len(list(open_stream(c, kind))) == len(events_of(kind))
    assert [r[9] for r in rows(rec)] == ["not_recorded"]
