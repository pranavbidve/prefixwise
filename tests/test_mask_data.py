"""Image and document data is not searched for dates, ids and numbers (#196: 0.3 s per MB)."""

import base64
import json
import random
import time

import pytest

from prefixwise.fingerprint import Fingerprinter, mask_only, mask_volatiles, mask_volatiles_kinds


def data(n=3000, seed=1):
    return base64.b64encode(random.Random(seed).randbytes(n)).decode()


def js(value):
    return json.dumps(value, separators=(",", ":"))


WRAPPED = {
    "anthropic": lambda d: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": d}},
    "converse": lambda d: {"type": "document", "document": {"format": "pdf", "source": {"bytes": d}}},
    "openai": lambda d: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + d}},
    "openai_file": lambda d: {"type": "file", "file": {"file_data": "data:application/pdf;base64," + d}},
    "gemini": lambda d: {"inlineData": {"mimeType": "image/png", "data": d}},
}


@pytest.mark.parametrize("shape", WRAPPED)
@pytest.mark.parametrize("urlsafe", [False, True])
def test_data_is_kept_and_not_searched(shape, urlsafe):
    d = data().replace("+", "-").replace("/", "_") if urlsafe else data()
    text = js({"a": WRAPPED[shape](d)})
    # (the word "base64" of a `type` was always masked as an id: only the data is left alone)
    kept = text.replace(':"base64"', ':"<ID>"')
    assert mask_volatiles_kinds(text, json_text=True) == (kept, ("id",) if kept != text else ())
    assert mask_only(text, frozenset(("date", "time", "id", "number")), json_text=True) == kept


def test_the_text_around_data_is_masked_as_before():
    def block(d):
        return js([{"text": "Today is 2026-11-26.\n42 items for session-7f at /home/a/b"}, WRAPPED["anthropic"](d),
                   {"text": "then 09:15:02"}, WRAPPED["converse"](d), {"n": 7}])
    d1, d2 = data(seed=1), data(seed=2)
    masked, kinds = mask_volatiles_kinds(block(d1), json_text=True)
    short, short_kinds = mask_volatiles_kinds(block("AAAA"), json_text=True)  # no data: the masks see it all
    assert masked == short.replace('"AAAA"', f'"{d1}"')
    assert kinds == short_kinds == ("date", "time", "path", "number", "id")
    assert mask_volatiles(block(d2), json_text=True) == masked.replace(d1, d2)  # each put back in its place


def test_several_data_strings_go_back_in_order():
    ds = [data(seed=i) for i in range(5)]
    text = js([WRAPPED["openai"](d) for d in ds])
    assert mask_volatiles(text, json_text=True) == text


@pytest.mark.parametrize("value", [
    data(600)[:1000],                                    # short: as before
    "see " + data(),                                     # text with base64 in it
    data() + " and 2026-11-26",
    '{"data": "' + data() + '"}'])                       # JSON inside a string: not a string of its own
def test_what_is_not_a_whole_data_string_is_masked_as_before(value):
    masked = mask_volatiles(js({"v": value}), json_text=True)
    assert masked == mask_volatiles(js({"v": value}))  # (no line breaks in it: the plain masks)
    assert masked != js({"v": value})


def test_text_that_is_not_json_is_masked_as_before():
    assert mask_volatiles('"' + data() + '"') != '"' + data() + '"'


def test_a_changed_image_is_a_changed_block_in_every_hash():
    fp = Fingerprinter()
    a, b = (fp.fingerprint_block("user", 0, WRAPPED["anthropic"](data(seed=s))) for s in (1, 2))
    assert a.raw != b.raw and a.canonical != b.canonical and a.masked != b.masked
    plain = fp.fingerprint_block("user", 0, WRAPPED["gemini"](data()))
    assert plain.volatile == []


def test_a_changed_image_whose_tokens_all_mask_alike_is_not_volatile():
    """Data of one long word with digits: the id mask made any two of them equal, so the change read as a
    volatile value."""
    a, b = "a1" * 1000, "b2" * 1000
    fp = Fingerprinter()
    x, y = (fp.fingerprint_block("user", 0, WRAPPED["anthropic"](d)) for d in (a, b))
    assert x.masked != y.masked


def test_masking_data_is_fast():
    text = js(WRAPPED["anthropic"](data(6_000_000)))  # 8 MB: 1 s with every mask run over it
    best = min(_timed(text) for _ in range(3))
    assert best < 0.5


def test_almost_data_does_not_backtrack():
    for tail in (" ", "\\", "!"):
        assert _timed(js({"v": data(3_000_000) + tail}) * 2) < 30


def _timed(text):
    started = time.perf_counter()
    mask_volatiles_kinds(text, json_text=True)
    return time.perf_counter() - started
