import json

from prefixwise import fingerprint
from prefixwise.fingerprint import SEGMENT_MAX, SEGMENT_MIN_BYTES, Fingerprinter, mask_volatiles, segment_span


def test_canonical_equal_for_same_tool_different_key_order():
    fp = Fingerprinter()
    a = fp.fingerprint_block("tools", 0, {"b": 1, "a": 2})
    assert a.canonical == fp.fingerprint_block("tools", 0, {"a": 2, "b": 1}).canonical


def test_masked_hash_equal_for_volatile_system():
    fp = Fingerprinter()
    a = fp.fingerprint_block("system", 0, "Today is 2026-11-05, session abc123")
    b = fp.fingerprint_block("system", 0, "Today is 2026-11-06, session xyz789")
    assert a.raw != b.raw
    assert a.masked == b.masked


def test_hmac_replaces_bare_hash_for_short_blocks():
    fp = Fingerprinter(hmac_key=b"test-key")
    block = fp.fingerprint_block("user", 0, "hi")
    assert block.hmac is True
    fp2 = Fingerprinter(hmac_key=b"other-key")
    assert fp2.fingerprint_block("user", 0, "hi").raw != block.raw


def test_soft_tokens_never_hash_content():
    fp = Fingerprinter()
    a = fp.fingerprint_block("soft_tokens", 0, 128)
    b = fp.fingerprint_block("soft_tokens", 0, 128)
    assert a.raw == b.raw
    assert a.raw != fp.fingerprint_block("soft_tokens", 0, 256).raw


def test_mask_volatiles():
    assert mask_volatiles("2026-11-05 and 10:30 and id 123e4567-e89b-12d3-a456-426614174000") == \
        "<DATE> and <TIME> and id <ID>"


def test_dates_without_a_year_are_masked_and_numbers_next_to_month_words_are_not():
    from prefixwise.fingerprint import mask_volatiles
    for text in ("Today is Nov 12.", "12 November", "12. November", "Thursday, November 12", "on 3rd March"):
        assert "<DATE>" in mask_volatiles(text), text
    # Found by review: a number before a month-like word is not a date, so a change to it stays a
    # number change (not "a date or timestamp").
    for text in ("Rule 1 may be skipped", "max 5 mar", "top 40 Aug", "version 2.1 May release"):
        assert "<DATE>" not in mask_volatiles(text), text


# Segment digests: where inside a large system prompt or tool a change is.

def _span(fp, role, old, new):
    return segment_span(fp.fingerprint_block(role, 0, old).segments, fp.fingerprint_block(role, 0, new).segments)


def test_only_system_and_tool_blocks_of_2_kb_and_up_are_segmented():
    assert SEGMENT_MIN_BYTES == 2048
    fp = Fingerprinter()
    small = "x" * (SEGMENT_MIN_BYTES - 3)  # with its quotes, one byte short
    assert fp.fingerprint_block("system", 0, small).segments == ""
    assert fp.fingerprint_block("system", 0, small + "y").segments != ""
    assert fp.fingerprint_block("tools", 0, {"name": "t", "description": small}).segments != ""
    assert fp.fingerprint_block("messages", 0, {"role": "user", "content": small * 2}).segments == ""


def test_a_change_is_located_to_the_segment_that_holds_it():
    fp = Fingerprinter()
    text = "\n".join(f"line {i} of the prompt, with some words in it to fill it out" for i in range(100))
    edited = text.replace("line 70 of", "line 70 off")
    at = json.dumps(edited).index("off")
    off, span = _span(fp, "system", text, edited)
    assert off <= at < off + span and span <= 128
    assert _span(fp, "system", text, text) is None  # nothing changed
    grown = text + "\nand one more line at the end"
    off, span = _span(fp, "system", text, grown)
    assert off <= len(json.dumps(text)) - 1 < off + span  # where the closing quote was


def test_segments_per_block_are_capped_and_a_huge_block_is_still_located():
    fp = Fingerprinter()
    text = "\n".join(f"rule {i}: short" for i in range(60_000))  # ~1 MB in 60,000 lines
    block = fp.fingerprint_block("system", 0, text)
    assert block.segments.count(",") + 1 <= SEGMENT_MAX
    edited = text.replace("rule 59000: short", "rule 59000: long")
    at = json.dumps(edited).index("long")
    off, span = _span(fp, "system", text, edited)
    assert off <= at < off + span and span < len(text) // 50  # a segment, not the block


def test_segments_are_memoised_by_canonical_content():
    fp = Fingerprinter()
    text = "a long system prompt line\n" * 200
    first = fp.fingerprint_block("system", 0, text)
    assert fp.fingerprint_block("system", 3, text).segments is first.segments  # not cut again
    assert fp.fingerprint_block("system", 0, [text]).segments != first.segments  # other canonical bytes


def test_segment_digests_are_keyed_with_the_process_salt_and_left_out_of_identity(monkeypatch):
    text = "\n".join(f"Be concise. Rule {i}." for i in range(300))
    before = Fingerprinter().fingerprint_block("system", 0, text)
    monkeypatch.setattr(fingerprint, "_SEGMENT_SALT", b"another process")
    after = Fingerprinter().fingerprint_block("system", 0, text)

    def digests(b):
        return [p.split(".")[1] for p in b.segments.split("/")[2].split(",")]
    assert set(digests(before)).isdisjoint(digests(after))  # not a plain function of the text
    assert before == after  # the block hashes are untouched, and equality ignores the segments
    monkeypatch.setattr(fingerprint, "SEGMENT_SALT_ID", "0" * 16)  # what another process would carry
    edited = text.replace("Rule 250.", "Rule 250!")
    assert segment_span(before.segments, Fingerprinter().fingerprint_block("system", 0, edited).segments) is None
