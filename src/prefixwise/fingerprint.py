"""Canonical block fingerprinting (v2).

Split a rendered request into blocks in prefix order and store four
hashes per block:

- ``raw``: SHA-256 (or HMAC) over the exact bytes as sent. This is the
  only hash that can see TOOL_RESERIALIZE, which is defined as
  canonical-equal, raw-different. One exception, for Anthropic messages
  and system prompts: a string and a block holding only its type and text
  are first written as one form (proxy._anthropic_text_blocks), since
  Anthropic renders them as the same prompt, so their raw hash sees neither
  that difference nor the order of those two keys.
- ``canonical``: SHA-256 (or HMAC) over canonicalised bytes (sorted keys,
  fixed separators, NFC unicode). Whitespace between JSON tokens never
  counts (blocks are hashed from the parsed request), but whitespace
  inside a string is kept byte for byte: a string with a trailing
  newline, CRLF line endings, tabs or another indentation is a different
  canonical hash, as it is a different prompt to the model. In a tool
  block, the JSON Schema arrays that are sets (``required``, a list
  ``type``) are sorted too (``schema_sets``).
- ``masked``: hash over canonical bytes with volatile values masked out
  (dates, times, numbers, UUIDs, ids). A system block whose raw hash
  changed but whose masked hash is equal is VOLATILE_SYSTEM, not a
  SYSTEM_EDIT.
- ``unspaced``: hash over canonical bytes with every whitespace
  character inside strings removed (``unspaced_text``). It decides no
  cause; it only lets a verdict say that a changed block changed in
  whitespace alone (the ``whitespace_only`` detail), as a formatter or a
  serializer does.

A system or tool block of SEGMENT_MIN_BYTES or more also carries
``segments``: short digests of its lines (block_segments), keyed with a
random salt that lives only in this process, so a collector can say
where inside the block a change is (segment_span) between two turns this
process fingerprinted. They travel in the turn record (records.SEGMENTS_TAG);
the salt never does. They are not hashes of the block: they never decide a
cause, are never written to the ledger and are left out of a block's equality.

Hashes are stored, never raw prompts, by default.

Privacy: a bare hash of a short or predictable block (a four-word user
message, a boilerplate system line) is dictionary-guessable. When an
HMAC key is supplied, every hash of every block is an HMAC with the
per-install key (raw, canonical, masked and unspaced), and so is every other
digest of prompt content a record carries (details.py, records.py), except the
segment digests above: those are keyed with the per-process salt, never with
the per-install key, whether or not one is set.
(Until 0.12.7 only blocks of 256 bytes or less were keyed. A length
limit cannot be applied the same way to two blocks that are equal once
canonical or masked but differ in raw length, so one of them was keyed
and the other not, and they compared as different; and a long block
can be guessable too.)

Soft tokens / summaries are fingerprinted as distinct block types:
their content is never hashed as text. A soft-token block hashes
only its type and token count.
"""

from __future__ import annotations

import hashlib
import hmac as hmac_mod
import json
import re
import secrets
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field

BLOCK_ROLES = (
    "system",
    "system_dynamic",
    "tools",
    "messages",
    "tool_results",
    "user",
    "summary",
    "soft_tokens",
    "cached_content",  # Gemini: the name of the explicit cache a request reads (prefixwise.gemini)
)

# Masked hashes are memoised by canonical hash: an agent resends the same
# system prompt, tools and history every turn, and masking (six regex passes)
# was ~80% of the proxy's per-request CPU on long prompts. Bounded LRU. The
# unspaced hash is kept in the same entry, so it costs nothing on a repeat.
MASK_CACHE_ENTRIES = 32768

# Volatile values, masked for the `masked` hash. Dates in any common form (ISO, slash, "Nov 9, 2026",
# "09 Nov 2026", RFC 2822 with a weekday, the `date` command's "Sun Nov  9 04:10:00 UTC 2026"), with or
# without a time and a zone, all become one <DATE>, so a timestamp whose *format* or precision changes
# between turns still reads as the same prompt with a volatile value in it (volatile_system, which has a
# fix) and not as an edit (reported on Reddit, Nov 2026: a timestamp normalised to another format was
# `system_edit`, with no fix shown). Month and weekday names are whole words, so "Marker 10 2026" and
# "Monitor" are not dates; dotted numbers ("3.11.12", "192.168.1.10") are numbers, not dates.
_MONTH = (r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
          r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?(?![A-Za-z])")
_WEEKDAY = (r"\b(?:Mon(?:day)?|Tue(?:s(?:day)?)?|Wed(?:nesday)?|Thu(?:rs(?:day)?)?|Fri(?:day)?|Sat(?:urday)?"
            r"|Sun(?:day)?)\b,?\s+")
_CLOCK = r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*[AP]M)?"
_ZONE = r"(?-i:Z|z|UTC|GMT|[ECMP][SD]T|[+-]\d{2}:?\d{2})"
_TZ = rf"(?:\s*{_ZONE})?(?![A-Za-z])"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
# Without a year, only a capitalized month and a day of 1 to 31 make a date: "Rule 1 may be skipped",
# "max 5 mar" and "top 40 Aug" are not dates, and a number change there must not read as one.
_DAY31 = r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?(?!\d)"
_DATE_RE = re.compile(
    rf"(?<!\d)(?:{_WEEKDAY})?(?:"
    rf"\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}"                       # 2026-11-09, 2026/11/09
    rf"|\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{4}}"                      # 09/11/2026, 11-09-2026
    rf"|{_MONTH}\s+{_DAY}\s+{_CLOCK}(?:\s+{_ZONE})?\s+\d{{4}}"  # Sun Nov  9 04:10:00 UTC 2026 (`date`)
    rf"|{_MONTH}\s+{_DAY},?\s+\d{{4}}"                          # Nov 9, 2026
    rf"|{_DAY}\.?\s+{_MONTH},?\s+\d{{4}}"                      # 09 Nov 2026, 9. November 2026
    rf"|(?-i:{_MONTH})\s+{_DAY31}(?![\d:])"                    # November 12, Oct 31 (no year: a date
    rf"|(?<![\d.]){_DAY31}\.?\s+(?-i:{_MONTH})"                          # 12 November     that changes daily)
    rf")(?:(?:[T ]|,\s*|\s+at\s+)?{_CLOCK})?{_TZ}", re.IGNORECASE)
_DATE_HINT_RE = re.compile(r"\d")  # cheap test before the date pattern runs: every date has a digit
_TIME_RE = re.compile(rf"\b{_CLOCK}{_TZ}", re.IGNORECASE)
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX_ID_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
# Absolute paths (two or more segments; a URL's path is not one, since it follows a letter or a slash).
# Recognised and named, not masked: a path in a system prompt is as often an instruction ("never write
# to /etc/passwd") as an injected working directory, and an edit to the former must stay an edit. The
# kind lets the verdict say the prompt carries a path, which blocks reuse across sessions and machines.
_PATH_RE = re.compile(r"(?<![\w.:/\\])~?/[\w.@+%-]+(?:/[\w.@+%-]*)+|\b[A-Za-z]:\\[^\s\"'<>|,;]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_TOKEN_WITH_DIGIT_RE = re.compile(r"\b\w*\d\w*\b")

# (pattern, placeholder or None to only note the kind, kind): applied in this order.
_MASKS = ((_DATE_RE, "<DATE>", "date"), (_TIME_RE, "<TIME>", "time"), (_UUID_RE, "<ID>", "id"),
          (_HEX_ID_RE, "<ID>", "id"), (_PATH_RE, None, "path"), (_NUMBER_RE, "<N>", "number"),
          (_TOKEN_WITH_DIGIT_RE, "<ID>", "id"))  # abc123 / session-42 are ids, not stable words


# The fingerprinter hands the masks JSON text, where a line break in the prompt is the two characters
# `\n`. That puts the letter n right before a value at the start of a line, and most patterns here
# begin at a word boundary or look at the character before: `\nThu Nov 26 09:15:02 2026` kept its
# date, `\n/home/a/b` was not seen as a path, and `\n42` lost its `n` to the id mask. With
# json_text=True a mark is put after each escaped line break and tab for the masks to see as a
# boundary, and taken out again afterwards, so the escapes themselves stay in the masked text: a
# prompt that differs only in its line breaks is still a different prompt. (An escaped backslash
# followed by n, a literal backslash-n in the prompt, is not a line break and gets no mark.) JSON
# text holds no raw control character, so the mark cannot collide with the prompt's own text.
_ESCAPED_SPACE_RE = re.compile(r"(?<!\\)((?:\\\\)*)(\\[nrt])")
_BREAK_MARK = "\x00"


def _mark_breaks(text: str) -> str:
    if "\\" not in text:
        return text
    if "\\\\" not in text:  # no escaped backslash: every backslash-n, -r, -t is an escape (the usual case, and fast)
        for esc in ("\\n", "\\r", "\\t"):
            text = text.replace(esc, esc + _BREAK_MARK)
        return text
    return _ESCAPED_SPACE_RE.sub(r"\1\2" + _BREAK_MARK, text)


# Image and document data in JSON text: a string that is nothing but base64 (or a data: URL of it), 1 KB or
# longer. It is prompt content with no date or id in it, and the masks took about 0.3 s per MB finding
# "ids" and "numbers" there (#196), so they do not see it: it stays in the masked text as it is, and a
# changed image is a changed block, never a volatile value. A mark stands in for it meanwhile (JSON text
# holds no raw control character). Only a whole string: base64 in the middle of a text is masked as before.
_DATA_RE = re.compile(r'(?<=")(?:data:[\w.+-]+/[\w.+-]+(?:;[\w=.-]+)*,)?[A-Za-z0-9+/_-]{1024,}={0,2}(?=")')
_DATA_MARK = "\x01"


def _masking_json(text: str, mask) -> str:
    """mask(text), with JSON text's data strings kept out of it and its line breaks marked."""
    data = _DATA_RE.findall(text) if len(text) >= 1024 else []
    if data:
        text = _DATA_RE.sub(_DATA_MARK, text)
    masked = mask(_mark_breaks(text)).replace(_BREAK_MARK, "")
    if not data:
        return masked
    parts = masked.split(_DATA_MARK)
    return "".join(p + d for p, d in zip(parts, [*data, ""]))


def mask_volatiles_kinds(text: str, json_text: bool = False) -> tuple[str, tuple[str, ...]]:
    """(the text with volatile values replaced by placeholders, the kinds of value found, in order:
    date, time, id, path, number). The kinds are the only thing kept about the values; `path` is
    noted but not masked. json_text: the text is JSON (escaped line breaks), not the prompt itself."""
    if json_text:
        found: list[tuple[str, ...]] = []

        def mask(plain: str) -> str:
            masked, kinds = mask_volatiles_kinds(plain)
            found.append(kinds)
            return masked
        return _masking_json(text, mask), found[0]
    kinds: list[str] = []
    for pattern, token, kind in _MASKS:
        if pattern is _DATE_RE and not _DATE_HINT_RE.search(text):
            continue
        if token is None:
            if pattern.search(text):
                kinds.append(kind)
            continue
        text, n = pattern.subn(token, text)
        if n and kind not in kinds:
            kinds.append(kind)
    return text, tuple(kinds)


def mask_volatiles(text: str, json_text: bool = False) -> str:
    """Replace volatile values (dates, times, ids, numbers) with placeholders."""
    return mask_volatiles_kinds(text, json_text)[0]


# A token with both letters and digits (alice42, session-7f, build_2026b): an id, where a bare number is not.
_ALNUM_ID_RE = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*\d)\w+\b")
_ONLY = {"date": ((_DATE_RE, "<DATE>"),), "time": ((_TIME_RE, "<TIME>"),),
         "id": ((_UUID_RE, "<ID>"), (_HEX_ID_RE, "<ID>"), (_ALNUM_ID_RE, "<ID>")), "number": ((_NUMBER_RE, "<N>"),)}


def mask_only(text: str, kinds: frozenset, json_text: bool = False) -> str:
    """The text with only the given kinds of volatile value masked (e.g. {"date", "time"}), so two
    texts can be compared with one kind of difference allowed. For "id" a bare number is not an id
    (the full masking turns numbers into <N> first; here they must stay apart). json_text as in
    mask_volatiles_kinds."""
    if json_text:
        return _masking_json(text, lambda plain: mask_only(plain, kinds))
    for kind in ("date", "time", "id", "number"):
        if kind not in kinds:
            continue
        for pattern, token in _ONLY[kind]:
            if pattern is _DATE_RE and not _DATE_HINT_RE.search(text):
                continue
            text = pattern.sub(token, text)
    return text


# A `cache_control` object is a cache marker wherever it sits in a request (the APIs and the gateways
# put one on the request, a tool or its `function`, a system block, a message, a content block),
# except inside a payload, where it is the user's data: a tool's schema can have a property of that
# name, a structured-output schema too, and a tool call's input a field. Text that merely contains
# the word is neither. Not every payload is known: a tool's `input_examples`, or a tool call in a
# format with another field name (Bedrock's `toolUse.input`, Gemini's `functionCall.args`), is
# still walked, as before.
_PAYLOAD_KEYS = frozenset(("input_schema", "parameters", "arguments", "json_schema", "schema"))


def _is_payload(holder: dict, key: str) -> bool:
    return key in _PAYLOAD_KEYS or (key == "input" and str(holder.get("type") or "").endswith("tool_use"))


def cache_markers(value: object, out: list | None = None) -> list:
    """Every cache marker in a request (or a part of one), in order: the dict values of the
    `cache_control` keys that sit where a marker can."""
    out = [] if out is None else out
    if isinstance(value, dict):
        if isinstance(value.get("cache_control"), dict):
            out.append(value["cache_control"])
        for k, v in value.items():
            if k != "cache_control" and not _is_payload(value, k):
                cache_markers(v, out)
    elif isinstance(value, list):
        for v in value:
            cache_markers(v, out)
    return out


def without_cache_markers(value: object) -> object:
    """The value with its cache markers removed, for hashing: a marker says where to cache, not what
    the prompt is, and the usual pattern moves it to the newest message every turn. A `cache_control`
    inside a payload is content and stays."""
    if isinstance(value, dict):
        return {k: (v if _is_payload(value, k) else without_cache_markers(v))
                for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [without_cache_markers(v) for v in value]
    return value


# JSON Schema arrays that are sets: their order means nothing, and a client that builds them from a
# Python set sends them in a different order after a restart. Everything else keeps its order: enum,
# anyOf, items and the rest can mean something in order, and literal values are never touched.
_SCHEMA_TYPES = frozenset(("array", "boolean", "integer", "null", "number", "object", "string"))
_SCHEMA_LITERALS = frozenset(("default", "examples", "example", "const", "enum"))
_SCHEMA_NAME_MAPS = frozenset(("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"))


def schema_sets(value: object) -> object:
    """A tool definition with the JSON Schema arrays that are sets sorted: `required` (a list of
    strings in a schema object, one with `properties` or type object) and `type` (a list of type
    names). A copy; dict key order is left to the caller (canonical_bytes sorts it). A schema nested
    too deep to walk is returned as it is: never an error on the request path."""
    try:
        return _schema_sets(value)
    except RecursionError:
        return value


def _schema_sets(value: object) -> object:
    if isinstance(value, list):
        return [_schema_sets(v) for v in value]
    if not isinstance(value, dict):
        return value
    is_schema = "properties" in value or value.get("type") == "object"
    out = {}
    for key, v in value.items():
        if key in _SCHEMA_LITERALS:
            out[key] = v
        elif key in _SCHEMA_NAME_MAPS and isinstance(v, dict):
            out[key] = {name: _schema_sets(s) for name, s in v.items()}  # names map to schemas
        elif key == "required" and is_schema and isinstance(v, list) and all(isinstance(x, str) for x in v):
            out[key] = sorted(v)
        elif key == "type" and isinstance(v, list) and v and all(isinstance(x, str) and x in _SCHEMA_TYPES for x in v):
            out[key] = sorted(v)
        else:
            out[key] = _schema_sets(v)
    return out


# Whitespace is Unicode's White_Space: tab, line feed, vertical tab, form feed, carriage return, space,
# U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F, U+205F and U+3000. In canonical JSON
# (fixed separators, no indentation) the only whitespace is inside strings: the control characters among
# it as escapes (\t \n \u000b \f \r), the rest as the characters themselves. An escaped backslash
# followed by n is a literal backslash-n in the prompt, not a line break, and stays.
_WHITESPACE_ESCAPES = ("\\n", "\\r", "\\t", "\\f", "\\u000b")
_WHITESPACE_ESCAPE_RE = re.compile(r"(?<!\\)((?:\\\\)*)\\(?:[nrtf]|u000b)")


def unspaced_text(canonical: str) -> str:
    """Canonical JSON text (canonical_bytes, decoded) with every whitespace character inside its
    strings removed: spaces, tabs, line breaks of any kind, and the rest of Unicode's White_Space
    (above). Two blocks with the same unspaced text differ, if at all, only in whitespace inside
    their strings (object keys included): a re-indented JSON document carried as a string, a trailing
    newline, CRLF for LF, tabs for spaces. Only ever hashed, never parsed. (str.split() also splits on
    U+001C to U+001F, which are not White_Space, but canonical JSON never holds those as characters: it
    writes every control character as an escape, and those escapes are kept.)"""
    text = canonical.replace(" ", "")
    if "\\" in text:
        if "\\\\" not in text:  # no escaped backslash: every backslash starts an escape (the usual case, fast)
            for esc in _WHITESPACE_ESCAPES:
                text = text.replace(esc, "")
        else:
            text = _WHITESPACE_ESCAPE_RE.sub(r"\1", text)
    # What is left of the whitespace is outside ASCII (U+00A0, U+2028, ...): ASCII's other whitespace
    # characters are control characters, which canonical JSON always escapes.
    return text if text.isascii() else "".join(text.split())


def canonical_bytes(value: object) -> bytes:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    text = unicodedata.normalize("NFC", text)
    return text.encode("utf-8", "surrogatepass")


def raw_bytes(value: object) -> bytes:
    """Exact bytes as sent: JSON without key sorting, as the caller rendered it."""
    if isinstance(value, (str, bytes)):
        raw = value if isinstance(value, bytes) else value.encode("utf-8", "surrogatepass")
    else:
        raw = json.dumps(value, ensure_ascii=False).encode("utf-8", "surrogatepass")
    return raw


def _hash(data: bytes, hmac_key: bytes | None) -> str:
    if hmac_key:
        return hmac_mod.new(hmac_key, data, hashlib.sha256).hexdigest()
    return hashlib.sha256(data).hexdigest()


# Segment digests: where inside a large block a change is. A system prompt or a tool of
# SEGMENT_MIN_BYTES or more (canonical bytes) is cut into segments: its lines (a line break is the
# two-character escape in its JSON), a long line in pieces, short ones merged, each at most `grain`
# bytes. `grain` is a power of two chosen from the block's length so a block has at most about
# SEGMENT_MAX segments (the last one takes whatever is left beyond that). Each segment gets a short
# HMAC with _SEGMENT_SALT, a random key made when the process starts, never written anywhere and
# never sent: a digest of a short line ("Be concise.") is then not guessable from a dictionary, with
# or without a per-install key. SEGMENT_SALT_ID, an unrelated random id, travels with the digests,
# so two blocks are compared segment by segment only when one process made both. The cuts depend
# only on the bytes before them, so two blocks that agree up to a point are cut alike up to there.
SEGMENT_MIN_BYTES = 2048
SEGMENT_MAX = 256
SEGMENT_ROLES = frozenset(("system", "system_dynamic", "tools"))
SEGMENT_CACHE_ENTRIES = 1024  # memoised by canonical hash; an entry is at most ~5 kB
_SEGMENT_MIN_GRAIN = 64
_SEGMENT_DIGEST_HEX = 12  # 48 bits: enough to tell two segments of one block apart
_SEGMENT_SALT = secrets.token_bytes(32)
SEGMENT_SALT_ID = secrets.token_hex(8)


def _segment_ends(canon: bytes, grain: int) -> list[int]:
    """The end offset of each segment of canonical bytes (see above)."""
    ends: list[int] = []
    start = pos = 0
    n = len(canon)
    while pos < n:
        nl = canon.find(b"\\n", pos)
        line_end = n if nl < 0 else nl + 2
        while pos < line_end:  # the line, in pieces of at most `grain` bytes
            piece_end = min(line_end, pos + grain)
            if piece_end - start > grain:  # the open segment is full: close it before this piece
                ends.append(pos)
                start = pos
            pos = piece_end
    ends.append(n)
    if len(ends) > SEGMENT_MAX:
        ends = ends[:SEGMENT_MAX - 1] + [n]
    return ends


def block_segments(canon: bytes) -> str:
    """A block's segment digests, as BlockFingerprint.segments holds them:
    `salt id/grain/end.digest,end.digest,...`, ends in bytes from the start of the canonical bytes."""
    grain = _SEGMENT_MIN_GRAIN
    while grain * SEGMENT_MAX < 2 * len(canon):
        grain *= 2
    salt, out, start = _SEGMENT_SALT, [], 0
    for end in _segment_ends(canon, grain):
        digest = hmac_mod.new(salt, canon[start:end], hashlib.sha256).hexdigest()[:_SEGMENT_DIGEST_HEX]
        out.append(f"{end}.{digest}")
        start = end
    return f"{SEGMENT_SALT_ID}/{grain}/{','.join(out)}"


def _parse_segments(segments: str) -> tuple[str, str, list[tuple[int, str]]] | None:
    try:
        salt_id, grain, body = segments.split("/")
        pairs = [(int(end), digest) for end, digest in (p.split(".") for p in body.split(","))]
    except ValueError:
        return None
    return salt_id, grain, pairs


_HEX = frozenset("0123456789abcdef")


def segments_well_formed(segments: str) -> bool:
    """Whether a string is a block's segment digests as block_segments makes them, at most SEGMENT_MAX
    of them: what a collector checks in a record from another process (so the string it keeps is
    bounded, about 5.4 kB for a 1 MB block)."""
    parsed = _parse_segments(segments) if isinstance(segments, str) else None
    if parsed is None:
        return False
    salt_id, grain, pairs = parsed
    if not (0 < len(salt_id) <= 32 and set(salt_id) <= _HEX) or not (grain.isdigit() and len(grain) <= 10):
        return False
    g = int(grain)
    if g < _SEGMENT_MIN_GRAIN or g & (g - 1) or not 0 < len(pairs) <= SEGMENT_MAX:
        return False
    ends = [end for end, _ in pairs]
    return (all(a < b for a, b in zip([0] + ends, ends)) and ends[-1] < 1 << 40
            and all(len(d) == _SEGMENT_DIGEST_HEX and set(d) <= _HEX for _, d in pairs))


def segment_span(old: str, new: str) -> tuple[int, int] | None:
    """(offset, length) in bytes of the first segment of `new` that differs from `old`, the two being
    one block's segment digests on two turns; the first changed byte is in it. None when either has
    none, they were made under different salts or grains, or they do not differ: no range, never a
    wrong one. A block cut short at a segment's end gives the offset where it ends, with length 0."""
    a, b = _parse_segments(old) if old else None, _parse_segments(new) if new else None
    if a is None or b is None or a[:2] != b[:2]:
        return None
    a_segs, b_segs = a[2], b[2]
    start = 0
    for (a_end, a_digest), (b_end, b_digest) in zip(a_segs, b_segs):
        if (a_end, a_digest) != (b_end, b_digest):
            return start, b_end - start
        start = b_end
    if len(b_segs) > len(a_segs):
        return start, b_segs[len(a_segs)][0] - start
    if len(b_segs) < len(a_segs):
        return start, 0
    return None


@dataclass
class BlockFingerprint:
    role: str
    index: int
    raw: str
    canonical: str
    masked: str
    byte_length: int
    hmac: bool = False
    # Kinds of volatile value the block carries ("date", "time", "id", "path", "number"), from the
    # masking (path: recognised, not masked); never the values. Lets a volatile_system verdict say
    # what to move or drop.
    volatile: list[str] = field(default_factory=list)
    # First-divergence position in tokens is filled by the caller when a
    # tokenizer is available; None means "not measured", never a guess.
    token_estimate: int | None = None
    # Rebuilt by the edge from a provider's response (a message thread's reply, prefixwise.threads), not
    # sent by the client: its bytes are the API's JSON, and the client's own copy of it has its block
    # fields in the client's order. Such a block is compared by `rendered`, not bytes.
    rebuilt: bool = False
    # An assistant message as the provider renders it (rendered_bytes): set on the assistant messages of
    # requests of a conversation that uses a message thread; "" elsewhere.
    rendered: str = ""
    # Hash over the canonical bytes with every whitespace character inside strings removed
    # (unspaced_text), keyed like the others. Only says that a changed block changed in whitespace alone;
    # "" from an edge older than this field (0.13.0 and before), which then gets no such detail.
    unspaced: str = ""
    # A large system or tool block's segment digests (block_segments), keyed with this process's salt:
    # where inside the block a change is (segment_span). "" for every other block. Not part of the
    # block's identity (two fingerprints of one block compare equal under any salt). On the wire it
    # rides in `volatile` (records.SEGMENTS_TAG), never as a key of its own.
    segments: str = field(default="", compare=False, repr=False)


@dataclass
class Fingerprinter:
    """Per-install fingerprinter. Supply hmac_key to key every hash (guessable blocks stay private)."""

    hmac_key: bytes | None = None
    _masked_cache: OrderedDict = field(default_factory=OrderedDict, repr=False, compare=False)
    _cache_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _segment_cache: OrderedDict = field(default_factory=OrderedDict, repr=False, compare=False)

    def _derived(self, canon: bytes, canon_hash: str) -> tuple[str, tuple[str, ...], str]:
        """(masked hash, kinds of volatile value found, unspaced hash), memoised by canonical hash."""
        # canon_hash already depends on the key, so it is a safe cache key for either mode.
        with self._cache_lock:
            hit = self._masked_cache.get(canon_hash)
            if hit is not None:
                self._masked_cache.move_to_end(canon_hash)
                return hit
        canon_text = canon.decode("utf-8", "surrogatepass")
        text, kinds = mask_volatiles_kinds(canon_text, json_text=True)
        unspaced = unspaced_text(canon_text)
        entry = (_hash(text.encode("utf-8", "surrogatepass"), self.hmac_key), kinds,
                 # (no whitespace in it at all: the canonical hash is the unspaced one)
                 canon_hash if unspaced == canon_text else _hash(unspaced.encode("utf-8", "surrogatepass"),
                                                                  self.hmac_key))
        with self._cache_lock:
            self._masked_cache[canon_hash] = entry
            if len(self._masked_cache) > MASK_CACHE_ENTRIES:
                self._masked_cache.popitem(last=False)
        return entry

    def _segments(self, canon: bytes, canon_hash: str) -> str:
        """block_segments(canon), memoised by canonical hash (and salt: a test can change it)."""
        key = (SEGMENT_SALT_ID, canon_hash)
        with self._cache_lock:
            hit = self._segment_cache.get(key)
            if hit is not None:
                self._segment_cache.move_to_end(key)
                return hit
        segments = block_segments(canon)
        with self._cache_lock:
            self._segment_cache[key] = segments
            if len(self._segment_cache) > SEGMENT_CACHE_ENTRIES:
                self._segment_cache.popitem(last=False)
        return segments

    def fingerprint_block(self, role: str, index: int, value: object) -> BlockFingerprint:
        if role == "soft_tokens":
            # Never hash soft-token content as text: hash type + count only.
            count = value if isinstance(value, int) else len(value)  # type: ignore[arg-type]
            payload = canonical_bytes({"type": "soft_tokens", "count": count})
            digest = _hash(payload, self.hmac_key)
            return BlockFingerprint(role=role, index=index, raw=digest, canonical=digest,
                                    masked=digest, byte_length=len(payload), hmac=bool(self.hmac_key),
                                    unspaced=digest)
        raw = raw_bytes(value)
        # A tool's schema sets (`required`, a `type` list) in another order are the same tool.
        canon = canonical_bytes(schema_sets(value) if role == "tools" else value)
        # With a key, every hash is keyed: all four, whatever the block's length (see the module's
        # note on privacy for why there is no length limit).
        key = self.hmac_key
        canon_hash = _hash(canon, key)
        masked, kinds, unspaced = self._derived(canon, canon_hash)
        segments = (self._segments(canon, canon_hash)
                    if role in SEGMENT_ROLES and len(canon) >= SEGMENT_MIN_BYTES else "")
        return BlockFingerprint(
            role=role, index=index,
            raw=_hash(raw, key), canonical=canon_hash, masked=masked,
            byte_length=len(raw), hmac=bool(key), volatile=list(kinds), unspaced=unspaced,
            segments=segments,
        )

    def fingerprint_blocks(self, blocks: list[tuple[str, object]]) -> list[BlockFingerprint]:
        return [self.fingerprint_block(role, i, value) for i, (role, value) in enumerate(blocks)]

    def rendered_hash(self, value: object) -> str:
        """rendered_bytes' hash, keyed like every other with a per-install key."""
        return _hash(rendered_bytes(value), self.hmac_key)

    def prefix_hash(self, fingerprints: list[BlockFingerprint]) -> str:
        joined = "".join(f.canonical for f in fingerprints).encode("utf-8", "surrogatepass")
        return _hash(joined, self.hmac_key)


# Blocks whose `input` is free JSON the model wrote: rendered into the prompt as written, so the order
# of its keys is part of the prompt (Anthropic's caching page: unstable key order in tool_use blocks
# breaks the cache).
_TOOL_CALLS = ("tool_use", "server_tool_use", "mcp_tool_use")
_AS_WRITTEN = "\x00as-written"  # (a key no JSON object of the API's carries)


def rendered_bytes(value: object) -> bytes:
    """A message as the provider renders it, for comparing a reply the edge rebuilt from a response with
    the client's copy of it. The keys of the message, of its blocks and of every object the API defines
    are put in one order (an SDK serializes them in its own); every value is kept as given, with no
    normalization; and a tool call's `input` is kept exactly as written, its key order included."""
    def walk(v):
        if isinstance(v, dict):
            return {k: ({_AS_WRITTEN: json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)}
                        if k == "input" and v.get("type") in _TOOL_CALLS else walk(x)) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v
    return json.dumps(walk(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=str).encode("utf-8", "surrogatepass")


def block_hash(value: object) -> str:
    """Backwards-compatible helper: canonical SHA-256 of a value."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def fingerprint_blocks(blocks: list[tuple[str, object]], hmac_key: bytes | None = None) -> list[BlockFingerprint]:
    return Fingerprinter(hmac_key=hmac_key).fingerprint_blocks(blocks)


def prefix_hash(fingerprints: list[BlockFingerprint]) -> str:
    joined = "".join(f.canonical for f in fingerprints).encode("utf-8", "surrogatepass")
    return hashlib.sha256(joined).hexdigest()
