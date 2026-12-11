"""The turn record: what the edge hands the collector, and all the collector needs.

Prefixwise has two halves. The **edge** sits where the request is (the proxy, `prefixwise.wrap`,
the LiteLLM callback): it fingerprints the request, reads the response's usage, and emits one
record per turn. The **collector** (`prefixwise.collector`) compares each record with the
previous turn of its conversation, names the cause, prices it and writes the ledger. In one
process (`prefixwise serve`, `prefixwise.wrap`) the edge calls the collector directly; across
machines the same record travels over the wire (`prefixwise.transport`).

A record never holds prompt text: blocks are hashes (`prefixwise.fingerprint`), the facts are
hashes, positions and counts (`prefixwise.details`) and what the conversation waited on (a label, or a
tool's name: WAITED_TAG), the usage is the provider's token counts.
Request parameters that affect the prompt are carried as digests of their values (`param_fingerprint`),
and so is `prompt_cache_key`: only equality is ever asked of them. `TurnRecord.to_dict()` /
`from_dict()` are its wire form; `RECORD_VERSION` changes when a field's meaning does, and a
collector refuses a version it does not know rather than guess. A collector also refuses a field it
does not know, so a new field is left out when it holds its default (an older collector then still
reads the record), and a block's unspaced hash, which every block carries, travels inside a field an
older collector already reads (UNSPACED_TAG), as do a large block's segment digests (SEGMENTS_TAG),
the marker on a Responses request's top-level instructions (INSTRUCTIONS_TAG), what the conversation
waited on (WAITED_TAG), the marker of Anthropic's async wait tool (WAIT_TOOL_TAG), and the request's owner
and the edge that saw it (ROW_TAGS: labels the gateway or the caller chose, and a name and version, never prompt text).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import asdict, dataclass, field, fields

from .details import TOOL_NAME, WAIT_TOOL_VALUES, Facts, valid_waited_on
from .fingerprint import BlockFingerprint, segments_well_formed

RECORD_VERSION = 1

# A block's unspaced hash (after 0.13.0) travels in the block's `volatile` list as one more string,
# UNSPACED_TAG + the 64-character digest, not as a key of its own. A collector up to 0.13.0 refuses a
# block with a key it does not know (the whole record is rejected and lost), and every block carries
# this hash; but it reads `volatile` as a list of strings and only ever looks for the kinds it knows
# in it, so it accepts the record and ignores the entry. A volatile kind is a plain word, never
# containing ':', so the tag cannot be taken for one. from_dict takes the entry back out.
UNSPACED_TAG = "unspaced:"
# A large system or tool block's segment digests (BlockFingerprint.segments, after 0.13.2) travel the
# same way, as SEGMENTS_TAG + the string: a collector up to 0.13.2 accepts the record and ignores the
# entry (no range), a later one takes it back out and reports where inside the block a change is. The
# digests are keyed with a salt that never leaves the edge's process; the salt id that comes with them
# tells the collector which turns it may compare. At most SEGMENT_MAX (256) segments a block: the entry
# is about 2.3 kB for a 30 kB system prompt and at most ~7 kB for any block (fingerprint.segments_well_formed).
SEGMENTS_TAG = "segments:"
# A Responses request's top-level instructions (Facts.instructions, after 0.13.2) are marked the same way:
# INSTRUCTIONS_TAG, exactly, in the `volatile` list of the record's first system block, which is their own
# block and holds their size (byte_length), never as a facts key, which a collector up to 0.13.2 refuses.
# Such a collector accepts the record and ignores the entry (it records no instructions_uncached finding);
# a later one takes it back out. A marker, never text.
INSTRUCTIONS_TAG = "instructions:top-level"
# What the conversation waited on (Facts.waited_on, after 0.14.0) travels the same way: WAITED_TAG + the label
# in the `volatile` list of the record's last block, never as a facts key, which a collector up to 0.14.0
# refuses. Such a collector accepts the record and ignores the entry; a later one takes it back out. A label
# from a fixed set or a tool's name (details.valid_waited_on), never text.
WAITED_TAG = "waited:"
# Anthropic's async wait tool (Facts.wait_tool, after 0.15.0) travels the same way: WAIT_TOOL_TAG + its value (one of
# details.WAIT_TOOL_VALUES: the request declares the wait tool, or also answers a wait call) in the `volatile` list of
# the record's first block, never as a facts key, which a collector up to 0.15.0 refuses. A marker, never text.
WAIT_TOOL_TAG = "wait-tool:"
# The request's owner (team, org, project) and the edge that saw it (after 0.15.0) travel the same way: one tag each,
# ROW_TAGS[name] + the value, in the `volatile` list of the record's first block, never as record fields: the edge is
# set on every record, and a collector up to 0.15.0 refuses a field it does not know, so it would refuse them all. Such
# a collector accepts the record and ignores the tags; a later one takes them back out. A failure record has no blocks
# of its own, so its tags ride on one block made to carry them (CARRIER_ROLE, all-zero hashes, no bytes): a collector up
# to 0.15.0 sends a failure record only to its failure path, which never reads blocks, and a later one takes the block
# back out. Owner names are the labels the gateway or the caller chose (owner_label), an edge is its name and version
# (valid_edge): never text from a prompt.
ROW_TAGS = {"team": "team:", "org": "org:", "project": "project:", "edge": "edge:"}
CARRIER_ROLE = "carrier"
_ZERO = "0" * 64
# The facts that travel only in `volatile`, by their tag: a record that sends one as a facts key is refused.
VOLATILE_FACTS = {"instructions": INSTRUCTIONS_TAG, "waited_on": WAITED_TAG, "wait_tool": WAIT_TOOL_TAG}


# An owner label (team, org, project) is kept only when it is a plain label, by the rule for a tool's name in
# waited_on: 64 characters at most of letters, digits, `_`, `.` and `-`. Anything else is dropped, never rewritten.
LABEL = TOOL_NAME
# An edge: its name, and its version after one `/` (litellm/1.113.2, prefixwise-proxy/0.15.0, import-gateway).
EDGE = re.compile(r"[A-Za-z0-9_.\-]{1,64}(/[A-Za-z0-9_.+\-]{1,64})?")


def owner_label(value) -> str | None:
    """An owner label as the row stores it: the value itself when it is a plain label (LABEL), else None."""
    return value if isinstance(value, str) and LABEL.fullmatch(value) else None


def valid_edge(value) -> bool:
    return isinstance(value, str) and EDGE.fullmatch(value) is not None


# What each of ROW_TAGS must be to travel, or to be accepted.
def _is_label(value) -> bool:
    return owner_label(value) is not None


_VALID_TAG = {"team": _is_label, "org": _is_label, "project": _is_label, "edge": valid_edge}


def _take_marker(blocks: list, tag: str, at: int | None, valid, what: str) -> str | None:
    """The value after `tag` of the one `volatile` entry that starts with it, taken out of its block; None when no
    block carries one. Refused when it is repeated, on any block but `at`, or not `valid`."""
    found = [(i, k) for i, b in enumerate(blocks) for k in b.volatile if k.startswith(tag)]
    if not found:
        return None
    (i, entry), = found if len(found) == 1 else [(None, None)]
    if i is None or i != at or not valid(entry[len(tag):]):
        raise RecordError(f"{what} is malformed, repeated, or not on the block it belongs on")
    blocks[i].volatile = [k for k in blocks[i].volatile if k != entry]
    return entry[len(tag):]

# Prompt-affecting request parameters the classifier compares (RequestSnapshot.params). A change
# in one of these re-renders the prompt without changing any block.
PARAM_KEYS = ("tool_choice", "thinking", "reasoning", "output_format",
              # Anthropic's current home of the effort level and the structured-output format
              # (output_format is the older field), and its context-editing settings
              "output_config", "context_management",
              # Chat Completions structured outputs: the schema is rendered into the prompt
              "response_format",
              # SGLang leaves extra_key out of its KV-event hashes, so a change must be seen here
              # (cache_salt is in them)
              "extra_key",
              "text_format", "text", "verbosity",
              # self-hosted engines render the prompt through a chat template: its arguments
              # (enable_thinking on Qwen3) and a per-request template change the rendered prompt
              # (on Qwen3 a 4-token tail; on others possibly the prefix). Compared as a whole: a
              # client that sends the same kwargs every turn sees no change
              "chat_template_kwargs", "chat_template",
              # Fields that change the engine's cache key or the rendered prompt while every block
              # stays the same: reasoning_effort (vLLM passes it to the chat template, and writes it
              # into gpt-oss's system message); image and video processing options (token counts,
              # media hashes); SGLang's LoRA adapter (its radix key); RAG documents and
              # continue_final_message (rendered by the template). Not cache_salt yet: the E1 harness
              # forces its retry misses with a fresh salt, so comparing it needs that harness changed
              # and re-run live first.
              "reasoning_effort", "mm_processor_kwargs", "media_io_kwargs", "lora_path",
              "documents", "continue_final_message")


def param_fingerprint(value, key: bytes | None = None) -> str:
    """A request parameter's value, as a record carries it: a digest of its canonical JSON. The
    classifier and the sub-reasons only ask whether a value changed, and a value can hold text
    (a tool name in tool_choice, a schema in text.format), so the value itself never leaves. With
    the per-install key the digest is keyed, so a short value cannot be guessed from it."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8", "surrogatepass")
    if key:
        return hmac.new(key, data, hashlib.sha256).hexdigest()[:32]
    return hashlib.sha256(data).hexdigest()[:32]


class RecordError(ValueError):
    """A record the collector cannot accept (unknown version, missing or malformed fields)."""


@dataclass
class TurnRecord:
    # -- identity --------------------------------------------------------------------------
    provider: str  # anthropic | openai (any OpenAI-compatible server) | gemini (generateContent)
    api: str  # chat | responses
    model: str  # as requested
    session_id: str
    agent_id: str
    request_id: str
    task_id: str | None = None
    session_is_user: bool = False  # the session id is an end-user id, not a conversation id
    # No conversation id came with the request: the session is the edge's default (or an end-user
    # id) and holds every conversation that named none. A new opening message there is a new
    # conversation, not an edit of the previous one.
    session_shared: bool = False
    fork_of: str | None = None  # X-Prefixwise-Fork-Of
    compaction_event: bool = False
    stream: bool = False
    previous_response_id: str | None = None  # OpenAI Responses: a stitched turn
    # Anthropic message threads: a continue request whose previous response this edge never saw, so
    # the conversation it stands for is not known (the blocks are only its new messages)
    thread_start_unseen: bool = False
    # -- the request, as the provider received it (no text) ---------------------------------
    blocks: list[BlockFingerprint] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    has_breakpoint: bool = False  # Anthropic cache_control anywhere
    ttl_seconds: float | None = None  # the cache lifetime that applies to this request
    facts: Facts = field(default_factory=Facts)  # positions, per-message hashes, write counts
    fixes_applied: list[str] = field(default_factory=list)
    # Who placed the request's cache markers, where that is known and is not the client: "litellm" when
    # the LiteLLM callback saw markers in the body LiteLLM sent and none in the caller's messages (its
    # cache_control_injection_points). None otherwise. Named in the rebuild overhang's fix.
    cache_markers_from: str | None = None
    # A note the edge adds to the evidence of a verdict on an unchanged prompt that was written to the cache again
    # (the LiteLLM callback: LiteLLM before 1.114 did that on Vertex AI's Claude by /v1/messages). Never on the wire:
    # only a collector in the same process (prefixwise.sdk.Recorder) sees it, and a remote one adds no note.
    gateway_note: str | None = None
    # Who the request belongs to (GLOSSARY.md: Owner), as the edge knows it: the X-Prefixwise-Team, -Org and -Project
    # headers, or a gateway's own key metadata (LiteLLM's team, organization and project). Plain labels only
    # (owner_label); None when nothing names one.
    team: str | None = None
    org: str | None = None
    project: str | None = None
    # The edge that saw the request, with its version (valid_edge): litellm/1.113.2, prefixwise-proxy/0.15.0.
    edge: str | None = None
    sent_at: float = 0.0  # unix time the request was sent (the gap is measured to it)
    # -- the engine join, when the edge subscribes to KV events ------------------------------
    engine: str | None = None  # vllm | sglang | None
    engine_caches: int = 1
    engine_verdict: list | None = None  # [evicted_blocks, resident_blocks, routed] or None
    engine_block: int | None = None  # tokens per KV block (page), from the engine's events; None if unseen
    # -- the response ---------------------------------------------------------------------
    status: int = 200
    error: str | None = None  # set on a failure record (no verdict)
    usage: dict = field(default_factory=dict)
    response_model: str | None = None  # the model the provider says answered (priced by it)
    # Google Cloud (Vertex AI): the location the request was sent to (global, us, eu, us-east5), from
    # its URL or the client's region. It sets the price; no model id names it. None elsewhere.
    vertex_location: str | None = None
    # Azure: the zone the request's deployment is declared in (global, us, eu, apac:
    # PREFIXWISE_AZURE_DEPLOYMENTS), and the model declared behind it, if any (priced when the model
    # the response names has no rate). They set the price; nothing in the request or response says
    # them. None for an undeclared deployment and elsewhere.
    azure_zone: str | None = None
    azure_model: str | None = None
    # Azure: the deployment as sent, when it is not `model` (the deployment path's URL names it, the body
    # another): a response that echoes it names no model. Carried only with the fields above.
    azure_deployment: str | None = None
    # Server-side fallback: the model the request asked for, when a fallback model answered (then
    # `model` is the model that answered, whose lane and cache the turn is)
    fallback_from: str | None = None
    response_id: str | None = None
    native_reason: str | None = None  # the provider's own cache-miss reason, if it gave one
    latency_ms: float | None = None  # upstream time
    overhead_ms: float | None = None  # the edge's own time
    done_at: float = 0.0  # unix time the response completed
    version: int = RECORD_VERSION

    @property
    def failed(self) -> bool:
        return self.status >= 400 or self.error is not None

    # -- wire form -------------------------------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)  # deep copies: nested lists are not shared with the record
        # Added in 0.11.4 and almost always False: left out then, so a 0.11.3 collector still reads the record.
        # no_prefix_cache (0.11.7) likewise.
        for name in ("session_unprotected", "no_prefix_cache", "continuation"):  # (continuation: Gemini, 0.13.0)
            if not d["facts"].get(name):
                d["facts"].pop(name, None)
        # session_shared likewise: left out when False, so an older collector still reads those records
        # (it refuses a record that carries it: upgrade the collector before the edges).
        if not d.get("session_shared"):
            d.pop("session_shared", None)
        # thread_start_unseen and fallback_from (after 0.12.8) likewise.
        if not d.get("thread_start_unseen"):
            d.pop("thread_start_unseen", None)
        if d.get("fallback_from") is None:
            d.pop("fallback_from", None)
        if d.get("cache_markers_from") is None:  # likewise (after 0.13.2): only the LiteLLM callback sets it
            d.pop("cache_markers_from", None)
        d.pop("gateway_note", None)  # never sent: for a collector in the same process only
        if d.get("vertex_location") is None:  # likewise (after 0.12.8): only Google Cloud requests carry it
            d.pop("vertex_location", None)
        for name in ("azure_zone", "azure_model", "azure_deployment"):  # likewise: only declared Azure deployments
            if d.get(name) is None:
                d.pop(name, None)
        for b in d["blocks"]:  # a block's `rebuilt` and `rendered` (after 0.12.8) likewise
            if not b.get("rebuilt"):
                b.pop("rebuilt", None)
            if not b.get("rendered"):
                b.pop("rendered", None)
            unspaced = b.pop("unspaced", "")  # (after 0.13.0) in `volatile`: see UNSPACED_TAG
            if unspaced:
                b["volatile"] = [*b["volatile"], UNSPACED_TAG + unspaced]
            segments = b.pop("segments", "")  # (after 0.13.2) likewise: see SEGMENTS_TAG
            if segments:
                b["volatile"] = [*b["volatile"], SEGMENTS_TAG + segments]
        marked = d["facts"].pop("instructions", False)  # (after 0.13.2) in `volatile`: see INSTRUCTIONS_TAG
        target = next((b for b in d["blocks"] if b.get("role") == "system"), None)
        if marked and self.api == "responses" and target is not None:  # (instructions have their block)
            target["volatile"] = [*target["volatile"], INSTRUCTIONS_TAG]
        waited = d["facts"].pop("waited_on", None)  # (after 0.14.0) in `volatile`: see WAITED_TAG
        if waited and valid_waited_on(waited) and d["blocks"]:
            d["blocks"][-1]["volatile"] = [*d["blocks"][-1]["volatile"], WAITED_TAG + waited]
        wait_tool = d["facts"].pop("wait_tool", None)  # (after 0.15.0) in `volatile`: see WAIT_TOOL_TAG
        if wait_tool in WAIT_TOOL_VALUES and d["blocks"]:
            d["blocks"][0]["volatile"] = [*d["blocks"][0]["volatile"], WAIT_TOOL_TAG + wait_tool]
        tags = [tag + d[name] for name, tag in ROW_TAGS.items()  # (after 0.15.0) in `volatile`: see ROW_TAGS
                if d.get(name) is not None and _VALID_TAG[name](d[name])]
        for name in ROW_TAGS:
            d.pop(name, None)
        if tags and not d["blocks"] and self.failed:  # a failure: one block to carry them (CARRIER_ROLE)
            d["blocks"] = [{"role": CARRIER_ROLE, "index": 0, "raw": _ZERO, "canonical": _ZERO, "masked": _ZERO,
                            "byte_length": 0, "volatile": []}]
        if tags and d["blocks"]:
            d["blocks"][0]["volatile"] = [*d["blocks"][0]["volatile"], *tags]
        return d

    def owner_and_edge(self) -> dict:
        """The row's team, org, project and edge."""
        return {name: getattr(self, name) for name in ROW_TAGS}

    @classmethod
    def from_dict(cls, d: dict) -> "TurnRecord":
        if not isinstance(d, dict):
            raise RecordError("a record must be an object")
        version = d.get("version")
        if version != RECORD_VERSION:
            raise RecordError(f"record version {version!r}; this collector reads version {RECORD_VERSION}")
        known = {f.name for f in fields(cls)} - {"gateway_note"} - set(ROW_TAGS)  # (never as fields on the wire)
        unknown = sorted(set(d) - known)
        if unknown:
            raise RecordError(f"unknown record fields: {unknown}")
        for name in ("provider", "api", "model", "session_id", "agent_id", "request_id"):
            if not isinstance(d.get(name), str) or not d[name]:
                raise RecordError(f"record field {name!r} must be a non-empty string")
        if any(isinstance(b, dict) and "segments" in b for b in d.get("blocks") or []):
            raise RecordError("unknown block field: segments")  # sent in `volatile` only (SEGMENTS_TAG)
        if isinstance(d.get("facts"), dict):
            for name in VOLATILE_FACTS:
                if name in d["facts"]:
                    raise RecordError(f"unknown facts field: {name}")  # sent in `volatile` only (VOLATILE_FACTS)
        try:
            blocks = [BlockFingerprint(**b) for b in d.get("blocks") or []]
            facts = Facts(**(d.get("facts") or {}))
        except TypeError as exc:
            raise RecordError(f"malformed record: {exc}") from None
        for b in blocks:
            if not isinstance(b.volatile, list) or not all(isinstance(k, str) for k in b.volatile):
                raise RecordError("a block's volatile kinds must be a list of strings")
            tagged = [k for k in b.volatile if k.startswith(UNSPACED_TAG)]
            if tagged:  # the unspaced hash, as an edge after 0.13.0 sends it (UNSPACED_TAG)
                if len(tagged) > 1 or b.unspaced:
                    raise RecordError("a block carries more than one unspaced hash")
                b.unspaced = tagged[0][len(UNSPACED_TAG):]
                if len(b.unspaced) != 64:  # (an empty tag too: an edge sends the tag only with a hash)
                    raise RecordError("a block's unspaced hash is not a 64-character digest")
                b.volatile = [k for k in b.volatile if not k.startswith(UNSPACED_TAG)]
            tagged = [k for k in b.volatile if k.startswith(SEGMENTS_TAG)]
            if tagged:  # the segment digests, as an edge after 0.13.2 sends them (SEGMENTS_TAG)
                if len(tagged) > 1 or not segments_well_formed(tagged[0][len(SEGMENTS_TAG):]):
                    raise RecordError("a block's segment digests are malformed or more than one")
                b.segments = tagged[0][len(SEGMENTS_TAG):]
                b.volatile = [k for k in b.volatile if not k.startswith(SEGMENTS_TAG)]
            if not (b.unspaced == "" or (isinstance(b.unspaced, str) and len(b.unspaced) == 64)):
                raise RecordError("a block's unspaced hash is not a 64-character digest")
            if not all(isinstance(getattr(b, h), str) and len(getattr(b, h)) == 64 for h in ("raw", "canonical", "masked")):
                raise RecordError("a block hash is not a 64-character digest")
            if not isinstance(b.rebuilt, bool) or not (b.rendered == "" or (isinstance(b.rendered, str)
                                                                             and len(b.rendered) == 64)):
                raise RecordError("a block's rebuilt must be a boolean and its rendered hash a 64-character digest")
        # The markers an edge after 0.13.2 (instructions), 0.14.0 (waited on) and 0.15.0 (wait tool) sends in `volatile`.
        first_system = next((i for i, b in enumerate(blocks) if b.role == "system"), None)
        if _take_marker(blocks, INSTRUCTIONS_TAG, first_system if d.get("api") == "responses" else None,
                        lambda rest: rest == "", "the instructions' marker (first system block, Responses)") is not None:
            facts.instructions = True
        facts.waited_on = _take_marker(blocks, WAITED_TAG, len(blocks) - 1, valid_waited_on,
                                       "the waited-on label (last block)")
        facts.wait_tool = _take_marker(blocks, WAIT_TOOL_TAG, 0, lambda v: v in WAIT_TOOL_VALUES,
                                       "the wait tool's marker (first block)")
        owner = {name: _take_marker(blocks, tag, 0, _VALID_TAG[name], f"the {name} label (first block)")
                 for name, tag in ROW_TAGS.items()}
        carried = any(b.role == CARRIER_ROLE for b in blocks)  # a failure's tags (CARRIER_ROLE): not a prompt block
        if carried and (len(blocks) != 1 or blocks[0].volatile or blocks[0].byte_length):
            raise RecordError("a carrier block is only the one block of a failure record, carrying its tags alone")
        if d.get("vertex_location") is not None and not isinstance(d["vertex_location"], str):
            raise RecordError("record field 'vertex_location' must be a string")
        for name in ("azure_zone", "azure_model", "azure_deployment", "cache_markers_from"):
            if d.get(name) is not None and not isinstance(d[name], str):
                raise RecordError(f"record field {name!r} must be a string")
        rest = {k: v for k, v in d.items() if k not in ("blocks", "facts")}
        if not isinstance(rest.get("usage", {}), dict) or not isinstance(rest.get("params", {}), dict):
            raise RecordError("usage and params must be objects")
        rec = cls(blocks=[] if carried else blocks, facts=facts, **rest, **owner)
        if carried and not rec.failed:  # (the edge adds one only to a failure: TurnRecord.failed, the same rule)
            raise RecordError("a carrier block is only the one block of a failure record, carrying its tags alone")
        if rec.engine_verdict is not None:
            rec.engine_verdict = list(rec.engine_verdict)
        return rec
