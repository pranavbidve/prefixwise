"""Ledger sinks: a copy of every row, where a fleet keeps its data.

    prefixwise collect --sink file:///var/log/prefixwise/rows.jsonl
    prefixwise collect --sink clickhouse://user:pass@clickhouse:8123/prefixwise.entries

The SQLite ledger stays the store `prefixwise report` and `/api/v1` read; a sink receives each
row after it is committed there, so the ledger never waits on a warehouse and a sink that is down
loses nothing from the ledger. Rows hold counts, causes and the caller's ids, never prompt text
(docs/DATA.md), so a sink is as private as the ledger.

- `JSONLSink`: one JSON object per line, appended; a file collectors like Vector, Fluent Bit or
  a log shipper already read.
- `ClickHouseSink`: batches to ClickHouse's HTTP interface (`INSERT ... FORMAT JSONEachRow`) on
  the same bounded sender as the record transport (`prefixwise.transport.Sender`): never blocks,
  retries, drops and counts. The table is created by the operator (docs/DATA.md has the DDL);
  columns match the ledger's. A column added after the first DDL is left out of a row while it is
  empty, so a table made before it takes those rows (`_LATER_COLUMNS`).

Postgres is not built in: ship the JSONL file, or write a `LedgerSink` (two methods) with your
driver and pass it to `Ledger.add_sink`.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict

from . import nofollow
from .transport import Reject, Retry, Sender

_TABLE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")
_RETRY_STATUSES = (408, 429, 500, 502, 503, 504)
# ClickHouse answers most query errors with HTTP 500 and names the error in X-ClickHouse-Exception-Code.
# These codes mean the rows or the table are wrong (a schema mismatch, a parse error, no such table):
# the batch is dropped and counted rather than retried six times. Anything else (a busy or
# read-only replica, Keeper, memory, timeouts) is retried as a 5xx normally is.
_CLICKHOUSE_PERMANENT = {"16", "27", "47", "53", "60", "62", "81", "117", "497", "516",  # no such column/type
                         "6", "26", "38", "41", "72", "130", "131"}  # cannot parse (text, quoted, date, number, ...)


# The ledger's columns that the first ClickHouse DDL in docs/DATA.md (schema 6) did not have, each with the
# schema that added it. A table made from an earlier version of that statement lacks some of them, and with
# input_format_skip_unknown_fields off ClickHouse refuses a whole insert that names a column the table lacks,
# even with a null value. In the DDL each is Nullable with no DEFAULT, so a table that has the column stores
# NULL for a row that leaves the key out (JSONEachRow gives an omitted field the column's default). A column
# added to LedgerEntry from now on goes here too (tests/test_sinks.py checks the list against the DDL).
_LATER_COLUMNS = {"cost_cache_read": 7, "cost_input": 7, "cost_cache_write": 7, "cost_output": 7,
                  "lifetime_evidence": 8,
                  "cache_age_seconds": 9, "missed_tokens": 9, "missed_cost": 9,
                  "priced_model": 10,
                  "divergence_offset": 11, "divergence_span": 11,
                  "instructions_uncached_tokens": 12, "instructions_uncached_cost": 12,
                  "rebuild_overhang_tokens": 13, "rebuild_tokens": 13, "rebuild_cost": 13,
                  "compaction_shrink_tokens": 13, "compaction_saving_cost": 13, "rebuild_basis": 13,
                  "cache_markers_from": 13,
                  "waited_on": 14,
                  "team": 15, "org": 15, "project": 15, "edge": 15}
# ClickHouse: every later column is left out of a row while it is None.
_CLICKHOUSE_OMIT_FROM = min(_LATER_COLUMNS.values())
# JSONL: schema 7 to 9's keys have always been on every line, as null when empty, and a file's readers may
# expect them, so they stay; a column from schema 10 on (priced_model, 0.12.9; divergence_offset and
# divergence_span, schema 11; instructions_uncached_tokens and _cost, schema 12; the rebuild columns, schema 13;
# waited_on, schema 14; team, org, project and edge, schema 15)
# is written only with a value.
_JSONL_OMIT_FROM = 10


def row_dict(entry, at: float | None = None, *, omit_empty_from: int = _JSONL_OMIT_FROM) -> dict:
    """A ledger row as a sink receives it: the entry's fields (booleans as 0/1, as in the ledger)
    plus recorded_at. A column of _LATER_COLUMNS added by schema `omit_empty_from` or later is left
    out while it is None, so a table made before it keeps taking the rows that have no value for it.
    The first DDL's columns are always sent, None included."""
    d = {k: (int(v) if isinstance(v, bool) else v) for k, v in asdict(entry).items()
         if not (v is None and k in _LATER_COLUMNS and _LATER_COLUMNS[k] >= omit_empty_from)}
    d["recorded_at"] = at if at is not None else time.time()
    return d


class JSONLSink:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._fh = open(path, "a", encoding="utf-8")  # noqa: SIM115 - held open for the process

    @property
    def name(self) -> str:
        return f"file://{self.path}"

    def record(self, entry, at: float | None = None) -> None:
        line = json.dumps(row_dict(entry, at, omit_empty_from=_JSONL_OMIT_FROM), separators=(",", ":"), default=str)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def stats(self) -> dict:
        return {}

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._fh.close()


class ClickHouseBackend:
    """Rows to ClickHouse over HTTP: INSERT INTO <table> FORMAT JSONEachRow."""

    def __init__(self, url: str, table: str, user: str | None = None, password: str | None = None,
                 timeout: float = 10.0):
        if not _TABLE.match(table):
            raise ValueError(f"not a table name: {table!r}")
        self.url, self.table, self.user, self.password, self.timeout = url.rstrip("/"), table, user, password, timeout

    @property
    def name(self) -> str:
        return f"{self.url}/{self.table}"

    def deliver(self, batch: list[dict]) -> dict:
        body = "\n".join(json.dumps(r, separators=(",", ":"), default=str) for r in batch).encode() + b"\n"
        query = urllib.parse.urlencode({"query": f"INSERT INTO {self.table} FORMAT JSONEachRow"})
        headers = {"Content-Type": "application/x-ndjson", "User-Agent": "prefixwise-sink"}
        if self.user:
            headers["X-ClickHouse-User"] = self.user
        if self.password:
            headers["X-ClickHouse-Key"] = self.password
        try:
            req = urllib.request.Request(f"{self.url}/?{query}", data=body, headers=headers, method="POST")
            with nofollow.urlopen(req, timeout=self.timeout) as r:
                r.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:200].decode("utf-8", "replace")
            code = exc.headers.get("X-ClickHouse-Exception-Code")
            if code is not None and code in _CLICKHOUSE_PERMANENT:
                raise Reject(f"ClickHouse error {code} (HTTP {exc.code}): {detail}") from None
            if exc.code in _RETRY_STATUSES:
                raise Retry(f"HTTP {exc.code}: {detail}") from None
            raise Reject(f"HTTP {exc.code} from ClickHouse: {detail}") from None
        except Exception as exc:  # noqa: BLE001
            raise Retry(f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}") from None
        return {}


class ClickHouseSink:
    def __init__(self, url: str, table: str, user: str | None = None, password: str | None = None, **sender_kw):
        self.sender = Sender(ClickHouseBackend(url, table, user, password), **sender_kw)

    @property
    def name(self) -> str:
        return self.sender.backend.name

    @staticmethod
    def row(entry, at: float | None = None) -> dict:
        """The row as inserted: without each later column (_LATER_COLUMNS) while it is empty."""
        return row_dict(entry, at, omit_empty_from=_CLICKHOUSE_OMIT_FROM)

    def record(self, entry, at: float | None = None) -> None:
        self.sender.send(self.row(entry, at))

    def stats(self) -> dict:
        return self.sender.stats()

    def close(self, timeout: float = 5.0) -> None:
        self.sender.close(timeout)


def sink_from_url(url: str):
    """file:///path.jsonl | /path.jsonl -> JSONLSink;
    clickhouse://[user[:password]@]host[:8123]/db.table (clickhouses:// for TLS) -> ClickHouseSink."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme in ("", "file"):
        path = parts.path if parts.scheme else url
        if not path:
            raise ValueError(f"no path in sink {url!r}")
        return JSONLSink(path)
    if parts.scheme in ("clickhouse", "clickhouses"):
        scheme = "https" if parts.scheme == "clickhouses" else "http"
        host = parts.hostname or "127.0.0.1"
        port = parts.port or (8443 if scheme == "https" else 8123)
        table = parts.path.lstrip("/")
        if not table:
            raise ValueError(f"sink {url!r} names no table: clickhouse://host:8123/db.table")
        unq = urllib.parse.unquote
        return ClickHouseSink(f"{scheme}://{host}:{port}", table, unq(parts.username) if parts.username else None,
                              unq(parts.password) if parts.password else None)
    raise ValueError(f"unknown sink {url!r}: file:///path.jsonl or clickhouse://host:8123/db.table")


def warn_once(state: set, key: str, msg: str) -> None:
    if key not in state:
        state.add(key)
        print(f"prefixwise: {msg}", file=sys.stderr, flush=True)
