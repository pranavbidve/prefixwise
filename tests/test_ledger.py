import os

from prefixwise.ledger import Ledger, LedgerEntry, avoidable_for_turn, avoidable_tokens, reuse_adjusted_reads


def entry(**kw):
    d = dict(session_id="s1", agent_id="a1", provider="openai", model="gpt-5.6",
             cause="volatile_system", prompt_tokens=1000, cached_tokens=200,
             avoidable_tokens=800, avoidable_cost=0.01, task_success=True)
    d.update(kw)
    return LedgerEntry(**d)


def test_avoidable_tokens():
    assert avoidable_tokens(1000, 200) == 800
    assert avoidable_tokens(1000, 200, first_write_tokens=800) == 0


def test_tokens_per_successful_task_counts_failures_and_tasks_not_requests():
    led = Ledger()
    # Task t1 succeeded in two requests; task t2 failed in one request.
    led.record(entry(task_id="t1", task_success=None, prompt_tokens=1000, completion_tokens=100))
    led.record(entry(task_id="t1", task_success=None, prompt_tokens=1500, completion_tokens=100))
    led.record(entry(task_id="t2", task_success=None, prompt_tokens=900, completion_tokens=0))
    assert led.tokens_per_successful_task() is None  # nothing resolved yet
    led.set_task_outcome("t1", True)
    led.set_task_outcome("t2", False)
    # (1100 + 1600 + 900) / 1 successful task; the failure's tokens count.
    assert led.tokens_per_successful_task() == 3600.0
    assert led.task_counts() == {"resolved": 2, "successful": 1}


def test_unresolved_and_untasked_requests_are_left_out():
    led = Ledger()
    led.record(entry(task_id="done", task_success=True, prompt_tokens=1000))
    led.record(entry(task_id="in-progress", task_success=None, prompt_tokens=5000))
    led.record(entry(task_id=None, task_success=None, prompt_tokens=7000))
    assert led.tokens_per_successful_task() == 1000.0


def test_task_outcome_overwrites_and_agent_filter():
    led = Ledger()
    led.record(entry(task_id="t", agent_id="a1", task_success=None, prompt_tokens=400))
    led.set_task_outcome("t", False)
    assert led.tokens_per_successful_task() is None
    led.set_task_outcome("t", True)  # retried and passed
    assert led.tokens_per_successful_task() == 400.0
    assert led.tokens_per_successful_task("a1") == 400.0
    assert led.tokens_per_successful_task("nope") is None


def test_old_ledger_file_is_migrated(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens) VALUES ('s', 'none', 10)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.record(entry(task_id="t", task_success=True, request_id="r1"))
    assert led.get_request("r1")["task_id"] == "t"
    assert sum(r["requests"] for r in led.rollup_by_cause()) == 2  # old row kept


def test_a_schema_10_ledger_gains_the_divergence_range_columns(tmp_path):
    import sqlite3

    from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION

    assert SCHEMA_VERSION == 15
    path = tmp_path / "v10.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col not in ("divergence_offset", "divergence_span",  # schema 10's columns
                       "instructions_uncached_tokens", "instructions_uncached_cost", *REBUILD_COLUMNS,
                       "waited_on"):
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, divergence_role, divergence_index, "
                 "schema_version, recorded_at) VALUES ('s', 'system_edit', 10, 'system', 0, 10, 1)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.record(entry(session_id="s", cause="system_edit", divergence_role="system", divergence_index=0,
                     divergence_offset=28_410, divergence_span=60), at=2)
    old, new = led.turns("s")
    assert old["divergence_offset"] is None and old["first_changed"] == "system[0]"
    assert new["schema_version"] == 15 and new["first_changed"] == "system[0] @ 28,410–28,470 B"


def test_a_schema_11_ledger_gains_the_instructions_uncached_columns(tmp_path):
    import sqlite3

    from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION

    path = tmp_path / "v11.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col not in ("instructions_uncached_tokens", "instructions_uncached_cost",  # schema 11's columns
                       *REBUILD_COLUMNS, "waited_on"):
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, schema_version, recorded_at) "
                 "VALUES ('s', 'none', 10, 11, 1)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.record(entry(session_id="s", cause="none", instructions_uncached_tokens=1697,
                     instructions_uncached_cost=0.004), at=2)
    led.flush()
    with led.reader() as c:
        rows = c.execute("SELECT schema_version, instructions_uncached_tokens, instructions_uncached_cost "
                         "FROM entries ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [(11, None, None), (SCHEMA_VERSION, 1697, 0.004)]


REBUILD_COLUMNS = ("rebuild_overhang_tokens", "rebuild_tokens", "rebuild_cost", "compaction_shrink_tokens",
                   "compaction_saving_cost", "rebuild_basis", "cache_markers_from")


def test_a_schema_12_ledger_gains_the_rebuild_columns(tmp_path):
    import sqlite3

    from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION

    path = tmp_path / "v12.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col not in (*REBUILD_COLUMNS, "waited_on"):  # schema 12's columns
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, schema_version, recorded_at) "
                 "VALUES ('s', 'tool_result_mutation', 10, 12, 1)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.record(entry(session_id="s", cause="tool_result_mutation", rebuild_overhang_tokens=2115,
                     rebuild_tokens=15545, rebuild_cost=0.0018, compaction_shrink_tokens=966,
                     compaction_saving_cost=0.00001, rebuild_basis="measured", cache_markers_from="litellm"), at=2)
    led.flush()
    with led.reader() as c:
        rows = c.execute(f"SELECT schema_version, {', '.join(REBUILD_COLUMNS)} FROM entries ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [(12, None, None, None, None, None, None, None),
                                        (SCHEMA_VERSION, 2115, 15545, 0.0018, 966, 0.00001, "measured", "litellm")]


OWNER_COLUMNS = ("team", "org", "project", "edge")


def test_a_schema_14_ledger_gains_the_owner_and_edge_columns(tmp_path):
    import sqlite3

    from prefixwise.ledger import _MIGRATIONS, SCHEMA_VERSION

    path = tmp_path / "v14.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, agent_id TEXT, provider TEXT, model TEXT, cause TEXT, legit INTEGER,
        prompt_tokens INTEGER, cached_tokens INTEGER, avoidable_tokens INTEGER,
        avoidable_cost REAL, task_success INTEGER, native_reason TEXT, classifier_version TEXT)""")
    for col, typ in _MIGRATIONS.items():
        if col not in OWNER_COLUMNS:  # schema 14's columns
            conn.execute(f"ALTER TABLE entries ADD COLUMN {col} {typ}")
    conn.execute("INSERT INTO entries (session_id, cause, prompt_tokens, schema_version, recorded_at) "
                 "VALUES ('s', 'none', 10, 14, 1)")
    conn.commit()
    conn.close()
    led = Ledger(str(path))
    led.record(entry(session_id="s", team="ml-platform", org="acme", project="rag", edge="litellm/1.113.2"), at=2)
    led.flush()
    with led.reader() as c:
        rows = c.execute(f"SELECT schema_version, {', '.join(OWNER_COLUMNS)} FROM entries ORDER BY id").fetchall()
    assert SCHEMA_VERSION == 15
    assert [tuple(r) for r in rows] == [(14, None, None, None, None),
                                        (15, "ml-platform", "acme", "rag", "litellm/1.113.2")]


def test_rollup_by_cause():
    led = Ledger()
    led.record(entry(cause="volatile_system", avoidable_tokens=800))
    led.record(entry(cause="tool_reserialize", avoidable_tokens=100))
    by_cause = {r["cause"]: r for r in led.rollup_by_cause()}
    assert by_cause["volatile_system"]["avoidable_tokens"] == 800


def test_reuse_adjusted_reads_is_a_model():
    # 1.25 / 0.9 ~= 1.4, 2.5 / 0.9 ~= 2.8 (model, not a verified fact).
    assert abs(reuse_adjusted_reads(1.25, 0.1) - 1.388) < 0.01
    assert abs(reuse_adjusted_reads(2.5, 0.1) - 2.777) < 0.01


def test_avoidable_for_turn_counts_waste_only():
    # Legitimate change (model switch, catalog change, compaction): not waste.
    assert avoidable_for_turn(True, 2000, 0, 2000) == 0
    # Undetermined legitimacy (NONE, routing, unknown): not counted, never a guess.
    assert avoidable_for_turn(None, 2400, 1900, 2000) == 0
    # Waste: the reusable prior prefix that was not read from cache.
    assert avoidable_for_turn(False, 2000, 400, 2000) == 1600
    # Tokens appended after the prior prefix are new content, not avoidable.
    assert avoidable_for_turn(False, 2500, 0, 2000) == 2000
    # No prior turn's usage to compare against: how much was reusable is not known, so nothing is
    # claimed (counting this whole prompt would count appended content as waste).
    assert avoidable_for_turn(False, 2000, 0, None) == 0
    assert avoidable_for_turn(False, 2000, 0, 0) == 0


def test_a_second_writer_on_one_ledger_is_warned_once_with_the_alternatives(tmp_path, capsys):
    path = str(tmp_path / "shared.db")
    first = Ledger(path, writer=True)
    assert capsys.readouterr().err == ""  # the only writer: nothing to say
    second = Ledger(path, writer=True)
    err = capsys.readouterr().err
    assert err.count("prefixwise:") == 1
    assert "another writer in this process" in err and path in err  # not "another process (PID <its own>)"
    assert "another Prefixwise process" not in err
    assert "prefixwise collect" in err and "Redis" in err
    # It warns, never refuses: both keep writing.
    first.record(entry(request_id="r1"))
    second.record(entry(request_id="r2"))
    assert Ledger(path).request_ids() == {"r1", "r2"}


def test_a_lock_left_by_a_process_that_is_gone_is_taken_over_quietly(tmp_path, capsys):
    import subprocess
    import sys

    path = str(tmp_path / "shared.db")
    # A writer that exits without cleaning up leaves its lock file behind, naming a dead PID.
    subprocess.run([sys.executable, "-c", f"from prefixwise.ledger import Ledger; Ledger({path!r}, writer=True)"],
                   check=True)
    assert os.path.exists(path + ".lock")
    first = Ledger(path, writer=True)
    assert capsys.readouterr().err == ""
    Ledger(path, writer=True)  # the next writer names the new holder (this process), not the dead one
    assert "another writer in this process" in capsys.readouterr().err
    first.record(entry(request_id="r1"))


def test_a_writer_in_another_live_process_is_named(tmp_path, capsys):
    import subprocess
    import sys

    path = str(tmp_path / "shared.db")
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; from prefixwise.ledger import Ledger; "
         f"led = Ledger({path!r}, writer=True); print('ready', flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        here = Ledger(path, writer=True)
        err = capsys.readouterr().err
        assert f"PID {child.pid}" in err and "prefixwise collect" in err
        here.record(entry(request_id="r1"))  # still writes
    finally:
        _, child_err = child.communicate("", timeout=30)
    assert child.returncode == 0, child_err
    assert child_err == ""  # the first writer was alone when it opened


def test_two_proxies_on_one_ledger_warn_and_report_and_turns_do_not(tmp_path, capsys):
    from prefixwise.cli import main
    from prefixwise.proxy import PrefixwiseProxy

    path = str(tmp_path / "prefixwise.db")
    serving = PrefixwiseProxy(ledger_path=path, mock=True)
    PrefixwiseProxy(ledger_path=path, mock=True).collector.ledger.record(entry(request_id="r1"))
    assert "prefixwise collect" in capsys.readouterr().err
    serving.collector.ledger.record(entry(request_id="r2"))
    assert main(["report", "--ledger", path]) == 0
    assert main(["report", "--session", "s1", "--ledger", path]) == 0  # the session's turns
    assert "prefixwise collect" not in capsys.readouterr().err


def test_a_lock_file_planted_as_a_link_is_not_written_through(tmp_path):
    """`<ledger>.lock` planted as a symbolic or hard link to another file: opening a writer must not
    truncate or write that file."""
    for kind in ("symlink", "link"):
        target = tmp_path / f"precious-{kind}"
        target.write_text("keep me")
        path = str(tmp_path / f"{kind}.db")
        getattr(os, kind)(target, path + ".lock")
        Ledger(path, writer=True).record(entry(request_id="r1"))  # still opens and writes
        assert target.read_text() == "keep me"
        assert Ledger(path).request_ids() == {"r1"}


def test_close_commits_the_queue_and_releases_the_lock(tmp_path, capsys):
    path = str(tmp_path / "shared.db")
    first = Ledger(path, writer=True)
    first.record(entry(request_id="r1"))
    first.close()
    first.close()  # twice is harmless
    Ledger(path, writer=True)  # the lock is free again: no warning, without waiting for the first to be freed
    assert capsys.readouterr().err == ""
    assert Ledger(path).request_ids() == {"r1"}


def test_without_advisory_locks_a_writer_opens_quietly(tmp_path, capsys, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "fcntl", None)  # as on Windows
    path = str(tmp_path / "shared.db")
    Ledger(path, writer=True)
    Ledger(path, writer=True).record(entry(request_id="r1"))
    assert capsys.readouterr().err == ""


def test_reading_a_ledger_takes_no_lock_and_says_nothing(tmp_path, capsys):
    path = str(tmp_path / "shared.db")
    writer = Ledger(path, writer=True)
    writer.record(entry(request_id="r1"))
    reader = Ledger(path)  # what report, turns and explain open
    assert reader.get_request("r1")["request_id"] == "r1"
    with reader.reader() as conn:
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 1
    assert capsys.readouterr().err == ""
    Ledger(path, writer=True)  # and the writer's lock is still the only one taken
    assert "another writer in this process" in capsys.readouterr().err
