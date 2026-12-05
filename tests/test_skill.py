"""skills/prefixwise-fix/SKILL.md tells a coding agent which causes, details, proxy fixes and report fields to act on.
It is plain text, so nothing else notices when one of them is renamed or removed: these tests do."""

import re
from pathlib import Path

from prefixwise.classifier import MissCause
from prefixwise.findings import DETAIL_PLAIN, findings
from prefixwise.fixes import AVAILABLE_FIXES
from prefixwise.ledger import Ledger, LedgerEntry

ROOT = Path(__file__).resolve().parent.parent
SKILL = (ROOT / "skills" / "prefixwise-fix" / "SKILL.md").read_text()


def entry(**kw):
    d = dict(session_id="s1", agent_id="a1", provider="anthropic", model="claude-haiku-5-5",
             prompt_tokens=1000, cached_tokens=0, avoidable_tokens=0, avoidable_cost=0.0)
    d.update(kw)
    return LedgerEntry(**d)


def test_the_skill_has_its_name_and_a_description():
    front = SKILL.split("---")[1]
    assert re.search(r"^name: prefixwise-fix$", front, re.M)
    assert re.search(r"^description: \S", front, re.M)


def test_every_cause_and_detail_the_skill_names_exists():
    named = set(re.findall(r"\*\*`([a-z_]+)`\*\*", SKILL))  # each one the skill fixes is a bold heading
    known = {c.value for c in MissCause} | set(DETAIL_PLAIN)
    assert named, "the skill names no cause"
    assert named <= known, f"not a Prefixwise cause or detail: {sorted(named - known)}"


def test_every_proxy_fix_the_skill_names_exists():
    named = set(re.findall(r"--fix ([a-z_]+)", SKILL))
    assert named, "the skill names no proxy fix"
    assert named <= set(AVAILABLE_FIXES), f"not a proxy fix: {sorted(named - set(AVAILABLE_FIXES))}"


def test_the_report_fields_the_skill_reads_exist():
    led = Ledger()
    led.record(entry(cause="history_edit", detail="thinking_stripped", cached_tokens=200,
                     avoidable_tokens=800, avoidable_cost=0.01))
    led.record(entry(session_id="s2", cause="first_write", detail="sent_before_cache_written"))
    f = findings(led)

    for key in ("waste", "expected", "unexplained", "ttl"):
        assert key in f and f"findings.{key}" in SKILL

    [waste] = f["waste"]
    assert "avoidable_cost_usd" in waste and "`avoidable_cost_usd`" in SKILL
    assert waste["details"] == [{"detail": "thinking_stripped", "what": DETAIL_PLAIN["thinking_stripped"],
                                 "requests": 1}]
    assert '{"detail", "what", "requests"}' in SKILL

    # The skill's reason for reading the report: this detail comes under an expected cause, not waste.
    [expected] = [e for e in f["expected"] if e["cause"] == "first_write"]
    assert [d["detail"] for d in expected["details"]] == ["sent_before_cache_written"]
    assert "`sent_before_cache_written` appears under `first_write`" in SKILL
