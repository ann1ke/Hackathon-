"""Helpers behind app.py (no Streamlit needed)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pydantic")

import app_helpers as h  # noqa: E402
from synthpop_constraints.agent import DatasetCard  # noqa: E402

CANARY = "Zqxv-Canary-7781"


@pytest.fixture()
def df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    start = rng.integers(0, 1000, n)
    return pd.DataFrame({"kind": rng.choice(["a-type", CANARY], n), "start": start,
                         "end": start + rng.integers(0, 50, n)})


# --- requirements and rule text -------------------------------------------------------------------

def test_parse_requirements_with_and_without_ids():
    items = h.parse_requirements("1: first rule\n\n# comment\n- second rule\n6.1: third\nfourth")
    assert items == [("1", "first rule"), ("R1", "second rule"), ("6.1", "third"), ("R2", "fourth")]
    assert h.parse_requirements(h.requirements_text(items)) == items


@pytest.mark.parametrize("text, message", [("", "at least one"), ("a: x\na: y", "used twice")])
def test_parse_requirements_errors(text, message):
    with pytest.raises(h.AppError, match=message):
        h.parse_requirements(text)


@pytest.mark.parametrize("text, message", [
    ("", "at least one rule"),
    ("[[rules]\n", "not valid TOML"),
    ("[aliases]\nx = 'y'\n", "no rules yet"),
    ("[[rules]]\nthen = 'x > 1'\n", "needs at least an 'id'"),
    ("[[rules]]\nid='1'\nthen='a'\n[[rules]]\nid='1'\nthen='b'\n", "duplicate rule ids"),
    ("[[derive]]\ncolumn = 'x'\n", "needs a 'column' and an 'expression'"),
])
def test_parse_rules_text_errors(text, message):
    with pytest.raises(h.AppError, match=message.replace("[", r"\[")):
        h.parse_rules_text(text)


def test_parse_tables_text():
    assert h.parse_tables_text("  ") == ({}, {})
    tables, aliases = h.parse_tables_text("[aliases]\nk = 'kind'\n[tables.ok]\na = [1, 2]\n")
    assert tables == {"ok": {"a": [1, 2]}} and aliases == {"k": "kind"}
    with pytest.raises(h.AppError, match="only"):
        h.parse_tables_text("[[rules]]\nid='1'\nthen='x'\n")


def test_example_tables_text_round_trips():
    tables, aliases = h.parse_tables_text(h.tables_text(h.EXAMPLES["students"].rules_file))
    assert tables["max_year"] == {"vmbo": 4, "havo": 5, "vwo": 6} and aliases == {}


# --- review session from TOML (no AI) ---------------------------------------------------------------

def test_session_from_spec_validates_every_rule_with_a_reason(df):
    spec = h.parse_rules_text(
        "[[rules]]\nid = 'order'\ndescription = 'end not before start'\nthen = 'end >= start'\ntarget = 'end'\n"
        "[[rules]]\nid = 'ghost'\nthen = 'missing_col > 1'\n"
        "[[derive]]\ncolumn = 'end'\nexpression = 'start + 1'\n")
    s = h.session_from_spec(df, spec, "t", "tester")
    assert s.requirement_status("order") == "awaiting_approval"
    assert s.requirement_status("ghost") == "invalid"
    assert "missing_col" in h.explain(s.current("ghost"))
    assert h.explain(s.current("order")).startswith("Valid: holds in every row")
    assert s.current("derive:end") is not None
    assert "order" in h.approvable_without_warnings(s) and "ghost" not in h.approvable_without_warnings(s)
    assert h.status_label(h.version_status(s.current("ghost"))) == "Invalid"
    assert h.rule_text(s.current("order")) == "always end >= start   (steers end)"
    assert s.ruleset(strict=False).constraints == ()  # nothing is used before a person approves
    s.approve("order", approver="tester")
    assert [c.id for c in s.ruleset(strict=False).constraints] == ["order"]


def test_both_examples_load_and_their_rules_hold():
    for key in ("students",):  # DUO's data may not be on this machine; see test_duo_example
        ex = h.EXAMPLES[key]
        s = h.session_from_spec(ex.loader(), h.parse_rules_text(ex.rules_file.read_text()), key, "t")
        assert not [r for r in s.requirements if s.requirement_status(r) == "invalid"]
        assert ex.requirements()


def test_duo_example(monkeypatch, tmp_path):
    if h.find_duo_csv() is None:
        monkeypatch.setenv("ONEGOV3_REPO", str(tmp_path))
        with pytest.raises(h.AppError, match="ONEGOV3_REPO"):
            h.EXAMPLES["duo"].loader()
    else:
        data = h.EXAMPLES["duo"].loader()
        assert "Main evidence type" in data.columns
        assert len(h.EXAMPLES["duo"].requirements()) == 11


def test_find_duo_csv_uses_the_environment(monkeypatch, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / h.DUO_CSV_NAME).write_text("a,b\n1,2\n")
    monkeypatch.setenv("ONEGOV3_REPO", str(tmp_path))
    assert h.find_duo_csv() == tmp_path / "data" / h.DUO_CSV_NAME


# --- CSV upload ---------------------------------------------------------------------------------

def test_read_csv_ok_and_errors():
    good = "a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(20))
    assert h.read_csv(good.encode()).shape == (20, 2)
    for content, message in [(b"", "empty"), (b"a,b\n1,2\n", "only 1 rows"), (b"a\n" + b"1\n" * 20, "2 columns"),
                             (b"a,,c\n" + b"1,2,3\n" * 20, "no name")]:
        with pytest.raises(h.AppError, match=message):
            h.read_csv(content)


# --- privacy and the AI client -------------------------------------------------------------------

def test_default_privacy_shares_names_and_types_only(df):
    strict = json.dumps(DatasetCard.from_frame(df, h.privacy_policy(False)).as_dict())
    assert CANARY not in strict and "a-type" not in strict
    assert all(c in strict for c in df.columns)
    shared = json.dumps(DatasetCard.from_frame(df, h.privacy_policy(True)).as_dict())
    assert CANARY in shared  # frequent labels only with explicit consent


def test_make_client_without_a_key_is_a_clear_error(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)
    with pytest.raises(h.AppError, match="no API key"):
        h.make_client("greenpt")
    with pytest.raises(h.AppError, match="URL"):
        h.make_client("local", base_url=" ")


def test_a_typed_key_is_not_left_in_the_environment(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)
    before = dict(os.environ)
    client = h.make_client("greenpt", api_key="sk-test-123456", model="m")
    assert client.describe()["host"] == "api.greenpt.ai" and client.model == "m"
    assert dict(os.environ) == before and "sk-test-123456" not in json.dumps(client.describe())
    monkeypatch.delenv("RULE_AGENT_MODEL", raising=False)
    assert h.make_client("greenpt", api_key="sk-test-123456").model == "glm-5.3"  # the benchmarked model
    local = h.make_client("local", base_url="http://localhost:11434/v1", model="llama")
    assert local.describe()["host"] == "localhost"


def test_greenpt_key_is_never_sent_to_another_server(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("GREENPT_API_KEY", "sk-greenpt-secret")
    monkeypatch.delenv("RULE_AGENT_LOCAL_API_KEY", raising=False)
    local = h.make_client("local", base_url="http://localhost:11434/v1")
    assert local._client.api_key != "sk-greenpt-secret"
    with pytest.raises(h.AppError, match="no API key"):
        h.make_client("local", base_url="https://elsewhere.example/v1")


def test_safe_error_removes_secrets():
    msg = h.safe_error(RuntimeError("bad key sk-secret-999 given"), ("sk-secret-999",))
    assert "sk-secret-999" not in msg and "***" in msg
    assert h.safe_error(h.AppError("plain")) == "plain"


# --- results and report --------------------------------------------------------------------------

def test_comparison_table_and_report(df):
    spec = h.parse_rules_text("[[rules]]\nid = 'order'\ndescription = 'end after start'\nthen = 'end >= start'\n")
    s = h.session_from_spec(df, spec, "t", "tester")
    s.approve("order", approver="tester")
    rules = s.ruleset(strict=False)
    report = {"mode": "fast", "mode_label": "Fast", "rows": 10, "seed": 1, "seconds": 0.1, "original_rows": 200,
              "violations_in_original": [{"rule": "order", "violations": 0}],
              "violations": [{"rule": "order", "description": "end after start", "violations": 0}],
              "rows_with_violation": 0, "quality": {"mean": 1.0, "median": 1.0, "max": 2.0}}
    _, before = h.baseline(df, rules, 300, 1)
    table = h.comparison_table(report, before)
    assert list(table.columns) == ["rule", "description", "original data", "before (no rules)", "after (with rules)"]
    assert table.loc[0, "after (with rules)"] == 0
    full = h.build_report(s, report, before, {"dataset": "t", "approver": "tester"}, s.export_spec(strict=False))
    assert full["audit_log"]["chain_valid"] and any(e["kind"] == "approved" for e in full["audit_log"]["events"])
    md = h.report_markdown(full)
    assert "| order | end after start |" in md and "audit log" in md
    assert CANARY not in h.to_json(full)  # the report holds no data values


def test_question_topics_and_option_labels():
    from synthpop_constraints.agent.schemas import Option, Question

    q = Question(id="q", requirement="r", question="?", why_it_matters="!", topics=["empty_values", "scope"],
                 options=[Option(label="fine", when="notna(a)", then="a > 1"), Option(label="strict", then="a > 1")])
    assert h.question_topics(q) == "Empty values · Scope"
    assert h.question_topics(q.model_copy(update={"topics": ["other"]})) == ""
    assert h.option_label(q.options[0]) == "fine  →  if notna(a) then a > 1"
    assert h.option_label(q.options[1]) == "strict  →  always a > 1"


# --- the rule form, the template, the name --------------------------------------------------------

def test_form_rule_builds_valid_toml(df):
    block, rid = h.form_rule(df, "", h.Condition("end", "is at least", other="start"))
    assert rid == "rule_1" and 'then = "end >= start"' in block and 'target = "end"' in block
    block2, rid2 = h.form_rule(df, block, h.Condition("start", "is at least", "1"),
                               when=h.Condition("end", "is filled in"), description="A start")
    assert rid2 == "rule_2" and 'if = "notna(end)"' in block2 and 'description = "A start"' in block2
    spec = h.parse_rules_text(h.rules_template(df) + block + block2)
    assert [r["id"] for r in spec["rules"]] == ["rule_1", "rule_2"]
    assert [r["id"] for r in h.listed_rules(block + block2)] == ["rule_1", "rule_2"]
    s = h.session_from_spec(df, spec, "t", "data owner")
    assert all(s.current(r).report.ok for r in ("rule_1", "rule_2"))


def test_condition_expressions_and_plain_errors():
    data = pd.DataFrame({"age": [1.0, 2.0], "school type": ["a", "b"], "if": [1, 2]})
    assert h.Condition("school type", "is one of", "vmbo, havo").expression(data) == '`school type` in ["vmbo", "havo"]'
    assert h.Condition("school type", "equals", 'say "hi"').expression(data) == '`school type` == "say \\"hi\\""'
    assert h.Condition("age", "is less than", "2.5").expression(data) == "age < 2.5"
    assert h.Condition("if", "is empty").expression(data) == "isna(`if`)"  # a Python keyword needs backticks
    for cond, message in [(h.Condition("age", "equals", "old"), "'old' is not a number"),
                          (h.Condition("age", "equals", " "), "fill in a value"),
                          (h.Condition("age", "is one of", ""), "allowed values"),
                          (h.Condition("age", "is at least", other="age"), "different column"),
                          (h.Condition("nope", "is empty"), "no column 'nope'")]:
        with pytest.raises(h.AppError, match=message):
            cond.expression(data)


def test_template_is_comments_only_and_errors_are_plain(df):
    template = h.rules_template(df)
    assert h.listed_rules(template) == [] and "remove the # signs" in template
    with pytest.raises(h.AppError, match="no rules yet"):
        h.parse_rules_text(template)
    with pytest.raises(h.AppError, match="not valid TOML.*in quotes"):
        h.parse_rules_text("[[rules]]\nid = 1\nthen = end > \n")


def test_clean_name_keeps_letters_only():
    assert h.clean_name("  Ana-María  O'Neil ") == "Ana-María O'Neil"
    assert h.clean_name("<script>x</script>") == "scriptxscript" and h.clean_name("**_123_**") == ""
    assert len(h.clean_name("a" * 100)) == 40


def test_status_labels_have_no_emoji():
    for status in h.STATUS_LABELS:
        assert h.status_label(status).isascii() and h.status_tone(status) in {"good", "pending", "question", "bad",
                                                                              "neutral"}


def test_card_preview_is_names_and_types_by_default(df):
    card = json.dumps(h.card_preview(df, share_labels=False))
    assert '"values": [' not in card and "start" in card


def test_a_misspelt_key_is_refused_instead_of_changing_the_rule():
    """'when' for 'if' must not turn a conditional rule into one that applies to every row."""
    text = "[[rules]]\nid = 'r'\nwhen = \"kind == 'a'\"\nthen = 'start > 5'\n"
    with pytest.raises(h.AppError, match=r"rule #1: unknown keys \['when'\]"):
        h.parse_rules_text(text)
    with pytest.raises(h.AppError, match=r"derivation #1: unknown keys \['formula'\]"):
        h.parse_rules_text("[[derive]]\ncolumn = 'x'\nexpression = 'a + b'\nformula = 'a + b'\n")
    assert h.parse_rules_text(text.replace("when", "if"))["rules"][0]["if"] == "kind == 'a'"


def test_each_provider_has_its_own_key_and_environment_variable(monkeypatch):
    pytest.importorskip("openai")
    """A key typed for one provider must never be sent to the other provider's endpoint."""
    assert h.KEY_FIELDS["greenpt"] != h.KEY_FIELDS["local"] and h.KEY_ENV["greenpt"] != h.KEY_ENV["local"]
    monkeypatch.setenv("GREENPT_API_KEY", "greenpt-secret")
    monkeypatch.delenv("RULE_AGENT_LOCAL_API_KEY", raising=False)
    local = h.make_client("local", "", "some-model", "http://localhost:11434/v1")
    assert local._client.api_key != "greenpt-secret" and "localhost" in str(local._client.base_url)
    typed = h.make_client("local", "typed-for-local", "some-model", "http://localhost:11434/v1")
    assert typed._client.api_key == "typed-for-local"


def test_coverage_label_says_which_rules_the_zero_covers():
    assert h.coverage_label({"total": 3, "approved": 3, "not_approved": []}).startswith("All 3 rules")
    assert h.coverage_label({"total": 10, "approved": 9, "not_approved": ["4a"]}) == \
        "Approved subset: 9 of 10 rules enforced"
    assert h.coverage_label({"total": 2, "approved": 0, "not_approved": ["a", "b"]}).startswith("No rules evaluated")


# --- public demo mode ------------------------------------------------------------------------------

def test_demo_mode_follows_the_variable_then_the_streamlit_cloud_path():
    from pathlib import Path
    cloud, local = Path("/mount/src/hackathon-"), Path("/home/me/Hackathon-")
    assert h.demo_mode({"DEMO_MODE": "1"}, local) and h.demo_mode({"DEMO_MODE": "true"}, local)
    assert not h.demo_mode({"DEMO_MODE": "0"}, cloud)
    assert h.demo_mode({}, cloud) and not h.demo_mode({}, local)


def test_demo_caps_rows_per_mode():
    assert h.max_rows("fast", demo=True) == 50_000
    assert h.max_rows("max_fidelity", demo=True) == 10_000
    assert h.max_rows("max_fidelity", demo=False) == 200_000


def test_demo_needs_a_typed_greenpt_key_and_refuses_other_servers(monkeypatch):
    monkeypatch.setenv("GREENPT_API_KEY", "server-key-must-not-be-used")
    with pytest.raises(h.AppError, match="no API key of its own"):
        h.make_client("greenpt", "", demo=True)
    with pytest.raises(h.AppError, match="only supports GreenPT"):
        h.make_client("local", "k", base_url="http://169.254.169.254/v1", demo=True)


def test_duo_data_is_found_in_this_repo_without_onegov3_repo(monkeypatch):
    monkeypatch.delenv("ONEGOV3_REPO", raising=False)
    assert h.find_duo_csv() is not None


def test_remove_rule_keeps_everything_else():
    text = ('# header\n[[rules]]\nid = "a"\nthen = "x > 1"\n\n# about b\n[[rules]]\nid = "b"\nthen = "y > 1"\n'
            '[[derive]]\ncolumn = "z"\nexpression = "x - y"\n[tables.t]\nk = 1\n')
    without_a = h.remove_rule(text, "a")
    assert [r["id"] for r in h.listed_rules(without_a)] == ["b", "derive:z"]
    assert "# header" in without_a and "# about b" in without_a and "[tables.t]" in without_a
    assert [r["id"] for r in h.listed_rules(h.remove_rule(text, "derive:z"))] == ["a", "b"]
    assert h.remove_rule(text, "missing") == text


def test_time_estimates_grow_with_rows_and_follow_the_benchmark():
    official = {m: h.estimated_seconds(m, 50_000, 22) for m in ("fast", "max_fidelity", "hybrid")}
    assert 10 < official["fast"] < 20 and 140 < official["max_fidelity"] < 165 and 290 < official["hybrid"] < 320
    assert h.estimated_seconds("hybrid", 10_000, 22) < official["hybrid"]
    assert h.estimated_seconds("fast", 5_000, 10, compare=True) > h.estimated_seconds("fast", 5_000, 10)
    assert h.estimated_seconds("some_new_mode", 1_000, 5) is None
    assert [h.duration_label(s) for s in (None, 3, 24, 60, 150, 300)] == [
        "not measured", "under 10 seconds", "about 20 seconds", "about 1 minute", "about 2.5 minutes",
        "about 5 minutes"]
    assert "10,000" in h.demo_limit_note() and "50,000 in Fast" in h.demo_limit_note()


def test_claim_kind_tells_duplicates_from_permissions():
    dup = ("Already implemented by existing rule 3.1 in the rule set: identical constraint (date_previous <= "
           "date_crime when the previous date is filled).")
    perm = ("'DNA', 'fingerprints' and 'witnesses' are always allowed' is a permission, not a restriction: it rules "
            "out no row. It only matters as context for the other evidence rules (6.2-6.4), which already permit "
            "these values.")
    assert h.claim_kind(dup) == ("duplicate", "3.1")
    assert h.claim_kind(perm) == ("permission", None)
    assert h.claim_kind("It is about the whole table, not a row.") == (None, None)
    assert h.claim_label("duplicate", "3.1") == "Duplicate of 3.1"
    assert h.claim_label(None, None) is None
