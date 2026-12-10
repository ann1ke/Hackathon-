"""The Streamlit app, run headless: the manual flow, the AI flow with a scripted model, clear errors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydantic")

from streamlit.testing.v1 import AppTest  # noqa: E402

import app_helpers as h  # noqa: E402
from synthpop_constraints.agent import ChatResponse, RuleAgent, ScriptedClient, ToolCall  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "students"))


def button(at: AppTest, label: str):
    """The button with exactly this label, else the first one that starts with it."""
    matches = [b for b in at.button if b.label == label] or [b for b in at.button if b.label.startswith(label)]
    assert matches, f"no button {label!r}; have {[b.label for b in at.button]}"
    return matches[0]


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def headers(at: AppTest) -> list[str]:
    return [x.value for x in at.header]


NAME = "Ada"


def start(ai: bool = False) -> AppTest:
    """Welcome -> name -> the students example -> the Rules step (by hand, or with the AI assistant)."""
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at.text_input(key="name_input").input(NAME)
    button(at, "Get started").click().run()
    assert headers(at)[0].startswith(f"Hi {NAME}")
    at.button(key="ex_students").click().run()
    assert metrics(at)["Columns"] == "10"
    button(at, "Continue").click().run()
    assert headers(at)[0].startswith(f"{NAME}, how would you like")      # first the choice: own rules or AI
    at.button(key="choose_ai" if ai else "choose_manual").click().run()
    assert headers(at)[0].startswith(f"{NAME}, which rules")
    return at


def check_rules(at: AppTest, toml: str | None = None) -> AppTest:
    if toml is not None:
        at.text_area(key="rules_toml").set_value(toml).run()
    button(at, "Check my rules").click().run()
    assert not at.exception
    return at


def decide_rest(at: AppTest) -> AppTest:
    """Reject every rule that has no decision yet (as a person would, one by one, on the review page)."""
    session = at.session_state["session"]
    for req in session.unresolved():
        session.decide(req, "rejected", by="data owner", reason="not needed in this test")
    return at.run()


def generate(at: AppTest, rows: int = 1000, mode: str | None = None) -> AppTest:
    decide_rest(at)
    button(at, "Continue to generate").click().run()
    if mode:
        at.selectbox(key="mode").set_value(mode).run()
    at.number_input(key="rows").set_value(rows).run()
    button(at, "Generate").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    return at


def scrolls_to_top(at: AppTest) -> bool:
    return any("scrollTo" in x.value for x in at.get("html"))


def test_each_step_opens_at_the_top():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert scrolls_to_top(at)                                       # first load
    button(at, "Get started").click().run()                         # no name: an error on the same step
    assert at.error and not scrolls_to_top(at)                      # same step: keep the position
    at.text_input(key="name_input").input(NAME)
    button(at, "Get started").click().run()
    assert scrolls_to_top(at)                                       # a new step


def test_choices_stay_visible_as_orange_buttons():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="name_input").input(NAME)
    button(at, "Get started").click().run()
    at.button(key="ex_students").click().run()
    chosen = at.button(key="ex_students")
    assert chosen.label == "Selected ✓" and chosen.disabled
    assert all(b.label == "Use this example" for b in at.button if b.key.startswith("ex_") and b.key != "ex_students")
    button(at, "Continue").click().run()
    at.button(key="choose_manual").click().run()
    check_rules(at)
    assert not [b for b in at.button if b.label == "Accepted ✓"]
    button(at, "Accept all valid rules").click().run()
    assert [b for b in at.button if b.label == "Accepted ✓"]


def test_welcome_needs_a_first_name():
    at = AppTest.from_file(APP, default_timeout=60).run()
    button(at, "Get started").click().run()
    assert "first name" in at.error[0].value and not at.header


def test_manual_rules_review_and_synthesis():
    at = check_rules(start())
    assert metrics(at)["Awaiting approval"] == "9" and metrics(at)["Approved"] == "0"
    # every rule needs its own decision before the next step opens
    assert button(at, "Continue to generate").disabled
    assert "9 of 9 still need a decision" in texts(at)
    button(at, "Accept all valid rules").click().run()
    assert int(metrics(at)["Approved"]) >= 7
    session = at.session_state["session"]
    left = session.unresolved()
    assert left and button(at, "Continue to generate").disabled      # the rules with a warning are still open
    for req in left:                                                  # reject them one by one, with one click
        v = session.current_versions(req)[0]
        at.button(key=f"rj_{v.key}_{v.version}").click().run()
    assert not at.session_state["session"].unresolved()
    assert any("Every rule has a decision" in x.value for x in at.success)
    assert not button(at, "Continue to generate").disabled
    at.button(key=f"reopen_{left[0]}").click().run()                  # a decision can be taken back
    assert at.session_state["session"].unresolved() == [left[0]] and button(at, "Continue to generate").disabled
    generate(at)
    assert metrics(at)["Rows with a rule violation"] == "0"
    assert headers(at)[0] == f"{NAME}, your synthetic data is ready"
    assert {"Synthetic data (CSV)", "Approved rules (TOML)", "Report + audit log (JSON)"} <= {
        d.label for d in at.get("download_button")}
    # the first name is only for greetings: not in the audit log, the report or the exported rules
    res = at.session_state["results"]
    assert NAME not in json.dumps(res["full"], default=str) and NAME not in res["rules_toml"]
    assert {e["actor"] for e in res["full"]["audit_log"]["events"]} <= {"system", "data owner"}


def test_accept_all_only_accepts_rules_without_errors_or_warnings():
    at = check_rules(start(), (
        '[[rules]]\nid = "registration"\nthen = "registration_date >= enrolment_date"\n'
        'target = "registration_date"\n'
        '[[rules]]\nid = "age"\nthen = "age >= 11 + school_year"\ntarget = "age"\n'  # would fill empty ages
        '[[rules]]\nid = "ghost"\nthen = "no_such_column > 1"\n'))
    session = at.session_state["session"]
    assert not session.current("age").report.ok and not session.current("ghost").report.ok
    assert button(at, "Accept all valid rules").label.endswith("(1)")
    button(at, "Accept all valid rules").click().run()
    session = at.session_state["session"]
    assert session.requirement_status("registration") == "approved"
    # the data has empty ages: the rule would fill them all in, which no checkbox can accept
    assert session.requirement_status("age") == "invalid"
    assert session.requirement_status("ghost") == "invalid"
    assert metrics(at) == {"Approved": "1", "Awaiting approval": "0", "Questions": "0", "Invalid": "2"}
    assert button(at, "Accept all valid rules").disabled
    accept = [b for b in at.button if b.label == "Accept"]
    assert len(accept) == 2 and all(b.disabled for b in accept)
    assert any("Enforcing the rule would leave no empty value" in m.value for m in at.markdown)
    at.checkbox(key=next(c.key for c in at.checkbox if c.label.startswith("I accept the warnings"))).check().run()
    assert all(b.disabled for b in at.button if b.label == "Accept")  # accepting the warnings does not unblock it


def test_rule_form_writes_the_toml():
    at = start()
    at.selectbox(key="b_then_col").set_value("registration_date").run()
    at.selectbox(key="b_then_op").set_value("is at least").run()
    at.checkbox(key="b_then_use_col").check().run()
    at.selectbox(key="b_then_other").set_value("enrolment_date").run()
    button(at, "Add rule").click().run()
    assert not at.error and "rule_1" in at.success[0].value
    toml = at.session_state["rules_toml"]
    assert 'id = "rule_1"' in toml and 'then = "registration_date >= enrolment_date"' in toml
    # a condition on another column, with a value; a plain-English error for a wrong value
    at.selectbox(key="b_then_col").set_value("age").run()
    at.checkbox(key="b_then_use_col").uncheck().run()
    at.text_input(key="b_then_val").input("eleven").run()
    button(at, "Add rule").click().run()
    assert "'eleven' is not a number" in at.error[0].value
    at.text_input(key="b_then_val").input("11").run()
    at.selectbox(key="b_if_col").set_value("age").run()  # "Only when age is filled in"
    button(at, "Add rule").click().run()
    toml = at.session_state["rules_toml"]
    assert 'if = "notna(age)"' in toml and 'then = "age >= 11"' in toml
    check_rules(at)
    assert at.session_state["session"].requirement_status("rule_1") == "awaiting_approval"
    assert "rule_2" in at.session_state["session"].requirements


def test_mode_list_shows_registered_modes_and_hybrid_runs():
    at = check_rules(start())
    button(at, "Accept all valid rules").click().run()
    decide_rest(at)
    button(at, "Continue to generate").click().run()
    assert list(at.selectbox(key="mode").options) == ["Fast", "Hybrid", "Max fidelity"]
    shown = texts(at)
    assert "Estimated time for 5,000 rows" in shown and "**Hybrid**  \nabout 20 seconds" in shown
    assert "**Fast** (selected)  \nunder 10 seconds" in shown
    assert "Public demo limit" not in shown                          # only the public demo has a row limit
    button(at, "Back").click().run()
    generate(at, mode="hybrid")
    m = metrics(at)
    assert m["Rows with a rule violation"] == "0"
    assert m["Exact copies of a real record"] == "0"          # privacy results are shown, and there are none
    assert {"Near-copies (one column differs)", "Closest-record distance, 5th pct"} <= set(m)


def test_invalid_rule_shows_status_and_reason():
    at = check_rules(start(), '[[rules]]\nid = "x"\nthen = "no_such_column > 1"\n')
    assert metrics(at)["Invalid"] == "1"
    assert any("no_such_column" in md.value for md in at.markdown)


def test_toml_syntax_error_is_a_message_not_a_crash():
    at = check_rules(start(), "[[rules]\n")
    assert "not valid TOML" in at.error[0].value
    assert headers(at)[0].startswith(f"{NAME}, which rules")  # stays on the Rules step


def test_no_emoji_in_the_interface():
    at = check_rules(start())
    texts = [x.value for x in [*at.markdown, *at.caption, *at.header, *at.info]] + [b.label for b in at.button]
    assert not [t for t in texts if any(ord(ch) >= 0x2600 and ch not in "·→" for ch in t)]


def test_ai_without_key_is_a_clear_error(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)
    at = start(ai=True)
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and "no api key" in at.error[0].value.lower()
    assert headers(at)[0].startswith(f"{NAME}, which rules")


def test_ai_flow_drafts_asks_and_needs_approval():
    sent: list[str] = []
    rule = {"id": "reg", "requirement": "reg", "description": "registration not before enrolment",
            "when": None, "then": "registration_date >= enrolment_date", "target": "registration_date"}
    question = {"id": "q1", "requirement": "age", "question": "Is the minimum age 11 + school year?",
                "why_it_matters": "It sets the lower bound.", "options": [
                    {"label": "Yes, 11 + school year", "when": "notna(age)", "then": "age >= 11 + school_year"},
                    {"label": "No, 10 + school year", "when": "notna(age)", "then": "age >= 10 + school_year"}]}

    def model(messages, tools, response_format):
        sent.append(json.dumps(messages))
        args = json.dumps({"rules": [rule], "questions": [question]})
        return ChatResponse(None, [ToolCall(id=f"c{len(sent)}", name="submit_rules", arguments=args)])

    at = start(ai=True)
    at.text_area(key="reqs").set_value("reg: Registration is not before enrolment.\nage: Pupils are old enough.").run()
    at.session_state["agent"] = RuleAgent(ScriptedClient(model))
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    m = metrics(at)
    assert m["Questions"] == "1" and m["Awaiting approval"] == "1" and m["Approved"] == "0"
    # privacy: requests carry names and types (no category labels by default) and never a data value
    from make_data import make_pupils

    data = make_pupils()
    values = {str(v) for v in data["enrolment_date"].head(50)} | {str(v) for v in data["registration_date"].head(50)}
    assert sent and all('"values": [' not in s and not any(v in s for v in values) for s in sent)
    # answer the question by choosing an option: applied without a model call
    calls = len(sent)
    at.radio(key="q_q1").set_value(0).run()
    button(at, "Answer").click().run()
    assert len(sent) == calls and metrics(at)["Questions"] == "0"
    button(at, "Accept all valid rules").click().run()
    assert metrics(at)["Approved"] == "2"
    assert not any(NAME in s for s in sent)  # the first name never goes to the AI


def test_drafting_a_changed_text_starts_a_fresh_review():
    def model(messages, tools, response_format):
        text = json.dumps(messages)
        rules = [{"id": rid, "requirement": rid, "description": rid, "when": None,
                  "then": "registration_date >= enrolment_date", "target": "registration_date"}
                 for rid in ("old", "new") if f'"{rid}' in text or f"{rid}:" in text]
        not_enf = [{"requirement": "dup", "reason": "Already implemented by existing rule new in the rule set."},
                   {"requirement": "perm", "reason": "A permission, not a restriction: it rules out no row."}]
        not_enf = [n for n in not_enf if n["requirement"] + ":" in text or f'"{n["requirement"]}' in text]
        return ChatResponse(None, [ToolCall(id="c", name="submit_rules",
                                            arguments=json.dumps({"rules": rules, "not_enforceable": not_enf}))])

    at = start(ai=True)
    at.text_area(key="reqs").set_value("old: Registration is not before enrolment.").run()
    at.session_state["agent"] = RuleAgent(ScriptedClient(model))
    button(at, "Draft rules with AI").click().run()
    assert list(at.session_state["session"].requirements) == ["old"]
    button(at, "Back").click().run()
    at.text_area(key="reqs").set_value("new: Registration is not before enrolment.\n"
                                       "dup: The same again.\nperm: Any school type is allowed.").run()
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert list(at.session_state["session"].requirements) == ["new", "dup", "perm"]   # "old" is gone
    shown = " ".join(x.value for x in at.get("html"))
    assert "Duplicate of new" in shown and "No restriction – nothing to enforce" in shown
    at.button(key="rjr_perm").click().run()                           # reject in one click
    assert at.session_state["session"].requirement_status("perm") == "rejected"


def _empty_values_model(sent: list[str], phase: dict):
    """A scripted model that follows the agent's rule: ask how empty values count for nullable columns."""
    rule = {"id": "age", "requirement": "age", "description": "old enough",
            "when": "notna(age)", "then": "age >= 11 + school_year", "target": "age"}
    question = {"id": "q_empty", "requirement": "age", "rule_id": "age", "topics": ["empty_values"],
                "question": "Does a pupil with an empty age break this rule?",
                "why_it_matters": "Decides whether empty ages are allowed.", "options": [
                    {"label": "An empty age is fine", "when": "notna(age)", "then": "age >= 11 + school_year"},
                    {"label": "An empty age is a violation", "when": None, "then": "age >= 11 + school_year"}]}

    def model(messages, tools, response_format):
        sent.append(json.dumps(messages))
        phase["calls"] = phase.get("calls", 0) + 1
        if phase["mode"] == "draft":
            # first submission forgets the question; the agent refuses it and the model then asks
            sub = {"rules": [rule]} if phase["calls"] == 1 else {"rules": [rule], "questions": [question]}
        else:  # after a free-text answer: the revised rule, no new question
            sub = {"rules": [{**rule, "when": None, "description": "empty age is a violation"}]}
        return ChatResponse(None, [ToolCall(id=f"c{len(sent)}", name="submit_rules", arguments=json.dumps(sub))])

    return model


def _draft_with_empty_question(phase: dict, sent: list[str]) -> AppTest:
    at = start(ai=True)
    at.text_area(key="reqs").set_value("age: A pupil is at least 11 plus the school year old.").run()
    at.session_state["agent"] = RuleAgent(ScriptedClient(_empty_values_model(sent, phase)))
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert metrics(at)["Questions"] == "1"
    shown = [w.value for w in at.warning]
    assert any("Empty values" in w and "empty age" in w for w in shown), shown
    assert any("→  if notna(age) then age >= 11 + school_year" in o for o in at.radio(key="q_q_empty").options)
    # an open question blocks approval of that requirement, also through "Accept all valid rules"
    assert button(at, "Accept all valid rules").disabled
    return at


def test_empty_values_question_is_shown_and_answered_by_option():
    phase, sent = {"mode": "draft"}, []
    at = _draft_with_empty_question(phase, sent)
    calls = len(sent)
    at.radio(key="q_q_empty").set_value(1).run()  # "an empty age is a violation"
    button(at, "Answer").click().run()
    assert len(sent) == calls  # an option is applied without a model call
    assert metrics(at)["Questions"] == "0" and metrics(at)["Invalid"] == "1"
    assert any("always age >= 11 + school_year" in c.value for c in at.code)
    # the original data has empty ages: enforcing this choice would fill them all in, so it cannot be approved
    assert button(at, "Accept").disabled
    assert any("Enforcing the rule would leave no empty value" in m.value for m in at.markdown)
    ack = [c for c in at.checkbox if c.label.startswith("I accept the warnings")]
    ack[0].check().run()
    assert button(at, "Accept").disabled and metrics(at)["Approved"] == "0"


def test_empty_values_question_answered_in_words_goes_to_the_assistant():
    phase, sent = {"mode": "draft"}, []
    at = _draft_with_empty_question(phase, sent)
    phase["mode"] = "answer"
    at.radio(key="q_q_empty").set_value(2).run()  # "Other answer"
    at.text_input(key="qt_q_empty").set_value("An unknown age should count as a violation.").run()
    calls = len(sent)
    button(at, "Answer").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert len(sent) > calls and "An unknown age should count as a violation." in sent[-1]
    assert metrics(at)["Questions"] == "0"
    assert any("always age >= 11 + school_year" in c.value for c in at.code)


# --- review findings: what the zero covers, keys per provider, misspelt keys ---------------------------

def texts(at: AppTest) -> str:
    return " ".join(str(x.value) for kind in ("markdown", "caption", "warning", "error", "info", "html")
                    for x in at.get(kind))


def test_a_run_without_approved_rules_says_no_rules_evaluated():
    at = check_rules(start())
    generate(at)                                     # nothing approved: plain synthpop-py
    assert metrics(at)["Rows with a rule violation"] == "no rules evaluated"
    assert "No rules evaluated" in texts(at)
    res = at.session_state["results"]
    assert res["full"]["settings"]["rule_coverage"]["approved"] == 0
    assert "No rules evaluated" in h.report_markdown(res["full"])


def test_a_partial_run_is_labelled_as_an_approved_subset():
    at = check_rules(start())
    button(at, "Accept all valid rules").click().run()
    coverage = h.rule_coverage(at.session_state["session"])
    assert 0 < coverage["approved"] < coverage["total"]          # a rule with a warning needs its own decision
    generate(at)
    label = f"Approved subset: {coverage['approved']} of {coverage['total']} rules enforced"
    assert label in texts(at) and all(r in texts(at) for r in coverage["not_approved"])
    assert metrics(at)["Rows with a rule violation"] == "0"
    res = at.session_state["results"]
    assert res["full"]["settings"]["rule_coverage"] == coverage and label in h.report_markdown(res["full"])


def test_data_that_fails_the_final_check_is_not_offered_for_download():
    at = check_rules(start())
    button(at, "Accept all valid rules").click().run()
    generate(at)
    at.session_state["results"]["report"]["rows_with_violation"] = 7     # as if a mode returned bad rows
    at.run()
    assert "not offered for download" in texts(at)
    labels = {d.label for d in at.get("download_button")}
    assert "Synthetic data (CSV)" not in labels and "Report (Markdown)" in labels


def test_a_typed_key_does_not_follow_a_provider_switch():
    at = start(ai=True)
    at.text_input(key="api_key_greenpt").input("key-for-greenpt").run()
    at.radio(key="provider").set_value("local").run()
    assert at.session_state["api_key_local"] == ""                      # the other provider starts empty
    assert at.text_input(key="api_key_local").value == ""
    at.text_input(key="api_key_local").input("key-for-local").run()
    at.text_input(key="base_url").input("http://other-host:8000/v1").run()
    assert at.session_state["api_key_local"] == ""                      # a new server never gets the old key
    at.radio(key="provider").set_value("greenpt").run()
    assert at.session_state["api_key_greenpt"] == "key-for-greenpt"     # each provider keeps its own


def test_a_misspelt_key_in_the_editor_is_an_error_not_an_unconditional_rule():
    at = check_rules(start(), '[[rules]]\nid = "r"\nwhen = "school_year > 3"\nthen = "age >= 14"\n')
    assert not at.exception and "unknown keys ['when']" in at.error[0].value
    assert "session" not in at.session_state and headers(at)[0].startswith(f"{NAME}, which rules")


def test_duo_example_with_label_sharing_off_drafts_with_ai():
    """The built-in DUO example, default requirements, sharing off: the request must reach the model.

    Column names of that dataset contain words that are also (hidden) labels; that used to trip the
    privacy guard before anything was sent."""
    if h.find_duo_csv() is None:
        pytest.skip("DUO's dataset is not available (set ONEGOV3_REPO)")
    sent: list[dict] = []

    def model(messages, tools, response_format):
        sent.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        ids = [r["id"] for r in json.loads(messages[1]["content"].split("## Requirements to implement now")[1])]
        rule = {"id": "age", "requirement": ids[0], "description": "the age of the victim is not negative",
                "when": "notna(age_victim)", "then": "age_victim >= 0", "target": "age_victim"}
        rest = [{"requirement": i, "reason": "left for a later turn in this test"} for i in ids[1:]]
        return ChatResponse(None, [ToolCall(id=f"c{len(sent)}", name="submit_rules",
                                            arguments=json.dumps({"rules": [rule], "not_enforceable": rest}))])

    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="name_input").input(NAME)
    button(at, "Get started").click().run()
    at.button(key="ex_duo").click().run()
    button(at, "Continue").click().run()
    at.button(key="choose_ai").click().run()
    assert at.session_state["share_labels"] is False and at.session_state["reqs"].strip()   # the defaults
    at.session_state["agent"] = RuleAgent(ScriptedClient(model))
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert sent, "the scripted client was not reached"
    session = at.session_state["session"]
    assert session.current("age").status != "approved" and metrics(at)["Awaiting approval"] == "1"   # for review

    # what left the process: names and types only. No label list, and no label that the user did not
    # write themselves (requirements, lookup tables) or that is not part of a column name.
    data, text = at.session_state["data"], json.dumps(sent, ensure_ascii=False).casefold()
    assert '"values": [' not in text
    permitted = (at.session_state["reqs"] + at.session_state["tables"] + " ".join(map(str, data.columns))).casefold()
    labels = {str(v) for c in data.columns if not pd.api.types.is_numeric_dtype(data[c]) for v in data[c].dropna()}
    hidden = {v for v in labels if len(v) >= 4 and v.casefold() not in permitted}
    assert len(hidden) > 5 and not [v for v in hidden if v.casefold() in text]


def test_public_demo_mode_has_no_upload_no_local_server_and_caps_rows(monkeypatch):
    monkeypatch.setattr(h, "DEMO", True)
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="name_input").input(NAME)
    button(at, "Get started").click().run()
    assert not at.get("file_uploader")
    assert "only uses the synthetic example data" in texts(at)
    at.button(key="ex_students").click().run()
    button(at, "Continue").click().run()
    at.button(key="choose_ai").click().run()
    assert at.radio(key="provider").options == [h.PROVIDERS["greenpt"]]
    assert "limit" not in texts(at).lower()                       # the row limit is only told where rows are chosen
    at.button(key="change_method").click().run()
    at.button(key="choose_manual").click().run()
    check_rules(at)
    decide_rest(at)
    button(at, "Continue to generate").click().run()
    assert "Public demo limit." in texts(at) and "At most 10,000 generated rows" in texts(at)
    at.number_input(key="rows").set_value(50_000).run()          # Fast allows the official size
    at.selectbox(key="mode").set_value("max_fidelity").run()     # a slow mode is capped
    assert at.number_input(key="rows").value == h.DEMO_MAX_ROWS_OTHER
    assert "Public demo." in texts(at)


def test_the_method_choice_says_that_no_ai_handles_the_data_and_ai_asks_for_the_key(monkeypatch):
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="name_input").input(NAME)
    button(at, "Get started").click().run()
    at.button(key="ex_students").click().run()
    button(at, "Continue").click().run()
    assert "No AI handles your data." in texts(at)
    assert {b.label for b in at.button} >= {"Write my own rules", "Use the AI assistant"}
    at.button(key="choose_ai").click().run()
    key = at.text_input(key="api_key_greenpt")                       # asked for at once, not inside the settings
    assert "(required)" in key.label and "Without a key the assistant cannot draft rules" in texts(at)
    key.input("a-key").run()
    assert "Without a key" not in texts(at)
    at.button(key="change_method").click().run()
    assert headers(at)[0].startswith(f"{NAME}, how would you like")


def test_a_listed_rule_is_removed_with_its_cross():
    at = start()
    before = h.listed_rules(at.session_state["rules_toml"])
    gone = before[1]["id"]
    assert at.button(key=f"rm_{gone}").label == "×"
    at.button(key=f"rm_{gone}").click().run()
    after = h.listed_rules(at.session_state["rules_toml"])
    assert [r["id"] for r in after] == [r["id"] for r in before if r["id"] != gone]
    assert not [b for b in at.button if b.key == f"rm_{gone}"]
    check_rules(at)
    assert gone not in at.session_state["session"].requirements
