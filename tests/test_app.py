"""The Streamlit app, run headless: the manual flow, the AI flow with a scripted model, clear errors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydantic")

from streamlit.testing.v1 import AppTest  # noqa: E402

from synthpop_constraints.agent import ChatResponse, RuleAgent, ScriptedClient, ToolCall  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "students"))


def button(at: AppTest, label: str):
    matches = [b for b in at.button if b.label.startswith(label)]
    assert matches, f"no button {label!r}; have {[b.label for b in at.button]}"
    return matches[0]


def metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def start(ai: bool = False) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at.selectbox[0].set_value("students").run()
    if ai:
        at.toggle[0].set_value(True).run()
    return at


def test_manual_rules_review_and_synthesis():
    at = start()
    button(at, "Check rules").click().run()
    assert metrics(at)["Awaiting approval"] == "9" and metrics(at)["Approved"] == "0"
    # nothing can be generated with rules before a person approves them
    assert button(at, "Generate").label.endswith("with 0 approved rules")
    button(at, "Approve all").click().run()
    assert int(metrics(at)["Approved"]) >= 7
    at.number_input[0].set_value(1000).run()
    button(at, "Generate").click().run()
    assert not at.exception and not at.error
    m = metrics(at)
    assert m["Rows with a rule violation"] == "0"
    assert {"Synthetic data (CSV)", "Approved rules (TOML)", "Report + audit log (JSON)"} <= {
        d.label for d in at.get("download_button")}


def test_mode_list_shows_registered_modes_and_high_fidelity_runs():
    at = start()
    button(at, "Check rules").click().run()
    button(at, "Approve all").click().run()
    mode = next(b for b in at.selectbox if b.label == "Mode")
    assert list(mode.options) == ["Fast", "Balanced", "High fidelity", "Max fidelity"]
    mode.set_value("high_fidelity").run()
    at.number_input[0].set_value(1000).run()
    button(at, "Generate").click().run()
    assert not at.exception and not at.error
    m = metrics(at)
    assert m["Rows with a rule violation"] == "0"
    assert m["Exact copies of a real record"] == "0"          # privacy results are shown, and there are none
    assert {"Near-copies (one column differs)", "Closest-record distance, 5th pct"} <= set(m)


def test_invalid_rule_shows_status_and_reason():
    at = start()
    at.text_area[0].set_value('[[rules]]\nid = "x"\nthen = "no_such_column > 1"\n').run()
    button(at, "Check rules").click().run()
    assert metrics(at)["Invalid"] == "1"
    assert any("no_such_column" in md.value for md in at.markdown)


def test_toml_syntax_error_is_a_message_not_a_crash():
    at = start()
    at.text_area[0].set_value("[[rules]\n").run()
    button(at, "Check rules").click().run()
    assert not at.exception and "not valid TOML" in at.error[0].value


def test_ai_without_key_is_a_clear_error(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("GREENPT_API_KEY", raising=False)
    at = start(ai=True)
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and "no API key" in at.error[0].value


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
    at.text_area[0].set_value("reg: Registration is not before enrolment.\nage: Pupils are old enough.").run()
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
    button(at, "Approve all").click().run()
    assert metrics(at)["Approved"] == "2"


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
    at.text_area[0].set_value("age: A pupil is at least 11 plus the school year old.").run()
    at.session_state["agent"] = RuleAgent(ScriptedClient(_empty_values_model(sent, phase)))
    button(at, "Draft rules with AI").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert metrics(at)["Questions"] == "1"
    shown = [w.value for w in at.warning]
    assert any("Empty values" in w and "empty age" in w for w in shown), shown
    assert any("→  if notna(age) then age >= 11 + school_year" in o for o in at.radio(key="q_q_empty").options)
    # an open question blocks approval of that requirement
    assert not [b for b in at.button if b.label.startswith("Approve all")]
    return at


def test_empty_values_question_is_shown_and_answered_by_option():
    phase, sent = {"mode": "draft"}, []
    at = _draft_with_empty_question(phase, sent)
    calls = len(sent)
    at.radio(key="q_q_empty").set_value(1).run()  # "an empty age is a violation"
    button(at, "Answer").click().run()
    assert len(sent) == calls  # an option is applied without a model call
    assert metrics(at)["Questions"] == "0" and metrics(at)["Awaiting approval"] == "1"
    assert any("always age >= 11 + school_year" in c.value for c in at.code)
    # the original data has empty ages, so this choice carries a warning a person must accept
    assert button(at, "✅ Approve").disabled
    ack = [c for c in at.checkbox if c.label.startswith("I accept the warnings")]
    assert ack and "violated_in_original" in ack[0].label
    ack[0].check().run()
    button(at, "✅ Approve").click().run()
    assert metrics(at)["Approved"] == "1"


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
