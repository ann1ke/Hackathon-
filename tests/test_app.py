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
