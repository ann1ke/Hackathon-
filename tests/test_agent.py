"""The rule agent, offline: a scripted model drives the real workflow, validation and approval.

No network: every 'model' answer is scripted, and every request it would have received is
inspected, so these tests also prove what leaves the process.
"""

from __future__ import annotations

import json
import tomllib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pydantic")

from synthpop_constraints import RuleSet  # noqa: E402
from synthpop_constraints.agent import (  # noqa: E402
    Answer,
    ApprovalError,
    ChatResponse,
    DatasetCard,
    IncompleteRuleSetError,
    OutboundGuard,
    PrivacyPolicy,
    PrivacyViolation,
    ReplayClient,
    RuleAgent,
    RuleSession,
    ScriptedClient,
    ToolCall,
    suggest,
    verify_chain,
)
from synthpop_constraints.agent.llm import RecordingClient  # noqa: E402
from synthpop_constraints.agent.schemas import Question, RuleDraft  # noqa: E402

CANARY = "Zqxv-Canary-7781"


@pytest.fixture()
def pupils() -> pd.DataFrame:
    """An artificial pupils table: vmbo has at most 4 years; end date never before start date."""
    rng = np.random.default_rng(1)
    n = 400
    school = rng.choice(["vmbo", "havo", "vwo"], n, p=[0.5, 0.3, 0.2])
    year = np.where(school == "vmbo", rng.integers(1, 5, n), rng.integers(1, 7, n)).astype(float)
    year[rng.random(n) < 0.05] = np.nan
    start = rng.integers(1_600_000_000, 1_700_000_000, n)
    end = (start + rng.integers(0, 50_000_000, n)).astype(float)
    end[rng.random(n) < 0.3] = np.nan
    city = np.array([f"city-{i}" for i in range(n)], dtype=object)
    city[7] = CANARY
    rare = rng.choice(["normal", "other"], n).astype(object)
    rare[:3] = "Rare-Label-Xy"
    return pd.DataFrame({"School type": school, "Year": year, "Start": start, "End": end,
                         "City": city, "Track": rare})


def tool(name: str, args: dict, i: int = 0) -> ToolCall:
    return ToolCall(id=f"call_{name}_{i}", name=name, arguments=json.dumps(args))


def scripted(*responses: ChatResponse) -> ScriptedClient:
    queue = list(responses)
    return ScriptedClient(lambda m, t, f: queue.pop(0))


GOOD_RULE = {"id": "R1", "requirement": "R1", "description": "vmbo has at most 4 years",
             "when": "`School type` == 'vmbo'", "then": "isna(Year) or Year <= 4", "target": "Year"}
DATE_RULE = {"id": "R2", "requirement": "R2", "description": "end not before start",
             "when": "notna(End)", "then": "End >= Start", "target": "End"}


def make_session(df: pd.DataFrame, **kw) -> RuleSession:
    s = RuleSession(df, dataset_name="pupils", **kw)
    s.add_requirements([("R1", "Pupils in vmbo are never in year 5 or higher."),
                        ("R2", "A pupil never leaves before starting.")])
    return s


# --- privacy -------------------------------------------------------------------------------------

def test_card_discloses_only_frequent_labels_and_no_rows(pupils):
    card = DatasetCard.from_frame(pupils, PrivacyPolicy(min_cell=10)).as_dict()
    text = json.dumps(card)
    cols = {c["name"]: c for c in card["columns"]}
    assert cols["School type"]["values"] == ["havo", "vmbo", "vwo"]
    assert cols["City"]["kind"] == "text" and "values" not in cols["City"]
    assert "Rare-Label-Xy" not in text and cols["Track"]["values_not_disclosed"] == 1
    assert CANARY not in text
    assert "Unix timestamp" in cols["Start"]["hint"]
    assert "1600" not in text  # no numeric values, ranges are off by default


def test_guard_blocks_undisclosed_values_but_allows_user_text(pupils):
    card = DatasetCard.from_frame(pupils)
    guard = OutboundGuard(pupils, card)
    guard.check({"messages": [{"content": "vmbo havo City"}]})
    with pytest.raises(PrivacyViolation) as exc:
        guard.check({"messages": [{"content": f"row: {CANARY}"}]})
    assert CANARY not in str(exc.value)  # the blocked value is not echoed into logs
    with pytest.raises(PrivacyViolation):
        guard.check("rare-label-xy")  # case-insensitive
    guard.allow(["The user wrote Rare-Label-Xy themselves"])
    guard.check("Rare-Label-Xy")


def test_small_counts_are_suppressed_for_the_model(pupils):
    s = make_session(pupils)
    r = s.validator.validate_rule(RuleDraft(id="x", requirement="R1", description="", then="Year != 3"))
    view = s.validator.for_model(r)
    assert isinstance(view["violations_in_original"], int) and view["violations_in_original"] >= 10
    r = s.validator.validate_rule(RuleDraft(id="y", requirement="R1", description="",
                                            then="Track != 'Rare-Label-Xy'"))
    view = s.validator.for_model(r)
    assert view["violations_in_original"] == "<10"
    assert r.violations_in_original == 3  # people see the exact count


def test_literal_check_does_not_reveal_whether_a_rare_value_exists(pupils):
    s = make_session(pupils)
    rare = s.validator.validate_rule(RuleDraft(id="a", requirement="R1", description="",
                                               then="Track != 'Rare-Label-Xy'"))
    absent = s.validator.validate_rule(RuleDraft(id="a", requirement="R1", description="",
                                                 then="Track != 'Never-Seen-Q'"))
    m_rare = [i for i in rare.issues if i.code == "literal_not_disclosed"][0]
    m_absent = [i for i in absent.issues if i.code == "literal_not_disclosed"][0]
    assert m_rare.message.replace("Rare-Label-Xy", "V") == m_absent.message.replace("Never-Seen-Q", "V")
    assert "3 rows" in m_rare.detail and "does not occur" in m_absent.detail


# --- deterministic validation ------------------------------------------------------------------

def test_validator_catches_typical_model_mistakes(pupils):
    v = make_session(pupils).validator
    wrong_case = v.validate_rule(RuleDraft(id="a", requirement="R1", description="",
                                           when="`School type` == 'VMBO'", then="Year <= 4"))
    assert not wrong_case.ok and "did you mean ['vmbo']" in wrong_case.issues[0].message
    bad_col = v.validate_rule(RuleDraft(id="a", requirement="R1", description="", then="Yeer <= 4"))
    assert not bad_col.ok and "Year" in bad_col.issues[0].message
    bad_type = v.validate_rule(RuleDraft(id="a", requirement="R1", description="", then="Year == 'four'"))
    assert not bad_type.ok and bad_type.issues[0].code == "type_mismatch"
    unsafe = v.validate_rule(RuleDraft(id="a", requirement="R1", description="", then="__import__('os')"))
    assert not unsafe.ok and unsafe.issues[0].code == "syntax"
    too_strict = v.validate_rule(RuleDraft(id="a", requirement="R1", description="", then="Year <= 4"))
    assert too_strict.ok and "violated_in_original" in too_strict.warning_codes  # havo/vwo years 5-6
    good = v.validate_rule(RuleDraft(**GOOD_RULE))
    assert good.ok and not good.warning_codes and good.acts_at == "Year"
    assert good.flagged_in_stress > 0  # can fire once relations are broken
    assert good.empty_handling == {"Year": "never flagged"}


# --- the agent loop ---------------------------------------------------------------------------

def test_agent_self_corrects_with_deterministic_feedback(pupils):
    s = make_session(pupils)
    wrong = {**GOOD_RULE, "when": "`School type` == 'VMBO'"}
    question = {"id": "q1", "requirement": "R2", "rule_id": "R2", "question": "Is an empty end date fine?",
                "why_it_matters": "missing values", "options": [
                    {"label": "empty end is fine", "when": "notna(End)", "then": "End >= Start"},
                    {"label": "end must be known", "when": None, "then": "notna(End) and End >= Start"}]}
    client = scripted(
        ChatResponse(None, [tool("validate_rule", wrong)]),
        ChatResponse(None, [tool("submit_rules", {"rules": [wrong, DATE_RULE]})]),       # rejected: error
        ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE, DATE_RULE]})]),   # review round
        ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE, DATE_RULE], "questions": [question]})]),
    )
    turn = RuleAgent(client, always_ask_empty=False).draft(s)
    assert turn.accepted and turn.rejected_submissions == 1 and turn.llm_calls == 4
    first_result = json.loads(client.requests[1]["messages"][-1]["content"])
    assert first_result["ok"] is False and first_result["issues"][0]["code"] == "unknown_value"
    review = json.loads(client.requests[3]["messages"][-1]["content"])
    assert review["accepted"] is False and {i["finding"] for i in review["review"]} == {"empty_values"}
    assert {v.key for v in s.current_versions()} == {"R1", "R2"}
    assert all(v.origin == "llm" and v.status == "draft" for v in s.current_versions())
    assert s.requirement_status("R1") == "awaiting_approval"
    assert s.requirement_status("R2") == "needs_clarification"
    # nothing that identifies a row ever reached the model
    sent = json.dumps(client.requests)
    assert CANARY not in sent and "city-12" not in sent and "Rare-Label-Xy" not in sent
    assert verify_chain(s.audit.events)
    kinds = [e["kind"] for e in s.audit.events]
    assert kinds.count("llm_request") == 4 and "review" in kinds


def test_requirements_must_be_covered_and_contradictions_explained(pupils):
    s = make_session(pupils)
    strict = {**GOOD_RULE, "when": None, "then": "Year <= 4"}  # the data contradicts it
    client = scripted(
        ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE]})]),
        ChatResponse(None, [tool("submit_rules", {"rules": [strict, DATE_RULE]})]),
        ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE, DATE_RULE]})]),
        ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE, DATE_RULE]})]),
    )
    turn = RuleAgent(client, always_ask_empty=False).draft(s)
    errors = [json.loads(r["messages"][-1]["content"]) for r in client.requests[1:3]]
    assert "'R2' has no rule" in " ".join(errors[0]["errors"])
    assert "original data breaks this rule" in " ".join(errors[1]["errors"])
    assert turn.accepted and turn.rejected_submissions == 2


def test_option_answer_needs_no_model_and_free_text_does(pupils):
    s = make_session(pupils)
    q = {"id": "q1", "requirement": "R2", "rule_id": "R2", "question": "empty end?", "why_it_matters": "x",
         "options": [{"label": "fine", "when": "notna(End)", "then": "End >= Start"},
                     {"label": "must be known", "when": None, "then": "notna(End) and End >= Start"}]}
    sub = {"rules": [GOOD_RULE, DATE_RULE], "questions": [q]}
    client = scripted(ChatResponse(None, [tool("submit_rules", sub)]))
    RuleAgent(client, review=False, always_ask_empty=False).draft(s)
    calls = len(client.requests)
    RuleAgent(client, always_ask_empty=False).answer(s, [Answer(question_id="q1", option=1)], by="owner")
    assert len(client.requests) == calls  # no model call
    v = s.current("R2")
    assert v.origin == "option" and v.rule.then == "notna(End) and End >= Start" and v.version == 2
    # the data has empty end dates: enforcing "must be known" would fill them all in, so it cannot be approved
    errors = [i for i in v.report.issues if i.severity == "error"]
    assert [i.code for i in errors] == ["fills_empty_values"] and "notna(`End`)" in errors[0].message
    assert s.requirement_status("R2") == "invalid"
    with pytest.raises(ApprovalError, match="has errors"):
        s.approve("R2", "owner", acknowledge=v.report.warning_codes)


def test_model_weakening_a_settled_rule_is_flagged(pupils):
    s = make_session(pupils)
    s.add_rule("R2", "R2", then="notna(End) and End >= Start", by="analyst")
    weaker = {**DATE_RULE, "requirement": "R2"}  # empty end date allowed again
    client = scripted(ChatResponse(None, [tool("submit_rules", {"rules": [weaker]})]))
    s.add_question(Question(id="q9", requirement="R2", question="Anything else?", why_it_matters="-"), "analyst")
    RuleAgent(client, review=False, always_ask_empty=False).answer(s, [Answer(question_id="q9", text="no")], by="owner")
    v = s.current("R2")
    assert v.origin == "llm" and "weakens_previous" in v.report.warning_codes
    with pytest.raises(ApprovalError, match="weakens_previous"):
        s.approve("R2", "owner")
    s.approve("R2", "owner", acknowledge=["weakens_previous"])


# --- approval and export -----------------------------------------------------------------------

def test_approval_gate_and_strict_export(pupils):
    s = make_session(pupils)
    s.add_rule("R1", "R1", then="Year <= 4", by="analyst")  # contradicted by the data
    with pytest.raises(ApprovalError, match="violated_in_original"):
        s.approve("R1", "owner")
    s.add_rule("R1", "R1", when="`School type` == 'vmbo'", then="isna(Year) or Year <= 4", target="Year",
               by="analyst")
    a = s.approve("R1", "owner")
    assert a.version == 2 and a.sha256 == s.current("R1").sha256
    with pytest.raises(ApprovalError, match="already approved"):
        s.approve("R1", "owner")
    with pytest.raises(IncompleteRuleSetError, match="R2"):
        s.export_toml()
    s.add_rule("R1", "R1", when="`School type` == 'vmbo'", then="isna(Year) or Year <= 4.0", target="Year",
               by="analyst")  # edit voids approval
    assert s.requirement_status("R1") == "awaiting_approval"
    # a rule that only the rows with an empty steered column break would fill in every empty value: an error
    s.add_rule("R1", "R1", when="`School type` == 'vmbo'", then="Year <= 4", by="analyst")
    assert s.requirement_status("R1") == "invalid"
    assert "fills_empty_values" in [i.code for i in s.current("R1").report.issues if i.severity == "error"]
    s.add_rule("R1", "R1", when="`School type` == 'vmbo'", then="isna(Year) or Year <= 4", target="Year",
               by="analyst")
    s.approve("R1", "owner")
    with pytest.raises(ValueError, match="reason"):
        s.decide("R2", "rejected", "owner", " ")
    s.decide("R2", "rejected", "owner", "covered by the registration system")
    text = s.export_toml()
    spec = tomllib.loads(text)
    rules = RuleSet.from_dict(spec)
    assert [c.id for c in rules.constraints] == ["R1"]
    assert spec["meta"]["approvals"][0]["approver"] == "owner"
    assert not rules.violations(pupils).any().any()
    assert verify_chain(s.audit.events)


def test_audit_chain_detects_tampering(pupils):
    s = make_session(pupils)
    s.add_rule("R1", "R1", when="`School type` == 'vmbo'", then="isna(Year) or Year <= 4", by="analyst")
    assert verify_chain(s.audit.events)
    event = s.audit.of_kind("version_created")[0]
    event["payload"]["content"]["then"] = "True"
    assert not verify_chain(s.audit.events)


def test_export_round_trips_the_homicide_style_rule_file(pupils):
    s = make_session(pupils, tables={"years": {"vmbo": [1, 2, 3, 4], "havo": [1, 2, 3, 4, 5]}},
                     aliases={"school": "School type"})
    s.add_rule("R1", "R1", when="notna(Year) and school == 'vmbo'", then="Year in years[school]", by="a")
    s.add_derivation("R2", "End", "Start + 1", missing="model", by="a")
    s.approve("R1", "owner")
    s.approve("derive:End", "owner", acknowledge=["derivation_inexact"])
    s.decide("R2", "not_enforceable", "owner", "derived instead")
    rules = RuleSet.from_dict(tomllib.loads(s.export_toml()))
    assert rules.tables["years"]["vmbo"] == [1, 2, 3, 4] and rules.derivations[0].missing == "model"


# --- replay and suggestions --------------------------------------------------------------------

def test_record_and_strict_replay(tmp_path, pupils):
    sub = {"rules": [GOOD_RULE, DATE_RULE]}
    rec = RecordingClient(scripted(ChatResponse(None, [tool("submit_rules", sub)])), tmp_path / "c.json")
    s1 = make_session(pupils)
    RuleAgent(rec, review=False, always_ask_empty=False).draft(s1)
    s2 = make_session(pupils)
    RuleAgent(ReplayClient(tmp_path / "c.json"), review=False, always_ask_empty=False).draft(s2)
    assert [v.sha256 for v in s1.current_versions()] == [v.sha256 for v in s2.current_versions()]
    s3 = RuleSession(pupils)
    s3.add_requirements([("R1", "A different text")])
    with pytest.raises(Exception, match="not in c.json"):
        RuleAgent(ReplayClient(tmp_path / "c.json"), review=False, always_ask_empty=False).draft(s3)


def test_suggestions_need_evidence(pupils):
    s = make_session(pupils)
    plain = suggest(s, None, min_support=30)
    assert any(c["then"] == "`Start` <= `End`" for c in plain)
    assert all(c["holds_in_original"] for c in plain)
    analysis = {"reviews": [{"candidate": plain[0]["id"], "question_for_owner": "Q?",
                             "assessment": "likely_business_rule", "reasoning": "r", "same_as": ["nonexistent"]}],
                "hypotheses": [
                    {"description": "vmbo at most year 4", "when": "`School type` == 'vmbo'",
                     "then": "isna(Year) or Year <= 4", "reasoning": "domain"},
                    {"description": "everyone below year 4", "when": None, "then": "Year < 4", "reasoning": "x"}]}
    client = ScriptedClient(lambda m, t, f: ChatResponse(json.dumps(analysis)))
    out = suggest(s, RuleAgent(client, always_ask_empty=False), min_support=30)
    hyp = {h["question_for_owner"]: h for h in out if h["origin"] == "model_hypothesis"}
    assert hyp["vmbo at most year 4"]["kept"] and hyp["vmbo at most year 4"]["support"] > 100
    assert not hyp["everyone below year 4"]["kept"]
    assert out[0]["assessment"] == "likely_business_rule" and out[0]["same_as"] == []
    assert client.requests[0]["response_format"]["type"] == "json_schema"
    assert CANARY not in json.dumps(client.requests)


# --- HTTP API ------------------------------------------------------------------------------------

def test_api_manual_flow_without_a_model(pupils):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from synthpop_constraints.agent.api import DatasetSpec, create_app

    app = TestClient(create_app({"pupils": DatasetSpec(data=pupils)}))
    assert app.get("/health").json()["llm"] is None
    sid = app.post("/sessions", json={"dataset": "pupils", "requirements": [
        {"id": "R1", "text": "vmbo max year 4"}]}).json()["session"]
    assert app.post(f"/sessions/{sid}/draft", json={}).status_code == 503
    r = app.put(f"/sessions/{sid}/rules/R1", json={"requirement": "R1", "when": "`School type` == 'vmbo'",
                                                   "then": "isna(Year) or Year <= 4", "by": "analyst"})
    assert r.status_code == 200 and r.json()["report"]["ok"]
    assert app.get(f"/sessions/{sid}/export").status_code == 409  # not approved yet
    assert app.post(f"/sessions/{sid}/rules/R1/approve", json={"approver": "owner"}).status_code == 200
    toml_text = app.get(f"/sessions/{sid}/export").text
    assert RuleSet.from_dict(tomllib.loads(toml_text)).constraints[0].id == "R1"
    audit = app.get(f"/sessions/{sid}/audit").json()
    assert audit["chain_valid"] and audit["events"][-1]["kind"] == "exported"
    assert CANARY not in json.dumps(app.get("/datasets/pupils/card").json())


def test_tool_budget_still_allows_submitting(pupils):
    s = RuleSession(pupils, policy=PrivacyPolicy(max_tool_calls=2))
    s.add_requirements([("R1", "vmbo max year 4")])
    probes = [tool("validate_rule", GOOD_RULE, i) for i in range(3)]
    client = scripted(ChatResponse(None, probes),
                      ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE]})]))
    turn = RuleAgent(client, review=False, always_ask_empty=False).draft(s)
    budget = json.loads(client.requests[1]["messages"][-1]["content"])
    assert "budget" in budget["error"] and turn.accepted


def test_target_that_cannot_repair_violations_is_an_error(pupils):
    v = make_session(pupils).validator
    rule = RuleDraft(id="t", requirement="R1", description="",
                     when="`School type` == 'vmbo'", then="notna(End) and notna(Year)")
    report = v.validate_rule(rule)  # no target: enforced at End, which cannot fill in a missing Year
    issue = [i for i in report.issues if i.code == "target_cannot_repair"][0]
    assert issue.severity == "error" and report.acts_at == "End" and report.repairable_at_target < 0.99
    assert "'School type'" in issue.message
    good = v.validate_rule(RuleDraft(**GOOD_RULE))
    assert good.repairable_at_target == 1.0


def test_api_agent_flow_with_scripted_model(pupils):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from synthpop_constraints.agent.api import DatasetSpec, create_app

    q = {"id": "q1", "requirement": "R2", "rule_id": "R2", "question": "Is an empty end date fine?",
         "why_it_matters": "x", "options": [{"label": "fine", "when": "notna(End)", "then": "End >= Start"},
                                            {"label": "must be known", "when": None,
                                             "then": "notna(End) and End >= Start"}]}
    submission = {"rules": [GOOD_RULE, DATE_RULE], "questions": [q]}
    # the same submission every time (the review round asks once more; the model keeps its drafts)
    client = ScriptedClient(lambda m, t, f: ChatResponse(None, [tool("submit_rules", submission)]))
    app = TestClient(create_app({"pupils": DatasetSpec(data=pupils)}, client=client,
                                agent_options={"always_ask_empty": False}))
    reqs = [{"id": "R1", "text": "vmbo max year 4"}, {"id": "R2", "text": "never leave before starting"}]
    sid = app.post("/sessions", json={"dataset": "pupils", "requirements": reqs}).json()["session"]
    body = app.post(f"/sessions/{sid}/draft", json={}).json()
    assert body["turn"]["accepted"] and body["session"]["unresolved"] == ["R1", "R2"]
    r = app.post(f"/sessions/{sid}/rules/R2/approve", json={"approver": "owner"})
    assert r.status_code == 409 and "open questions" in r.json()["detail"]
    calls = len(client.requests)
    app.post(f"/sessions/{sid}/answers", json={"answers": [{"question_id": "q1", "option": 0}], "by": "owner"})
    assert len(client.requests) == calls
    for key in ("R1", "R2"):
        assert app.post(f"/sessions/{sid}/rules/{key}/approve", json={"approver": "owner"}).status_code == 200
    spec = tomllib.loads(app.get(f"/sessions/{sid}/export").text)
    assert [r["id"] for r in spec["rules"]] == ["R1", "R2"] and spec["meta"]["session"] == sid


def test_rejection_with_reason_makes_the_agent_revise(pupils):
    s = make_session(pupils)
    narrow = {**DATE_RULE, "when": "notna(End) and Start > 1650000000"}  # wrong scope
    client = scripted(ChatResponse(None, [tool("submit_rules", {"rules": [GOOD_RULE, narrow]})]),
                      ChatResponse(None, [tool("submit_rules", {"rules": [DATE_RULE]})]))
    agent = RuleAgent(client, review=False, always_ask_empty=False)
    agent.draft(s)
    turn = agent.revise(s, {"R2": "It applies to every pupil with an end date."}, by="owner")
    assert turn.accepted
    hist = s.history("R2")
    assert [v.status for v in hist] == ["rejected", "draft"] and hist[0].origin == "llm"
    assert any(e["kind"] == "rejected" and e["payload"]["reason"].startswith("It applies")
               for e in s.audit.events)
    assert "every pupil with an end date" in client.requests[-1]["messages"][-1]["content"]
    assert hist[1].change_vs_previous["tightened"] > 0
    assert s.current("R1").status == "draft"  # other requirements untouched


# --- always ask how empty values count -----------------------------------------------------------

EMPTY_Q = {"id": "qe", "requirement": "R2", "rule_id": "R2", "question": "Does an empty end date break the rule?",
           "why_it_matters": "which rows are flagged", "topics": ["empty_values"],
           "options": [{"label": "empty end is fine", "when": "notna(End)", "then": "End >= Start"},
                       {"label": "end must be known", "when": None, "then": "notna(End) and End >= Start"}]}


def test_rules_on_nullable_columns_need_an_empty_value_question(pupils):
    s = RuleSession(pupils)
    s.add_requirements([("R2", "A pupil never leaves before starting.")])
    untagged = {**EMPTY_Q, "topics": ["other"]}
    client = scripted(ChatResponse(None, [tool("submit_rules", {"rules": [DATE_RULE]})]),
                      ChatResponse(None, [tool("submit_rules", {"rules": [DATE_RULE], "questions": [untagged]})]),
                      ChatResponse(None, [tool("submit_rules", {"rules": [DATE_RULE], "questions": [EMPTY_Q]})]))
    turn = RuleAgent(client, review=False).draft(s)
    first = json.loads(client.requests[1]["messages"][-1]["content"])
    assert "can be empty (['End'])" in first["errors"][0] and "empty_values" in first["errors"][0]
    second = json.loads(client.requests[2]["messages"][-1]["content"])
    assert second["accepted"] is False  # a question about something else does not count
    assert turn.accepted and turn.rejected_submissions == 2
    assert s.open_questions("R2")[0].topics == ["empty_values"]


def test_rules_on_complete_columns_need_no_empty_value_question(pupils):
    s = RuleSession(pupils)
    s.add_requirements([("R3", "vmbo pupils started after 2020.")])
    rule = {"id": "R3", "requirement": "R3", "description": "", "when": "`School type` == 'vmbo'",
            "then": "Start > 1500000000"}  # School type and Start are never empty
    client = scripted(ChatResponse(None, [tool("submit_rules", {"rules": [rule]})]))
    assert RuleAgent(client, review=False).draft(s).accepted and len(client.requests) == 1


def test_an_answered_empty_value_question_settles_later_turns(pupils):
    s = RuleSession(pupils)
    s.add_requirements([("R2", "A pupil never leaves before starting.")])
    strict = {**DATE_RULE, "when": None, "then": "isna(End) or End >= Start"}
    client = scripted(ChatResponse(None, [tool("submit_rules", {"rules": [DATE_RULE], "questions": [EMPTY_Q]})]),
                      ChatResponse(None, [tool("submit_rules", {"rules": [strict]})]))
    agent = RuleAgent(client, review=False)
    agent.draft(s)
    turn = agent.answer(s, [Answer(question_id="qe", text="An empty end date is fine.")], by="owner")
    assert turn.accepted and turn.rejected_submissions == 0
    assert s.requirement_status("R2") == "awaiting_approval"


# --- the outbound guard: fixed app text, schema names, and dynamic content on later turns --------------

def _hidden_labels_frame(label: str, column: str = "Kind", n: int = 60) -> pd.DataFrame:
    """A table with a text column whose labels are hidden (sharing off) and include ``label``."""
    rng = np.random.default_rng(3)
    return pd.DataFrame({column: rng.choice([label, "other-label"], n), "Amount": rng.integers(0, 9, n)})


def test_fixed_app_text_may_contain_a_word_that_is_also_a_hidden_label():
    from synthpop_constraints.agent.agent import TOOLS
    from synthpop_constraints.agent.privacy import dumps, fixed_fields
    from synthpop_constraints.agent.prompts import SYSTEM, drafting_request

    label = "requirement"                      # a hidden label that is also an ordinary word of the prompts
    assert label in SYSTEM and label in json.dumps(TOOLS)
    data = _hidden_labels_frame(label)
    session = RuleSession(data, policy=PrivacyPolicy(max_categories=0))     # sharing off: labels are hidden
    assert label not in json.dumps(session.card.as_dict()) and session.guard.n_sensitive == 2
    request = drafting_request(session.card.as_dict(), [{"id": "r", "text": "Amount is positive"}], {}, {}, [])
    fixed = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]
    session.guard.check({"messages": fixed, "tools": TOOLS, "response_format": None})   # fixed text passes

    # the same text is blocked when it comes from anywhere that can carry dataset values ...
    for leak in (f"the column holds {label}",                                           # a later user turn
                 dumps(fixed_fields({"error": f"{label!r} is not allowed here"})),      # a tool result
                 drafting_request({"columns": [{"name": "Kind", "values": [label]}]}, [], {}, {}, [])):   # the card
        with pytest.raises(PrivacyViolation) as exc:
            session.guard.check({"messages": [*fixed, {"role": "tool", "content": leak}], "tools": TOOLS})
        assert label not in str(exc.value) and "messages[2].content" in str(exc.value)
    # ... and the exemption follows where the text comes from, not what it says
    with pytest.raises(PrivacyViolation):
        session.guard.check({"messages": [{"role": "system", "content": SYSTEM + " "}]})
    with pytest.raises(PrivacyViolation):
        session.guard.check({"messages": [{"role": "system", "content": json.loads(json.dumps(SYSTEM))}]})
    cleaned, n = session.guard.redact({"error": f"{label!r} is not a value", "instructions": SYSTEM})
    assert n == 1 and label not in cleaned["error"] and "[redacted]" in cleaned["error"]
    assert cleaned["instructions"] == SYSTEM                                           # fixed text is left alone


def test_a_hidden_label_inside_a_column_name_is_allowed_only_there():
    """Column names are permitted schema metadata. A label that is a word of a column name may be sent
    as part of that name, and nowhere else."""
    from synthpop_constraints.agent.prompts import drafting_request

    data = _hidden_labels_frame("rural", column="Urban vs rural").assign(Place=lambda d: d["Urban vs rural"])
    session = RuleSession(data, policy=PrivacyPolicy(max_categories=0))
    card = session.card.as_dict()
    assert "rural" not in json.dumps([c for c in card["columns"] if c["name"] == "Place"])
    session.guard.check({"messages": [{"role": "user", "content": drafting_request(card, [], {}, {}, [])}]})
    session.guard.check("the rule acts at column 'Urban vs rural'")
    for leak in ("'rural' is a value of 'Urban vs rural'", "Place is rural", "rural vs Urban", "RURAL"):
        with pytest.raises(PrivacyViolation):
            session.guard.check({"messages": [{"role": "tool", "content": leak}]})
    with pytest.raises(PrivacyViolation):   # a longer value is not sheltered by a name inside it
        RuleSession(data.assign(Place="Urban vs rural area"), policy=PrivacyPolicy(max_categories=0)).guard.check(
            "Urban vs rural area")


def test_a_value_in_json_cannot_hide_behind_escaping():
    data = _hidden_labels_frame('say "cheese" now')
    session = RuleSession(data, policy=PrivacyPolicy(max_categories=0))
    hidden = json.dumps({"error": 'say "cheese" now'})          # the quotes are escaped inside the JSON string
    assert 'say "cheese" now' not in hidden
    with pytest.raises(PrivacyViolation):
        session.guard.check({"messages": [{"role": "tool", "content": hidden}]})


def test_a_secret_in_a_validation_error_on_a_later_turn_never_reaches_the_client_or_the_logs(pupils, monkeypatch):
    """A validator that (wrongly) echoed a data value: the value is removed at its source."""
    session = RuleSession(pupils, policy=PrivacyPolicy(max_categories=0))
    session.add_requirements([("order", "The end is not before the start.")])
    rule = {"id": "order", "requirement": "order", "description": "end after start",
            "when": "notna(End)", "then": "End >= Start", "target": "End"}
    original = session.validator.for_model
    calls = {"n": 0}

    def leaky(report):
        out = dict(original(report))
        calls["n"] += 1
        if calls["n"] >= 2:                                  # only from the second check on: a later turn
            out["issues"] = [*out.get("issues", []), {"severity": "warning", "code": "note",
                                                      "message": f"example value: {CANARY} (row 7)"}]
        return out

    monkeypatch.setattr(session.validator, "for_model", leaky)
    step = {"n": 0}

    def model(messages, tools, response_format):
        step["n"] += 1
        if step["n"] <= 3:
            return ChatResponse(None, [ToolCall(id=f"c{step['n']}", name="validate_rule", arguments=json.dumps(
                {k: rule[k] for k in ("id", "requirement", "description", "when", "then", "target")}))])
        return ChatResponse(None, [ToolCall(id="done", name="submit_rules", arguments=json.dumps({"rules": [rule]}))])

    client = ScriptedClient(model)
    turn = RuleAgent(client, review=False, always_ask_empty=False).draft(session)
    assert turn.accepted and calls["n"] >= 3 and len(client.requests) == 4      # the flow went on after the leak
    everything = json.dumps([client.requests, session.messages, session.audit.events], default=str)
    assert CANARY not in everything                                             # client, history and audit log
    assert "example value: [redacted] (row 7)" in json.dumps(client.requests)
    redactions = [e for e in session.audit.events if e["payload"].get("values_redacted")]
    assert redactions                                                           # counted, without the value

    # a value that enters the history some other way is blocked before the next request, and not echoed
    session.messages.append({"role": "user", "content": f"note from a tool: {CANARY}"})
    session.add_requirements([("positive", "Year is positive.")])
    before = len(client.requests)
    with pytest.raises(PrivacyViolation) as exc:
        RuleAgent(client, review=False, always_ask_empty=False).draft(session)
    assert len(client.requests) == before and CANARY not in str(exc.value)
    assert CANARY not in json.dumps(session.audit.events, default=str)


def test_a_column_name_passes_but_a_separate_hidden_value_next_to_it_does_not():
    """The documented edge case: a permitted column name contains a hidden label. The name may be sent;
    a hidden value in the surrounding dynamic text is blocked in a request and redacted in a tool result."""
    from synthpop_constraints.agent.privacy import dumps, fixed_fields

    name = "Urban vs rural"
    data = _hidden_labels_frame("rural", column=name).assign(Place=lambda d: np.where(d.index % 2, "harbour", "rural"))
    session = RuleSession(data, policy=PrivacyPolicy(max_categories=0))
    guard = session.guard

    for fine in (f"enforced at column {name!r}", f"{name}: missing 2%", f'{{"name": "{name}", "kind": "text"}}',
                 f"{name} and {name.upper()}"):
        guard.check({"messages": [{"role": "tool", "content": fine}]})
        assert guard.redact(fine) == (fine, 0)

    leaks = {
        f"{name!r} holds the value rural": 1,                 # the same label, separately
        f"rural is a value of {name!r}": 1,
        f"{name}: harbour": 1,                                # another hidden value next to the name
        f"{name}ity": 1,                                      # the name running on is not the name
        f"x{name}": 1,
        f"{name} / rural / harbour / {name}": 2,
    }
    for leak, hidden in leaks.items():
        for content in (leak, dumps(fixed_fields({"error": leak})), json.dumps({"issues": [{"message": leak}]})):
            with pytest.raises(PrivacyViolation) as exc:
                guard.check({"messages": [{"role": "user", "content": "ok"}, {"role": "tool", "content": content}]})
            assert "rural" not in str(exc.value) and "harbour" not in str(exc.value)
        cleaned, n = guard.redact({"error": leak})
        assert n == hidden, leak
        rest = cleaned["error"].replace(name, "").replace(name.upper(), "").casefold()
        assert "rural" not in rest and "harbour" not in rest   # only the permitted name is left
        guard.check({"messages": [{"role": "tool", "content": dumps(fixed_fields(cleaned))}]})   # now it may go

    # in the agent loop: a tool result that names the column and leaks a value is redacted before it is logged or sent
    session.add_requirements([("r", "Amount is not negative.")])
    monkey = session.validator.for_model
    session.validator.for_model = lambda report: {**monkey(report), "note": f"{name!r} is mostly harbour"}
    rule = {"id": "r", "requirement": "r", "description": "not negative", "when": None, "then": "Amount >= 0",
            "target": "Amount"}
    step = {"n": 0}

    def model(messages, tools, response_format):
        step["n"] += 1
        tool = "validate_rule" if step["n"] == 1 else "submit_rules"
        return ChatResponse(None, [ToolCall(id=f"c{step['n']}", name=tool,
                                            arguments=json.dumps(rule if step["n"] == 1 else {"rules": [rule]}))])

    client = ScriptedClient(model)
    assert RuleAgent(client, review=False, always_ask_empty=False).draft(session).accepted
    everything = json.dumps([client.requests, session.audit.events], default=str)
    assert "harbour" not in everything and f"'{name}' is mostly [redacted]" in everything
