"""The rule agent: one tool-calling model inside a controlled Python workflow.

Workflow (the model never leaves it):

``draft``    requirements in plain language -> the model drafts rules, calls deterministic tools
             (``validate_rule``, ``validate_derivation``, ``describe_column``) to check and correct
             them, and ends with ``submit_rules``. The submission is validated again in Python; with
             errors it goes back to the model, without errors it becomes *draft versions* in the
             session. Ambiguities come back as questions with rule variants as options.
``answer``   choosing an option applies that variant without any model call; free-text answers go
             back to the model, which revises only the affected requirements.
``suggest``  a deterministic search finds candidate rules with evidence; the model phrases them as
             questions, judges them and may add hypotheses, which are kept only if the data supports
             them. Nothing is applied: a person adopts a suggestion, then approves it like any rule.

Approval, export and synthesis happen in :class:`~.session.RuleSession` and the engine, without
the model. Every request passes :class:`~.privacy.OutboundGuard` and is written to the audit log.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel, ValidationError

from ..suggest import suggest_rules
from .audit import canonical_hash
from .llm import ChatClient, ChatResponse
from .privacy import suppress
from .prompts import (
    PROMPT_VERSION,
    SUGGEST_SYSTEM,
    SYSTEM,
    answers_message,
    drafting_request,
    revision_message,
    suggestion_request,
)
from .schemas import (
    Answer,
    DerivationDraft,
    Option,
    Requirement,
    RuleDraft,
    Submission,
    SuggestionAnalysis,
)
from .session import RuleSession


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic schemas use $defs/$ref; inline them for providers that do not resolve refs."""
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    return _inline_refs(model.model_json_schema())


def _tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [
    _tool("describe_column", "The privacy-filtered description of one column (type, missing share, labels).",
          {"type": "object", "properties": {"column": {"type": "string"}}, "required": ["column"]}),
    _tool("validate_rule", "Deterministically check one draft rule: syntax, columns, labels, whether the "
          "original data follows it, whether it can fire, where synthesis enforces it.", _schema(RuleDraft)),
    _tool("validate_derivation", "Deterministically check a derived column: does the expression reproduce "
          "the column in the original data, and its missing values?", _schema(DerivationDraft)),
    _tool("submit_rules", "Submit the final drafts for the requirements of this turn. They are validated again; "
          "on errors you get them back. Call once at the end.", _schema(Submission)),
]


@dataclass
class TurnResult:
    """What happened in one agent turn (also recorded in the audit log)."""

    accepted: bool
    steps: int = 0
    tool_calls: int = 0
    rejected_submissions: int = 0
    versions: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    not_enforceable: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    llm_calls: int = 0
    review: bool = False  # the first error-free submission gets one review round
    review_items: list[dict[str, Any]] = field(default_factory=list)


class RuleAgent:
    """A single tool-calling agent bound to a :class:`ChatClient` (GreenPT, local or fake)."""

    def __init__(self, client: ChatClient, max_steps: int = 16, max_nudges: int = 2, review: bool = True,
                 always_ask_empty: bool = True):
        """:param review: give the first error-free submission of a drafting turn one review round
        with the deterministic ambiguity findings (empty values, overlapping rules).
        :param always_ask_empty: refuse a submission unless every requirement whose rules use a column
        that can be empty has a question about empty values (topic ``empty_values``), or had one answered.
        How missing values count is rarely in the text, and an unasked assumption is never confirmed."""
        self.client = client
        self.review = review
        self.always_ask_empty = always_ask_empty
        self.max_steps = max_steps
        self.max_nudges = max_nudges

    # --- public workflow -------------------------------------------------------------------------
    def draft(self, session: RuleSession, requirements: Iterable[str] | None = None) -> TurnResult:
        """Draft rules for the given requirement ids (default: all without a draft)."""
        ids = list(requirements) if requirements is not None else [
            r for r in session.requirements if session.requirement_status(r) == "no_draft"]
        if not ids:
            return TurnResult(accepted=True)
        reqs = [{"id": r, "text": session.requirements[r].text} for r in ids]
        existing = [self._rule_view(v) for v in session.current_versions() if v.requirement not in ids]
        if not session.messages:
            session.messages.append({"role": "system", "content": SYSTEM})
        message = drafting_request(session.card.as_dict(), reqs, session.tables, session.aliases, existing)
        return self._run(session, message, ids, review=self.review)

    def answer(self, session: RuleSession, answers: Iterable[Answer], by: str = "user") -> TurnResult:
        """Apply answers. Option choices are applied directly; free-text answers go to the model."""
        free: list[dict[str, Any]] = []
        result = TurnResult(accepted=True)
        for a in answers:
            v = session.answer(a, by)
            if v is not None:
                result.versions.append(f"{v.key}@{v.version}")
            else:
                q = session.questions[a.question_id]
                free.append({"question_id": q.id, "requirement": q.requirement, "rule_id": q.rule_id,
                             "question": q.question, "answer": a.text})
        if not free:
            return result
        if not session.messages:
            session.messages.append({"role": "system", "content": SYSTEM})
        ids = list(dict.fromkeys(f["requirement"] for f in free))
        turn = self._run(session, answers_message(free), ids)
        turn.versions = result.versions + turn.versions
        return turn

    def revise(self, session: RuleSession, feedback: dict[str, str], by: str = "user") -> TurnResult:
        """A person rejected drafts with a reason (``{requirement id: reason}``): the model revises them.

        The rejected versions stay in the history; the revision is a new draft that needs approval."""
        for req, reason in feedback.items():
            if req not in session.requirements:
                raise KeyError(f"unknown requirement {req!r}")
            for v in session.current_versions(req):
                if v.status != "approved":
                    session.reject(v.key, by, reason)
        session.guard.allow(feedback.values())
        if not session.messages:
            session.messages.append({"role": "system", "content": SYSTEM})
        items = [{"requirement": r, "text": session.requirements[r].text, "feedback": t} for r, t in feedback.items()]
        return self._run(session, revision_message(items), list(feedback))

    # --- the loop --------------------------------------------------------------------------------
    def _run(self, session: RuleSession, user_message: str, expected: list[str], review: bool = False) -> TurnResult:
        result = TurnResult(accepted=False, review=review)
        session.messages.append({"role": "user", "content": user_message})
        sent = len(session.messages) - 1
        nudges = 0
        last_submission: Submission | None = None
        session.audit.record("turn_started", "system", requirements=expected, prompt_version=PROMPT_VERSION)
        while result.steps < self.max_steps:
            result.steps += 1
            response, call_id = self._call(session, session.messages, TOOLS, sent)
            sent = len(session.messages)
            result.llm_calls += 1
            for k, v in response.usage.items():
                result.usage[k] = result.usage.get(k, 0) + int(v or 0)
            session.messages.append(response.as_message())
            if not response.tool_calls:
                if nudges >= self.max_nudges:
                    result.errors.append("the model stopped without submitting")
                    break
                nudges += 1
                session.messages.append({"role": "user", "content": "Call submit_rules with your drafts now."})
                continue
            accepted = False
            for tc in response.tool_calls:
                result.tool_calls += 1
                if result.tool_calls > session.policy.max_tool_calls and tc.name != "submit_rules":
                    out: dict[str, Any] = {"error": "tool budget exhausted: call submit_rules now"}
                else:
                    out, submission = self._dispatch(session, tc.name, tc.arguments, expected, call_id, result)
                    if submission is not None:
                        last_submission = submission
                    if out.get("accepted"):
                        accepted = True
                    elif tc.name == "submit_rules" and "review" not in out:
                        result.rejected_submissions += 1
                session.audit.record("tool_call", "system", llm_call=call_id, tool=tc.name,
                                     arguments=tc.arguments, result=out)
                session.messages.append({"role": "tool", "tool_call_id": tc.id,
                                         "content": json.dumps(out, ensure_ascii=False)})
            if accepted:
                result.accepted = True
                break
        if not result.accepted and last_submission is not None:
            # keep the last attempt, visibly invalid, so a person can fix it by hand
            self._apply(session, last_submission, expected, "llm-unaccepted", result)
            result.errors.append("submission not accepted within the step budget; drafts kept for manual review")
        session.audit.record("turn_finished", "system", accepted=result.accepted, steps=result.steps,
                             tool_calls=result.tool_calls, rejected_submissions=result.rejected_submissions,
                             usage=result.usage, errors=result.errors)
        return result

    def _call(self, session: RuleSession, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
              new_from: int, response_format: dict[str, Any] | None = None) -> tuple[ChatResponse, str]:
        payload = {"messages": messages, "tools": tools, "response_format": response_format}
        session.guard.check(payload)  # raises PrivacyViolation before anything leaves the process
        call_id = session.audit.record(
            "llm_request", self.client.model, client=self.client.describe(), prompt_version=PROMPT_VERSION,
            messages_sha256=canonical_hash(messages), new_messages=messages[new_from:],
            tools=[t["function"]["name"] for t in tools or []], response_format=bool(response_format))
        response = self.client.chat(messages, tools, response_format)
        session.audit.record("llm_response", self.client.model, request=call_id, **response.to_dict())
        return response, call_id

    # --- tools -----------------------------------------------------------------------------------
    def _dispatch(self, session: RuleSession, name: str, arguments: str, expected: list[str], call_id: str,
                  result: TurnResult) -> tuple[dict[str, Any], Submission | None]:
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return {"error": f"arguments are not valid JSON: {exc.msg}"}, None
        v = session.validator
        try:
            if name == "describe_column":
                col = session.aliases.get(args.get("column", ""), args.get("column", ""))
                if col not in session.card.names:
                    return {"error": f"unknown column {args.get('column')!r}",
                            "columns": list(session.card.names)}, None
                return session.card.column(col).as_dict(), None
            if name == "validate_rule":
                return v.for_model(v.validate_rule(RuleDraft.model_validate(args))), None
            if name == "validate_derivation":
                return v.for_model(v.validate_derivation(DerivationDraft.model_validate(args))), None
            if name == "submit_rules":
                sub = Submission.model_validate(args)
                errors = self._check_submission(session, sub, expected)
                if errors:
                    return {"accepted": False, "errors": errors}, sub
                if result.review:
                    result.review = False
                    items = self._review_items(session, sub)
                    if items:
                        result.review_items = items
                        session.audit.record("review", "system", llm_call=call_id, items=items)
                        return {"accepted": False, "review": items, "instructions": (
                            "No errors. Before acceptance, settle these points once. They are facts about your "
                            "drafts, not mistakes. For each: keep the draft only if the requirement text states "
                            "the answer explicitly (e.g. it says what an empty value means, or names the cases the "
                            "rule applies to). Otherwise ask the data owner: an assumption is not a decision, "
                            "nobody confirms it. Combine the points of one requirement into one question, with "
                            "your draft as one option. Then call submit_rules again with the complete "
                            "submission.")}, sub
                self._apply(session, sub, expected, call_id, result)
                return {"accepted": True, "rules": [r.id for r in sub.rules],
                        "questions": [q.id for q in sub.questions]}, sub
        except ValidationError as exc:
            return {"error": "arguments do not match the schema",
                    "details": [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()][:10]}, None
        return {"error": f"unknown tool {name!r}"}, None

    def _check_submission(self, session: RuleSession, sub: Submission, expected: list[str]) -> list[str]:
        v = session.validator
        errors: list[str] = []
        ids = [r.id for r in sub.rules]
        for dup in sorted({i for i in ids if ids.count(i) > 1}):
            errors.append(f"duplicate rule id {dup!r}")
        others = {x.key for x in session.current_versions() if x.requirement not in expected}
        for clash in sorted(set(ids) & others):
            errors.append(f"rule id {clash!r} is already used by another requirement")
        allowed = set(expected)
        for item in [*sub.rules, *sub.derivations, *sub.questions, *sub.not_enforceable]:
            if item.requirement not in allowed:
                errors.append(f"{item.requirement!r} is not a requirement of this turn ({sorted(allowed)})")
        covered = {r.requirement for r in sub.rules} | {n.requirement for n in sub.not_enforceable}
        for req in expected:
            if req not in covered:
                errors.append(f"requirement {req!r} has no rule (submit your best draft, and a question if unsure; "
                              "or list it under not_enforceable with a reason)")
        claimed = {n.requirement for n in sub.not_enforceable}
        for req in sorted(claimed & ({r.requirement for r in sub.rules} | {d.requirement for d in sub.derivations})):
            errors.append(f"requirement {req!r} is listed as not enforceable but also has rules or derivations; "
                          "choose one")
        asked = {q.requirement for q in sub.questions}
        if self.always_ask_empty:
            errors += self._missing_empty_questions(session, sub)
        # Findings that mean "the draft and the data disagree" must not reach a person silently:
        # either the draft is fixed, or the data owner is asked.
        must_ask = {"violated_in_original", "never_applies", "derivation_inexact", "missing_pattern_differs"}
        constraints = []
        for r in sub.rules:
            rep = v.validate_rule(r)
            errs = [i.message for i in rep.issues if i.severity == "error"]
            errors += [f"rule {r.id}: {e}" for e in errs]
            unexplained = [i for i in rep.issues if i.code in must_ask]
            if unexplained and r.requirement not in asked:
                errors += [f"rule {r.id}: {i.message} Re-read the requirement and fix the rule; if you are sure it is "
                           "right, add a question for the data owner about it." for i in unexplained]
            c, _ = v.constraint(r)
            if c is not None:
                constraints.append(c)
        derivations = []
        for d in sub.derivations:
            rep = v.validate_derivation(d)
            errors += [f"derivation {d.column}: {i.message}" for i in rep.issues if i.severity == "error"]
            unexplained = [i for i in rep.issues if i.code in must_ask]
            if unexplained and d.requirement not in asked:
                errors += [f"derivation {d.column}: {i.message} Fix it, drop it, or ask the data owner."
                           for i in unexplained]
            dv, _ = v.derivation(d)
            if dv is not None:
                derivations.append(dv)
        rules_by_id = {r.id: r for r in sub.rules}
        for q in sub.questions:
            base = rules_by_id.get(q.rule_id) if q.rule_id else None
            if q.rule_id and base is None and session.current(q.rule_id) is None:
                errors.append(f"question {q.id}: rule_id {q.rule_id!r} is not a submitted rule")
            target = base.target if base is not None else None
            for i, opt in enumerate(q.options):
                _, issues = v.constraint(opt, f"{q.id}-option{i}", target)
                errors += [f"question {q.id} option {i}: {x.message}" for x in issues if x.severity == "error"]
        if not errors:
            kept_c = [c for x in session.current_versions() if x.requirement not in expected and x.rule is not None
                      for c in [v.constraint(x.rule)[0]] if c is not None]
            kept_d = [d for x in session.current_versions() if x.requirement not in expected
                      and x.derivation is not None for d in [v.derivation(x.derivation)[0]] if d is not None]
            errors += [i.message for i in v.check_order(kept_c + constraints, kept_d + derivations)]
        return errors

    @staticmethod
    def _missing_empty_questions(session: RuleSession, sub: Submission) -> list[str]:
        """Requirements whose rules use a column that can be empty, without an empty-value question."""
        data = session.validator.data
        settled = {q.requirement for qid, q in session.questions.items() if "empty_values" in q.topics
                   and qid in session.answers and not (session.answers[qid].text or "").startswith("(superseded")}
        asking = {q.requirement for q in sub.questions if "empty_values" in q.topics}
        nullable: dict[str, set[str]] = {}
        for r in sub.rules:
            c, _ = session.validator.constraint(r)
            if c is not None:
                nullable.setdefault(r.requirement, set()).update(
                    col for col in c.columns if col in data.columns and data[col].isna().any())
        return [f"requirement {req!r}: its rules use columns that can be empty ({sorted(cols)}). Ask the data owner "
                "how an empty value counts: add a question with topics ['empty_values'] (your draft as one option)."
                for req, cols in nullable.items() if cols and req not in settled | asking]

    @staticmethod
    def _review_items(session: RuleSession, sub: Submission) -> list[dict[str, Any]]:
        """Deterministic ambiguity findings: how empty values are treated, and overlapping rules."""
        v = session.validator
        asked = {q.requirement for q in sub.questions}
        items: list[dict[str, Any]] = []
        compiled = []
        for r in sub.rules:
            c, _ = v.constraint(r)
            if c is None:
                continue
            compiled.append((r.id, c))
            if r.requirement in asked:
                continue
            handling = v.empty_handling(c)
            if handling:
                items.append({"rule": r.id, "finding": "empty_values",
                              "when_column_is_empty": handling,
                              "check": "Does the requirement say how an empty value of these columns counts?"})
        req_of = {r.id: r.requirement for r in sub.rules}
        for o in v.overlaps(compiled):
            a, b = o["rules"]
            if req_of[a] == req_of[b]:
                continue
            items.append({"rules": [a, b], "finding": "overlap", "shared_columns": o["shared_columns"],
                          "check": f"Some rows break both {a} and {b}. Should each rule also apply to the cases "
                                   "the other one covers, or is its scope narrower?"})
        return items

    def _apply(self, session: RuleSession, sub: Submission, expected: list[str], call_id: str,
               result: TurnResult) -> None:
        author = self.client.model
        new_keys = {r.id for r in sub.rules} | {f"derive:{session.aliases.get(d.column, d.column)}"
                                                for d in sub.derivations}
        for req in {*expected}:
            for old in session.current_versions(req):
                if old.key not in new_keys:
                    session.retire(old.key, author, "not in the model's revised submission")
            for q in session.open_questions(req):  # questions of an earlier turn are replaced
                session.answers[q.id] = Answer(question_id=q.id, text="(superseded by a revised submission)")
                session.audit.record("question_superseded", author, question=q.id)
        known = set(expected)
        sub = sub.model_copy(update={
            "rules": [r for r in sub.rules if r.requirement in known],
            "derivations": [d for d in sub.derivations if d.requirement in known],
            "questions": [q for q in sub.questions if q.requirement in known],
            "not_enforceable": [n for n in sub.not_enforceable if n.requirement in known]})
        for r in sub.rules:
            ver = session.add_version(r, "llm", author, call_id)
            result.versions.append(f"{ver.key}@{ver.version}")
        for d in sub.derivations:
            ver = session.add_version(d, "llm", author, call_id)
            result.versions.append(f"{ver.key}@{ver.version}")
        for q in sub.questions:
            session.add_question(q, author, call_id)
            result.questions.append(q.id)
        for n in sub.not_enforceable:
            session.claims[n.requirement] = n
            session.audit.record("claimed_not_enforceable", author, llm_call=call_id, **n.model_dump())
            result.not_enforceable.append(n.requirement)

    @staticmethod
    def _rule_view(v) -> dict[str, Any]:
        if v.rule is not None:
            return {"id": v.rule.id, "requirement": v.requirement, "when": v.rule.when, "then": v.rule.then}
        return {"derive": v.derivation.column, "expression": v.derivation.expression}

    # --- suggestions -----------------------------------------------------------------------------
    def suggest(self, session: RuleSession, min_support: int = 30, max_candidates: int = 25) -> list[dict[str, Any]]:
        """Evidence-backed candidate rules for the data owner (never applied automatically)."""
        return suggest(session, self, min_support=min_support, max_candidates=max_candidates)


def _candidate_evidence(session: RuleSession, when: str | None, then: str, min_support: int) -> dict[str, Any] | None:
    """Deterministic evidence for a candidate rule, or ``None`` if it does not compile."""
    v = session.validator
    c, issues = v.constraint(Option(label="", when=when, then=then), "candidate")
    if c is None:
        return None
    report = v.validate_rule(Option(label="", when=when, then=then), "candidate")
    if not report.ok:
        return None
    # implied by the current rules? test on original + scrambled rows that satisfy all of them
    current = [x for x in session.current_versions() if x.rule is not None]
    both = pd.concat([session.data, v.stress], ignore_index=True)
    ok = pd.Series(True, index=both.index)
    for x in current:
        cc, _ = v.constraint(x.rule)
        if cc is not None:
            ok &= ~cc.violations(both)
    applies = c.when.evaluate_bool(both[ok]) if c.when is not None else pd.Series(True, index=both[ok].index)
    implied = bool(applies.any()) and not bool(c.violations(both[ok]).any())
    return {
        "holds_in_original": report.violations_in_original == 0,
        "support": report.applies_in_original,
        "violations_in_original": report.violations_in_original,
        "implied_by_current_rules": implied,
        "broken_in_reference": report.violations_in_reference,
        "reference_rows": report.reference_rows,
        "meets_min_support": (report.applies_in_original or 0) >= min_support,
    }


def suggest(session: RuleSession, agent: RuleAgent | None = None, min_support: int = 30,
            max_candidates: int = 25) -> list[dict[str, Any]]:
    """Candidate rules with evidence. Works without a model (``agent=None``): then the questions
    are templated and there is no assessment or hypothesis."""
    min_support = max(min_support, session.policy.min_cell)
    raw = suggest_rules(session.data, min_support=min_support)
    cands: list[dict[str, Any]] = []
    for i, r in enumerate(raw.head(max_candidates).to_dict(orient="records")):
        ev = _candidate_evidence(session, r["if"], r["then"], min_support)
        if ev is None:
            continue
        cands.append({"id": f"c{i + 1}", "origin": "data_search", "kind": r["kind"], "when": r["if"],
                      "then": r["then"], "p_chance": float(f"{r['p_chance']:.2e}"), **ev})
    session.audit.record("candidates_found", "system", n=len(cands), min_support=min_support)

    if agent is not None and cands:
        model_view = [{"id": c["id"], "when": c["when"], "then": c["then"], "kind": c["kind"],
                       "support": suppress(c["support"], session.policy), "p_chance": c["p_chance"],
                       "implied_by_current_rules": c["implied_by_current_rules"],
                       "broken_by_unconstrained_synthesis": (suppress(c["broken_in_reference"], session.policy)
                                                             if c["broken_in_reference"] is not None else None)}
                      for c in cands]
        existing = [RuleAgent._rule_view(v) for v in session.current_versions()]
        messages = [{"role": "system", "content": SUGGEST_SYSTEM},
                    {"role": "user", "content": suggestion_request(session.card.as_dict(), existing, model_view)}]
        fmt = {"type": "json_schema", "json_schema": {"name": "suggestion_analysis",
                                                      "schema": _schema(SuggestionAnalysis)}}
        analysis = None
        for _attempt in range(2):
            response, _ = agent._call(session, messages, None, 0, fmt)
            try:
                analysis = SuggestionAnalysis.model_validate_json(_strip_fences(response.content or ""))
            except ValidationError as exc:
                messages = messages + [response.as_message(), {"role": "user", "content":
                                       f"That did not match the schema: {exc.errors()[:3]}. Reply with JSON only."}]
                continue
            missing = [c["id"] for c in cands if c["id"] not in {r.candidate for r in analysis.reviews}]
            if not missing:
                break
            messages = messages + [response.as_message(), {"role": "user", "content":
                                   f"Review every candidate; missing: {missing}. Reply with the complete JSON."}]
        if analysis is not None:
            by_id = {c["id"]: c for c in cands}
            for rev in analysis.reviews:
                if rev.candidate in by_id:
                    by_id[rev.candidate].update(question_for_owner=rev.question_for_owner,
                                                assessment=rev.assessment, reasoning=rev.reasoning,
                                                same_as=[s for s in rev.same_as if s in by_id])
            for j, h in enumerate(analysis.hypotheses):
                ev = _candidate_evidence(session, h.when, h.then, min_support)
                entry = {"id": f"h{j + 1}", "origin": "model_hypothesis", "kind": "hypothesis", "when": h.when,
                         "then": h.then, "question_for_owner": h.description, "reasoning": h.reasoning}
                if ev is None:
                    entry.update(kept=False, why="does not compile or cannot be evaluated")
                elif not ev["holds_in_original"]:
                    entry.update(ev, kept=False, why="the original data contradicts it")
                elif not ev["meets_min_support"]:
                    entry.update(ev, kept=False, why="too few rows to support it")
                else:
                    entry.update(ev, kept=True)
                cands.append(entry)
    for c in cands:
        c.setdefault("question_for_owner", f"Is it always true that{' if ' + c['when'] + ',' if c['when'] else ''} "
                                           f"{c['then']}?")
        c.setdefault("assessment", "unclear")
        c.setdefault("kept", True)
    session.suggestions = cands
    session.audit.record("suggestions", "system", items=cands)
    return cands


def adopt_suggestion(session: RuleSession, suggestion_id: str, by: str, target: str | None = None):
    """A person turns a suggestion into a requirement with a draft rule (still to be approved)."""
    items = {s["id"]: s for s in session.suggestions}
    s = items.get(suggestion_id)
    if s is None or not s.get("kept", True):
        raise KeyError(f"no usable suggestion {suggestion_id!r}")
    req_id = f"S-{suggestion_id}"
    session.add_requirements([Requirement(id=req_id, text=s["question_for_owner"], source="suggestion")], by=by)
    draft = RuleDraft(id=req_id, requirement=req_id, description=s["question_for_owner"], when=s["when"],
                      then=s["then"], target=target)
    return session.add_version(draft, "suggestion", by)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()
