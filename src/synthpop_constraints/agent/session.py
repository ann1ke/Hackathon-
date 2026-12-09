"""A rule-authoring session: requirements in plain language, rule drafts, questions, approvals.

The session is the single source of truth and works without any language model: a person
can add, edit, validate, approve and export rules directly. The agent (:mod:`.agent`) only
adds *draft* versions and questions to it.

Guarantees, enforced here in code:

* Every version is validated deterministically when it is created and again when approved.
* A version with errors cannot be approved. Warnings must be acknowledged by code.
* Approval is bound to the SHA-256 of the exact version; any edit creates a new, unapproved version.
* A revision that flags fewer rows than a version a person settled on is marked ``weakens_previous``.
* A strict export refuses while any requirement is unresolved: every requirement must be
  approved as rules, or explicitly rejected / confirmed not enforceable by a person, with a reason.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from ..ordering import plan_column_order
from ..rules import Constraint, Derivation, RuleSet
from .audit import AuditLog, canonical_hash, now
from .privacy import DatasetCard, OutboundGuard, PrivacyPolicy, allowed_from_tables
from .schemas import (
    Answer,
    Approval,
    DerivationDraft,
    Issue,
    NotEnforceable,
    Origin,
    Question,
    Requirement,
    RequirementDecision,
    RuleDraft,
    RuleVersion,
)
from .validation import Validator


class ApprovalError(ValueError):
    """A version cannot be approved (errors, unacknowledged warnings or open questions)."""


class IncompleteRuleSetError(ValueError):
    """A strict export was asked while some requirements are unresolved."""


def data_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 over the data's values and column names: identifies the dataset in the audit log."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    return canonical_hash([list(map(str, df.columns)), h.hex()])


class RuleSession:
    """State of one authoring session on one dataset.

    :param data: the original data. It stays in this process; only the card is ever shared.
    :param tables: lookup tables (user knowledge, e.g. valid cities per country).
    :param aliases: column aliases for expressions.
    :param reference: optional dataset to count violations in (e.g. baseline synthetic data).
    """

    def __init__(self, data: pd.DataFrame, *, dataset_name: str = "dataset",
                 tables: Mapping[str, Mapping[Any, Any]] | None = None, aliases: Mapping[str, str] | None = None,
                 policy: PrivacyPolicy | None = None, reference: pd.DataFrame | None = None,
                 audit_path: str | None = None, session_id: str | None = None):
        self.id = session_id or uuid.uuid4().hex[:12]
        self.dataset_name = dataset_name
        self.data = data
        self.policy = policy or PrivacyPolicy()
        self.tables = {k: dict(v) for k, v in (tables or {}).items()}
        self.aliases = dict(aliases or {})
        self.card = DatasetCard.from_frame(data, self.policy)
        self.validator = Validator(data, self.card, aliases=self.aliases, tables=self.tables, reference=reference)
        self.guard = OutboundGuard(data, self.card, allowed=allowed_from_tables(self.tables) | set(self.aliases))
        self.audit = AuditLog(audit_path)
        self.requirements: dict[str, Requirement] = {}
        self.versions: dict[str, list[RuleVersion]] = {}
        self.questions: dict[str, Question] = {}
        self.answers: dict[str, Answer] = {}
        self.claims: dict[str, NotEnforceable] = {}  # the model says: not a row-level rule
        self.decisions: dict[str, RequirementDecision] = {}
        self.approvals: list[Approval] = []
        self.messages: list[dict[str, Any]] = []  # conversation with the model
        self.suggestions: list[dict[str, Any]] = []  # evidence-backed candidates (see agent.suggest)
        self.audit.record("session_created", "system", session=self.id, dataset=dataset_name,
                          data_sha256=data_fingerprint(data), rows=len(data), columns=len(data.columns),
                          card_sha256=canonical_hash(self.card.as_dict()), policy=vars(self.policy))

    # --- requirements ---------------------------------------------------------------------------
    def add_requirements(self, items: Iterable[Requirement | tuple[str, str] | Mapping[str, str]],
                         by: str = "user") -> list[Requirement]:
        added = []
        for it in items:
            if isinstance(it, Requirement):
                req = it
            elif isinstance(it, tuple):
                req = Requirement(id=str(it[0]), text=it[1])
            else:
                req = Requirement(**it)
            if req.id in self.requirements:
                raise ValueError(f"requirement {req.id!r} already exists")
            self.requirements[req.id] = req
            added.append(req)
            self.audit.record("requirement_added", by, id=req.id, text=req.text, source=req.source)
        self.guard.allow([r.text for r in added])
        return added

    # --- versions -------------------------------------------------------------------------------
    def history(self, key: str) -> list[RuleVersion]:
        return self.versions.get(key, [])

    def current(self, key: str) -> RuleVersion | None:
        live = [v for v in self.history(key) if v.status != "superseded"]
        return live[-1] if live else None

    def current_versions(self, requirement: str | None = None) -> list[RuleVersion]:
        out = [v for k in self.versions if (v := self.current(k)) is not None and v.status != "rejected"]
        return [v for v in out if requirement is None or v.requirement == requirement]

    def _settled_previous(self, key: str) -> RuleVersion | None:
        """The last version a person approved, wrote or chose (the reference for weakening)."""
        for v in reversed(self.history(key)):
            if v.status == "approved" or v.origin in ("human", "option"):
                return v
        return None

    def add_version(self, item: RuleDraft | DerivationDraft, origin: Origin, author: str,
                    llm_call: str | None = None) -> RuleVersion:
        """Validate a draft and store it as the new current version of its rule."""
        if item.requirement not in self.requirements:
            raise ValueError(f"unknown requirement {item.requirement!r}")
        if isinstance(item, RuleDraft):
            key, kind = item.id, "rule"
            if item.target is not None:
                item = item.model_copy(update={"target": self.aliases.get(item.target, item.target)})
            report = self.validator.validate_rule(item)
        else:
            column = self.aliases.get(item.column, item.column)
            item = item.model_copy(update={"column": column})
            key, kind = f"derive:{column}", "derivation"
            report = self.validator.validate_derivation(item)
        previous = self.current(key)
        change = None
        if kind == "rule" and previous is not None and previous.rule is not None and report.ok:
            old, _ = self.validator.constraint(previous.rule)
            new, _ = self.validator.constraint(item)
            if old is not None and new is not None:
                change = self.validator.diff(old, new)
                settled = self._settled_previous(key)
                if settled is not None and settled.rule is not None and origin == "llm":
                    ref, _ = self.validator.constraint(settled.rule)
                    vs_settled = self.validator.diff(ref, new) if ref is not None else change
                    if vs_settled["relaxed"]:
                        report.issues.append(Issue(
                            severity="warning", code="weakens_previous",
                            message="this revision flags fewer rows than the version a person settled on",
                            detail=f"{vs_settled['relaxed']} of {vs_settled['rows']} test rows are no longer flagged "
                                   f"compared to version {settled.version}."))
        version = RuleVersion(key=key, version=len(self.history(key)) + 1, kind=kind, requirement=item.requirement,
                              rule=item if kind == "rule" else None, derivation=item if kind == "derivation" else None,
                              origin=origin, author=author, llm_call=llm_call, report=report,
                              change_vs_previous=change)
        version.sha256 = canonical_hash(self._content(version))
        if previous is not None and previous.status != "rejected":  # a rejection stays visible in the history
            previous.status = "superseded"
        self.versions.setdefault(key, []).append(version)
        self.audit.record("version_created", author, key=key, version=version.version, origin=origin,
                          requirement=item.requirement, content=self._content(version), sha256=version.sha256,
                          llm_call=llm_call, report=report.model_dump(), change_vs_previous=change)
        return version

    @staticmethod
    def _content(v: RuleVersion) -> dict[str, Any]:
        item = v.rule if v.rule is not None else v.derivation
        return {"kind": v.kind, **item.model_dump()}  # type: ignore[union-attr]

    def retire(self, key: str, by: str, reason: str) -> None:
        """Mark the current version superseded without a successor (e.g. the model restructured a requirement)."""
        cur = self.current(key)
        if cur is not None:
            cur.status = "superseded"
            self.audit.record("version_retired", by, key=key, version=cur.version, reason=reason)

    # --- human actions --------------------------------------------------------------------------
    def add_rule(self, requirement: str, rule_id: str, then: str, when: str | None = None,
                 target: str | None = None, description: str = "", by: str = "user") -> RuleVersion:
        """Write or edit a rule by hand (no model involved)."""
        draft = RuleDraft(id=rule_id, requirement=requirement, description=description, when=when, then=then,
                          target=target)
        return self.add_version(draft, "human", by)

    def add_derivation(self, requirement: str, column: str, expression: str, missing: str = "propagate",
                       description: str = "", by: str = "user") -> RuleVersion:
        d = DerivationDraft(requirement=requirement, column=column, expression=expression,
                            missing=missing, description=description)  # type: ignore[arg-type]
        return self.add_version(d, "human", by)

    def add_question(self, q: Question, author: str, llm_call: str | None = None) -> None:
        if q.id in self.questions:
            q = q.model_copy(update={"id": f"{q.id}-{len(self.questions) + 1}"})
        self.questions[q.id] = q
        self.audit.record("question_opened", author, llm_call=llm_call, **q.model_dump())

    def open_questions(self, requirement: str | None = None) -> list[Question]:
        return [q for qid, q in self.questions.items() if qid not in self.answers
                and (requirement is None or q.requirement == requirement)]

    def answer(self, answer: Answer, by: str = "user") -> RuleVersion | None:
        """Record an answer. Choosing an option applies that rule variant directly (no model);
        a free-text answer is stored for the agent to act on."""
        q = self.questions.get(answer.question_id)
        if q is None:
            raise KeyError(f"unknown question {answer.question_id!r}")
        if answer.question_id in self.answers:
            raise ValueError(f"question {answer.question_id!r} is already answered")
        if answer.option is None and not (answer.text or "").strip():
            raise ValueError("give an option index or a text answer")
        if answer.option is not None and not 0 <= answer.option < len(q.options):
            raise ValueError(f"question {q.id!r} has {len(q.options)} options")
        self.answers[q.id] = answer
        if answer.text:
            self.guard.allow([answer.text])
        self.audit.record("question_answered", by, question=q.id, option=answer.option, text=answer.text)
        if answer.option is None:
            return None
        opt = q.options[answer.option]
        rule_id = q.rule_id or f"{q.requirement}"
        base = self.current(rule_id)
        base_rule = base.rule if base is not None and base.rule is not None else None
        draft = RuleDraft(id=rule_id, requirement=q.requirement,
                          description=base_rule.description if base_rule else opt.label,
                          when=opt.when, then=opt.then, target=base_rule.target if base_rule else None,
                          assumptions=[f"Chosen by {by}: {opt.label}"])
        return self.add_version(draft, "option", by)

    def approve(self, key: str, approver: str, acknowledge: Iterable[str] = (), note: str = "") -> Approval:
        """Approve the current version of a rule or derivation, after validating it again."""
        v = self.current(key)
        if v is None:
            raise ApprovalError(f"no current version of {key!r}")
        if v.status == "approved":
            raise ApprovalError(f"{key!r} version {v.version} is already approved")
        item = v.rule if v.rule is not None else v.derivation
        report = (self.validator.validate_rule(item) if v.kind == "rule"  # type: ignore[arg-type]
                  else self.validator.validate_derivation(item))  # type: ignore[arg-type]
        report.issues += [i for i in v.report.issues if i.code == "weakens_previous"]
        errors = [i for i in report.issues if i.severity == "error"]
        if errors:
            raise ApprovalError(f"{key!r} has errors: " + "; ".join(i.message for i in errors))
        if self.open_questions(v.requirement):
            raise ApprovalError(f"requirement {v.requirement!r} has open questions: "
                                f"{[q.id for q in self.open_questions(v.requirement)]}")
        missing = sorted(set(report.warning_codes) - set(acknowledge))
        if missing:
            details = "; ".join(i.detail or i.message for i in report.issues if i.code in missing)
            raise ApprovalError(f"{key!r} has warnings that must be acknowledged {missing}: {details}")
        approved = [x for x in self.current_versions() if x.status == "approved"]
        cons = [c for x in approved + [v] if x.rule is not None
                for c in [self.validator.constraint(x.rule)[0]] if c is not None]
        ders = [d for x in approved + [v] if x.derivation is not None
                for d in [self.validator.derivation(x.derivation)[0]] if d is not None]
        order_issues = self.validator.check_order(cons, ders)
        if order_issues:
            raise ApprovalError(order_issues[0].message)
        if canonical_hash(self._content(v)) != v.sha256:
            raise ApprovalError(f"{key!r} changed after it was created")  # pragma: no cover - defensive
        v.status = "approved"
        v.report = report
        a = Approval(key=key, version=v.version, sha256=v.sha256, approver=approver,
                     acknowledged=sorted(set(acknowledge) & set(report.warning_codes)), note=note, at=now())
        self.approvals.append(a)
        self.audit.record("approved", approver, **a.model_dump(), report=report.model_dump())
        return a

    def reject(self, key: str, by: str, reason: str) -> None:
        if not reason.strip():
            raise ValueError("a reason is required")
        v = self.current(key)
        if v is None:
            raise KeyError(key)
        v.status = "rejected"
        self.audit.record("rejected", by, key=key, version=v.version, reason=reason)

    def decide(self, requirement: str, decision: str, by: str, reason: str) -> RequirementDecision:
        """A person rejects a requirement, or confirms it is not a row-level rule. Needs a reason."""
        if requirement not in self.requirements:
            raise KeyError(requirement)
        if not reason.strip():
            raise ValueError("a reason is required")
        d = RequirementDecision(requirement=requirement, decision=decision, by=by, reason=reason,  # type: ignore[arg-type]
                                at=now())
        self.decisions[requirement] = d
        self.audit.record("requirement_decided", by, **d.model_dump())
        return d

    # --- status and export ----------------------------------------------------------------------
    def requirement_status(self, req: str) -> str:
        if req in self.decisions:
            return self.decisions[req].decision
        versions = self.current_versions(req)
        if self.open_questions(req):
            return "needs_clarification"
        if req in self.claims and not versions:
            return "claimed_not_enforceable"
        if not versions:
            return "no_draft"
        if any(not v.report.ok for v in versions):
            return "invalid"
        if all(v.status == "approved" for v in versions):
            return "approved"
        return "awaiting_approval"

    def unresolved(self) -> list[str]:
        return [r for r in self.requirements
                if self.requirement_status(r) not in ("approved", "rejected", "not_enforceable")]

    def ruleset(self, strict: bool = True) -> RuleSet:
        """The approved rules as an engine :class:`RuleSet`.

        :raises IncompleteRuleSetError: if ``strict`` and a requirement is unresolved.
        """
        if strict and self.unresolved():
            raise IncompleteRuleSetError(
                "unresolved requirements: "
                + ", ".join(f"{r} ({self.requirement_status(r)})" for r in self.unresolved()))
        approved = [v for v in self.current_versions() if v.status == "approved"]
        cons: list[Constraint] = []
        ders: list[Derivation] = []
        for v in approved:
            if v.rule is not None:
                c, _ = self.validator.constraint(v.rule)
                cons.append(c)  # type: ignore[arg-type]
            else:
                d, _ = self.validator.derivation(v.derivation)  # type: ignore[arg-type]
                ders.append(d)  # type: ignore[arg-type]
        rules = RuleSet(tuple(cons), tuple(ders), self.aliases, self.tables)
        plan_column_order(list(self.data.columns), rules)
        return rules

    def export_spec(self, strict: bool = True) -> dict[str, Any]:
        """The approved rules in the engine's file format (TOML/JSON), with provenance in ``meta``."""
        self.ruleset(strict)  # validates completeness and order
        approved = [v for v in self.current_versions() if v.status == "approved"]
        rules, derive = [], []
        for v in approved:
            if v.rule is not None:
                r = v.rule
                entry = {"id": r.id, "description": r.description}
                if r.when:
                    entry["if"] = r.when
                entry["then"] = r.then
                if r.target:
                    entry["target"] = r.target
                rules.append(entry)
            else:
                d = v.derivation
                derive.append({"column": d.column, "expression": d.expression, "missing": d.missing,  # type: ignore
                               "description": d.description})  # type: ignore[union-attr]
        approvals = [a.model_dump() for a in self.approvals
                     if any(v.key == a.key and v.version == a.version for v in approved)]
        spec: dict[str, Any] = {
            "meta": {"dataset": self.dataset_name, "session": self.id, "exported_at": now(),
                     "data_sha256": data_fingerprint(self.data),
                     "requirements": [{"id": r.id, "text": r.text, "status": self.requirement_status(r.id)}
                                      for r in self.requirements.values()],
                     "approvals": approvals},
        }
        if self.aliases:
            spec["aliases"] = dict(self.aliases)
        if self.tables:
            spec["tables"] = self.tables
        if derive:
            spec["derive"] = derive
        spec["rules"] = rules
        self.audit.record("exported", "system", rules=[r["id"] for r in rules],
                          derive=[d["column"] for d in derive], strict=strict)
        return spec

    def export_toml(self, strict: bool = True) -> str:
        return to_toml(self.export_spec(strict))

    def export_json(self, strict: bool = True) -> str:
        return json.dumps(self.export_spec(strict), indent=2, ensure_ascii=False)

    def summary(self) -> dict[str, Any]:
        """Everything a person (or a frontend) needs to review the session. Contains exact counts."""
        return {
            "session": self.id, "dataset": self.dataset_name,
            "requirements": [{**r.model_dump(), "status": self.requirement_status(r.id),
                              "claim_not_enforceable": self.claims[r.id].reason if r.id in self.claims else None,
                              "decision": self.decisions[r.id].model_dump() if r.id in self.decisions else None}
                             for r in self.requirements.values()],
            "rules": [v.model_dump() for v in self.current_versions()],
            "questions": [{**q.model_dump(), "answered": q.id in self.answers} for q in self.questions.values()],
            "unresolved": self.unresolved(),
        }


# --- a minimal TOML writer for the rule format (tomllib only reads) ------------------------------

_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(k: Any) -> str:
    k = str(k)
    return k if _BARE.match(k) else json.dumps(k, ensure_ascii=False)


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple, set, frozenset)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, Mapping):
        return "{ " + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + " }"
    if v is None:
        raise ValueError("TOML has no null; leave the key out")
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def _table(prefix: str, d: Mapping[str, Any], lines: list[str], array: bool = False) -> None:
    scalars = {k: v for k, v in d.items() if v is not None and not _is_table(v) and not _is_table_array(v)}
    lines.append(f"[[{prefix}]]" if array else f"[{prefix}]")
    lines += [f"{_key(k)} = {_value(v)}" for k, v in scalars.items()]
    lines.append("")
    for k, v in d.items():
        if _is_table(v):
            _table(f"{prefix}.{_key(k)}", v, lines)
        elif _is_table_array(v):
            for item in v:
                _table(f"{prefix}.{_key(k)}", item, lines, array=True)


def _is_table(v: Any) -> bool:
    return isinstance(v, Mapping)


def _is_table_array(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(x, Mapping) for x in v)


def to_toml(spec: Mapping[str, Any]) -> str:
    """Write a rule specification as TOML (round-trips through ``tomllib``)."""
    lines = ["# Generated by synthpop-constraints rule agent. Every rule below was validated",
             "# deterministically and approved by a person; see [meta] for provenance.", ""]
    for k, v in spec.items():
        if _is_table_array(v):
            for item in v:
                _table(_key(k), item, lines, array=True)
        elif _is_table(v):
            _table(_key(k), v, lines)
        else:
            lines.append(f"{_key(k)} = {_value(v)}")
    return "\n".join(lines).rstrip() + "\n"
