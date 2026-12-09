"""Structured objects exchanged with the language model and stored in a session.

The model only ever *proposes* these objects. Pydantic checks their shape; the deterministic
validator (:mod:`.validation`) checks their meaning; a person approves them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- what the model submits ---------------------------------------------------------------------

class RuleDraft(_Strict):
    """A row-level constraint in the engine's rule format: ``if <when> then <then>``."""

    id: str = Field(description="Unique rule id, e.g. '4' or '4a' when one requirement needs two rules.")
    requirement: str = Field(description="Id of the plain-language requirement this rule implements.")
    description: str = Field(description="One short line in plain language.")
    when: str | None = Field(None, description="Condition expression; null if the rule always applies.")
    then: str = Field(description="Requirement expression that must hold whenever 'when' holds.")
    target: str | None = Field(None, description="Column steered during synthesis; null = the last of its columns.")
    assumptions: list[str] = Field(default_factory=list,
                                   description="Interpretations you chose where the text was not explicit.")


class DerivationDraft(_Strict):
    """A column that a requirement fully determines: computed instead of synthesised."""

    requirement: str
    column: str
    expression: str
    missing: Literal["propagate", "model"] = "propagate"
    description: str = ""


class Option(_Strict):
    """One interpretation of an ambiguous requirement, as a complete rule variant."""

    label: str = Field(description="Short plain-language description of this interpretation.")
    when: str | None = None
    then: str


class Question(_Strict):
    """A clarification question for the data owner."""

    id: str = Field(description="Unique question id, e.g. 'q1'.")
    requirement: str
    rule_id: str | None = Field(None, description="The draft rule the options replace, if any.")
    question: str
    why_it_matters: str = Field(description="What changes in the rule depending on the answer.")
    topics: list[Literal["empty_values", "scope", "bounds", "values", "other"]] = Field(
        default_factory=lambda: ["other"],
        description="What the question is about. 'empty_values': how an empty (missing) value counts.")
    options: list[Option] = Field(default_factory=list, max_length=4)


class NotEnforceable(_Strict):
    """A requirement that is not a row-level constraint (needs human confirmation)."""

    requirement: str
    reason: str


class Submission(_Strict):
    rules: list[RuleDraft] = Field(default_factory=list)
    derivations: list[DerivationDraft] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    not_enforceable: list[NotEnforceable] = Field(default_factory=list)


# --- deterministic validation -------------------------------------------------------------------

Severity = Literal["error", "warning", "info"]


class Issue(_Strict):
    severity: Severity
    code: str
    message: str  # privacy-safe: may be shown to the model
    detail: str | None = None  # for people only (may contain exact small counts or values)


class ValidationReport(_Strict):
    """Deterministic findings about one draft. Exact counts are for people; ``for_model`` is not."""

    subject: str  # rule id or "derive:<column>"
    ok: bool
    issues: list[Issue] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    acts_at: str | None = None
    applies_in_original: int | None = None  # rows where the condition holds
    violations_in_original: int | None = None
    flagged_in_stress: int | None = None  # rows flagged in scrambled data (shows the rule can fire)
    stress_rows: int | None = None
    violations_in_reference: int | None = None  # e.g. baseline synthetic data, if given
    reference_rows: int | None = None
    # how the draft treats an empty value of each rule column that can be empty (on stress data):
    # "never flagged" or "can be flagged"
    empty_handling: dict[str, str] = Field(default_factory=dict)
    # share of violating stress rows that the enforcement column can repair (see Validator.repairable_share)
    repairable_at_target: float | None = None

    @property
    def warning_codes(self) -> list[str]:
        return sorted({i.code for i in self.issues if i.severity == "warning"})


# --- session state ------------------------------------------------------------------------------

Origin = Literal["llm", "human", "option", "suggestion"]
Status = Literal["draft", "approved", "rejected", "superseded"]


class Requirement(_Strict):
    id: str
    text: str
    source: Literal["user", "suggestion"] = "user"


class RuleVersion(_Strict):
    """One version of a rule (or derivation) with its provenance and validation."""

    key: str  # rule id, or "derive:<column>"
    version: int
    kind: Literal["rule", "derivation"]
    requirement: str
    rule: RuleDraft | None = None
    derivation: DerivationDraft | None = None
    origin: Origin
    author: str  # model id, or the person's name
    llm_call: str | None = None  # audit id of the model call that produced it
    status: Status = "draft"
    report: ValidationReport
    change_vs_previous: dict | None = None  # semantic diff vs the previous version, on stress data
    sha256: str = ""


class Approval(_Strict):
    key: str
    version: int
    sha256: str
    approver: str
    acknowledged: list[str] = Field(default_factory=list)
    note: str = ""
    at: str


class RequirementDecision(_Strict):
    """A person's decision about a whole requirement (reject it, or confirm it is not enforceable)."""

    requirement: str
    decision: Literal["rejected", "not_enforceable"]
    by: str
    reason: str
    at: str


class Answer(_Strict):
    question_id: str
    option: int | None = Field(None, description="Index of the chosen option; null for a free-text answer.")
    text: str | None = None


# --- suggestions -----------------------------------------------------------------------------

class SuggestionReview(_Strict):
    """The model's reading of one deterministic candidate (it cannot change the evidence)."""

    candidate: str  # candidate id
    question_for_owner: str = Field(description="The candidate as a plain-language question for the data owner.")
    assessment: Literal["likely_business_rule", "likely_data_artifact", "redundant", "unclear"]
    reasoning: str
    same_as: list[str] = Field(default_factory=list, description="Ids of candidates that express the same fact.")


class Hypothesis(_Strict):
    """A rule the model proposes from domain knowledge; it is only kept if the data supports it."""

    description: str
    when: str | None = None
    then: str
    reasoning: str


class SuggestionAnalysis(_Strict):
    reviews: list[SuggestionReview] = Field(description="Exactly one review per candidate id.")
    hypotheses: list[Hypothesis] = Field(default_factory=list, max_length=8)
