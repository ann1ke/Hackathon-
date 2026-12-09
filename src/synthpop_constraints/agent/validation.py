"""Deterministic checks of drafted rules. This is where validity is decided, never in a model.

For each draft the :class:`Validator`

1. compiles it in the engine's safe expression language (unknown functions, syntax, columns);
2. type-checks literals against columns, and checks that category labels exist
   (``'Bullets'`` vs ``'bullets'``) without revealing whether a rare value exists;
3. evaluates it on the original data (does the data follow the rule? does the condition ever
   hold?), on *stress data* (each column of the original permuted independently, so every
   relation is broken: a correct rule must be able to fire there) and, optionally, on a
   reference dataset such as the baseline synthetic data;
4. checks that all rules together admit a synthesis order.

:meth:`Validator.diff` compares two versions of a rule on the same data, so a revision that
silently *weakens* a rule (flags fewer rows) is visible to the person who approves it.

Reports carry exact counts for people. :meth:`Validator.for_model` is the only view a
language model gets: small counts are suppressed and details are left out.
"""

from __future__ import annotations

import ast
import difflib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..expressions import Expression, ExpressionError, _resolve_name
from ..ordering import OrderingError, enforcement_column, plan_column_order
from ..rules import Constraint, Derivation, RuleSet
from .privacy import DatasetCard, Fixed, PrivacyPolicy, fixed_fields, suppress
from .schemas import DerivationDraft, Issue, Option, RuleDraft, ValidationReport


def scramble(df: pd.DataFrame, copies: int = 4, seed: int = 0) -> pd.DataFrame:
    """Each column permuted independently, ``copies`` times: same marginals, no relations."""
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(copies):
        parts.append(pd.DataFrame({c: df[c].to_numpy()[rng.permutation(len(df))] for c in df.columns}))
    out = pd.concat(parts, ignore_index=True)
    return out.astype(df.dtypes.to_dict())


def _literal_comparisons(expr: Expression) -> list[tuple[str, Any]]:
    """``(column, literal)`` pairs compared directly in ``expr`` (``==``, ``!=``, ``<``..., ``in``)."""
    tree = expr._tree  # type: ignore[attr-defined]
    placeholders = expr._placeholders  # type: ignore[attr-defined]

    def column_of(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            kind, name = _resolve_name(node.id, expr, placeholders)
            return name if kind == "column" else None
        return None

    def constants(node: ast.AST) -> list[Any]:
        if isinstance(node, ast.Constant):
            return [node.value]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [e.value for e in node.elts if isinstance(e, ast.Constant)]
        return []

    pairs: list[tuple[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for i, _op in enumerate(node.ops):
            a, b = operands[i], operands[i + 1]
            for col_node, lit_node in ((a, b), (b, a)):
                col = column_of(col_node)
                if col is not None:
                    pairs += [(col, v) for v in constants(lit_node)]
    return pairs


class Validator:
    """Deterministic validation against one dataset.

    :param data: the original data (stays in this process).
    :param card: its privacy-filtered description (what a model may know).
    :param aliases: column aliases available to expressions.
    :param tables: lookup tables available to expressions.
    :param reference: optional extra dataset to count violations in, e.g. baseline synthetic data.
    """

    def __init__(self, data: pd.DataFrame, card: DatasetCard | None = None, *, policy: PrivacyPolicy | None = None,
                 aliases: Mapping[str, str] | None = None, tables: Mapping[str, Mapping[Any, Any]] | None = None,
                 reference: pd.DataFrame | None = None, stress_copies: int = 4, seed: int = 0):
        self.data = data
        self.policy = policy or (card.policy if card else PrivacyPolicy())
        self.card = card or DatasetCard.from_frame(data, self.policy)
        self.base = RuleSet(aliases=dict(aliases or {}), tables={k: dict(v) for k, v in (tables or {}).items()})
        self.stress = scramble(data, stress_copies, seed)
        self.reference = reference
        self._observed = {c: set(map(str, data[c].dropna().unique())) for c in data.columns
                          if not pd.api.types.is_numeric_dtype(data[c])}

    # --- compilation -----------------------------------------------------------------------------
    def _compile(self, source: str | None, field: str, issues: list[Issue]) -> Expression | None:
        if source is None or not str(source).strip():
            return None
        try:
            return self.base.expression(source)
        except ExpressionError as exc:
            issues.append(Issue(severity="error", code="syntax", message=f"{field}: {exc}"))
            return None

    def _check_columns(self, expr: Expression, field: str, issues: list[Issue]) -> bool:
        ok = True
        for col in expr.columns:
            if col not in self.data.columns:
                close = difflib.get_close_matches(col, list(self.data.columns), n=3, cutoff=0.5)
                hint = f"; did you mean {close}?" if close else ""
                issues.append(Issue(severity="error", code="unknown_column",
                                    message=f"{field}: column {col!r} does not exist{hint} "
                                            "Use `backticks` for column names with spaces."))
                ok = False
        return ok

    def _check_literals(self, expr: Expression, field: str, issues: list[Issue]) -> None:
        for col, lit in _literal_comparisons(expr):
            if col not in self.data.columns:
                continue
            numeric = pd.api.types.is_numeric_dtype(self.data[col])
            if isinstance(lit, bool):
                continue
            if numeric and isinstance(lit, str):
                issues.append(Issue(severity="error", code="type_mismatch",
                                    message=f"{field}: numeric column {col!r} is compared with text {lit!r}"))
                continue
            if not numeric and isinstance(lit, (int, float)):
                issues.append(Issue(severity="error", code="type_mismatch",
                                    message=f"{field}: text column {col!r} is compared with number {lit!r}"))
                continue
            if numeric or not isinstance(lit, str):
                continue
            disclosed = self.card.disclosed_values(col)
            if lit in disclosed:
                continue
            observed = lit in self._observed[col]
            close = [v for v in disclosed if v.casefold() == lit.casefold()] or \
                difflib.get_close_matches(lit, sorted(disclosed), n=3, cutoff=0.6)
            if close and not observed:
                issues.append(Issue(severity="error", code="unknown_value",
                                    message=f"{field}: {lit!r} is not a value of {col!r}; did you mean {close}?"))
                continue
            # Same message whether the value is rare or absent, so a model cannot probe for rare values.
            n = int((self.data[col].astype(object) == lit).sum())
            issues.append(Issue(
                severity="warning", code="literal_not_disclosed",
                message=f"{field}: {lit!r} is not among the disclosed values of {col!r}; it may be rare or absent. "
                        "A person must confirm it.",
                detail=(f"{lit!r} occurs in {n} rows of {col!r}." if observed
                        else f"{lit!r} does not occur in {col!r} at all: the comparison is probably a typo."),
            ))

    # --- rules -----------------------------------------------------------------------------------
    def constraint(self, draft: RuleDraft | Option, rule_id: str = "", target: str | None = None,
                   description: str = "") -> tuple[Constraint | None, list[Issue]]:
        """Compile a draft into an engine :class:`Constraint` (``None`` if it does not compile)."""
        issues: list[Issue] = []
        when = self._compile(draft.when, "when", issues)
        then = self._compile(draft.then, "then", issues)
        if then is None and not issues:
            issues.append(Issue(severity="error", code="syntax", message="then: an expression is required"))
        if issues:
            return None, issues
        ok = all(self._check_columns(e, f, issues) for e, f in ((when, "when"), (then, "then")) if e is not None)
        if not ok:
            return None, issues
        for e, f in ((when, "when"), (then, "then")):
            if e is not None:
                self._check_literals(e, f, issues)
        rid = rule_id or getattr(draft, "id", "") or "draft"
        target = target if target is not None else getattr(draft, "target", None)
        if target is not None:
            target = self.base.aliases.get(target, target)
        try:
            c = Constraint(rid, then=then, when=when, target=target,
                           description=description or getattr(draft, "description", ""))
            cols = c.columns
            if target is not None and target not in cols:
                issues.append(Issue(severity="error", code="bad_target",
                                    message=f"target {target!r} is not one of the rule's columns {list(cols)}"))
                return None, issues
        except ValueError as exc:
            issues.append(Issue(severity="error", code="invalid", message=str(exc)))
            return None, issues
        return c, issues

    def _mask(self, c: Constraint, df: pd.DataFrame, issues: list[Issue], where: str) -> pd.Series | None:
        try:
            return c.violations(df)
        except Exception as exc:  # noqa: BLE001 - any evaluation error is a finding, not a crash
            issues.append(Issue(severity="error", code="evaluation_error",
                                message=f"the rule cannot be evaluated on the {where} ({type(exc).__name__}); "
                                        "check types and functions", detail=str(exc)))
            return None

    def validate_rule(self, draft: RuleDraft | Option, rule_id: str = "",
                      target: str | None = None) -> ValidationReport:
        rid = rule_id or getattr(draft, "id", "") or "draft"
        c, issues = self.constraint(draft, rid, target)
        if c is None:
            return ValidationReport(subject=rid, ok=False, issues=issues)
        report = ValidationReport(subject=rid, ok=True, columns=list(c.columns))
        mask = self._mask(c, self.data, issues, "original data")
        stress = self._mask(c, self.stress, issues, "stress data") if mask is not None else None
        if mask is None or stress is None:
            report.issues, report.ok = issues, False
            return report
        applies = int(c.when.evaluate_bool(self.data).sum()) if c.when is not None else len(self.data)
        report.applies_in_original = applies
        report.violations_in_original = int(mask.sum())
        report.flagged_in_stress = int(stress.sum())
        report.stress_rows = len(self.stress)
        if self.reference is not None:
            ref = self._mask(c, self.reference, issues, "reference data")
            if ref is not None:
                report.violations_in_reference = int(ref.sum())
                report.reference_rows = len(self.reference)
        if applies == 0:
            issues.append(Issue(severity="warning", code="never_applies",
                                message="the condition ('when') is not true in any row of the original data; "
                                        "check the values and missing-value handling"))
        if report.violations_in_original:
            n = report.violations_in_original
            issues.append(Issue(
                severity="warning", code="violated_in_original",
                message=f"the original data breaks this rule in {suppress(n, self.policy)} rows. Either the draft "
                        "does not express the requirement (check it again), or the data owner must confirm.",
                detail=f"{n} of {len(self.data)} original rows break the rule."))
        if report.flagged_in_stress == 0:
            issues.append(Issue(severity="warning", code="never_fires",
                                message="the rule flags no row even in scrambled data, where relations are broken. "
                                        "Fine if the values that occur already guarantee it (e.g. an upper bound "
                                        "no value exceeds); otherwise it may be a tautology or a label may not match"))
        report.empty_handling = self.empty_handling(c)
        try:
            order = plan_column_order(list(self.data.columns), RuleSet((c,), aliases=self.base.aliases,
                                                                     tables=self.base.tables))
            report.acts_at = enforcement_column(c, order)
        except (OrderingError, ValueError) as exc:
            issues.append(Issue(severity="error", code="order", message=str(exc)))
        if report.acts_at is not None and report.violations_in_original:
            # Every original row that breaks the rule has an empty value in the column the rule steers: the
            # rule reads "empty" as a violation. Enforcing it would fill in every empty value of that column,
            # which removes a pattern of the data (and ruins S_pMSE) without anyone having asked for it.
            empty = self.data[report.acts_at].isna()
            if bool(empty[mask].all()):
                n = report.violations_in_original
                issues.append(Issue(
                    severity="error", code="fills_empty_values",
                    message=(f"the rule counts an empty {report.acts_at!r} as a violation: every original row that "
                             "breaks it has that column empty. Enforcing it would fill in every empty value of the "
                             f"column. If an empty value is fine, add notna(`{report.acts_at}`) to the condition "
                             "('if')."),
                    detail=(f"{n} of {len(self.data)} original rows break the rule, and in all of them "
                            f"{report.acts_at!r} is empty ({int(empty.sum())} rows have it empty). Enforcing the rule "
                            f"would leave no empty value in that column. Add notna(`{report.acts_at}`) to the "
                            "condition ('if') if an empty value is fine.")))
        if report.acts_at is not None:
            share = self.repairable_share(c, report.acts_at)
            report.repairable_at_target = share
            if share is not None and share < 0.99:
                options = {col: self.repairable_share(c, col) for col in c.columns if col != report.acts_at}
                position = {col: i for i, col in enumerate(self.data.columns)}
                good = sorted((col for col, x in options.items() if (x or 0.0) >= 0.99),
                              key=position.__getitem__, reverse=True)
                issues.append(Issue(
                    severity="error" if good else "warning", code="target_cannot_repair",
                    message=(f"the rule is enforced at {report.acts_at!r}, but changing that column repairs only "
                             f"{share:.0%} of the rows that break the rule (on scrambled data). "
                             + (f"Steering any of {good} repairs all of them: set target to the one the "
                                "requirement restricts (the value that should give way), not a fact it depends on."
                                if good else "No single column of the rule repairs them all; consider splitting "
                                "the rule."))))
        report.issues = issues
        report.ok = not any(i.severity == "error" for i in issues)
        return report

    def repairable_share(self, c: Constraint, column: str, sample: int = 300, max_values: int = 200) -> float | None:
        """Share of stress rows breaking ``c`` that *some* observed value of ``column`` would repair.

        During synthesis a rule can only change the column it is enforced at; everything before it
        is fixed. If that column cannot repair a violation, the engine reports the row as infeasible.
        This measures that in advance, and lets the agent pick a better ``target``."""
        flagged = self.stress[c.violations(self.stress)]
        if flagged.empty:
            return None
        rows = flagged.sample(min(sample, len(flagged)), random_state=0)
        observed = self.data[column].dropna().unique()
        if len(observed) > max_values:
            observed = self.data[column].dropna().sample(max_values, random_state=0).unique()
        values = list(observed) + ([np.nan] if self.data[column].isna().any() else [])
        repaired = np.zeros(len(rows), dtype=bool)
        for value in values:
            trial = rows.copy()
            trial[column] = value
            repaired |= ~c.violations(trial).to_numpy()
            if repaired.all():
                break
        return round(float(repaired.mean()), 3)

    def empty_handling(self, c: Constraint) -> dict[str, str]:
        """For each rule column that can be empty: does an empty value ever lead to a violation?

        Requirements rarely say how missing values count, and the answer changes which rows break
        the rule. This makes the draft's choice explicit, so it can be confirmed or asked about."""
        out: dict[str, str] = {}
        flagged = c.violations(self.stress)
        for col in c.columns:
            if not self.data[col].isna().any():
                continue
            empty = self.stress[col].isna()
            out[col] = "can be flagged" if bool((flagged & empty).any()) else "never flagged"
        return out

    def overlaps(self, constraints: Sequence[tuple[str, Constraint]]) -> list[dict[str, Any]]:
        """Pairs of rules from different requirements that share a column and flag the same rows
        of the stress data: a sign that the scope of one may need to exclude the other's case."""
        masks = {rid: c.violations(self.stress) for rid, c in constraints}
        cols = {rid: set(c.columns) for rid, c in constraints}
        out = []
        for i, (a, _) in enumerate(constraints):
            for b, _ in constraints[i + 1:]:
                shared = cols[a] & cols[b]
                n = int((masks[a] & masks[b]).sum())
                if shared and n:
                    out.append({"rules": [a, b], "shared_columns": sorted(shared),
                                "rows_flagged_by_both": n, "stress_rows": len(self.stress)})
        return out

    # --- derivations -----------------------------------------------------------------------------
    def derivation(self, d: DerivationDraft) -> tuple[Derivation | None, list[Issue]]:
        issues: list[Issue] = []
        column = self.base.aliases.get(d.column, d.column)
        if column not in self.data.columns:
            issues.append(Issue(severity="error", code="unknown_column", message=f"column {d.column!r} does not exist"))
            return None, issues
        expr = self._compile(d.expression, "expression", issues)
        if expr is None or not self._check_columns(expr, "expression", issues):
            return None, issues
        try:
            return Derivation(column, expr, d.missing, d.description), issues
        except ValueError as exc:
            issues.append(Issue(severity="error", code="invalid", message=str(exc)))
            return None, issues

    def validate_derivation(self, d: DerivationDraft) -> ValidationReport:
        subject = f"derive:{self.base.aliases.get(d.column, d.column)}"
        deriv, issues = self.derivation(d)
        if deriv is None:
            return ValidationReport(subject=subject, ok=False, issues=issues)
        try:
            computed = deriv.expression.evaluate(self.data)
        except Exception as exc:  # noqa: BLE001
            issues.append(Issue(severity="error", code="evaluation_error",
                                message=f"the expression cannot be evaluated ({type(exc).__name__})", detail=str(exc)))
            return ValidationReport(subject=subject, ok=False, issues=issues)
        actual = self.data[deriv.column]
        both = actual.notna() & computed.notna()
        mismatch = int((both & (actual != computed)).sum())
        if mismatch:
            issues.append(Issue(severity="warning", code="derivation_inexact",
                                message=f"the expression differs from the column in {suppress(mismatch, self.policy)} "
                                        "rows where both are known",
                                detail=f"{mismatch} rows differ."))
        same_missing = bool((actual.isna() == computed.isna()).all())
        if deriv.missing == "propagate" and not same_missing:
            n = int((actual.isna() != computed.isna()).sum())
            issues.append(Issue(severity="warning", code="missing_pattern_differs",
                                message=f"the column is missing in a different set of rows than the expression "
                                        f"({suppress(n, self.policy)} rows); consider missing = 'model'",
                                detail=f"{n} rows differ in missingness."))
        if deriv.missing == "model" and same_missing:
            issues.append(Issue(severity="info", code="propagate_suffices",
                                message="the column is missing exactly when the expression is; 'propagate' suffices"))
        report = ValidationReport(subject=subject, ok=not any(i.severity == "error" for i in issues),
                                  issues=issues, columns=[deriv.column, *deriv.columns], acts_at=deriv.column,
                                  violations_in_original=mismatch)
        return report

    # --- the rule set as a whole -----------------------------------------------------------------
    def check_order(self, constraints: Sequence[Constraint], derivations: Sequence[Derivation]) -> list[Issue]:
        rules = RuleSet(tuple(constraints), tuple(derivations), self.base.aliases, self.base.tables)
        try:
            plan_column_order(list(self.data.columns), rules)
        except (OrderingError, ValueError) as exc:
            return [Issue(severity="error", code="cyclic_order", message=str(exc))]
        return []

    def diff(self, old: Constraint, new: Constraint) -> dict[str, int]:
        """How ``new`` differs from ``old`` on original + stress data: rows it no longer flags
        (``relaxed``: the rule got weaker there) and rows it newly flags (``tightened``)."""
        frames = [self.data, self.stress] + ([self.reference] if self.reference is not None else [])
        both = pd.concat(frames, ignore_index=True)
        a, b = old.violations(both), new.violations(both)
        return {"rows": len(both), "relaxed": int((a & ~b).sum()), "tightened": int((b & ~a).sum())}

    # --- the model's view ------------------------------------------------------------------------
    def for_model(self, report: ValidationReport) -> dict[str, Any]:
        """The privacy-safe view of a report: no details, small counts suppressed."""
        # field names, severities and codes are written in this file: fixed text. Subjects and messages can
        # carry content from the data or the model and are scanned (and redacted) like any other text.
        out: dict[str, Any] = {"subject": report.subject, "ok": report.ok,
                               "issues": [fixed_fields({"severity": Fixed(i.severity), "code": Fixed(i.code),
                                                        "message": i.message}) for i in report.issues]}
        if report.acts_at:
            out["enforced_at_column"] = report.acts_at
        if report.applies_in_original is not None:
            out["condition_true_in_original_rows"] = suppress(report.applies_in_original, self.policy)
        if report.violations_in_original is not None:
            out["violations_in_original"] = suppress(report.violations_in_original, self.policy)
        if report.flagged_in_stress is not None:
            out["fires_on_scrambled_data"] = report.flagged_in_stress > 0
        if report.empty_handling:
            out["when_column_is_empty"] = report.empty_handling
        if report.repairable_at_target is not None:
            out["share_repairable_at_enforced_column"] = report.repairable_at_target
        return fixed_fields(out)
