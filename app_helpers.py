"""Helpers for app.py, kept free of Streamlit so they can be tested.

They only call the public Python APIs of the engine (``synthpop_constraints``, ``.api``) and of the
rule agent (``synthpop_constraints.agent``); no engine or agent logic lives here.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import tomllib
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from synthpop_constraints.agent import PrivacyPolicy, RuleSession, verify_chain
from synthpop_constraints.agent.llm import GREENPT_BASE_URL, LLMConfig
from synthpop_constraints.agent.schemas import RuleVersion
from synthpop_constraints.api import SynthesisInputError, evaluate, load_rules

ROOT = Path(__file__).resolve().parent
DUO_CSV_NAME = "Synthetic_Homicide.csv"


class AppError(ValueError):
    """An error with a message meant for the person using the app."""


# --- examples ----------------------------------------------------------------------------------

def find_duo_csv() -> Path | None:
    """DUO's challenge data: $ONEGOV3_REPO, or a checkout of onegov3-synthpop-py next to this repo."""
    candidates = []
    if os.environ.get("ONEGOV3_REPO"):
        candidates.append(Path(os.environ["ONEGOV3_REPO"]).expanduser())
    candidates += [ROOT.parent / "onegov3-synthpop-py", Path.home() / "Desktop" / "hackaton" / "onegov3-synthpop-py"]
    for repo in candidates:
        path = repo / "data" / DUO_CSV_NAME
        if path.is_file():
            return path
    return None


def _load_duo() -> pd.DataFrame:
    path = find_duo_csv()
    if path is None:
        raise AppError(f"DUO's dataset ({DUO_CSV_NAME}) was not found. Clone onegov3-synthpop-py next to this "
                       "repository, or set ONEGOV3_REPO to its folder, then reload the page.")
    return pd.read_csv(path)


def _load_students() -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "examples" / "students"))
    try:
        from make_data import make_pupils  # artificial, seeded: no real data involved
    finally:
        sys.path.pop(0)
    return make_pupils()


STUDENT_REQUIREMENTS = [
    ("year", "The school year is at most the final year of the school type (lookup table max_year)."),
    ("profile", "The profile exists for the school type (lookup table profiles)."),
    ("age", "A pupil is at least 11 plus the school year old."),
    ("registration", "The registration date is not before the enrolment date."),
    ("duration", "If filled in, the number of days to graduate is positive."),
    ("final_year", "Only pupils in the final year of their school type have graduated."),
    ("diploma", "A diploma ('yes') needs a graduation date and a final grade of at least 5.5."),
    ("graduation_date", "The graduation date is the enrolment date plus the days to graduate."),
]


@dataclass(frozen=True)
class Example:
    label: str
    loader: Callable[[], pd.DataFrame]
    rules_file: Path
    requirements: Callable[[], list[tuple[str, str]]]


def _duo_requirements() -> list[tuple[str, str]]:
    spec = tomllib.loads((ROOT / "examples" / "agent" / "homicide_requirements.toml").read_text())
    return [(k, v) for k, v in spec["requirements"].items()]


EXAMPLES: dict[str, Example] = {
    "duo": Example("DUO homicide dataset (challenge data)", _load_duo, ROOT / "examples" / "homicide" / "rules.toml",
                   _duo_requirements),
    "students": Example("Students (artificial, examples/students)", _load_students,
                        ROOT / "examples" / "students" / "rules.toml", lambda: list(STUDENT_REQUIREMENTS)),
}


def read_csv(file: bytes | io.IOBase | str | Path) -> pd.DataFrame:
    """Read an uploaded CSV, with a clear message if it cannot be used."""
    try:
        data = pd.read_csv(io.BytesIO(file) if isinstance(file, bytes) else file)
    except pd.errors.EmptyDataError as exc:
        raise AppError("the file is empty") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise AppError(f"this is not a readable CSV file: {exc}") from exc
    if data.empty or len(data.columns) < 2:
        raise AppError("the CSV needs a header row, at least 2 columns and some rows")
    if len(data) < 10:
        raise AppError(f"the CSV has only {len(data)} rows; at least 10 are needed to fit a model")
    unnamed = [c for c in data.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        raise AppError(f"some columns have no name in the header: {unnamed}")
    return data


# --- rules as TOML (no AI) ---------------------------------------------------------------------

RULES_TEMPLATE = """# One block per rule. 'if' is optional; 'then' must hold whenever 'if' holds.
# Columns with spaces go in backticks: `Age of victim`. See the README for the expression language.

[[rules]]
id = "1"
description = "Describe the rule in one line"
if = "notna(column_a)"
then = "column_a >= column_b"
target = "column_a"     # the column that is steered during synthesis
"""


def parse_rules_text(text: str) -> dict[str, Any]:
    """Parse TOML rule text into a spec; raises :class:`AppError` with the line of a syntax error."""
    if not text.strip():
        raise AppError("write at least one rule")
    try:
        spec = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise AppError(f"the rules are not valid TOML: {exc}") from exc
    rules, derive = spec.get("rules", []), spec.get("derive", [])
    if not isinstance(rules, list) or not isinstance(derive, list):
        raise AppError("use [[rules]] and [[derive]] blocks (arrays of tables)")
    if not rules and not derive:
        raise AppError("no [[rules]] or [[derive]] blocks found")
    for i, r in enumerate(rules, 1):
        if not isinstance(r, dict) or not r.get("id") or not r.get("then"):
            raise AppError(f"rule block {i} needs at least an 'id' and a 'then'")
    ids = [str(r["id"]) for r in rules]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise AppError(f"duplicate rule ids: {dupes}")
    for i, d in enumerate(derive, 1):
        if not isinstance(d, dict) or not d.get("column") or not d.get("expression"):
            raise AppError(f"derive block {i} needs a 'column' and an 'expression'")
    return spec


def tables_and_aliases(spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    return dict(spec.get("tables", {})), {str(k): str(v) for k, v in spec.get("aliases", {}).items()}


def parse_tables_text(text: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Lookup tables and aliases written as TOML ([aliases], [tables.name]); empty text is fine."""
    if not text.strip():
        return {}, {}
    try:
        spec = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise AppError(f"the tables/aliases are not valid TOML: {exc}") from exc
    unknown = sorted(set(spec) - {"aliases", "tables", "meta"})
    if unknown:
        raise AppError(f"only [aliases] and [tables.<name>] belong here, not {unknown}")
    return tables_and_aliases(spec)


def tables_text(rules_file: Path) -> str:
    """The [aliases] and [tables.*] sections of a rule file, as TOML (user knowledge, not data)."""
    from synthpop_constraints.agent import to_toml

    spec = tomllib.loads(rules_file.read_text())
    out = {k: spec[k] for k in ("aliases", "tables") if k in spec}
    return to_toml(out).split("\n", 3)[-1] if out else ""


def privacy_policy(share_labels: bool) -> PrivacyPolicy:
    """Default: the AI sees column names and types only (no category labels).

    With ``share_labels``, category labels that occur in at least 10 rows are shown too (the agent's
    default policy); rarer labels and free text are never shown."""
    return PrivacyPolicy() if share_labels else PrivacyPolicy(max_categories=0)


def requirement_id_for_derivation(column: str) -> str:
    return f"derive:{column}"


def session_from_spec(data: pd.DataFrame, spec: Mapping[str, Any], name: str, by: str,
                      policy: PrivacyPolicy | None = None) -> RuleSession:
    """A review session in which every rule of ``spec`` is a hand-written draft (validated, not approved)."""
    tables, aliases = tables_and_aliases(spec)
    session = RuleSession(data, dataset_name=name, tables=tables, aliases=aliases, policy=policy)
    for r in spec.get("rules", []):
        rid = str(r["id"])
        session.add_requirements([(rid, r.get("description") or f"Rule {rid}")], by=by)
        session.add_rule(rid, rid, then=str(r["then"]), when=r.get("if") or None, target=r.get("target") or None,
                         description=r.get("description", ""), by=by)
    for d in spec.get("derive", []):
        rid = requirement_id_for_derivation(str(d["column"]))
        session.add_requirements([(rid, d.get("description") or f"{d['column']} is derived")], by=by)
        session.add_derivation(rid, str(d["column"]), str(d["expression"]), d.get("missing", "propagate"),
                               d.get("description", ""), by=by)
    return session


# --- requirements in plain language (AI) -------------------------------------------------------

_REQ_LINE = re.compile(r"^\s*(?:[-*]\s*)?([A-Za-z0-9_.\-]{1,16})\s*:\s+(.+?)\s*$")


def parse_requirements(text: str) -> list[tuple[str, str]]:
    """One requirement per line, optionally ``id: text``; lines without an id get R1, R2, ..."""
    out: list[tuple[str, str]] = []
    used: set[str] = set()
    auto = 0
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        m = _REQ_LINE.match(line)
        if m:
            rid, body = m.group(1), m.group(2)
        else:
            auto += 1
            while f"R{auto}" in used:
                auto += 1
            rid, body = f"R{auto}", line.strip().lstrip("-* ").strip()
        if rid in used:
            raise AppError(f"requirement id {rid!r} is used twice")
        used.add(rid)
        out.append((rid, body))
    if not out:
        raise AppError("write at least one requirement")
    return out


def requirements_text(items: list[tuple[str, str]]) -> str:
    return "\n".join(f"{rid}: {text}" for rid, text in items)


def add_new_requirements(session: RuleSession, items: list[tuple[str, str]], by: str) -> list[str]:
    """Add requirements that are not in the session yet; refuse a changed text for an existing id."""
    new = []
    for rid, text in items:
        old = session.requirements.get(rid)
        if old is None:
            new.append((rid, text))
        elif old.text != text:
            raise AppError(f"requirement {rid!r} already exists with another text; give the new one another id")
    if new:
        session.add_requirements(new, by=by)
    return [rid for rid, _ in new]


# --- review: status and reason per rule --------------------------------------------------------

STATUS_LABELS = {
    "approved": ("✅", "Approved"),
    "awaiting_approval": ("🟡", "Awaiting approval"),
    "invalid": ("❌", "Invalid"),
    "needs_clarification": ("❓", "Needs clarification"),
    "no_draft": ("⚪", "No rule yet"),
    "claimed_not_enforceable": ("💬", "AI says: not a row-level rule"),
    "rejected": ("🚫", "Rejected"),
    "not_enforceable": ("➖", "Not enforceable (confirmed)"),
    "draft": ("🟡", "Awaiting approval"),
}


def status_label(status: str) -> str:
    icon, label = STATUS_LABELS.get(status, ("•", status))
    return f"{icon} {label}"


def version_status(version: RuleVersion) -> str:
    if version.status == "approved":
        return "approved"
    if not version.report.ok:
        return "invalid"
    return version.status if version.status != "draft" else "awaiting_approval"


def rule_text(version: RuleVersion) -> str:
    """The rule in the engine's language, on one line."""
    if version.rule is not None:
        r = version.rule
        body = f"if {r.when} then {r.then}" if r.when else f"always {r.then}"
        return body + (f"   (steers {r.target})" if r.target else "")
    d = version.derivation
    return f"{d.column} = {d.expression}   (derived, missing: {d.missing})"  # type: ignore[union-attr]


def explain(version: RuleVersion) -> str:
    """Why a version has its status, in plain language (from the deterministic validation report)."""
    rep = version.report
    errors = [i for i in rep.issues if i.severity == "error"]
    if errors:
        return "; ".join(i.detail or i.message for i in errors)
    parts = []
    if rep.violations_in_original == 0:
        parts.append("holds in every row of the original data")
    elif rep.violations_in_original:
        parts.append(f"the original data breaks it in {rep.violations_in_original} rows")
    if rep.applies_in_original is not None and version.rule is not None and version.rule.when:
        parts.append(f"its condition applies to {rep.applies_in_original} rows")
    if rep.flagged_in_stress:
        parts.append(f"it catches {rep.flagged_in_stress} of {rep.stress_rows} rows of scrambled test data")
    if rep.acts_at:
        parts.append(f"enforced at column '{rep.acts_at}'")
    reason = ("Valid: " + ", ".join(parts)) if parts else "Valid"
    warn = [i for i in rep.issues if i.severity == "warning"]
    if warn:
        reason += ". Check: " + "; ".join(i.detail or i.message for i in warn)
    return reason


QUESTION_TOPICS = {"empty_values": "🕳️ Empty values", "scope": "🎯 Scope", "bounds": "📏 Bounds",
                   "values": "🏷️ Values", "other": ""}


def question_topics(question: Any) -> str:
    """Badges for a clarification question's topics (e.g. how empty values count)."""
    topics = getattr(question, "topics", None) or []
    badges = [QUESTION_TOPICS.get(t, t) for t in topics if QUESTION_TOPICS.get(t, t)]
    return " · ".join(f"[{b}]" for b in badges)


def option_label(option: Any) -> str:
    """An answer option with the exact rule it would apply, so the person sees what they choose."""
    rule = f"if {option.when} then {option.then}" if option.when else f"always {option.then}"
    return f"{option.label}  →  {rule}"


def warning_codes(version: RuleVersion) -> list[str]:
    return version.report.warning_codes


def review_rows(session: RuleSession) -> list[dict[str, Any]]:
    """A compact overview table: one row per current rule version (or per requirement without one)."""
    rows = []
    for req in session.requirements.values():
        versions = session.current_versions(req.id)
        if not versions:
            rows.append({"requirement": req.id, "rule": "", "status": status_label(session.requirement_status(req.id)),
                         "reason": ""})
        for v in versions:
            rows.append({"requirement": req.id, "rule": rule_text(v), "status": status_label(version_status(v)),
                         "reason": explain(v)})
    return rows


def approvable_without_warnings(session: RuleSession) -> list[str]:
    """Keys of current versions that have no errors, no warnings and no open question."""
    return [v.key for v in session.current_versions()
            if v.status not in ("approved", "rejected") and v.report.ok and not v.report.warning_codes
            and not session.open_questions(v.requirement)]


# --- the AI client -----------------------------------------------------------------------------

_KEY_LOCK = threading.Lock()
# the model the team benchmarked on GreenPT (results/agent/benchmark.md); RULE_AGENT_MODEL overrides it
DEFAULT_MODEL = "glm-5.3"
PROVIDERS = {"greenpt": "GreenPT (EU-hosted)", "local": "Local model (OpenAI-compatible, e.g. Ollama)"}


def make_client(provider: str, api_key: str = "", model: str = "", base_url: str = ""):
    """An OpenAI-compatible client for the agent. A key typed in the app is used for this client only:
    it is passed through a temporary environment variable that is removed at once, never written anywhere."""
    from synthpop_constraints.agent import OpenAICompatibleClient

    if provider == "greenpt":
        base_url = GREENPT_BASE_URL
    elif not base_url.strip():
        raise AppError("give the URL of the local model server, e.g. http://localhost:11434/v1")
    model = model.strip() or os.environ.get("RULE_AGENT_MODEL", DEFAULT_MODEL)
    # never send the GreenPT key to another server: a local server has its own (optional) variable
    key_env = "GREENPT_API_KEY" if provider == "greenpt" else "RULE_AGENT_LOCAL_API_KEY"
    temp_env = None
    try:
        with _KEY_LOCK:
            if api_key.strip():
                temp_env = key_env = f"_SYNTHPOP_APP_KEY_{uuid.uuid4().hex}"
                os.environ[temp_env] = api_key.strip()
            try:
                return OpenAICompatibleClient(LLMConfig(base_url=base_url.strip(), model=model, api_key_env=key_env))
            finally:
                if temp_env:
                    os.environ.pop(temp_env, None)
    except ImportError as exc:
        raise AppError('the AI assistant needs the "openai" package: pip install -e ".[app]"') from exc
    except RuntimeError as exc:
        raise AppError(f"no API key: paste it in the password field or set {key_env} before starting "
                       "the app") from exc


def safe_error(exc: BaseException, secrets: tuple[str, ...] = ()) -> str:
    """An error message for the screen, with any secret removed."""
    msg = f"{type(exc).__name__}: {exc}" if not isinstance(exc, AppError) else str(exc)
    for s in secrets:
        if s and len(s) >= 4:
            msg = msg.replace(s, "***")
    return msg


# --- before (synthpop-py defaults) and after (with rules) --------------------------------------

def baseline(data: pd.DataFrame, rules, n: int, seed: int | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Plain synthpop-py (defaults, no rules) at the same settings: the 'before' picture."""
    from synthpop import Synthesiser

    ruleset = load_rules(rules)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synthetic = Synthesiser(random_seed=seed).fit(data).generate(n)[list(data.columns)]
    return synthetic, evaluate(data, synthetic, ruleset)


def comparison_table(report: Mapping[str, Any], before: Mapping[str, Any] | None) -> pd.DataFrame:
    """Violations per rule: original data, before (no rules) and after (with rules)."""
    original = {r["rule"]: r["violations"] for r in report.get("violations_in_original", [])}
    prior = {r["rule"]: r["violations"] for r in (before or {}).get("violations", [])}
    rows = []
    for r in report.get("violations", []):
        row = {"rule": r["rule"], "description": r["description"], "original data": original.get(r["rule"])}
        if before is not None:
            row["before (no rules)"] = prior.get(r["rule"])
        row["after (with rules)"] = r["violations"]
        rows.append(row)
    return pd.DataFrame(rows)


PRIVACY_NOTE = ("Exact copies are removed in every mode (replaced by newly generated rows). A near-copy differs "
                "from a real record in exactly one column; near-copies are removed too when copies and near-copies "
                "are rare (at most 1% of the rows), otherwise only counted. Distance to the closest real record: "
                "0 = identical. These are signals, not a privacy guarantee.")


def privacy_table(report: Mapping[str, Any], before: Mapping[str, Any] | None) -> pd.DataFrame:
    """Copies, near-copies and distance to the closest real record: before (no rules) and after."""
    rows = []
    for name, r in (("before (synthpop-py defaults, no rules)", before), ("after (with rules)", report)):
        p = (r or {}).get("privacy")
        if not p:
            continue
        rows.append({
            "data": name,
            "exact copies of a real record": f"{p['exact_copies']:,}",
            "exact copies removed": (f"{p['exact_copies_removed']:,}" if "exact_copies_removed" in p
                                     else "not removed"),
            "near-copies removed": (f"{p['near_copies_removed']:,}" if p.get("near_copies_excluded")
                                    else "not removed" if "near_copies_excluded" not in p else "no (too common)"),
            "near-copies": f"{p['near_copies']:,} of {p['measured_rows']:,} ({p['near_copy_percentage']}%)",
            "closest-record distance, 5th percentile": p["dcr_p05"],
            "closest-record distance, median": p["dcr_median"],
        })
    return pd.DataFrame(rows)


# --- report and downloads ----------------------------------------------------------------------

def build_report(session: RuleSession, report: Mapping[str, Any], before: Mapping[str, Any] | None,
                 settings: Mapping[str, Any], rules_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Everything needed to reproduce and audit a run. Contains no data rows and no API key."""
    events = session.audit.events
    return {
        "settings": dict(settings),
        "requirements": [{"id": r.id, "text": r.text, "status": session.requirement_status(r.id)}
                         for r in session.requirements.values()],
        "approved_rules": dict(rules_spec),
        "synthesis": dict(report),
        "before_without_rules": dict(before) if before is not None else None,
        "audit_log": {"chain_valid": verify_chain(events), "events": events},
    }


def report_markdown(full: Mapping[str, Any]) -> str:
    """A short human-readable version of :func:`build_report`."""
    s, syn, before = full["settings"], full["synthesis"], full["before_without_rules"]
    lines = [f"# Synthesis report: {s.get('dataset', '')}", "",
             f"- Mode: {syn['mode_label']} · rows: {syn['rows']:,} · seed: {syn['seed']} · time: {syn['seconds']} s",
             f"- Original data: {syn['original_rows']:,} rows · rule assistant: {s.get('assistant', 'off')}",
             f"- Approved by: {s.get('approver', '')} · audit log intact: {full['audit_log']['chain_valid']}", "",
             "## Rule violations", ""]
    head = "| Rule | Description | Original |" + (" Before (no rules) |" if before else "") + " After (with rules) |"
    lines += [head, "|---|---|---:|" + ("---:|" if before else "") + "---:|"]
    orig = {r["rule"]: r["violations"] for r in syn["violations_in_original"]}
    prior = {r["rule"]: r["violations"] for r in (before or {}).get("violations", [])}
    for r in syn["violations"]:
        cells = [r["rule"], r["description"], f"{orig.get(r['rule'], 0):,}"]
        if before:
            cells.append(f"{prior.get(r['rule'], 0):,}")
        cells.append(f"{r['violations']:,}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Rows with at least one violation: "
              + (f"{before['rows_with_violation']:,} before → " if before else "")
              + f"{syn['rows_with_violation']:,} after.", "",
              "## Quality (pairwise S_pMSE, lower is better)", "",
              "| | mean | median | max |", "|---|---:|---:|---:|"]
    if before:
        q = before["quality"]
        lines.append(f"| before (no rules) | {q['mean']} | {q['median']} | {q['max']} |")
    q = syn["quality"]
    lines += [f"| after (with rules) | {q['mean']} | {q['median']} | {q['max']} |", ""]
    table = privacy_table(syn, before)
    if not table.empty:
        lines += ["## Privacy signals", "", "| " + " | ".join(table.columns) + " |",
                  "|---|" + "---:|" * (len(table.columns) - 1)]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
        lines += ["", PRIVACY_NOTE, ""]
    lines += ["## Requirements", ""]
    lines += [f"- **{r['id']}** ({r['status']}): {r['text']}" for r in full["requirements"]]
    lines += ["", f"The full audit log ({len(full['audit_log']['events'])} hash-chained events) is in the JSON report."]
    return "\n".join(lines) + "\n"


def to_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


__all__ = ["AppError", "EXAMPLES", "SynthesisInputError"]
