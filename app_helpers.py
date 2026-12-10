"""Helpers for app.py, kept free of Streamlit so they can be tested.

They only call the public Python APIs of the engine (``synthpop_constraints``, ``.api``) and of the
rule agent (``synthpop_constraints.agent``); no engine or agent logic lives here.
"""

from __future__ import annotations

import io
import json
import keyword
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

from synthpop_constraints.agent import DatasetCard, PrivacyPolicy, RuleSession, verify_chain
from synthpop_constraints.agent.llm import GREENPT_BASE_URL, LLMConfig
from synthpop_constraints.agent.schemas import RuleVersion
from synthpop_constraints.api import SynthesisInputError, evaluate, load_rules
from synthpop_constraints.rules import check_spec

ROOT = Path(__file__).resolve().parent
DUO_CSV_NAME = "Synthetic_Homicide.csv"


def demo_mode(env: Mapping[str, str] | None = None, root: Path = ROOT) -> bool:
    """The locked-down public demo: DEMO_MODE=1 turns it on, DEMO_MODE=0 off. Without the variable it is on
    when the app runs on Streamlit Community Cloud (which serves apps from /mount/src)."""
    value = (os.environ if env is None else env).get("DEMO_MODE", "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return root.as_posix().startswith("/mount/src/")


DEMO = demo_mode()
# In the demo, rows are capped so one visitor cannot exhaust the shared server (Max fidelity at 50,000 rows
# takes ~150 s and ~0.9 GB, Hybrid about twice as long; Fast at 50,000 rows ~15 s and ~0.3 GB).
DEMO_MAX_ROWS = {"fast": 50_000}
DEMO_MAX_ROWS_OTHER = 10_000
MAX_ROWS = 200_000


def max_rows(mode: str, demo: bool | None = None) -> int:
    demo = DEMO if demo is None else demo
    return DEMO_MAX_ROWS.get(mode, DEMO_MAX_ROWS_OTHER) if demo else MAX_ROWS


def demo_limit_note() -> str:
    """The row limit of the public demo, in words (only shown there)."""
    more = "".join(f", and {limit:,} in {mode.replace('_', ' ').capitalize()}" for mode, limit in DEMO_MAX_ROWS.items()
                   if limit != DEMO_MAX_ROWS_OTHER)
    return (f"**Public demo limit.** At most {DEMO_MAX_ROWS_OTHER:,} generated rows per run{more}. "
            "Run the app on your own computer to generate more.")


# Seconds per generated cell (row x column), from the benchmark on DUO's data (50,000 rows x 22 columns;
# results/modes/benchmark.md, hybrid = max_fidelity x the paired ratio). A rough guide, not a promise.
SECONDS_PER_CELL = {"fast": 11e-6, "hybrid": 274e-6, "max_fidelity": 137e-6}
BASELINE_SECONDS_PER_CELL = 7.5e-6   # plain synthpop-py, for "compare before and after"
FIXED_SECONDS = 2.0                  # fitting and the final checks


def estimated_seconds(mode: str, rows: int, columns: int, compare: bool = False) -> float | None:
    """Roughly how long generating takes; ``None`` for a mode that was never timed."""
    if mode not in SECONDS_PER_CELL:
        return None
    cells = rows * columns
    return FIXED_SECONDS + cells * (SECONDS_PER_CELL[mode] + (BASELINE_SECONDS_PER_CELL if compare else 0.0))


def duration_label(seconds: float | None) -> str:
    """'under 10 seconds', 'about 40 seconds', 'about 3 minutes'."""
    if seconds is None:
        return "not measured"
    if seconds < 10:
        return "under 10 seconds"
    if seconds < 55:
        return f"about {int(round(seconds, -1))} seconds"
    minutes = seconds / 60
    if minutes < 1.25:
        return "about 1 minute"
    return f"about {minutes:.0f} minutes" if minutes >= 3 else f"about {round(minutes * 2) / 2:g} minutes"


class AppError(ValueError):
    """An error with a message meant for the person using the app."""


# --- examples ----------------------------------------------------------------------------------

def find_duo_csv() -> Path | None:
    """DUO's challenge data: $ONEGOV3_REPO, or a checkout of onegov3-synthpop-py next to this repo."""
    candidates = []
    if os.environ.get("ONEGOV3_REPO"):
        candidates.append(Path(os.environ["ONEGOV3_REPO"]).expanduser())
    candidates += [ROOT,   # data/ in this repo: a copy for hosting (see data/README.md)
                   ROOT.parent / "onegov3-synthpop-py", Path.home() / "Desktop" / "hackaton" / "onegov3-synthpop-py"]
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
    title: str = ""
    blurb: str = ""


def _duo_requirements() -> list[tuple[str, str]]:
    spec = tomllib.loads((ROOT / "examples" / "agent" / "homicide_requirements.toml").read_text())
    return [(k, v) for k, v in spec["requirements"].items()]


EXAMPLES: dict[str, Example] = {
    "duo": Example("DUO homicide dataset (challenge data)", _load_duo, ROOT / "examples" / "homicide" / "rules.toml",
                   _duo_requirements, title="DUO dataset",
                   blurb="The challenge data: synthetic homicide records with 13 business rules."),
    "students": Example("Students (artificial, examples/students)", _load_students,
                        ROOT / "examples" / "students" / "rules.toml", lambda: list(STUDENT_REQUIREMENTS),
                        title="Students",
                        blurb="An artificial school dataset: school types, ages, dates and diplomas."),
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


# --- data check: column formats that make synthesis slow, wrong or risky (warnings only) -------

_TIME = r"(?:[T ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
_ISO_DATE = re.compile(rf"^\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}{_TIME}$")
_LOCAL_DATE = re.compile(rf"^(\d{{1,2}})[-/.](\d{{1,2}})[-/.](?:\d{{4}}|\d{{2}}){_TIME}$")
_TEXT_NUMBER = re.compile(r"^(?:[€$£]|EUR|USD)?\s*[-+]?\d{1,3}(?:[., ]?\d{3})*(?:[.,]\d+)?\s*(?:%|[€$£]|EUR|USD)?$",
                          re.IGNORECASE)
_YES_NO = {"yes": True, "y": True, "true": True, "t": True, "1": True, "ja": True, "j": True,
           "no": False, "n": False, "false": False, "f": False, "0": False, "nee": False}
_DATE_WHY = ("Dates are treated as categories: slow, and dates come out inconsistent (for example a discharge "
             "before an admission).")
_DATE_FIX = "Convert them to numbers (for example days since a fixed date) before uploading."
CHECK_SHARE = 0.95       # a column 'looks like' dates or numbers when this share of its values does
CHECK_SAMPLE = 5_000     # values looked at per column


def _column_problem(series: pd.Series, rows: int) -> tuple[str, str, str] | None:
    """(problem, why, suggestion) for one column, or None. Messages never quote a value of the data."""
    present = series.dropna()
    if len(present) < 0.05 * rows:
        return ("Almost empty", f"{1 - len(present) / rows:.0%} of the values are missing. Adds nothing; costs time.",
                "Consider removing it.")
    if present.nunique() == 1:
        return "Constant", "Every value is the same. Adds nothing; costs time.", "Consider removing it."
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return None   # numbers (and true/false) are what synthpop-py handles best
    text = present.astype(str).str.strip()
    if len(text) > CHECK_SAMPLE:
        text = text.sample(CHECK_SAMPLE, random_state=0)
    if text.str.match(_ISO_DATE).mean() >= CHECK_SHARE:
        return "Dates stored as text (year-month-day)", _DATE_WHY, _DATE_FIX
    parts = text.str.extract(_LOCAL_DATE)
    if parts[0].notna().mean() >= CHECK_SHARE:
        first, second = (pd.to_numeric(parts[i]).max() > 12 for i in (0, 1))
        order = ("the order is clear: day first" if first and not second else
                 "the order is clear: month first" if second and not first else
                 "the order is mixed or invalid" if first else
                 "the order is ambiguous: no value has a day above 12, so day and month cannot be told apart")
        return f"Dates stored as text ({order})", _DATE_WHY, _DATE_FIX
    if text.str.match(_TEXT_NUMBER).mean() >= CHECK_SHARE:
        return ("Numbers stored as text", "Treated as categories instead of numbers (for example because of a "
                "currency sign, a percent sign or a decimal comma).",
                "Store plain numbers (1234.56) before uploading.")
    meanings = text.str.casefold().map(_YES_NO)
    if meanings.notna().all() and text.nunique() > meanings.nunique():
        return ("Inconsistent yes/no", f"{text.nunique()} spellings of yes and no are split into separate "
                "categories.", "Use one spelling for yes and one for no.")
    distinct = present.nunique()
    if text.str.len().median() > 40 and distinct > max(20, 0.1 * rows):
        return "Free text", "synthpop-py does not support free text.", "Remove it, or replace it by categories."
    if distinct >= 0.9 * rows:
        return ("ID-like column", "Almost every row has its own value. Slow, adds nothing, and can identify "
                "people.", "Consider removing it.")
    return None


def check_columns(df: pd.DataFrame) -> list[dict[str, str]]:
    """Warnings about column formats that make synthesis slow, wrong or risky. Nothing is changed.

    One entry per column with a problem: ``{"column", "problem", "why", "suggestion"}``. Text columns are
    checked for dates, numbers, yes/no spellings, free text and identifiers; every column for being
    constant or almost empty. The messages hold counts and shares only, never a value of the data.
    """
    out = []
    for column in df.columns:
        found = _column_problem(df[column], len(df))
        if found:
            out.append({"column": str(column), "problem": found[0], "why": found[1], "suggestion": found[2]})
    return out


# --- rules as TOML (no AI) ---------------------------------------------------------------------

RULES_HEADER = """\
# Your rules: one [[rules]] block per rule. Lines that start with # are comments.
#   id           a short, unique name
#   description  what the rule means, in words
#   if           optional: the rule only applies to rows where this is true
#   then         what must be true (whenever 'if' is true)
#   target       the column that is adjusted during synthesis
# Put text in quotes ("vwo") and column names with spaces in backticks (`Age of victim`).
# You can use == != < <= > >=, in [...], and, or, not, notna(column) and isna(column).
"""


def rules_template(data: pd.DataFrame, example: bool = True) -> str:
    """The starting TOML for a new dataset: short comments and a commented-out example rule."""
    if not example:
        return RULES_HEADER
    numeric = [str(c) for c in data.columns if _is_number(data[c])]
    col = column_ref(numeric[0] if numeric else str(data.columns[0]))
    then = f"{col} >= 0" if numeric else f"notna({col})"
    return RULES_HEADER + f"""#
# Example (remove the # signs to use it):
# [[rules]]
# id = "example"
# description = "Describe the rule in one line"
# if = "notna({col})"
# then = {json.dumps(then)}
# target = {json.dumps(str(numeric[0] if numeric else data.columns[0]))}
"""


def parse_rules_text(text: str) -> dict[str, Any]:
    """Parse TOML rule text into a spec; raises :class:`AppError` with the line of a syntax error."""
    if not text.strip():
        raise AppError("write at least one rule")
    try:
        spec = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise AppError(f"the rules are not valid TOML ({exc}). Check that every text is in quotes and "
                       "that each rule starts with [[rules]].") from exc
    rules, derive = spec.get("rules", []), spec.get("derive", [])
    if not isinstance(rules, list) or not isinstance(derive, list):
        raise AppError("use [[rules]] and [[derive]] blocks (arrays of tables)")
    if not rules and not derive:
        raise AppError("there are no rules yet. Add one with the form, or write a [[rules]] block")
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
    try:
        check_spec(spec)   # the engine's own schema: a misspelt key (say 'when' for 'if') is an error
    except ValueError as exc:
        raise AppError(f"{exc}. Correct the key and check again.") from exc
    return spec


def listed_rules(text: str) -> list[dict[str, str]]:
    """The rules in TOML text as short lines for the screen (no validation against the data yet)."""
    try:
        spec = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise AppError(f"the rules are not valid TOML ({exc})") from exc
    out = []
    for r in spec.get("rules", []) if isinstance(spec.get("rules"), list) else []:
        if isinstance(r, dict):
            body = f"if {r.get('if')} then {r.get('then')}" if r.get("if") else f"always {r.get('then')}"
            out.append({"id": str(r.get("id", "?")), "description": str(r.get("description", "")), "rule": body})
    for d in spec.get("derive", []) if isinstance(spec.get("derive"), list) else []:
        if isinstance(d, dict):
            out.append({"id": f"derive:{d.get('column')}", "description": str(d.get("description", "")),
                        "rule": f"{d.get('column')} = {d.get('expression')}"})
    return out


_BLOCK_HEADER = re.compile(r"^\s*\[")


def remove_rule(text: str, rule_id: str) -> str:
    """The TOML text without the ``[[rules]]`` block with this id (or the ``[[derive]]`` block ``derive:<column>``).

    Everything else, comments included, stays as it is. Unknown ids leave the text unchanged."""
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if _BLOCK_HEADER.match(line)] + [len(lines)]
    for start, end in zip(starts, starts[1:], strict=False):
        kind = lines[start].strip()
        if kind not in ("[[rules]]", "[[derive]]"):
            continue
        while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
            end -= 1          # comments and blank lines after the block belong to what follows
        try:
            block = tomllib.loads("".join(lines[start:end]))
        except tomllib.TOMLDecodeError:
            continue
        found = (str(block["rules"][0].get("id")) if kind == "[[rules]]"
                 else f"derive:{block['derive'][0].get('column')}")
        if found == rule_id:
            return "".join(lines[:start] + lines[end:])
    return text


# --- the rule form (no AI): picks from dropdowns become a TOML block ---------------------------

ALWAYS = "(every row)"
CONDITIONS: dict[str, tuple[str, bool]] = {  # label -> (operator, needs a value)
    "is filled in": ("notna", False),
    "is empty": ("isna", False),
    "equals": ("==", True),
    "does not equal": ("!=", True),
    "is greater than": (">", True),
    "is at least": (">=", True),
    "is less than": ("<", True),
    "is at most": ("<=", True),
    "is one of": ("in", True),
}


def _is_number(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def column_ref(name: str) -> str:
    """A column as the rule language writes it: bare if it is a plain name, else in backticks."""
    if "`" in name:
        raise AppError(f"the column name {name!r} contains a backtick, which rules cannot refer to")
    return name if name.isidentifier() and not keyword.iskeyword(name) else f"`{name}`"


def _literal(text: str, column: str, numeric: bool) -> str:
    value = text.strip()
    if not value:
        raise AppError(f"fill in a value to compare '{column}' with")
    if not numeric:
        return json.dumps(value, ensure_ascii=False)  # text, in quotes
    try:
        number = float(value)
    except ValueError:
        raise AppError(f"'{value}' is not a number, but '{column}' holds numbers") from None
    return str(int(number)) if number.is_integer() and re.fullmatch(r"-?\d+", value) else repr(number)


@dataclass(frozen=True)
class Condition:
    """One line of the rule form: <column> <condition> <value or other column>."""

    column: str
    label: str
    value: str = ""
    other: str | None = None

    def expression(self, data: pd.DataFrame) -> str:
        if self.column not in data.columns:
            raise AppError(f"there is no column '{self.column}' in the data")
        if self.label not in CONDITIONS:
            raise AppError(f"choose a condition for '{self.column}'")
        op, needs_value = CONDITIONS[self.label]
        col = column_ref(self.column)
        if not needs_value:
            return f"{op}({col})"
        numeric = _is_number(data[self.column])
        if self.other:
            if op == "in":
                raise AppError("'is one of' needs a list of values, not another column")
            if self.other == self.column:
                raise AppError(f"compare '{self.column}' with a different column")
            return f"{col} {op} {column_ref(self.other)}"
        if op == "in":
            items = [v for v in self.value.split(",") if v.strip()]
            if not items:
                raise AppError(f"fill in the allowed values for '{self.column}', separated by commas")
            return f"{col} in [{', '.join(_literal(v, self.column, numeric) for v in items)}]"
        return f"{col} {op} {_literal(self.value, self.column, numeric)}"

    def sentence(self) -> str:
        if not CONDITIONS.get(self.label, ("", False))[1]:
            return f"{self.column} {self.label}"
        value = ", ".join(v.strip() for v in self.value.split(",") if v.strip()) if self.label == "is one of" \
            else self.value.strip()
        return f"{self.column} {self.label} {self.other or value}"


def next_rule_id(text: str) -> str:
    used = set(re.findall(r"""^\s*id\s*=\s*["']([^"']+)["']""", text, flags=re.M))
    i = 1
    while f"rule_{i}" in used:
        i += 1
    return f"rule_{i}"


def form_rule(data: pd.DataFrame, existing: str, then: Condition, when: Condition | None = None,
              description: str = "") -> tuple[str, str]:
    """A [[rules]] block for the rule form, and its id. The 'then' column is the one that is steered."""
    then_expr = then.expression(data)
    when_expr = when.expression(data) if when is not None else None
    rule_id = next_rule_id(existing)
    sentence = description.strip() or (f"If {when.sentence()}, then {then.sentence()}" if when else then.sentence())
    lines = ["", "[[rules]]", f"id = {json.dumps(rule_id)}",
             f"description = {json.dumps(sentence, ensure_ascii=False)}"]
    if when_expr:
        lines.append(f"if = {json.dumps(when_expr, ensure_ascii=False)}")
    lines += [f"then = {json.dumps(then_expr, ensure_ascii=False)}", f"target = {json.dumps(then.column)}"]
    return "\n".join(lines) + "\n", rule_id


def clean_name(text: str) -> str:
    """A first name for on-screen greetings only: letters, spaces, hyphens, apostrophes and dots."""
    kept = "".join(ch for ch in text if ch.isalpha() or ch in " -'.")
    return " ".join(kept.split())[:40]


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


def card_preview(data: pd.DataFrame, share_labels: bool) -> dict[str, Any]:
    """Exactly what the AI may see about the dataset (the agent's dataset card) under this policy."""
    return DatasetCard.from_frame(data, privacy_policy(share_labels)).as_dict()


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

STATUS_LABELS = {  # status -> (label, tone); the tone only picks the badge colour, the label says it
    "approved": ("Approved", "good"),
    "awaiting_approval": ("Awaiting approval", "pending"),
    "draft": ("Awaiting approval", "pending"),
    "invalid": ("Invalid", "bad"),
    "needs_clarification": ("Question for you", "question"),
    "no_draft": ("No rule yet", "neutral"),
    "claimed_not_enforceable": ("AI: not a row-level rule", "question"),
    "rejected": ("Rejected", "neutral"),
    "not_enforceable": ("Not enforceable", "neutral"),
}


# The assistant files both duplicates and permissions under "not a row-level rule"; say which one it is.
_DUPLICATE = re.compile(r"(?:already (?:implemented|covered|enforced|expressed|in)|duplicates?|same as|identical to|"
                        r"repeats)[^.]*?\brule\s+([A-Za-z0-9_][A-Za-z0-9_.\-]*[A-Za-z0-9_]|[A-Za-z0-9_])", re.I)
_PERMISSION = re.compile(r"permission|rules out no row|not a restriction|always allowed|nothing to (?:check|enforce)|"
                         r"forbids nothing", re.I)


def claim_kind(reason: str) -> tuple[str | None, str | None]:
    """("duplicate", other rule id), ("permission", None) or (None, None) for the assistant's reason."""
    m = _DUPLICATE.search(reason or "")
    if m:
        return "duplicate", m.group(1)
    if _PERMISSION.search(reason or ""):
        return "permission", None
    return None, None


def claim_label(kind: str | None, other_rule: str | None) -> str | None:
    if kind == "duplicate":
        return f"Duplicate of {other_rule}"
    if kind == "permission":
        return "No restriction – nothing to enforce"
    return None


def claim_intro(kind: str | None, other_rule: str | None) -> str:
    if kind == "duplicate":
        return f"The assistant says this repeats rule {other_rule}, so no new rule is needed:"
    if kind == "permission":
        return "The assistant says this allows values but forbids nothing, so there is nothing to enforce:"
    return "The assistant says this is not a row-level rule:"


def requirements_changed(session: RuleSession, items: list[tuple[str, str]]) -> bool:
    """True if the text box no longer lists exactly the session's requirements."""
    return {rid: r.text for rid, r in session.requirements.items()} != dict(items)


def status_label(status: str) -> str:
    return STATUS_LABELS.get(status, (status.replace("_", " ").capitalize(), "neutral"))[0]


def status_tone(status: str) -> str:
    return STATUS_LABELS.get(status, ("", "neutral"))[1]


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


QUESTION_TOPICS = {"empty_values": "Empty values", "scope": "Scope", "bounds": "Bounds", "values": "Values",
                   "other": ""}


def question_topics(question: Any) -> str:
    """The topics of a clarification question in words (e.g. how empty values count)."""
    topics = getattr(question, "topics", None) or []
    return " · ".join(QUESTION_TOPICS.get(t, t) for t in topics if QUESTION_TOPICS.get(t, t))


def option_label(option: Any) -> str:
    """An answer option with the exact rule it would apply, so the person sees what they choose."""
    rule = f"if {option.when} then {option.then}" if option.when else f"always {option.then}"
    return f"{option.label}  →  {rule}"


def warning_codes(version: RuleVersion) -> list[str]:
    return version.report.warning_codes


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


# One typed key per provider, each with its own environment variable: a key typed for one destination is
# never used for another.
KEY_FIELDS = {"greenpt": "api_key_greenpt", "local": "api_key_local"}
KEY_ENV = {"greenpt": "GREENPT_API_KEY", "local": "RULE_AGENT_LOCAL_API_KEY"}


def rule_coverage(session: RuleSession) -> dict[str, Any]:
    """Which of the session's rules a run enforces and checks: the approved ones."""
    status = {r: session.requirement_status(r) for r in session.requirements}
    return {"total": len(status), "approved": sum(s == "approved" for s in status.values()),
            "not_approved": [r for r, s in status.items() if s != "approved"]}


def coverage_label(coverage: Mapping[str, Any]) -> str:
    approved, total = coverage["approved"], coverage["total"]
    if not approved:
        return "No rules evaluated (no approved rules)"
    if approved == total:
        return f"All {total} rules approved and enforced"
    return f"Approved subset: {approved} of {total} rules enforced"


def make_client(provider: str, api_key: str = "", model: str = "", base_url: str = "", demo: bool | None = None):
    """An OpenAI-compatible client for the agent. A key typed in the app is used for this client only:
    it is passed through a temporary environment variable that is removed at once, never written anywhere."""
    from synthpop_constraints.agent import OpenAICompatibleClient

    if DEMO if demo is None else demo:   # the public demo holds no key and never calls a server a visitor names
        if provider != "greenpt":
            raise AppError("the public demo only supports GreenPT")
        if not api_key.strip():
            raise AppError("the public demo has no API key of its own: paste your own GreenPT key in the "
                           "key field, or run the app locally")
    if provider == "greenpt":
        base_url = GREENPT_BASE_URL
    elif not base_url.strip():
        raise AppError("give the URL of the local model server, e.g. http://localhost:11434/v1")
    model = model.strip() or os.environ.get("RULE_AGENT_MODEL", DEFAULT_MODEL)
    # never send the GreenPT key to another server: a local server has its own (optional) variable
    key_env = KEY_ENV[provider]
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
        raise AppError(f"no API key: paste it in the key field or set {key_env} before starting "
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
    prior = {d["column"]: d["mismatches"] for d in (before or {}).get("derivations", [])}
    original = {d["column"]: d["mismatches"] for d in report.get("derivations_in_original", [])}
    for d in report.get("derivations", []):   # a derived column must hold the value its formula gives
        row = {"rule": f"derive:{d['column']}",
               "description": d.get("description") or f"{d['column']} = {d['expression']}",
               "original data": original.get(d["column"])}
        if before is not None:
            row["before (no rules)"] = prior.get(d["column"])
        row["after (with rules)"] = d["mismatches"]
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
                 settings: Mapping[str, Any], rules_spec: Mapping[str, Any],
                 data_check: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Everything needed to reproduce and audit a run. Contains no data rows and no API key."""
    events = session.audit.events
    return {
        "settings": dict(settings),
        "data_check": list(data_check or []),   # format warnings about the uploaded columns (check_columns)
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
             f"- Approved by: {s.get('approver', '')} · audit log intact: {full['audit_log']['chain_valid']}"]
    coverage = s.get("rule_coverage")
    if coverage:
        lines.append(f"- Rules: {coverage_label(coverage)}"
                     + (f" · not enforced and not checked: {', '.join(coverage['not_approved'])}"
                        if coverage["approved"] and coverage["not_approved"] else ""))
    lines += ["", "## Rule violations", ""]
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
    prior = {x["column"]: x["mismatches"] for x in (before or {}).get("derivations", [])}
    for d in syn.get("derivations", []):   # derived columns checked against their formulas
        cells = [f"derive:{d['column']}", d.get("description") or f"{d['column']} = {d['expression']}", "–"]
        if before:
            cells.append(f"{prior.get(d['column'], 0):,}")
        cells.append(f"{d['mismatches']:,}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", ("No rules evaluated." if coverage and not coverage["approved"] else
                   "Rows with at least one violation (approved rules only): "
                   + (f"{before['rows_with_violation']:,} before → " if before else "")
                   + f"{syn['rows_with_violation']:,} after."), "",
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
    lines += ["## Data check", ""]
    checks = full.get("data_check", [])
    lines += [f"- **{c['column']}**: {c['problem']}. {c['why']} {c['suggestion']}" for c in checks] \
        or ["No format problems found."]
    lines += ["", "## Requirements", ""]
    lines += [f"- **{r['id']}** ({r['status']}): {r['text']}" for r in full["requirements"]]
    lines += ["", f"The full audit log ({len(full['audit_log']['events'])} hash-chained events) is in the JSON report."]
    return "\n".join(lines) + "\n"


def to_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


__all__ = ["AppError", "EXAMPLES", "SynthesisInputError"]
