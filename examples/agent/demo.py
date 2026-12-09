"""End-to-end demo: plain-language rules -> agent -> questions -> human approval -> synthesis -> rulecheck.

    python examples/agent/demo.py                      # offline: replays a recorded GreenPT session
    python examples/agent/demo.py --live               # live: GreenPT (GREENPT_API_KEY), you answer and approve
    RULE_AGENT_BASE_URL=http://localhost:11434/v1 RULE_AGENT_MODEL=<local model> \\
        python examples/agent/demo.py --live           # the same with a local model (no data leaves the machine)

In replay mode the data owner's answers are DUO's documented clarifications (as in the benchmark),
because a recorded session can only replay the exact same conversation. A follow-up question that the
documentation does not cover is answered by choosing the option that is DUO's rule: the one that flags
exactly the same rows as DUO's rulecheck (a real owner knows their own rules). Choosing an option needs
no model call. Approval is always yours, unless you pass --yes.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import tomllib
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import constrained_synthesiser, enforcement_report  # noqa: E402
from synthpop_constraints.agent import (  # noqa: E402
    Answer,
    ApprovalError,
    LLMConfig,
    OpenAICompatibleClient,
    ReplayClient,
    RuleAgent,
    RuleSession,
    verify_chain,
)
from synthpop_constraints.agent.validation import scramble  # noqa: E402

W = 100


def rulecheck_option(session: RuleSession, question, datasets: list[pd.DataFrame]) -> int | None:
    """The option of ``question`` that flags exactly the rows DUO's rulecheck flags for its requirement."""
    from rulecheck.rules import violations

    target = session.current(question.rule_id).rule.target if question.rule_id and session.current(
        question.rule_id) else None
    matches = []
    for i, opt in enumerate(question.options):
        c, _ = session.validator.constraint(opt, f"{question.id}-option{i}", target)
        if c is None:
            continue
        if all((c.violations(df) == violations(df)[question.requirement]).all() for df in datasets):
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


def say(text: str = "", indent: int = 0) -> None:
    for line in (text.splitlines() or [""]):
        print(textwrap.fill(line, W, initial_indent=" " * indent, subsequent_indent=" " * (indent + 2)) or "")


def show_rules(s: RuleSession) -> None:
    for v in s.current_versions():
        say(f"[{v.key}] v{v.version} ({v.origin}, {'valid' if v.report.ok else 'INVALID'})", 2)
        if v.rule is not None:
            r = v.rule
            say(f"if   {r.when or '(always)'}", 6)
            say(f"then {r.then}", 6)
            say(f"steers {r.target or '(last column)'}; original rows breaking it: "
                f"{v.report.violations_in_original}; baseline synthetic rows breaking it: "
                f"{v.report.violations_in_reference}", 6)
            for a in r.assumptions:
                say(f"assumes: {a}", 6)
        else:
            d = v.derivation
            say(f"derive {d.column} = {d.expression}  (missing: {d.missing})", 6)
        for i in v.report.issues:
            say(f"{i.severity}: {i.detail or i.message}", 6)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live", action="store_true")
    p.add_argument("--cassette", type=Path, default=ROOT / "results" / "agent" / "cassettes" /
                   "glm-5.3__agent_rep1.json")
    p.add_argument("--yes", action="store_true", help="approve every valid rule without asking")
    p.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py")
    p.add_argument("--rows", type=int, default=50_000)
    args = p.parse_args()

    sys.path.insert(0, str(args.challenge / "src"))
    from rulecheck.evaluate import evaluate, markdown_table

    orig = pd.read_csv(args.challenge / "data" / "Synthetic_Homicide.csv")
    baseline = pd.read_csv(args.challenge / "output" / "baseline_n50000_seed2834727.csv")
    spec = tomllib.loads((HERE / "homicide_requirements.toml").read_text("utf-8"))
    tables = tomllib.loads((ROOT / "examples" / "homicide" / "rules.toml").read_text("utf-8"))["tables"]

    client = OpenAICompatibleClient(LLMConfig.from_env()) if args.live else ReplayClient(args.cassette)
    session = RuleSession(orig, dataset_name="Synthetic_Homicide.csv", tables=tables, reference=baseline)
    session.add_requirements(list(spec["requirements"].items()))
    agent = RuleAgent(client)
    say(f"Model: {client.describe()}")
    say(f"The model sees a dataset card ({len(session.card.columns)} columns, {session.card.n_rows} rows, "
        f"labels occurring < {session.policy.min_cell} times hidden) and never a row.\n")

    say("== 1. The agent drafts rules from plain language (validated by deterministic tools)")
    turn = agent.draft(session)
    say(f"{turn.llm_calls} model calls, {turn.tool_calls} tool calls, {turn.rejected_submissions} submissions "
        f"rejected by validation, {len(turn.review_items)} review findings.\n")

    say("== 2. Questions for the data owner")
    answers = []
    for q in session.open_questions():
        say(f"[{q.id}] requirement {q.requirement}: {q.question}", 2)
        say(f"why: {q.why_it_matters}", 6)
        for i, o in enumerate(q.options):
            say(f"{i}) {o.label}: if {o.when or '(always)'} then {o.then}", 6)
        if args.live:
            raw = input("   your answer (option number, or text): ").strip()
            answers.append(Answer(question_id=q.id, option=int(raw)) if raw.isdigit()
                           else Answer(question_id=q.id, text=raw))
        else:
            text = spec["owner_answers"][q.requirement]
            say(f"data owner: {text}", 6)
            answers.append(Answer(question_id=q.id, text=text))
    if answers:
        agent.answer(session, answers, by="data owner")
    followups = session.open_questions()
    if followups:
        say("\n== 2b. Follow-up questions (answered by choosing an option: no model call)")
        datasets = [orig, baseline, scramble(orig, copies=8, seed=987_654)]
    for q in followups:
        say(f"[{q.id}] requirement {q.requirement}: {q.question}", 2)
        for i, o in enumerate(q.options):
            say(f"{i}) {o.label}: if {o.when or '(always)'} then {o.then}", 6)
        if args.live:
            raw = input("   your choice (option number, or empty to leave it open): ").strip()
            choice = int(raw) if raw.isdigit() else None
        else:
            choice = rulecheck_option(session, q, datasets)
            say(f"data owner chooses option {choice}: the one that is DUO's rule (same rows as rulecheck)"
                if choice is not None else "data owner: no option is DUO's rule; the question stays open", 6)
        if choice is not None:
            agent.answer(session, [Answer(question_id=q.id, option=choice)], by="data owner")
    for req, claim in session.claims.items():
        say(f"The agent says requirement {req} is not a row-level rule: {claim.reason}", 2)
    print()

    say("== 3. Review and approval (a person decides; warnings must be acknowledged)")
    show_rules(session)
    for v in list(session.current_versions()):
        if not v.report.ok:
            say(f"{v.key} is invalid and cannot be approved; edit it by hand (session.add_rule).", 2)
            continue
        ok = args.yes or input(f"   approve {v.key}? [y/N] ").strip().lower() == "y"
        if ok:
            try:
                session.approve(v.key, "demo user", acknowledge=v.report.warning_codes + ["weakens_previous"])
            except ApprovalError as exc:
                say(f"not approved: {exc}", 2)
    for req in session.unresolved():
        if req in session.claims:
            ok = args.yes or input(f"   confirm that {req} is not enforceable? [y/N] ").strip().lower() == "y"
            if ok:
                session.decide(req, "not_enforceable", "demo user", session.claims[req].reason)
    if session.unresolved():
        say(f"Unresolved: {session.unresolved()}. A strict export refuses; exporting the approved part only.")
    out = ROOT / "results" / "agent" / "demo_rules.toml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(session.export_toml(strict=False), "utf-8")
    say(f"\nApproved rules written to {out.relative_to(ROOT)} (with provenance in [meta]).\n")

    say(f"== 4. Synthesis with the approved rules ({args.rows} rows, seed 2834727), measured with rulecheck")
    rules = session.ruleset(strict=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth = constrained_synthesiser(rules, orig, random_seed=2834727)
        syn = synth.fit(orig).generate(args.rows)
        res = evaluate(orig, syn, "agent rules")
        base = evaluate(orig, baseline, "baseline")
    print(markdown_table([base, res]))
    print(enforcement_report(synth).to_string(index=False))
    say(f"\nAudit log: {len(session.audit.events)} events, hash chain valid: {verify_chain(session.audit.events)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
