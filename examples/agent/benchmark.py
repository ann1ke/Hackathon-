"""Does the agent add value? Measured against DUO's own rule definitions (rulecheck).

    python examples/agent/benchmark.py --models glm-5.3 --repeats 2            # live (GreenPT), records cassettes
    python examples/agent/benchmark.py --replay                               # offline, from the cassettes

Input: DUO's 11 rules *in plain language*, exactly as in the challenge brief
(examples/agent/homicide_requirements.toml). Ground truth: rulecheck, DUO's reference code.

A drafted requirement counts as **correct** only if it flags exactly the same rows as rulecheck on
three datasets: the original data (1,291 rows), DUO's baseline synthetic data (50,000 rows, which
breaks the rules often) and held-out scrambled data (each column permuted independently, with a seed
the agent never saw). For 6.5, which rulecheck does not count, correct means flagging nothing.

Conditions (same model, same prompt text, same data card):

* ``one_shot``         one structured-output call, no tools, no questions: "an LLM writes the rules".
* ``agent``            the agent: deterministic tools, self-correction, guardrails; questions unanswered.
* ``agent+owner``      the agent's questions are answered by a simulated data owner, who only knows
                       DUO's documented clarifications and only answers what the agent asks.
* ``agent+owner+review`` then the owner reviews the drafts before approval and rejects every one that is not
                       their rule, giving their documented clarification as the reason (a real owner knows
                       their rules; here rulecheck plays that part). The agent revises once.
* ``one_shot+docs``    one call that gets all of DUO's clarifications up front (an upper bound on
                       information: the documentation a real data owner rarely has written down).

For ``agent+owner+review`` the approved rules are then used for synthesis (50,000 rows, seed 2834727) and
measured with rulecheck and S_pMSE, as DUO's evaluate script does. Approval is *simulated* here
(every rule approved, warnings acknowledged): in real use a person decides.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints import constrained_synthesiser  # noqa: E402
from synthpop_constraints.agent import (  # noqa: E402
    Answer,
    LLMConfig,
    OpenAICompatibleClient,
    RecordingClient,
    ReplayClient,
    RuleAgent,
    RuleSession,
    Submission,
)
from synthpop_constraints.agent.agent import _schema, _strip_fences  # noqa: E402
from synthpop_constraints.agent.prompts import SYSTEM, drafting_request  # noqa: E402
from synthpop_constraints.agent.validation import scramble  # noqa: E402
from synthpop_constraints.diagnostics import to_markdown  # noqa: E402

CASSETTES = ROOT / "results" / "agent" / "cassettes"
OUT = ROOT / "results" / "agent"


def load_inputs(challenge: Path):
    sys.path.insert(0, str(challenge / "src"))
    import rulecheck  # noqa: F401

    orig = pd.read_csv(challenge / "data" / "Synthetic_Homicide.csv")
    baseline = pd.read_csv(challenge / "output" / "baseline_n50000_seed2834727.csv")
    spec = tomllib.loads((HERE / "homicide_requirements.toml").read_text("utf-8"))
    tables = tomllib.loads((ROOT / "examples" / "homicide" / "rules.toml").read_text("utf-8"))["tables"]
    return orig, baseline, spec, tables


def reference_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    from rulecheck.rules import violations

    masks = violations(df)
    masks["6.5"] = pd.Series(False, index=df.index)
    return masks


def score(session: RuleSession, drafts: dict[str, list], datasets: dict[str, pd.DataFrame],
          refs: dict[str, dict[str, pd.Series]]) -> list[dict]:
    """Per requirement: exact row-level agreement with rulecheck on every dataset."""
    rows = []
    for req in session.requirements:
        entry = {"requirement": req, "status": "correct", "mismatch_rows": 0}
        rules = drafts.get(req, [])
        compiled = []
        for r in rules:
            c, issues = session.validator.constraint(r)
            if c is None:
                entry["status"] = "invalid"
            compiled.append(c)
        if entry["status"] == "invalid":
            rows.append(entry)
            continue
        if not rules and req != "6.5":
            entry["status"] = "missing"
            rows.append(entry)
            continue
        for name, df in datasets.items():
            mask = pd.Series(False, index=df.index)
            try:
                for c in compiled:
                    mask |= c.violations(df)
            except Exception:  # noqa: BLE001
                entry["status"] = "invalid"
                break
            diff = int((mask != refs[name][req]).sum())
            entry[f"diff_{name}"] = diff
            entry["mismatch_rows"] += diff
        if entry["status"] == "correct" and entry["mismatch_rows"]:
            entry["status"] = "wrong"
        rows.append(entry)
    return rows


def session_drafts(session: RuleSession) -> dict[str, list]:
    out: dict[str, list] = {}
    for v in session.current_versions():
        if v.rule is not None:
            out.setdefault(v.requirement, []).append(v.rule)
    return out


def one_shot(session: RuleSession, client, with_docs: dict[str, str] | None) -> tuple[dict[str, list], dict]:
    """Baseline: one structured-output call, no tools, no feedback, no questions answered."""
    reqs = [{"id": k, "text": r.text + (f" Clarification from the data owner: {with_docs[k]}" if with_docs else "")}
            for k, r in session.requirements.items()]
    system = SYSTEM.split("## How to work")[0] + (
        "## How to answer\nYou have no tools. Reply with one JSON object that matches the schema: rules, "
        "derivations, questions (may stay empty) and not_enforceable. Cover every requirement.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": drafting_request(session.card.as_dict(), reqs, session.tables, {}, [])}]
    fmt = {"type": "json_schema", "json_schema": {"name": "submission", "schema": _schema(Submission)}}
    session.guard.check(messages)
    t0 = time.perf_counter()
    response = client.chat(messages, None, fmt)
    info = {"llm_calls": 1, "seconds": round(time.perf_counter() - t0, 1), **response.usage}
    try:
        sub = Submission.model_validate_json(_strip_fences(response.content or ""))
    except Exception as exc:  # noqa: BLE001
        info["parse_error"] = str(exc)[:200]
        return {}, info
    out: dict[str, list] = {}
    for r in sub.rules:
        out.setdefault(r.requirement, []).append(r)
    return out, info


def make_client(model: str, tag: str, replay: bool):
    path = CASSETTES / f"{model}__{tag}.json"
    if replay:
        return ReplayClient(path)
    path.unlink(missing_ok=True)
    return RecordingClient(OpenAICompatibleClient(LLMConfig(model=model)), path)


def new_session(orig, baseline, spec, tables) -> RuleSession:
    s = RuleSession(orig, dataset_name="Synthetic_Homicide.csv", tables=tables, reference=baseline)
    s.add_requirements(list(spec["requirements"].items()))
    return s


def run_agent(orig, baseline, spec, tables, client, review: bool = True, suffix: str = "",
              review_round: tuple | None = None) -> tuple[RuleSession, dict, dict]:
    s = new_session(orig, baseline, spec, tables)
    agent = RuleAgent(client, review=review)
    t0 = time.perf_counter()
    turn = agent.draft(s)
    after_draft = session_drafts(s)
    info_draft = {"llm_calls": turn.llm_calls, "tool_calls": turn.tool_calls, "accepted": turn.accepted,
                  "rejected_submissions": turn.rejected_submissions, "seconds": round(time.perf_counter() - t0, 1),
                  **turn.usage, "questions": [(q.requirement, q.question) for q in s.questions.values()],
                  "not_enforceable": sorted(s.claims)}
    # simulated data owner: answers only what was asked, with DUO's documented clarification
    owner = spec["owner_answers"]
    answers = [Answer(question_id=q.id, text=owner[q.requirement]) for q in s.open_questions()]
    t1 = time.perf_counter()
    turn2 = agent.answer(s, answers, by="simulated data owner") if answers else None
    info_answer = {"asked_about": sorted({q.requirement for q in s.questions.values()}),
                   "llm_calls": turn2.llm_calls if turn2 else 0, "tool_calls": turn2.tool_calls if turn2 else 0,
                   "accepted": turn2.accepted if turn2 else True,
                   "seconds": round(time.perf_counter() - t1, 1),
                   "prompt_tokens": (turn2.usage.get("prompt_tokens", 0) if turn2 else 0),
                   "completion_tokens": (turn2.usage.get("completion_tokens", 0) if turn2 else 0),
                   "follow_up_questions": [(q.requirement, q.question) for q in s.open_questions()]}
    drafts = {"agent" + suffix: after_draft, "agent+owner" + suffix: session_drafts(s)}
    infos = {"agent" + suffix: info_draft, "agent+owner" + suffix: info_answer}
    if review_round is not None:
        # The owner reviews the drafts before approval and rejects the ones that are not their rule, with their
        # documented clarification as the reason (a real owner knows their own rules: here rulecheck decides).
        datasets, refs = review_round
        wrong = [x["requirement"] for x in score(s, session_drafts(s), datasets, refs) if x["status"] != "correct"]
        feedback = {r: owner[r] for r in wrong}
        t2 = time.perf_counter()
        turn3 = agent.revise(s, feedback, by="simulated data owner") if feedback else None
        drafts["agent+owner+review" + suffix] = session_drafts(s)
        infos["agent+owner+review" + suffix] = {
            "rejected": wrong, "llm_calls": turn3.llm_calls if turn3 else 0,
            "tool_calls": turn3.tool_calls if turn3 else 0, "seconds": round(time.perf_counter() - t2, 1),
            "prompt_tokens": turn3.usage.get("prompt_tokens", 0) if turn3 else 0,
            "completion_tokens": turn3.usage.get("completion_tokens", 0) if turn3 else 0}
    return s, drafts, infos


def synthesise(session: RuleSession, orig: pd.DataFrame) -> dict:
    """Simulated approval of every current draft, then synthesis and DUO's metrics."""
    from rulecheck.evaluate import evaluate

    # answer anything still open with the owner's text is not possible without the model: leave it,
    # and approve what exists (the benchmark's stand-in for a person).
    for q in session.open_questions():
        session.answers[q.id] = Answer(question_id=q.id, text="(benchmark: closed without answer)")
    for v in list(session.current_versions()):
        if v.report.ok:
            session.approve(v.key, "benchmark (simulated approval)", acknowledge=v.report.warning_codes + [
                "weakens_previous", "never_fires", "literal_not_disclosed", "violated_in_original"])
    for req in session.unresolved():
        if req in session.claims or not session.current_versions(req):
            session.decide(req, "not_enforceable", "benchmark (simulated approval)", "agent: not a row-level rule")
    rules = session.ruleset(strict=False)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth = constrained_synthesiser(rules, orig, random_seed=2834727)
        syn = synth.fit(orig).generate(50_000)
        result = evaluate(orig, syn, "agent rules")
    return {"seconds": round(time.perf_counter() - t0, 1), "violating_rows": result.get("rows_with_violation"),
            "violations": {r["rule"]: r["violations"] for r in result["rules"]}, "spmse": result.get("spmse"),
            "derived": [d.column for d in rules.derivations], "n_rules": len(rules.constraints)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["glm-5.3"])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--replay", action="store_true", help="use recorded cassettes, no network")
    p.add_argument("--no-synthesis", action="store_true")
    p.add_argument("--ablation", action="store_true", help="also run the agent without the review round")
    p.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py")
    p.add_argument("--report-only", action="store_true", help="rewrite benchmark.md from benchmark.json")
    args = p.parse_args()
    if args.report_only:
        runs = json.loads((OUT / "benchmark.json").read_text("utf-8"))
        (OUT / "benchmark.md").write_text(report(runs), "utf-8")
        print(report(runs))
        return 0

    orig, baseline, spec, tables = load_inputs(args.challenge)
    datasets = {"original": orig, "baseline": baseline, "heldout": scramble(orig, copies=8, seed=987_654)}
    refs = {name: reference_masks(df) for name, df in datasets.items()}
    if args.replay:
        models = sorted({p.name.split("__")[0] for p in CASSETTES.glob("*__*.json")})
        reps = sorted({int(p.stem.rsplit("rep", 1)[1]) for p in CASSETTES.glob("*__agent_rep*.json")})
        args.ablation = any(CASSETTES.glob("*__agent-noreview_rep*.json"))
    else:
        models, reps = args.models, list(range(1, args.repeats + 1))

    runs = []
    for model in models:
        for rep in reps:
            print(f"== {model} repeat {rep}", flush=True)
            for cond, docs in (("one_shot", None), ("one_shot+docs", spec["owner_answers"])):
                s = new_session(orig, baseline, spec, tables)
                drafts, info = one_shot(s, make_client(model, f"{cond}_rep{rep}", args.replay), docs)
                runs.append({"model": model, "repeat": rep, "condition": cond, "info": info,
                             "scores": score(s, drafts, datasets, refs)})
            s, drafts_by_cond, infos = run_agent(orig, baseline, spec, tables,
                                                 make_client(model, f"agent_rep{rep}", args.replay),
                                                 review_round=(datasets, refs))
            for cond, drafts in drafts_by_cond.items():
                runs.append({"model": model, "repeat": rep, "condition": cond, "info": infos[cond],
                             "scores": score(s, drafts, datasets, refs),
                             "rules": {k: [r.model_dump(exclude={"description", "assumptions"}) for r in v]
                                       for k, v in drafts.items()}})
            if rep == reps[0] and not args.no_synthesis:
                runs[-1]["synthesis"] = synthesise(s, orig)
                print("   synthesis:", runs[-1]["synthesis"]["violating_rows"], "violating rows", flush=True)
            if args.ablation:
                s2, d2, i2 = run_agent(orig, baseline, spec, tables,
                                       make_client(model, f"agent-noreview_rep{rep}", args.replay),
                                       review=False, suffix=" (no review)")
                for cond, drafts in d2.items():
                    runs.append({"model": model, "repeat": rep, "condition": cond, "info": i2[cond],
                                 "scores": score(s2, drafts, datasets, refs)})
            for r in [x for x in runs if x["model"] == model and x["repeat"] == rep]:
                n = sum(x["status"] == "correct" for x in r["scores"])
                print(f"   {r['condition']:14s} {n}/{len(r['scores'])} correct", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.json").write_text(json.dumps(runs, indent=1, ensure_ascii=False, default=str), "utf-8")
    (OUT / "benchmark.md").write_text(report(runs), "utf-8")
    print(report(runs))
    return 0


def report(runs: list[dict]) -> str:
    order = ["one_shot", "agent (no review)", "agent+owner (no review)", "agent", "agent+owner",
             "agent+owner+review", "one_shot+docs"]
    rows = []
    for (model, cond), group in pd.DataFrame(runs).groupby(["model", "condition"], sort=False):
        correct = [sum(x["status"] == "correct" for x in r) for r in group["scores"]]
        n = len(group["scores"].iloc[0])
        infos = list(group["info"])
        tok_in = sum(i.get("prompt_tokens", 0) for i in infos) / len(infos) / 1e3
        tok_out = sum(i.get("completion_tokens", 0) for i in infos) / len(infos) / 1e3
        rows.append({"model": model, "condition": cond, "runs": len(group),
                     "correct (of 11)": " / ".join(map(str, correct)),
                     "mean %": round(100 * sum(correct) / (n * len(correct)), 1),
                     "questions": (round(sum(len(i.get("questions", [])) for i in infos) / len(infos), 1)
                                   if cond.startswith("agent") and "owner" not in cond else ""),
                     "LLM calls": round(sum(i.get("llm_calls", 0) for i in infos) / len(infos), 1),
                     "tokens in/out (k)": f"{tok_in:.0f} / {tok_out:.1f}"})
    table = pd.DataFrame(rows)
    table["_o"] = table["condition"].map(order.index)
    table = table.sort_values(["model", "_o"]).drop(columns="_o")
    lines = ["# Rule agent benchmark", "",
             "Correct = flags exactly the same rows as DUO's rulecheck on the original data, the baseline "
             "synthetic data (50,000 rows) and held-out scrambled data. One number per repeat. For "
             "agent+owner the LLM calls and tokens are those of the answer turn only (add the agent row).", "",
             to_markdown(table, digits=1)]
    per_req = []
    for r in runs:
        for x in r["scores"]:
            per_req.append({"model": r["model"], "condition": r["condition"], "repeat": r["repeat"], **x})
    pr = pd.DataFrame(per_req)
    pivot = pr.pivot_table(index="requirement", columns=["model", "condition"], values="status",
                           aggfunc=lambda s: "".join("✓" if v == "correct" else "✗" for v in s))
    pivot = pivot.reindex(columns=[c for m in pr["model"].unique() for c in [(m, o) for o in order]
                                   if c in pivot.columns])
    pivot.columns = [f"{m} {c}" for m, c in pivot.columns]
    lines += ["", "## Per requirement (✓ correct, ✗ not; one mark per repeat)", "",
              to_markdown(pivot.reset_index())]
    asked = {(r["model"], r["repeat"]): r["info"].get("asked_about") for r in runs if r["condition"] == "agent+owner"}
    rejected = {(r["model"], r["repeat"]): r["info"].get("rejected") for r in runs
                if r["condition"] == "agent+owner+review"}
    lines += ["", "## Questions asked by the agent, and drafts the owner rejected at review (requirements)", ""]
    lines += [f"- {m} repeat {k}: asked about {', '.join(a or []) or '(none)'}; rejected at review: "
              f"{', '.join(rejected.get((m, k)) or []) or '(none)'}" for (m, k), a in asked.items()]
    synth = [(r["model"], r["synthesis"]) for r in runs if r.get("synthesis")]
    if synth:
        lines += ["", "## Synthesis with the agent's final rules (after owner review; simulated approval; "
                  "50,000 rows, seed 2834727)", "",
                  "| model | rows violating a DUO rule | S_pMSE mean / median / max | derived columns | seconds |",
                  "|---|---:|---|---|---:|"]
        for m, s in synth:
            sp = s.get("spmse") or {}
            lines.append(f"| {m} | {s['violating_rows']} | {sp.get('mean', float('nan')):.2f} / "
                         f"{sp.get('median', float('nan')):.2f} / {sp.get('max', float('nan')):.2f} | "
                         f"{', '.join(s['derived']) or '-'} | {s['seconds']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
