"""C3 with the agent: candidate rules with evidence, phrased and judged by a model, never applied.

    python examples/agent/suggest_with_agent.py            # live (GreenPT), records a cassette
    python examples/agent/suggest_with_agent.py --replay   # offline, from the cassette

The current rule set is DUO's rules (examples/homicide/rules.toml). The deterministic search finds
patterns that hold without exception; the model writes the question for the data owner, judges each
candidate and may add hypotheses. A hypothesis is kept only if the data supports it.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthpop_constraints.agent import (  # noqa: E402
    LLMConfig,
    OpenAICompatibleClient,
    RecordingClient,
    ReplayClient,
    RuleAgent,
    RuleSession,
    suggest,
)

CASSETTE = ROOT / "results" / "agent" / "cassettes" / "suggestions.json"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--model", default="glm-5.3")
    p.add_argument("--challenge", type=Path, default=ROOT.parent / "onegov3-synthpop-py")
    args = p.parse_args()

    orig = pd.read_csv(args.challenge / "data" / "Synthetic_Homicide.csv")
    baseline = pd.read_csv(args.challenge / "output" / "baseline_n50000_seed2834727.csv")
    spec = tomllib.loads((ROOT / "examples" / "homicide" / "rules.toml").read_text("utf-8"))
    s = RuleSession(orig, dataset_name="Synthetic_Homicide.csv", tables=spec["tables"], aliases=spec["aliases"],
                    reference=baseline)
    s.add_requirements([(r["id"], r["description"]) for r in spec["rules"]])
    for r in spec["rules"]:
        s.add_rule(r["id"], r["id"], then=r["then"], when=r.get("if"), target=r.get("target"),
                   description=r["description"], by="DUO rules.toml")
    if args.replay:
        client = ReplayClient(CASSETTE)
    else:
        CASSETTE.unlink(missing_ok=True)
        client = RecordingClient(OpenAICompatibleClient(LLMConfig(model=args.model)), CASSETTE)
    items = suggest(s, RuleAgent(client))

    lines = ["# Suggested rules (C3), reviewed by the agent", "",
             f"Model: {client.describe()}. Candidates come from a deterministic search (no exception in the "
             "original data, unlikely by chance); hypotheses come from the model and are kept only if the data "
             "supports them. `broken by baseline` = rows of DUO's 50,000-row baseline synthetic data that break "
             "it. Nothing here is applied: a person adopts a suggestion and approves it like any rule.", "",
             "| id | origin | assessment | question for the data owner | rule | support | implied by DUO's rules "
             "| broken by baseline | kept |", "|---|---|---|---|---|---:|---|---:|---|"]
    for c in items:
        rule = f"if {c['when']} then {c['then']}" if c.get("when") else c["then"]
        lines.append(f"| {c['id']} | {c['origin']} | {c.get('assessment', '')} | {c['question_for_owner']} | "
                     f"`{rule}` | {c.get('support', '')} | {c.get('implied_by_current_rules', '')} | "
                     f"{c.get('broken_in_reference', '')} | {'yes' if c.get('kept') else 'no: ' + c.get('why', '')} |")
    reasons = [f"- **{c['id']}**: {c['reasoning']}" for c in items if c.get("reasoning")]
    text = "\n".join(lines + ["", "## The model's reasoning", ""] + reasons) + "\n"
    out = ROOT / "results" / "agent" / "suggestions.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
