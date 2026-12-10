# Rule agent: from plain-language business rules to approved, enforced rules

Orda's optional AI assistant, built on the `synthpop-constraints` Python package. A data scientist writes business rules in
words; the agent drafts them in the engine's rule format, checks them with deterministic tools, asks
the data owner where the text is ambiguous, and suggests missing rules with evidence. A person
approves every rule. The engine then enforces the approved rules during synthesis, inside synthpop-py.

**The model never sees a data row, never decides whether a record is valid, and never produces a data
value.** It writes text (rule drafts, questions, explanations). Everything else is deterministic.

## Why an agent, and what it measurably adds

The hard part of business rules is not syntax, it is meaning. DUO's ten rules look simple, but DUO
had to publish clarifications for them: is the age difference signed? does a known city with an
unknown country break rule 1? does rule 6.2 apply to unsolved cases? A rule written without those
answers looks right, passes the original data, and still flags different rows than DUO intended.

We measured this on DUO's own rules (`examples/agent/benchmark.py`, results in
[results/agent/benchmark.md](../results/agent/benchmark.md)). Input: the rule texts exactly as in the
challenge brief. Ground truth: DUO's `rulecheck`. A requirement counts as correct only if the draft
flags *exactly* the same rows as rulecheck on the original data, DUO's 50,000-row baseline synthetic
data and held-out scrambled data. See the README section "AI rule assistant" for the numbers; they
come from **one model (glm-5.3) and one repeat**, so they are a worked example, not a statistical result.

What that run shows (with the agent always asking about empty values; see the README for the run before):

* **The model is a good translator when the meaning is fully specified.** Given DUO's clarifications
  up front, one call gets all 11 rules right. Writing the expression is not the bottleneck.
* **The brief alone is ambiguous, and a one-shot LLM silently picks an interpretation** (7/11). Its
  rules pass the original data, so nothing looks wrong.
* **Asking about empty values every time closes the gap.** The agent asked 10 questions (one per
  requirement whose rules use a column that can be empty); with the owner's answers all 11 rules matched
  rulecheck. The price is the owner's time.
* **Open questions block approval.** One follow-up question (6.3) stayed open; the approval gate keeps
  that rule out until it is answered.

## Architecture

```
 plain-language requirements ──┐                         ┌──── data stays here ─────────────────────┐
 lookup tables (user knowledge)│                         │ original data, optional reference data   │
                               ▼                         │                                          │
 ┌──────────── RuleAgent (one tool-calling model, controlled loop) ───────────┐  Validator           │
 │ draft ─► validate_rule / validate_derivation / describe_column ◄──────────┼─ compile, columns,    │
 │   ▲               (aggregates only, small counts suppressed)              │  labels, original,    │
 │   └──── errors / review findings ◄── submit_rules ──────────────────────┼─ stress data, order,  │
 │                                       (re-validated in Python)            │  empty values,overlap │
 └───────────────┬────────────────────────────────────────────────────────────┘                      │
                 │ draft versions, questions (with rule variants), claims    └──────────────────────────┘
                 ▼
 RuleSession ── answers (option = no model call) ── approval (person, hash-bound, warnings acked)
     │                                                                  │
     └── audit log (hash chain: every prompt, response, tool call, decision)
                 ▼
 export TOML/JSON (approved only; strict = every requirement resolved) ─► constrained_synthesiser ─► synthpop-py
```

| Module (`src/synthpop_constraints/agent/`) | Role |
|---|---|
| `privacy.py` | `DatasetCard` (what a model may know), small-cell suppression, `OutboundGuard` (blocks requests containing undisclosed values) |
| `validation.py` | Deterministic checks of a draft, stress data, semantic diff between versions, empty-value handling, overlaps |
| `agent.py` | The controlled loop: tools, submission checks, one review round, answers, evidence-gated suggestions |
| `session.py` | Requirements, versioned drafts, questions, approval gate, decisions, strict export, TOML writer |
| `llm.py` | `ChatClient` protocol; OpenAI-compatible client (GreenPT default, or local), record/replay, scripted fake |
| `audit.py` | Append-only, hash-chained audit log |
| `prompts.py` | All prompts, versioned (`PROMPT_VERSION`) and recorded with every call |
| `api.py` | FastAPI app for a frontend |

### Why this shape (and not a framework)

* **One model, one loop, four tools.** The task is a single, bounded conversation per turn. A
  multi-agent framework would add dependencies and nondeterminism and remove control. The loop is
  ~100 lines of Python, with a step budget and a tool-call budget.
* **Tools are read-only and return aggregates.** The model can check a draft but cannot change state.
  Only `submit_rules` proposes changes, and Python validates the whole submission again before it
  becomes a *draft version*, never an active rule.
* **Guardrails in code, not in the prompt.** Every requirement must be covered. Every requirement
  whose rules use a column that can be empty must come with a question about empty values (topic
  `empty_values`), unless one was answered already (`RuleAgent(always_ask_empty=True)`, the default). A rule the original data
  contradicts, or a derivation that does not reproduce its column, is only accepted together with a
  question for the data owner. A requirement cannot be both "not enforceable" and implemented. The first
  error-free submission gets one review round with deterministic ambiguity findings.
* **Pydantic for structure** (tool arguments, structured output for suggestions); **the engine's own
  expression language** for meaning: a whitelist over Python's `ast`, so a drafted rule can never run code.
* **Dependencies**: `openai` (the SDK, for any OpenAI-compatible server) and `pydantic`; `fastapi` only for
  the HTTP layer. The core engine does not depend on any of them.

### Why the agent asks: deterministic ambiguity detection

* **Empty values.** For every column of a draft that can be empty, the validator measures on stress data
  whether an empty value can lead to a violation, and reports `never flagged` / `can be flagged`. Most of
  DUO's clarifications are exactly this.
* **Overlap.** Two rules of different requirements that flag the same stress rows (e.g. 6.1 "unsolved ⇒
  no evidence" and 6.2 "bullets ⇒ firearm") raise a scope question: does 6.2 also apply to unsolved cases?
* **Contradiction with the data.** `violated_in_original` usually means a sign, a bound or empty values
  are wrong (the signed age difference is the classic). The model must fix the draft or ask.
* **A rule that would fill in empty values.** If every original row that breaks a rule has an empty value in
  the column the rule steers, the rule reads "empty" as a violation, and enforcing it would leave no empty
  value in that column. This is an error (`fills_empty_values`), not a warning: it cannot be acknowledged
  away, for a model draft, an answer option or a hand-written rule. On DUO's data, rule 3.1 without
  `notna(date_previous)` takes the mean S_pMSE of `max_fidelity` from 12.37 to 670.94 with 0 violations
  either way (README, "Empty values"). The fix is to add `notna(<column>)` to the condition.
* **Stress data** is the original with each column permuted independently: same values, no relations. A
  correct rule must be able to fire there; it also separates interpretations that the original data
  cannot tell apart, because the original follows every rule.

### Questions with rule variants

A question carries 2-4 options, each a complete rule variant (validated when the question is
submitted). Choosing an option applies that variant **without any model call**: auditable and
reproducible. A free-text answer goes back to the model, which revises only the affected requirements.

### Review in the Streamlit application

Choose **Use the AI assistant** in the Rules step. The provider key is requested immediately; the public demo supports GreenPT only. The local app exposes provider and model settings. The assistant drafts from one requirement per line; changing that text and drafting again starts a fresh review rather than retaining removed requirements.

The review screen offers one-click Reject (recorded with the default reason "Rejected in review"), Reconsider, and a separate assistant revision control. Duplicate and no-restriction claims have distinct labels; they are not automatically treated as approved enforceable rules. Every requirement must have a decision before generation. Only approved rules are included in synthesis and evaluation; the resulting coverage is displayed and exported.

### Rejection with a reason

At review, a person can reject the drafts of a requirement and say why (`agent.revise(session,
{"6.4": "only for solved cases"})`). The rejected version stays in the history with its reason; the
agent drafts a new version, which goes through validation and approval again.

### Approval and "never weaken silently"

* Approval re-validates the version, refuses errors and open questions, and requires every warning to be
  acknowledged by its code (e.g. `violated_in_original`, `never_fires`, `literal_not_disclosed`).
* An approval is bound to the SHA-256 of the exact version. Any edit creates a new, unapproved version.
* Every new version gets a semantic diff against the previous one on original + stress (+ reference) data:
  rows it no longer flags (`relaxed`) and newly flags (`tightened`). A model revision that flags fewer
  rows than a version a person wrote, chose or approved is marked `weakens_previous` and must be
  acknowledged.
* A strict export refuses while any requirement is unresolved. A requirement is resolved only by approved
  rules, or by a person who rejects it or confirms it is not enforceable, **with a reason**.

### Suggestions (bonus C3) with evidence, never applied

`suggest()` runs the engine's deterministic search for patterns that hold without exception and are
unlikely by chance, adds whether the current rules already imply each one, and how often unconstrained
synthesis breaks it. The model phrases each candidate as a question for the data owner, judges it
(business rule, data artefact, redundant) and may propose hypotheses from domain knowledge. A hypothesis
is kept only if the data supports it (no violation in the original, enough rows). A person can adopt a
suggestion; it then goes through approval like any rule.

## Privacy, security and autonomy

| Concern | Measure |
|---|---|
| Rows to an external model | Never. The model gets a `DatasetCard`: column names, types, missing share, labels that occur ≥ `min_cell` (10) times. Numeric values and free-text values are not disclosed. |
| Small counts | Counts from tools pass `suppress()`: 1..9 become `"<10"`. People see exact counts. |
| Probing for rare values | A label check gives the *same* message whether a value is rare or absent; the exact finding goes to people only. Tool calls per turn are budgeted (`max_tool_calls`). |
| Defence in depth | `OutboundGuard` scans every outgoing request for values of the data that are not disclosed (rare labels, free text; with label sharing off, every label) and blocks it. Text the user wrote and lookup tables are allowed. Two things are not a disclosure and are scoped to where they occur: text that ships with the app (prompts, tool schemas; marked `Fixed` in the code, by origin and never by content) is not scanned, and a hidden label that is a word of a column name may be sent as part of that name. Tool results and validation messages are produced from the data: an undisclosed value in them is replaced by `[redacted]` before the result is logged or sent, and the number of replacements is recorded in the audit log. Every string of a request is scanned on every turn, also inside JSON. |
| Code execution | Rules are expressions in a whitelisted language; nothing the model writes is executed as code. |
| API keys | Read from the environment at call time; never stored, logged, recorded or returned by `/health`. |
| Auditability | Hash-chained log of every prompt (new messages + hash of the full conversation), response, tool call and result, review, version (with its validation report), question, answer, approval, rejection and export. `verify_chain` detects tampering. |
| Reproducibility | Pinned model, temperature 0, fixed seed, versioned prompts. Cassettes record every exchange; `ReplayClient` replays them offline and fails if any request differs. The exported TOML carries the data fingerprint and the approvals. |
| Digital autonomy | The model is replaceable: any OpenAI-compatible endpoint (GreenPT in the EU, or Ollama/vLLM/llama.cpp on-premise) via `RULE_AGENT_BASE_URL` / `RULE_AGENT_MODEL`. Without any model, the session still offers manual rules, validation, approval, audit and export. The rule file is plain TOML for the open-source engine. |

GreenPT: prompts are processed in the EU (default endpoint), payloads are not stored according to its
privacy policy. With synthetic or real data, the agent sends the same thing: the card and rule text.

## Integration

### Python

```python
import pandas as pd
from synthpop_constraints import constrained_synthesiser
from synthpop_constraints.agent import Answer, LLMConfig, OpenAICompatibleClient, RuleAgent, RuleSession

session = RuleSession(df, tables={"cities_in_country": {...}}, reference=baseline_synthetic)  # data stays local
session.add_requirements([("1", "The birth city lies in the birth country."),
                          ("2", "The age difference follows from both ages.")])
agent = RuleAgent(OpenAICompatibleClient(LLMConfig(model="glm-5.3")))   # or LLMConfig.from_env()
turn = agent.draft(session)                       # draft versions + questions, all validated
for q in session.open_questions():
    ...                                           # show q.question and q.options to the data owner
agent.answer(session, [Answer(question_id="q1", option=0)], by="data owner")   # option: no model call
agent.revise(session, {"2": "an empty difference is fine"}, by="data owner")  # reject with a reason
session.approve("1", approver="data owner", acknowledge=[])                  # a person decides
session.decide("6.5", "not_enforceable", by="data owner", reason="allows everything")
open("rules.toml", "w").write(session.export_toml())                         # strict: all resolved
synth = constrained_synthesiser(session.ruleset(), df, random_seed=2834727)
```

Without a model: `session.add_rule(...)`, `session.add_derivation(...)`, then approve and export.

### HTTP (FastAPI)

```bash
pip install -e ".[api]"
export GREENPT_API_KEY=...            # or RULE_AGENT_BASE_URL=http://localhost:11434/v1 for a local model
export RULE_AGENT_MODEL=glm-5.3
python -m synthpop_constraints.agent.api --dataset homicide=../onegov3-synthpop-py/data/Synthetic_Homicide.csv \
    --tables examples/homicide/rules.toml --audit-dir audit/
```

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | model provider, host, model (never the key); datasets |
| GET | `/datasets/{name}/card` | | exactly what a model may see |
| POST | `/sessions` | `{dataset, requirements?: [{id, text}]}` | session summary |
| GET | `/sessions/{sid}` | | requirements with status, current rules with reports, questions |
| POST | `/sessions/{sid}/requirements` | `{requirements}` | summary |
| POST | `/sessions/{sid}/draft` | `{requirements?: [ids]}` | turn stats + summary |
| POST | `/sessions/{sid}/answers` | `{answers: [{question_id, option?, text?}], by}` | turn + summary |
| POST | `/sessions/{sid}/revise` | `{feedback: {requirement: reason}, by}` | rejects the drafts with that reason; the agent revises them |
| PUT | `/sessions/{sid}/rules/{key}` | `{requirement, when?, then, target?, by}` | the new version (manual edit) |
| POST | `/sessions/{sid}/rules/{key}/approve` | `{approver, acknowledge: [codes], note?}` | approval (409 with reasons if refused) |
| POST | `/sessions/{sid}/rules/{key}/reject` | `{by, reason}` | summary |
| POST | `/sessions/{sid}/requirements/{rid}/decision` | `{decision: rejected \| not_enforceable, by, reason}` | decision |
| POST | `/sessions/{sid}/suggestions` | | candidates with evidence |
| POST | `/sessions/{sid}/suggestions/{cid}/adopt` | `{by, target?}` | new draft version |
| GET | `/sessions/{sid}/export?format=toml\|json&strict=true` | | rule file (409 if unresolved) |
| GET | `/sessions/{sid}/audit` | | events + `chain_valid` |

Status codes: 404 unknown session/rule, 409 approval/export refused (message says why), 403 blocked by
the privacy guard, 422 invalid input, 503 no model configured.

Session statuses per requirement: `no_draft`, `needs_clarification`, `invalid`, `awaiting_approval`,
`approved`, `claimed_not_enforceable`, `rejected`, `not_enforceable`.

## Offline testing

* `pytest tests/test_agent.py`: the whole workflow with a scripted model (self-correction, review round,
  coverage, contradiction guardrail, option answers without model calls, weakening detection, approval
  gate, strict export round trip, audit tampering, strict replay, suggestions with evidence, HTTP API,
  and a canary value that must never reach the model).
* `python examples/agent/benchmark.py --replay` and `python examples/agent/demo.py` replay recorded GreenPT
  sessions from `results/agent/cassettes/` without network or key.

## AI-assisted statistical optimisation: considered, not built

The engine's tunable choices (which column a rule steers, column order, rule features, attempts) form a
small, discrete space with a cheap, deterministic objective (rule violations and S_pMSE over seeds). The
README already measures them over 5 seeds. A search over that space is reproducible and cheaper than a
model; a model would add nondeterminism without new information. Where a model helps is *meaning*, not
tuning, so that is where we used it.

## Limitations

* The benchmark covers one dataset and DUO's ten rules; the simulated data owner only knows DUO's
  documented clarifications. Results vary between models and runs (we report every repeat).
* The model can still choose an interpretation without asking; the review round makes this less likely,
  and the approver sees every assumption, but a person must read them.
* Stress data (independent permutations) can only reveal differences between interpretations on values
  that occur in the data. Bounds that no value reaches (e.g. sentences above 10 years) cannot be told
  apart; such rules get a `never_fires` warning for the approver.
* With label sharing off, the model does not know the labels. If it writes a label that happens to be a
  hidden value of the data and that the user did not write themselves, its own message contains that
  value and the next request is blocked. Name the labels in the requirement text, or turn sharing on.
* A hidden label that is a word of a column name may be sent as part of that complete name only. A
  separate occurrence of the label in the same text is blocked (requests) or redacted (tool results).
* Small-cell suppression and the outbound guard reduce disclosure risk but are not a formal privacy
  guarantee; the guard matches literal strings (not paraphrases), and numeric values are protected by not
  being disclosed at all. Counts of large groups are disclosed by design.
* Sessions in the HTTP API are kept in memory; persistence and authentication belong to the host
  application.
* The model's questions can be redundant (asking what the text states); this costs the data owner time,
  not correctness. The benchmark reports how many questions were asked.
