"""Synthetic data with business rules: a Streamlit front end for synthpop-constraints.

    streamlit run app.py

Data -> rules (written by hand in TOML, or drafted by the AI rule assistant) -> human review and
approval -> synthesis -> results and downloads. The app only calls the engine's and the agent's
Python APIs; see app_helpers.py.
"""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

import app_helpers as h
from synthpop_constraints.agent import Answer, ApprovalError, PrivacyViolation, RuleAgent
from synthpop_constraints.api import SynthesisInputError, available_modes, synthesise

st.set_page_config(page_title="Synthetic data with business rules", page_icon="🧩", layout="wide")
ss = st.session_state
BEFORE_COLOR, AFTER_COLOR = "#257de0", "#f47230"  # validated categorical slots 1 and 2


def reset_rules() -> None:
    for key in ("session", "agent", "results", "turn_note"):
        ss.pop(key, None)


@st.cache_data(show_spinner="Loading the example…")
def load_example(key: str) -> pd.DataFrame:
    return h.EXAMPLES[key].loader()


def reset_agent() -> None:
    ss.pop("agent", None)


def fail(exc: BaseException) -> None:
    st.error(h.safe_error(exc, (ss.get("api_key", ""),)))


# --- sidebar: how rules are written -------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    ss.setdefault("approver", "data owner")
    st.text_input("Your name (recorded with every approval)", key="approver")
    use_ai = st.toggle("Use the AI rule assistant", value=False,
                       help="Off: write rules yourself in TOML. The app works fully without AI.")
    if use_ai:
        provider = st.radio("Model", list(h.PROVIDERS), format_func=h.PROVIDERS.get, key="provider",
                            on_change=reset_agent)
        if provider == "local":
            st.text_input("Server URL", value=os.environ.get("RULE_AGENT_BASE_URL", "http://localhost:11434/v1"),
                          key="base_url", on_change=reset_agent)
        st.text_input("Model name", value=os.environ.get("RULE_AGENT_MODEL", h.DEFAULT_MODEL), key="model",
                      on_change=reset_agent)
        env_key = bool(os.environ.get("GREENPT_API_KEY"))
        st.text_input("API key", type="password", key="api_key", on_change=reset_agent,
                      placeholder="using GREENPT_API_KEY" if env_key else "paste your key",
                      help="Only kept in memory for this browser session. Never stored, logged or exported.")
        share = st.checkbox("Also share frequent category labels (≥10 rows)", value=False, key="share_labels",
                            help="Helps the AI spell values exactly. Rare labels and free text are never shared.")
        st.info("🔒 **Privacy:** the AI only receives column names and types (with the share of empty values)"
                + (", plus category labels that occur in at least 10 rows" if share else "")
                + ", your own rule texts and lookup tables, and counts from the checks (below 10 hidden). "
                "**Never data rows.** Every outgoing request is scanned and blocked if it contains a hidden value.")
    else:
        st.caption("Rules are written by you in TOML and checked by the same deterministic validator.")
    st.divider()
    st.caption("Nothing is used without human approval. Every draft, check, decision and synthesis run is "
               "recorded in a hash-chained audit log, included in the report download.")

st.title("🧩 Synthetic data that follows your business rules")
st.caption("OneGov #3 · Challenge 3 · synthpop-py + synthpop-constraints"
           + (" + AI rule assistant" if use_ai else ""))

# --- 1. data ------------------------------------------------------------------------------------
st.header("1 · Data")
source = st.radio("Source", ["example", "upload"], horizontal=True,
                  format_func={"example": "Use an example", "upload": "Upload a CSV"}.get)
data, data_name, example = None, None, None
try:
    if source == "example":
        key = st.selectbox("Example", list(h.EXAMPLES), format_func=lambda k: h.EXAMPLES[k].label)
        example = h.EXAMPLES[key]
        data, data_name = load_example(key), example.label
    else:
        upload = st.file_uploader("CSV file with a header row", type=["csv"])
        if upload is not None:
            data, data_name = h.read_csv(upload.getvalue()), upload.name
except Exception as exc:  # noqa: BLE001 - shown to the user
    fail(exc)

if data is None:
    st.stop()

identity = (data_name, data.shape, use_ai, ss.get("share_labels", False))
if ss.get("data_identity") != identity:
    reset_rules()
    ss.data_identity = identity
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(data):,}")
c2.metric("Columns", len(data.columns))
c3.metric("Missing cells", f"{data.isna().mean().mean():.0%}")
with st.expander("Preview the data (stays on this machine)"):
    st.dataframe(data.head(20), width="stretch")

# --- 2. rules -----------------------------------------------------------------------------------
st.header("2 · Rules")
by = ss.approver or "data owner"

if not use_ai:
    default_rules = example.rules_file.read_text() if example else h.RULES_TEMPLATE
    st.caption("Write rules as `if <condition> then <requirement>`. Lookup tables and column aliases go in the "
               "same file. Each rule is checked against your data, then waits for your approval.")
    rules_src = st.text_area("Rules (TOML)", value=default_rules, height=320, key=f"rules_toml_{data_name}")
    if st.button("Check rules", type="primary"):
        try:
            ss.session = h.session_from_spec(data, h.parse_rules_text(rules_src), data_name, by)
            ss.pop("results", None)
        except Exception as exc:  # noqa: BLE001
            fail(exc)
else:
    default_reqs = h.requirements_text(example.requirements()) if example else ""
    default_tables = h.tables_text(example.rules_file) if example else ""
    st.caption("Write each rule in plain English, one per line (optionally `id: text`). The assistant drafts "
               "rules in the engine's format, checks them, and asks you when something is unclear.")
    req_src = st.text_area("Business rules in plain English", value=default_reqs, height=220,
                           key=f"reqs_{data_name}")
    with st.expander("Lookup tables and column aliases (optional, TOML; your knowledge, not data)"):
        tables_src = st.text_area("Tables and aliases", value=default_tables, height=200,
                                  key=f"tables_{data_name}", label_visibility="collapsed")
    if st.button("Draft rules with AI", type="primary"):
        try:
            items = h.parse_requirements(req_src)
            if "session" not in ss:
                tables, aliases = h.parse_tables_text(tables_src)
                from synthpop_constraints.agent import RuleSession

                ss.session = RuleSession(data, dataset_name=data_name, tables=tables, aliases=aliases,
                                         policy=h.privacy_policy(ss.get("share_labels", False)))
            if "agent" not in ss:
                client = h.make_client(ss.provider, ss.get("api_key", ""), ss.get("model", ""),
                                       ss.get("base_url", ""))
                ss.agent = RuleAgent(client)
            new = h.add_new_requirements(ss.session, items, by)
            with st.spinner(f"The assistant drafts and checks {len(new) or 'the open'} rules…"):
                turn = ss.agent.draft(ss.session)
            ss.turn_note = (f"Drafted {len(turn.versions)} rule versions, {len(turn.questions)} questions "
                            f"({turn.llm_calls} model calls, {turn.tool_calls} checks).")
            if turn.errors:
                ss.turn_note += " Problems: " + "; ".join(turn.errors[:3])
            ss.pop("results", None)
        except PrivacyViolation as exc:
            st.error(f"Blocked by the privacy guard, nothing was sent: {exc}")
        except Exception as exc:  # noqa: BLE001
            fail(exc)
    if ss.get("session") is not None:
        with st.expander("Exactly what the AI may see about this dataset"):
            st.json(ss.session.card.as_dict())
    if ss.get("turn_note"):
        st.info(ss.turn_note)

session = ss.get("session")
if session is None:
    st.stop()

# --- 3. review ----------------------------------------------------------------------------------
st.header("3 · Review and approve")
summary = {s: sum(session.requirement_status(r) == s for r in session.requirements)
           for s in ("approved", "awaiting_approval", "needs_clarification", "invalid")}
m = st.columns(4)
m[0].metric("Approved", summary["approved"])
m[1].metric("Awaiting approval", summary["awaiting_approval"])
m[2].metric("Questions", summary["needs_clarification"])
m[3].metric("Invalid", summary["invalid"])

quick = h.approvable_without_warnings(session)
if quick and st.button(f"Approve all {len(quick)} valid rules without warnings"):
    for k in quick:
        try:
            session.approve(k, approver=by)
        except ApprovalError as exc:
            st.warning(str(exc))
    st.rerun()


def agent_turn(fn, *args) -> None:
    if ss.get("agent") is None:
        st.error("This needs the AI assistant. Switch it on in the sidebar, or edit the rule yourself.")
        return
    try:
        with st.spinner("The assistant revises the draft…"):
            fn(session, *args)
    except Exception as exc:  # noqa: BLE001
        fail(exc)
        return
    st.rerun()


for req in session.requirements.values():
    status = session.requirement_status(req.id)
    title = f"**{req.id}** · {h.status_label(status)} · {req.text}"
    with st.expander(title if len(title) < 150 else title[:147] + "…", expanded=status != "approved"):
        st.markdown(req.text)

        for q in session.open_questions(req.id):
            st.warning(f"❓ {h.question_topics(q)} **{q.question}**  \n_{q.why_it_matters}_")
            labels = [h.option_label(o) for o in q.options] + ["Other answer (the assistant revises the rule)"]
            pick = st.radio("Your answer", range(len(labels)), format_func=labels.__getitem__, key=f"q_{q.id}")
            text = st.text_input("Your answer in words", key=f"qt_{q.id}") if pick == len(q.options) else None
            if st.button("Answer", key=f"qa_{q.id}"):
                if pick < len(q.options):
                    try:
                        session.answer(Answer(question_id=q.id, option=pick), by=by)  # no model call
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        fail(exc)
                elif text and text.strip():
                    agent_turn(lambda s, a: ss.agent.answer(s, a, by=by), [Answer(question_id=q.id, text=text)])
                else:
                    st.error("Type an answer first.")

        if req.id in session.claims and status == "claimed_not_enforceable":
            st.info(f"The assistant says this is not a row-level rule: {session.claims[req.id].reason}")

        for v in session.current_versions(req.id):
            vstatus = h.version_status(v)
            st.code(h.rule_text(v), language=None)
            st.markdown(f"{h.status_label(vstatus)} · version {v.version} by {v.author}  \n{h.explain(v)}")
            if v.rule is not None and v.rule.assumptions:
                st.caption("Assumptions: " + " · ".join(v.rule.assumptions))
            if vstatus == "approved":
                continue
            a, e, r = st.columns([1, 1, 1])
            with a:
                codes = h.warning_codes(v)
                ack = st.checkbox(f"I accept the warnings ({', '.join(codes)})", key=f"ack_{v.key}_{v.version}") \
                    if codes else True
                if st.button("✅ Approve", key=f"ap_{v.key}_{v.version}", disabled=not v.report.ok or not ack):
                    try:
                        session.approve(v.key, approver=by, acknowledge=codes)
                        st.rerun()
                    except ApprovalError as exc:
                        st.error(str(exc))
            with e, st.popover("✏️ Edit"):
                with st.form(f"edit_{v.key}_{v.version}"):
                    if v.rule is not None:
                        when = st.text_input("if (optional)", value=v.rule.when or "")
                        then = st.text_input("then", value=v.rule.then)
                        target = st.text_input("steers column (optional)", value=v.rule.target or "")
                        desc = st.text_input("description", value=v.rule.description)
                    else:
                        expr = st.text_input("expression", value=v.derivation.expression)
                    if st.form_submit_button("Save as new version"):
                        try:
                            if v.rule is not None:
                                session.add_rule(req.id, v.rule.id, then=then, when=when or None,
                                                 target=target or None, description=desc, by=by)
                            else:
                                session.add_derivation(req.id, v.derivation.column, expr, v.derivation.missing,
                                                       v.derivation.description, by=by)
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            fail(exc)
            with r, st.popover("🚫 Reject"):
                reason = st.text_input("Why? (required, goes into the audit log)", key=f"rr_{v.key}_{v.version}")
                if st.button("Reject", key=f"rj_{v.key}_{v.version}", disabled=not reason.strip()):
                    session.reject(v.key, by=by, reason=reason)
                    st.rerun()
                if use_ai and st.button("Reject and let the assistant revise", key=f"rv_{v.key}_{v.version}",
                                        disabled=not reason.strip()):
                    agent_turn(lambda s, fb: ss.agent.revise(s, fb, by=by), {req.id: reason})

        if status in ("no_draft", "claimed_not_enforceable", "invalid", "awaiting_approval", "needs_clarification"):
            with st.popover("More decisions"):
                if not session.current_versions(req.id):
                    with st.form(f"new_{req.id}"):
                        st.caption("Write the rule yourself")
                        when = st.text_input("if (optional)")
                        then = st.text_input("then")
                        target = st.text_input("steers column (optional)")
                        if st.form_submit_button("Add rule"):
                            try:
                                session.add_rule(req.id, req.id, then=then, when=when or None,
                                                 target=target or None, description=req.text[:80], by=by)
                                st.rerun()
                            except Exception as exc:  # noqa: BLE001
                                fail(exc)
                reason = st.text_input("Reason", key=f"dr_{req.id}")
                d1, d2 = st.columns(2)
                for col, decision, label in ((d1, "not_enforceable", "Not a row-level rule"),
                                             (d2, "rejected", "Drop this requirement")):
                    if col.button(label, key=f"dec_{decision}_{req.id}", disabled=not reason.strip()):
                        session.decide(req.id, decision, by=by, reason=reason)
                        st.rerun()

# --- 4. generate --------------------------------------------------------------------------------
st.header("4 · Generate synthetic data")
try:
    rules = session.ruleset(strict=False)  # approved rules only
except Exception as exc:  # noqa: BLE001
    fail(exc)
    st.stop()
unresolved = session.unresolved()
n_rules = len(rules.constraints) + len(rules.derivations)
if unresolved:
    st.warning(f"{len(unresolved)} requirement(s) are not approved yet and will **not** be enforced: "
               + ", ".join(unresolved))
if not n_rules:
    st.info("No approved rules yet: the result would be plain synthpop-py. Approve rules above first.")

modes = available_modes()
g = st.columns([2, 1, 1, 1])
mode = g[0].selectbox("Mode", list(modes), format_func=lambda k: modes[k].label,
                      help="\n\n".join(f"**{m.label}**: {m.description}" for m in modes.values()))
g[0].caption(modes[mode].description)
n = g[1].number_input("Rows", min_value=100, max_value=200_000, value=5_000, step=1_000)
seed = g[2].number_input("Seed", min_value=0, value=2834727, step=1)
compare = g[3].checkbox("Compare with no rules", value=True, help="Also run synthpop-py defaults (the 'before').")

if st.button(f"Generate {int(n):,} rows with {n_rules} approved rules", type="primary"):
    try:
        with st.spinner("Synthesising…"):
            synthetic, report = synthesise(data, rules, mode=mode, n=int(n), seed=int(seed))
            before = h.baseline(data, rules, int(n), int(seed))[1] if compare else None
        session.audit.record("synthesised", by, mode=mode, rows=int(n), seed=int(seed),
                             rules=report["rules"], rows_with_violation=report["rows_with_violation"],
                             spmse_mean=report["quality"]["mean"])
        rules_toml = session.export_toml(strict=False)
        rules_spec = session.export_spec(strict=False)
        settings = {"dataset": data_name, "original_rows": len(data), "columns": list(map(str, data.columns)),
                    "mode": mode, "rows": int(n), "seed": int(seed), "approver": by,
                    "assistant": (f"{h.PROVIDERS[ss.provider]} · {ss.agent.client.describe()}"
                                  if use_ai and ss.get("agent") else "off (rules written by hand)"),
                    "privacy": "names and types" + (" + frequent labels" if ss.get("share_labels") else "")
                    if use_ai else "no AI"}
        full = h.build_report(session, report, before, settings, rules_spec)
        ss.results = {"synthetic": synthetic, "report": report, "before": before, "rules_toml": rules_toml,
                      "full": full}
    except SynthesisInputError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001
        fail(exc)

# --- 5. results ---------------------------------------------------------------------------------
res = ss.get("results")
if not res:
    st.stop()
st.header("5 · Results")
report, before = res["report"], res["before"]
k = st.columns(4)
k[0].metric("Rows with a rule violation", f"{report['rows_with_violation']:,}",
            delta=(f"{report['rows_with_violation'] - before['rows_with_violation']:,} vs no rules"
                   if before else None), delta_color="inverse")
k[1].metric("S_pMSE mean (lower is better)", report["quality"]["mean"],
            delta=round(report["quality"]["mean"] - before["quality"]["mean"], 2) if before else None,
            delta_color="inverse")
k[2].metric("S_pMSE max", report["quality"]["max"])
k[3].metric("Time", f"{report['seconds']} s", help=f"Mode: {report['mode_label']}, seed {report['seed']}")

table = h.comparison_table(report, before)
if not table.empty:
    series = [c for c in ("before (no rules)", "after (with rules)") if c in table]
    long = table.melt(id_vars=["rule", "description"], value_vars=series, var_name="data",
                      value_name="violating rows")
    base = alt.Chart(long).encode(
        y=alt.Y("rule:N", sort=list(table["rule"]), title=None),
        yOffset=alt.YOffset("data:N", sort=series),
        x=alt.X("violating rows:Q", title="Rows that break the rule (log scale)",
                scale=alt.Scale(type="symlog"),
                axis=alt.Axis(format=",d", values=[0, 1, 10, 100, 1_000, 10_000, 100_000])),
        tooltip=["rule", "description", "data", alt.Tooltip("violating rows:Q", format=",")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("data:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=series, range=[BEFORE_COLOR, AFTER_COLOR][-len(series):])))
    labels = base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("violating rows:Q", format=","))
    st.altair_chart((bars + labels).properties(height=max(160, 52 * len(table)),
                                               title="Rule violations in the synthetic data"), width="stretch")
    st.dataframe(table, hide_index=True, width="stretch")
if before:
    stats = ("mean", "median", "max")
    q = pd.DataFrame([{"data": "before (no rules)", **{k_: before["quality"][k_] for k_ in stats}},
                      {"data": "after (with rules)", **{k_: report["quality"][k_] for k_ in stats}}])
    st.caption("Quality: pairwise S_pMSE between original and synthetic data (lower is better)")
    st.dataframe(q, hide_index=True)
privacy = report.get("privacy")
if privacy:
    st.subheader("Privacy signals")
    prior = (before or {}).get("privacy")
    c = st.columns(4)
    c[0].metric("Exact copies of a real record", f"{privacy['exact_copies']:,}",
                delta=f"{privacy['exact_copies'] - prior['exact_copies']:,} vs no rules" if prior else None,
                delta_color="inverse",
                help=f"{privacy.get('exact_copies_removed', 0):,} copies were generated and replaced by new rows.")
    c[1].metric("Near-copies (one column differs)", f"{privacy['near_copy_percentage']}%",
                delta=(f"{round(privacy['near_copy_percentage'] - prior['near_copy_percentage'], 3)} pt vs no rules"
                       if prior else None), delta_color="inverse",
                help=f"{privacy['near_copies']:,} of {privacy['measured_rows']:,} measured rows.")
    c[2].metric("Closest-record distance, 5th pct", privacy["dcr_p05"],
                delta=round(privacy["dcr_p05"] - prior["dcr_p05"], 4) if prior else None,
                help="Gower distance to the closest real record; higher is further away.")
    c[3].metric("Closest-record distance, median", privacy["dcr_median"],
                delta=round(privacy["dcr_median"] - prior["dcr_median"], 4) if prior else None)
    st.dataframe(h.privacy_table(report, before), hide_index=True, width="stretch")
    st.caption(h.PRIVACY_NOTE)
if report["warnings"]:
    with st.expander(f"{len(report['warnings'])} warning(s) during synthesis"):
        st.write(report["warnings"])
with st.expander("How the rules were enforced"):
    st.dataframe(pd.DataFrame(report["details"].get("enforcement", [])), hide_index=True)
    st.json({k_: v for k_, v in report["details"].items() if k_ != "enforcement"}, expanded=False)
with st.expander("Preview the synthetic data"):
    st.dataframe(res["synthetic"].head(50), width="stretch")

st.subheader("Downloads")
d = st.columns(4)
stem = f"synthetic_{report['mode']}_n{report['rows']}_seed{report['seed']}"
d[0].download_button("Synthetic data (CSV)", res["synthetic"].to_csv(index=False), f"{stem}.csv", "text/csv")
d[1].download_button("Approved rules (TOML)", res["rules_toml"], "approved_rules.toml", "application/toml")
d[2].download_button("Report + audit log (JSON)", h.to_json(res["full"]), f"{stem}_report.json", "application/json")
d[3].download_button("Report (Markdown)", h.report_markdown(res["full"]), f"{stem}_report.md", "text/markdown")
st.caption(f"Audit log: {len(res['full']['audit_log']['events'])} events, "
           f"hash chain {'intact ✅' if res['full']['audit_log']['chain_valid'] else 'BROKEN ❌'}.")
