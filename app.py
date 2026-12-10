"""Synthetic data with business rules: a Streamlit front end for synthpop-constraints.

    streamlit run app.py

A guided flow: welcome -> data -> rules (first a choice: your own rules with a simple form or TOML, or plain
English with the AI rule assistant) -> check and approve -> generate -> results. The app only calls the engine's and the
agent's Python APIs; see app_helpers.py. Nothing is used without a person's approval.
"""

from __future__ import annotations

import html
import os
import threading

import altair as alt
import pandas as pd
import streamlit as st

import app_helpers as h
from synthpop_constraints.agent import Answer, ApprovalError, PrivacyViolation, RuleAgent, RuleSession
from synthpop_constraints.api import SynthesisInputError, available_modes, synthesise

st.set_page_config(page_title="Orda · Synthetic data with business rules", layout="centered",
                   initial_sidebar_state="collapsed")
ss = st.session_state

ACCENT = "#BF5313"  # the single accent colour; also theme.primaryColor in .streamlit/config.toml
BEFORE_COLOR = "#8C959F"  # in the chart "before" is context (grey) and "after" is the result (accent)
STEPS = ("Data", "Rules", "Check and approve", "Generate", "Results")
# Approvals in the audit log are recorded under a role. The first name typed on the welcome page is only
# used for on-screen greetings: it is never logged, saved, exported or sent to the AI.
BY = "data owner"

# Streamlit forgets a widget's value when its page is not shown; re-assigning keeps it for this session.
PERSIST = ("method", "provider", "base_url", "model", *h.KEY_FIELDS.values(), "share_labels", "rules_toml", "reqs",
           "tables", "mode", "rows", "seed", "compare")
for _key in PERSIST:
    if _key in ss:
        ss[_key] = ss[_key]
for _key, _value in {"step": 0, "method": None, "provider": "greenpt", "share_labels": False,
                     "base_url": os.environ.get("RULE_AGENT_BASE_URL", "http://localhost:11434/v1"),
                     "model": os.environ.get("RULE_AGENT_MODEL", h.DEFAULT_MODEL),
                     **dict.fromkeys(h.KEY_FIELDS.values(), ""),
                     "mode": "fast", "rows": 5_000, "seed": 2834727, "compare": True}.items():
    ss.setdefault(_key, _value)

st.html(f"""<style>
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"],
[data-testid="stSidebarCollapsedControl"] {{display: none !important;}}
[data-testid="stMainBlockContainer"] {{max-width: 980px; padding-top: 2.5rem; padding-bottom: 6rem;}}
@keyframes page-in {{from {{opacity: 0; transform: translateY(6px);}} to {{opacity: 1; transform: none;}}}}
[class*="st-key-page-"] {{animation: page-in .35s ease-out both;}}
.st-key-scroll-top {{display: none;}}
/* a choice that was made stays visible: "Selected" example and "Accepted" rules are filled orange buttons */
[class*="st-key-accepted_"] button, [class*="st-key-ex_"] button:disabled {{
    background: {ACCENT} !important; border-color: {ACCENT} !important; color: #FFFFFF !important;
    opacity: 1 !important; cursor: default !important;}}
[class*="st-key-accepted_"] button *, [class*="st-key-ex_"] button:disabled * {{color: #FFFFFF !important;}}
@media (prefers-reduced-motion: reduce) {{[class*="st-key-page-"] {{animation: none;}}}}
.steps {{display: flex; gap: .75rem; list-style: none; padding: 0 !important; margin: 0 0 2.25rem 0 !important;}}
.steps li {{flex: 1; display: flex; align-items: center; gap: .5rem; padding-top: .7rem; font-size: .9rem;
           margin: 0 !important; color: #8A8F98; border-top: 3px solid #ECE7E2;
           transition: border-color .3s, color .3s;}}
.steps .n {{display: inline-flex; flex: none; width: 1.65rem; height: 1.65rem; border-radius: 50%;
           align-items: center; justify-content: center; font-weight: 600; font-size: .8rem;
           border: 1.5px solid #D5CFC9;}}
.steps li.done {{color: #1F2933; border-top-color: {ACCENT};}}
.steps li.done .n {{background: #FBEDE5; border-color: {ACCENT}; color: {ACCENT};}}
.steps li.current {{color: #1F2933; font-weight: 600; border-top-color: {ACCENT};}}
.steps li.current .n {{background: {ACCENT}; border-color: {ACCENT}; color: #fff;}}
@media (max-width: 640px) {{.steps .label {{display: none;}} .steps li.current .label {{display: inline;}}}}
.badge {{display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
        white-space: nowrap;}}
.badge.good {{background: #E7F4EC; color: #1B6B3F;}}
.badge.pending {{background: #FBEDE5; color: #8F3E0E;}}
.badge.question {{background: #FFF3D6; color: #6E4A00;}}
.badge.bad {{background: #FDECEA; color: #A1261B;}}
.badge.neutral {{background: #F1F2F4; color: #4B5563;}}
.eyebrow {{text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; font-weight: 700; color: {ACCENT};
          margin: 0;}}
.lead {{font-size: 1.15rem; line-height: 1.65; color: #4B5563; margin: .25rem 0 1.5rem 0;}}
.rule-list {{list-style: none; padding: 0 !important; margin: 0 !important;}}
.rule-list li {{padding: .55rem 0; margin: 0 !important; border-bottom: 1px solid #F0EBE6;}}
.rule-list code {{font-size: .85rem;}}
</style>""")


# --- small building blocks ----------------------------------------------------------------------

def go(step: int) -> None:
    ss.step = step


def scroll_to_top() -> None:
    """Open a step at its top. Streamlit keeps the scroll position on a rerun, and the buttons that change the
    step sit at the bottom of a page, so without this the next step would open at its bottom."""
    ss.scroll_count = ss.get("scroll_count", 0) + 1  # a new script body each time, so the browser runs it again
    with st.container(key="scroll-top"):
        st.html(f"""<script data-n="{ss.scroll_count}">
(() => {{
  const top = () => {{
    for (const sel of ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main']) {{
      const el = document.querySelector(sel);
      if (el) el.scrollTo({{top: 0, left: 0, behavior: "instant"}});
    }}
    window.scrollTo(0, 0);
  }};
  top();
  [50, 200, 500].forEach(ms => setTimeout(top, ms));  // again once the rest of the page has rendered
}})();
</script>""", unsafe_allow_javascript=True)


def reset_rules() -> None:
    for key in ("session", "agent", "results", "turn_note"):
        ss.pop(key, None)


def reset_agent() -> None:
    ss.pop("agent", None)


def server_changed() -> None:
    """A key typed for one server is never sent to another: a new URL starts without a typed key."""
    ss[h.KEY_FIELDS["local"]] = ""
    reset_agent()


def typed_keys() -> tuple[str, ...]:
    return tuple(ss.get(field, "") for field in h.KEY_FIELDS.values())


def fail(exc: BaseException, prefix: str = "") -> None:
    msg = h.safe_error(exc, typed_keys())
    st.error(prefix + msg if prefix else msg[:1].upper() + msg[1:])


def note(text: str) -> None:
    """A neutral, bordered note: the page keeps one accent colour (Streamlit's info box is blue)."""
    with st.container(border=True):
        st.markdown(text)


def badge(status: str, label: str | None = None) -> str:
    return f'<span class="badge {h.status_tone(status)}">{html.escape(label or h.status_label(status))}</span>'


def step_indicator(current: int) -> None:
    items = []
    for i, label in enumerate(STEPS, 1):
        state = "done" if i < current else "current" if i == current else ""
        aria = ' aria-current="step"' if i == current else ""
        items.append(f'<li class="{state}"{aria}><span class="n">{i}</span><span class="label">{label}</span></li>')
    st.html(f'<ol class="steps" aria-label="Progress">{"".join(items)}</ol>')


def nav(back: int | None = None, forward: int | None = None, label: str = "Continue", disabled: bool = False):
    """Back on the left, the main action on the right; returns the right column for a page's own action."""
    st.write("")
    left, _, right = st.columns([1, 1.6, 1.7])
    if back is not None:
        left.button("Back", key=f"back_{ss.step}", on_click=go, args=(back,), width="stretch")
    if forward is not None:
        right.button(label, key=f"next_{ss.step}", type="primary", on_click=go, args=(forward,),
                     disabled=disabled, width="stretch")
    return right


@st.cache_resource
def heavy_job_lock() -> threading.Lock:
    """One lock for the whole server (shared by all sessions)."""
    return threading.Lock()


@st.cache_data(show_spinner="Loading the example...")
def load_example(key: str) -> pd.DataFrame:
    return h.EXAMPLES[key].loader()


def select_data(data: pd.DataFrame, name: str, example_key: str | None) -> None:
    """Use this dataset; start the rule texts from the example's rules, or from a short template."""
    ss.data, ss.data_name, ss.example_key = data, name, example_key
    ss.data_check = h.check_columns(data)   # warnings only: the data is used as it is
    reset_rules()
    example = h.EXAMPLES.get(example_key) if example_key else None
    ss.rules_toml = (h.rules_template(data, example=False) + "\n" + example.rules_file.read_text()) if example \
        else h.rules_template(data)
    ss.reqs = h.requirements_text(example.requirements()) if example else ""
    ss.tables = h.tables_text(example.rules_file) if example else ""
    for key in [k for k in ss if str(k).startswith("b_")]:  # the rule form refers to the old columns
        del ss[key]


NO_AI_NOTE = ("**No AI handles your data.** The synthetic data is generated by statistical models (synthpop-py) and "
              "fixed rule checks, never by an AI model. The optional AI assistant only helps to write the rules: it "
              "sees column names and your rule texts, never data rows, and no rule is used until you approve it.")


def privacy_note() -> str:
    labels = ", plus category labels that occur in at least 10 rows" if ss.share_labels else ""
    return ("**Privacy.** The assistant only receives column names and types (with the share of empty values)"
            f"{labels}, your own rule texts and lookup tables, and counts from the checks (counts below 10 are "
            "hidden). **It never receives data rows.** Every request is scanned and blocked if it contains a "
            "value it should not.")


# --- welcome ------------------------------------------------------------------------------------

def page_welcome() -> None:
    st.write("")
    st.html('<p class="eyebrow">OneGov #3 · Challenge 3</p>')
    st.title("Orda: synthetic data that follows your business rules")
    st.html('<p class="lead">Make a realistic, synthetic copy of a sensitive dataset, one that also respects the '
            "rules your data has to follow. You stay in control: no rule is used until you approve it.</p>")
    for col, (title, text) in zip(st.columns(3), [
        ("Choose your data", "Upload a CSV file or try one of our examples."),
        ("Describe your rules", "With a simple form, or in plain English with the AI assistant."),
        ("Approve and generate", "Check every rule, then download your synthetic data and a report."),
    ], strict=True):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(text)
    st.write("")
    with st.form("welcome", border=False):
        st.text_input("What is your first name?", key="name_input", max_chars=40, placeholder="Your first name")
        started = st.form_submit_button("Get started", type="primary")
    st.caption("Your name is only used to greet you in this browser tab. It is never saved, logged or sent to "
               "the AI.")
    if started:
        name = h.clean_name(ss.get("name_input", ""))
        if not name:
            st.error("Please enter your first name to continue.")
        else:
            ss.name, ss.step = name, 1
            st.rerun()


# --- 1. data ------------------------------------------------------------------------------------

def data_check_box() -> None:
    """Format warnings about the columns. They never block anything and the data is not changed."""
    problems = ss.get("data_check") or []
    with st.container(border=True):
        st.markdown("**Data check**")
        if not problems:
            st.caption("No format problems found.")
            return
        st.caption(f"{len(problems)} of {len(ss.data.columns)} columns have a format that can make the synthetic "
                   "data slow, wrong or risky. You can continue: nothing is changed or removed.")
        table = pd.DataFrame(problems)
        table["problem"] = table["problem"] + ". " + table["why"]
        st.dataframe(table[["column", "problem", "suggestion"]], hide_index=True, width="stretch")


def page_data() -> None:
    st.header(f"Hi {ss.name}, which data would you like to use?")
    if h.DEMO:   # the public demo only works with the synthetic examples: no one's real data reaches it
        st.caption("This public demo runs on a shared server and only uses the synthetic example data. "
                   "To use your own data, run the app on your own computer (see the README).")
        upload = None
    else:
        st.caption("Your data stays on this computer. It is never sent to the AI.")
        upload = st.file_uploader("Upload your CSV file", type=["csv"],
                                  help="A CSV file with a header row and at least 10 rows.")
    if upload is not None and ss.get("upload_id") != upload.file_id:
        try:
            select_data(h.read_csv(upload.getvalue()), upload.name, None)
            ss.upload_id = upload.file_id
        except Exception as exc:  # noqa: BLE001 - shown to the user
            fail(exc, "This file can't be used: ")

    st.markdown("**Choose an example**" if h.DEMO else "**Or use an example**")
    for col, (key, example) in zip(st.columns(len(h.EXAMPLES)), h.EXAMPLES.items(), strict=True):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{example.title}**")
            st.caption(example.blurb)
            chosen = ss.get("data") is not None and ss.get("example_key") == key
            if st.button("Selected ✓" if chosen else "Use this example", key=f"ex_{key}", width="stretch",
                         type="primary" if chosen else "secondary", disabled=chosen):
                try:
                    select_data(load_example(key), example.label, key)
                except Exception as exc:  # noqa: BLE001
                    fail(exc)
                else:
                    st.rerun()  # show this example as selected at once

    data = ss.get("data")
    if data is not None:
        st.write("")
        with st.container(border=True):
            st.markdown(f"**Selected:** {ss.data_name}")
            m = st.columns(3)
            m[0].metric("Rows", f"{len(data):,}")
            m[1].metric("Columns", len(data.columns))
            m[2].metric("Empty cells", f"{data.isna().mean().mean():.0%}")
            with st.expander("Preview the first rows"):
                st.dataframe(data.head(20), width="stretch")
        data_check_box()
    nav(forward=2, disabled=data is None)


# --- 2. rules -----------------------------------------------------------------------------------

def condition_inputs(prefix: str, columns: list[str], label: str) -> None:
    """One line of the rule form: column, condition, value (or another column)."""
    c = st.columns([1.3, 1.1, 1.3])
    c[0].selectbox(label, ([h.ALWAYS] if prefix == "b_if" else []) + columns, key=f"{prefix}_col")
    if ss[f"{prefix}_col"] == h.ALWAYS:
        return
    op = c[1].selectbox("Condition", list(h.CONDITIONS), key=f"{prefix}_op")
    if not h.CONDITIONS[op][1]:
        return
    if op != "is one of" and ss.get(f"{prefix}_use_col"):
        c[2].selectbox("Other column", [x for x in columns if x != ss[f"{prefix}_col"]], key=f"{prefix}_other")
    else:
        c[2].text_input("Values, separated by commas" if op == "is one of" else "Value", key=f"{prefix}_val",
                        placeholder="e.g. vmbo, havo" if op == "is one of" else "e.g. 18")
    if op != "is one of":
        c[2].checkbox("Compare with another column", key=f"{prefix}_use_col")


def form_condition(prefix: str) -> h.Condition | None:
    column = ss.get(f"{prefix}_col")
    if column in (None, h.ALWAYS):
        return None
    op = ss.get(f"{prefix}_op", "is filled in")
    other = ss.get(f"{prefix}_other") if ss.get(f"{prefix}_use_col") and op != "is one of" else None
    return h.Condition(column, op, ss.get(f"{prefix}_val", ""), other)


def add_form_rule() -> None:
    then = form_condition("b_then")
    try:
        if then is None:
            raise h.AppError("choose the column the rule is about")
        block, rule_id = h.form_rule(ss.data, ss.rules_toml, then, form_condition("b_if"), ss.get("b_desc", ""))
    except h.AppError as exc:
        ss.form_msg = ("error", f"This rule is not complete yet: {exc}.")
        return
    ss.rules_toml = ss.rules_toml.rstrip() + "\n" + block
    ss.form_msg = ("ok", f"Rule '{rule_id}' was added. Add another one, or check your rules below.")
    ss.b_desc = ""


def remove_listed_rule(rule_id: str) -> None:
    ss.rules_toml = h.remove_rule(ss.rules_toml, rule_id)


def rules_by_hand() -> None:
    columns = [str(c) for c in ss.data.columns]
    with st.container(border=True):
        st.markdown("**Add a rule**")
        st.caption("Pick a column and a condition; the app writes the rule for you.")
        condition_inputs("b_then", columns, "Column")
        condition_inputs("b_if", columns, "Only when (optional)")
        st.text_input("Description (optional)", key="b_desc", placeholder="e.g. A pupil is old enough")
        st.button("Add rule", on_click=add_form_rule)
        kind, msg = ss.pop("form_msg", (None, None))
        if kind == "error":
            st.error(msg)
        elif kind == "ok":
            st.success(msg)

    st.markdown("**Your rules**")
    try:
        listed = h.listed_rules(ss.rules_toml)
    except h.AppError as exc:
        st.error(f"The rule text below has a mistake: {exc}.")
        listed = []
    if listed:
        st.caption("Remove a rule you do not want with the × on its right.")
        for i, r in enumerate(listed):
            with st.container(key=f"rule-row-{i}"):
                text, remove = st.columns([12, 1], vertical_alignment="center")
                text.html(f'<ul class="rule-list"><li><strong>{html.escape(r["id"])}</strong> · '
                          f'{html.escape(r["description"])}<br><code>{html.escape(r["rule"])}</code></li></ul>')
                remove.button("×", key=f"rm_{r['id']}", help=f"Remove rule {r['id']}", on_click=remove_listed_rule,
                              args=(r["id"],), width="stretch")
    else:
        st.caption("No rules yet. Add one with the form above, or write them in the editor below.")
    with st.expander("Edit the rules directly (TOML)"):
        st.text_area("Rules (TOML)", key="rules_toml", height=380, label_visibility="collapsed")
        st.caption("Each rule is checked against your data in the next step. Lookup tables ([tables.name]) and "
                   "column aliases ([aliases]) can go here too.")


def check_rules_by_hand() -> None:
    try:
        ss.session = h.session_from_spec(ss.data, h.parse_rules_text(ss.rules_toml), ss.data_name, BY)
    except Exception as exc:  # noqa: BLE001
        fail(exc, "Your rules need a small fix: ")
        return
    ss.pop("results", None)
    ss.step = 3
    st.rerun()


def api_key_input() -> None:
    """The key the assistant needs, asked for at once (not tucked away in the settings)."""
    providers = ["greenpt"] if h.DEMO else list(h.PROVIDERS)   # the demo never calls a URL a visitor types
    if ss.provider not in providers:
        ss.provider = providers[0]
    provider = ss.provider
    key_env = h.KEY_ENV[provider]   # each provider has its own field: a key never follows a provider switch
    from_env = bool(os.environ.get(key_env)) and not h.DEMO
    needed = provider != "local" and not from_env
    with st.container(border=True):
        st.markdown("**The AI assistant needs an API key**" if needed else "**API key for the AI assistant**")
        st.text_input(f"API key for {h.PROVIDERS[provider]}" + (" (required)" if needed else " (optional)"),
                      type="password", key=h.KEY_FIELDS[provider], on_change=reset_agent,
                      placeholder=f"using {key_env}" if from_env else "paste your key",
                      help="Only used for this provider, and only kept in memory for this browser session. "
                           "Never stored, logged or exported.")
        if needed and not ss[h.KEY_FIELDS[provider]].strip() and "agent" not in ss:
            st.caption("Without a key the assistant cannot draft rules. No key? Go back and write your own "
                       "rules: that needs no AI and no key.")
        else:
            st.caption("The key stays in this browser session. Another model or server: see 'Assistant settings'.")


def rules_with_ai() -> None:
    api_key_input()
    st.text_area("Describe your rules in plain English, one per line", key="reqs", height=200,
                 placeholder="For example:\nA pupil is at least 11 plus the school year old.\n"
                             "The registration date is not before the enrolment date.")
    st.caption("Tip: start a line with a short name and a colon, such as 'age: ...', to name the rule. "
               "The assistant drafts each rule, checks it and asks you when something is unclear.")
    with st.expander("Lookup tables and column aliases (optional)"):
        st.text_area("Tables and aliases (TOML)", key="tables", height=200, label_visibility="collapsed")
        st.caption("Your own knowledge, such as the final school year per school type. Not data.")
    with st.expander("Assistant settings"):
        providers = ["greenpt"] if h.DEMO else list(h.PROVIDERS)
        provider = st.radio("Model", providers, format_func=h.PROVIDERS.get, key="provider",
                            on_change=reset_agent, horizontal=True)
        if provider == "local":
            st.text_input("Server URL", key="base_url", on_change=server_changed,
                          help="Changing the URL clears the key typed below.")
        st.text_input("Model name", key="model", on_change=reset_agent)
        st.checkbox("Also share category labels that occur in at least 10 rows", key="share_labels",
                    on_change=reset_rules,
                    help="Helps the assistant spell values exactly. Rare labels and free text are never shared.")
    note(privacy_note())
    with st.expander("Exactly what the assistant can see about this dataset"):
        st.json(h.card_preview(ss.data, ss.share_labels), expanded=False)


def draft_with_ai() -> None:
    try:
        items = h.parse_requirements(ss.reqs)
        if "session" in ss and h.requirements_changed(ss.session, items):
            for key in ("session", "results", "turn_note"):  # the review shows exactly the rules in the text
                ss.pop(key, None)                                 # box: a changed text is a fresh start
        if "session" not in ss:
            tables, aliases = h.parse_tables_text(ss.tables)
            ss.session = RuleSession(ss.data, dataset_name=ss.data_name, tables=tables, aliases=aliases,
                                     policy=h.privacy_policy(ss.share_labels))
        if "agent" not in ss:
            ss.agent = RuleAgent(h.make_client(ss.provider, ss[h.KEY_FIELDS[ss.provider]], ss.model, ss.base_url))
        new = h.add_new_requirements(ss.session, items, BY)
        with st.spinner(f"The assistant drafts and checks {len(new) or 'the open'} rules..."):
            turn = ss.agent.draft(ss.session)
    except PrivacyViolation as exc:
        st.error(f"Blocked by the privacy guard, nothing was sent: {exc}")
        return
    except Exception as exc:  # noqa: BLE001
        fail(exc)
        return
    ss.turn_note = (f"The assistant drafted {len(turn.versions)} rule versions and asked {len(turn.questions)} "
                    f"questions ({turn.llm_calls} model calls, {turn.tool_calls} checks).")
    if turn.errors:
        ss.turn_note += " Problems: " + "; ".join(turn.errors[:3])
    ss.pop("results", None)
    ss.step = 3
    st.rerun()


METHODS = {"manual": ("Write my own rules", "A simple form or the rule editor. No AI involved, no key needed."),
           "ai": ("Use the AI assistant", "Describe the rules in plain English; the assistant drafts them and you "
                                          "approve each one. Needs an API key, which is asked for next.")}


def choose_method(method: str | None) -> None:
    ss.method = method
    reset_rules()


def page_method() -> None:
    """The first screen of the Rules step: own rules or the AI assistant."""
    st.header(f"{ss.name}, how would you like to write your rules?")
    note(NO_AI_NOTE)
    for col, (method, (title, text)) in zip(st.columns(2), METHODS.items(), strict=True):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(text)
            st.button(title, key=f"choose_{method}", on_click=choose_method, args=(method,), width="stretch",
                      type="primary" if method == "manual" else "secondary")
    nav(back=1)


def page_rules() -> None:
    if ss.method not in METHODS:
        page_method()
        return
    st.header(f"{ss.name}, which rules should your data follow?")
    chosen, change = st.columns([4, 1.2], vertical_alignment="center")
    chosen.caption(f"You chose: **{METHODS[ss.method][0]}**. "
                   + ("No AI is involved." if ss.method == "manual" else "The AI only drafts rules; it never "
                                                                         "sees data rows."))
    change.button("Change", key="change_method", on_click=choose_method, args=(None,), width="stretch")
    by_hand = ss.method == "manual"
    if by_hand:
        rules_by_hand()
    else:
        rules_with_ai()
    action = nav(back=1).button("Check my rules" if by_hand else "Draft rules with AI", type="primary",
                                width="stretch")
    if action and by_hand:
        check_rules_by_hand()
    elif action:
        draft_with_ai()


# --- 3. check and approve -----------------------------------------------------------------------

def agent_turn(fn, *args) -> None:
    if ss.get("agent") is None:
        st.error("This needs the AI assistant. Choose 'Describe them in plain English' in the Rules step, or "
                 "edit the rule yourself.")
        return
    try:
        with st.spinner("The assistant revises the rule..."):
            fn(ss.session, *args)
    except Exception as exc:  # noqa: BLE001
        fail(exc)
        return
    st.rerun()


def show_questions(req_id: str) -> None:
    session = ss.session
    for q in session.open_questions(req_id):
        topics = h.question_topics(q)
        st.warning(f"**Question{' · ' + topics if topics else ''}:** {q.question}  \n{q.why_it_matters}")
        labels = [h.option_label(o) for o in q.options] + ["Another answer (the assistant revises the rule)"]
        pick = st.radio("Your answer", range(len(labels)), format_func=labels.__getitem__, key=f"q_{q.id}")
        text = st.text_input("Your answer in words", key=f"qt_{q.id}") if pick == len(q.options) else None
        if st.button("Answer", key=f"qa_{q.id}"):
            if pick < len(q.options):
                try:
                    session.answer(Answer(question_id=q.id, option=pick), by=BY)  # no model call
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    fail(exc)
            elif text and text.strip():
                agent_turn(lambda s, a: ss.agent.answer(s, a, by=BY), [Answer(question_id=q.id, text=text)])
            else:
                st.error("Type your answer first.")


def show_version(req, v) -> None:
    session = ss.session
    st.code(h.rule_text(v), language=None, wrap_lines=True)
    st.markdown(h.explain(v))
    if v.rule is not None and v.rule.assumptions:
        st.caption("Assumptions: " + " · ".join(v.rule.assumptions))
    if h.version_status(v) == "approved":
        a, _ = st.columns([1, 4])
        a.button("Accepted ✓", key=f"accepted_{v.key}_{v.version}", type="primary", disabled=True, width="stretch")
        return
    codes = h.warning_codes(v)
    ack = st.checkbox(f"I accept the warnings ({', '.join(codes)})", key=f"ack_{v.key}_{v.version}") \
        if codes else True
    a, e, r, rv = st.columns([1, 1, 1, 2])
    if a.button("Accept", key=f"ap_{v.key}_{v.version}", disabled=not v.report.ok or not ack,
                width="stretch"):
        try:
            session.approve(v.key, approver=BY, acknowledge=codes)
            st.rerun()
        except ApprovalError as exc:
            st.error(str(exc))
    with e.popover("Edit", width="stretch"), st.form(f"edit_{v.key}_{v.version}", border=False):
        if v.rule is not None:
            when = st.text_input("If (optional)", value=v.rule.when or "")
            then = st.text_input("Then", value=v.rule.then)
            target = st.text_input("Adjusted column (optional)", value=v.rule.target or "")
            desc = st.text_input("Description", value=v.rule.description)
        else:
            expr = st.text_input("Expression", value=v.derivation.expression)
        if st.form_submit_button("Save as new version", type="primary"):
            try:
                if v.rule is not None:
                    session.add_rule(req.id, v.rule.id, then=then, when=when or None, target=target or None,
                                     description=desc, by=BY)
                else:
                    session.add_derivation(req.id, v.derivation.column, expr, v.derivation.missing,
                                           v.derivation.description, by=BY)
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                fail(exc)
    r.button("Reject", key=f"rj_{v.key}_{v.version}", on_click=reject_requirement, args=(req.id,),
             width="stretch")
    if ss.method == "ai":
        with rv.popover("Ask the assistant to revise", width="stretch"):
            reason = st.text_input("What should change?", key=f"rr_{v.key}_{v.version}")
            if st.button("Revise", key=f"rv_{v.key}_{v.version}", disabled=not reason.strip()):
                agent_turn(lambda s, fb: ss.agent.revise(s, fb, by=BY), {req.id: reason})


REJECT_REASON = "Rejected in review"


def reject_requirement(req_id: str) -> None:
    """One click: the rule and every draft of it are rejected (kept in the audit log; Reconsider undoes it)."""
    session = ss.session
    for v in session.current_versions(req_id):
        session.reject(v.key, by=BY, reason=REJECT_REASON)
    session.decide(req_id, "rejected", by=BY, reason=REJECT_REASON)


def show_other_decisions(req) -> None:
    session = ss.session
    with st.popover("Other options", width="stretch"):
        if not session.current_versions(req.id):
            with st.form(f"new_{req.id}", border=False):
                st.caption("Write the rule yourself")
                when = st.text_input("If (optional)")
                then = st.text_input("Then")
                target = st.text_input("Adjusted column (optional)")
                if st.form_submit_button("Add rule"):
                    try:
                        session.add_rule(req.id, req.id, then=then, when=when or None, target=target or None,
                                         description=req.text[:80], by=BY)
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        fail(exc)
        reason = st.text_input("Reason", key=f"dr_{req.id}")
        for decision, label in (("not_enforceable", "Not a row-level rule"), ("rejected", "Drop this rule")):
            if st.button(label, key=f"dec_{decision}_{req.id}", disabled=not reason.strip()):
                session.decide(req.id, decision, by=BY, reason=reason)
                st.rerun()


def page_review() -> None:
    session = ss.session
    st.header("Check and approve your rules")
    st.caption("Every rule was checked against your data. Nothing is used until you accept it.")
    counts = {s: sum(session.requirement_status(r) == s for r in session.requirements)
              for s in ("approved", "awaiting_approval", "needs_clarification", "invalid")}
    m = st.columns(4)
    m[0].metric("Approved", counts["approved"])
    m[1].metric("Awaiting approval", counts["awaiting_approval"])
    m[2].metric("Questions", counts["needs_clarification"])
    m[3].metric("Invalid", counts["invalid"])
    if ss.get("turn_note"):
        note(ss.turn_note)

    quick = h.approvable_without_warnings(session)
    undecided = [r for r in session.requirements
                 if session.requirement_status(r) not in ("approved", "rejected", "not_enforceable")]
    if undecided:
        rest = len(set(undecided) - {v.requirement for v in session.current_versions() if v.key in quick})
        with st.container(border=True):
            left, right = st.columns([2.2, 1.3], vertical_alignment="center")
            left.markdown(f"**{len(quick)} rules passed every check without warnings.**")
            left.caption("Only these are accepted at once. " + (
                f"{rest} rules with a warning, an error or a question need your own decision below."
                if rest else "No other rules are waiting."))
            if right.button(f"Accept all valid rules ({len(quick)})", key="accept_all", type="primary",
                            disabled=not quick, width="stretch"):
                for key in quick:
                    try:
                        session.approve(key, approver=BY)
                    except ApprovalError as exc:
                        st.warning(str(exc))
                st.rerun()

    st.write("")
    for req in session.requirements.values():
        status = session.requirement_status(req.id)
        with st.container(border=True):
            head, tag = st.columns([4, 1.4], vertical_alignment="center")
            head.markdown(f"**{req.id}** · {req.text}")
            claim = session.claims.get(req.id) if status == "claimed_not_enforceable" else None
            kind, other_rule = h.claim_kind(claim.reason) if claim else (None, None)
            tag.html(f'<div style="text-align: right">{badge(status, h.claim_label(kind, other_rule))}</div>')
            show_questions(req.id)
            if claim:
                note(f"{h.claim_intro(kind, other_rule)} {claim.reason}")
            for v in session.current_versions(req.id):
                show_version(req, v)
            if status in ("no_draft", "claimed_not_enforceable", "invalid", "needs_clarification"):
                rj, other, _ = st.columns([1, 1.4, 2.6])
                if not session.current_versions(req.id):  # otherwise the draft's own row has Reject
                    rj.button("Reject", key=f"rjr_{req.id}", on_click=reject_requirement, args=(req.id,),
                              width="stretch")
                with other:
                    show_other_decisions(req)
            if status in ("rejected", "not_enforceable") and req.id in session.decisions:
                st.caption(f"Your decision: {h.status_label(status).lower()}. Reason: "
                           f"{session.decisions[req.id].reason}")
                if st.button("Reconsider", key=f"reopen_{req.id}"):
                    del session.decisions[req.id]
                    session.audit.record("requirement_reopened", BY, requirement=req.id)
                    st.rerun()
    open_ids = session.unresolved()
    if open_ids:
        st.warning(f"Decide on every rule before you continue: {len(open_ids)} of {len(session.requirements)} still "
                   f"need a decision ({', '.join(open_ids)}). Accept or reject each one above.")
    else:
        st.success("Every rule has a decision. You can continue.")
    nav(back=2, forward=4, label="Continue to generate", disabled=bool(open_ids))


# --- 4. generate --------------------------------------------------------------------------------

def page_generate() -> None:
    session = ss.session
    st.header("Generate your synthetic data")
    try:
        rules = session.ruleset(strict=False)  # approved rules only
    except Exception as exc:  # noqa: BLE001
        fail(exc)
        return
    n_rules = len(rules.constraints) + len(rules.derivations)
    coverage = h.rule_coverage(session)
    st.markdown(f"**{h.coverage_label(coverage)}.**")
    unresolved = coverage["not_approved"]
    if unresolved and n_rules:
        st.warning(f"{len(unresolved)} rules are not approved and will not be enforced or checked: "
                   f"{', '.join(unresolved)}. The result will be labelled as an approved subset.")
    if not n_rules:
        st.warning("No approved rules yet: the result would be plain synthpop-py and no rule would be evaluated. "
                   "Go back to approve rules first.")

    modes = available_modes()  # modes registered later appear here without changes to the app
    if ss.mode not in modes:
        ss.mode = next(iter(modes))
    with st.container(border=True):
        c = st.columns([1.6, 1, 1])
        c[0].selectbox("Mode", list(modes), key="mode", format_func=lambda k: modes[k].label)
        limit = h.max_rows(ss.mode)
        if ss.rows > limit:
            ss.rows = limit
        c[1].number_input("Rows", min_value=100, max_value=limit, step=1_000, key="rows",
                          help=f"At most {limit:,} rows in this mode in the public demo." if h.DEMO else None)
        c[2].number_input("Seed", min_value=0, step=1, key="seed", help="The same seed gives the same result.")
        st.caption(modes[ss.mode].description)
        st.checkbox("Also generate without rules, to compare before and after", key="compare")
        st.markdown(f"**Estimated time for {int(ss.rows):,} rows**")
        for col, (name, mode) in zip(st.columns(len(modes)), modes.items(), strict=True):
            estimate = h.duration_label(h.estimated_seconds(name, min(int(ss.rows), h.max_rows(name)),
                                                            len(ss.data.columns), ss.compare))
            col.markdown(f"**{mode.label}**{' (selected)' if name == ss.mode else ''}  \n{estimate}")
        st.caption("Rough estimates from our benchmark, for this number of rows and columns. A slow or shared "
                   "computer takes longer.")
    if h.DEMO:
        note(h.demo_limit_note())

    rows, seed = int(ss.rows), int(ss.seed)
    if nav(back=3).button(f"Generate {rows:,} rows with {n_rules} approved rules", type="primary", width="stretch"):
        # the public demo runs one slow-mode job at a time, so one visitor cannot exhaust the shared server
        lock = heavy_job_lock() if h.DEMO and ss.mode != "fast" else None
        if lock is not None and not lock.acquire(blocking=False):
            st.warning("Someone else is generating data in a slow mode right now. Try again in a minute, "
                       "or use the Fast mode.")
            return
        try:
            wait = h.duration_label(h.estimated_seconds(ss.mode, rows, len(ss.data.columns), ss.compare))
            with st.spinner(f"Generating your synthetic data. Estimated time: {wait}..."):
                synthetic, report = synthesise(ss.data, rules, mode=ss.mode, n=rows, seed=seed)
                before = h.baseline(ss.data, rules, rows, seed)[1] if ss.compare else None
        except SynthesisInputError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            fail(exc)
            return
        finally:
            if lock is not None:
                lock.release()
        session.audit.record("synthesised", BY, mode=ss.mode, rows=rows, seed=seed, rules=report["rules"],
                             rows_with_violation=report["rows_with_violation"],
                             spmse_mean=report["quality"]["mean"],
                             data_check=[{"column": c["column"], "problem": c["problem"]}
                                         for c in ss.get("data_check") or []])
        ai = ss.method == "ai"
        settings = {"dataset": ss.data_name, "original_rows": len(ss.data), "columns": list(map(str, ss.data.columns)),
                    "mode": ss.mode, "rows": rows, "seed": seed, "approver": BY, "rule_coverage": coverage,
                    "assistant": (f"{h.PROVIDERS[ss.provider]} · {ss.agent.client.describe()}"
                                  if ai and ss.get("agent") else "off (rules written by hand)"),
                    "privacy": ("names and types" + (" + frequent labels" if ss.share_labels else "")) if ai
                    else "no AI"}
        full = h.build_report(session, report, before, settings, session.export_spec(strict=False),
                              ss.get("data_check"))
        ss.results = {"synthetic": synthetic, "report": report, "before": before, "coverage": coverage,
                      "rules_toml": session.export_toml(strict=False), "full": full}
        ss.step = 5
        st.rerun()


# --- 5. results ---------------------------------------------------------------------------------

def violation_chart(table: pd.DataFrame) -> alt.LayerChart:
    series = [c for c in ("before (no rules)", "after (with rules)") if c in table]
    long = table.melt(id_vars=["rule", "description"], value_vars=series, var_name="data",
                      value_name="violating rows")
    base = alt.Chart(long).encode(
        y=alt.Y("rule:N", sort=list(table["rule"]), title=None),
        yOffset=alt.YOffset("data:N", sort=series),
        x=alt.X("violating rows:Q", title="Rows that break the rule (log scale)", scale=alt.Scale(type="symlog"),
                axis=alt.Axis(format=",d", values=[0, 1, 10, 100, 1_000, 10_000, 100_000], grid=False)),
        tooltip=["rule", "description", "data", alt.Tooltip("violating rows:Q", format=",")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("data:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=series, range=[BEFORE_COLOR, ACCENT][-len(series):])))
    labels = base.mark_text(align="left", dx=4, fontSize=11, color="#4B5563").encode(
        text=alt.Text("violating rows:Q", format=","))
    return (bars + labels).properties(height=max(160, 52 * len(table)))


def page_results() -> None:
    res = ss.results
    report, before = res["report"], res["before"]
    st.header(f"{ss.name}, your synthetic data is ready")
    st.caption(f"{report['mode_label']} mode · {report['rows']:,} rows · seed {report['seed']} · "
               f"{report['seconds']} seconds")
    coverage = res["coverage"]
    failed = report["rows_with_violation"] > 0   # the final check on the generated rows
    if not coverage["approved"]:
        note("No rules evaluated: no rule was approved, so this is plain synthpop-py output.")
    elif coverage["not_approved"]:
        note(f"{h.coverage_label(coverage)}. Not enforced and not checked: {', '.join(coverage['not_approved'])}.")
    k = st.columns(3)
    if coverage["approved"]:
        k[0].metric("Rows with a rule violation", f"{report['rows_with_violation']:,}",
                    delta=(f"{report['rows_with_violation'] - before['rows_with_violation']:,} vs no rules"
                           if before else None), delta_color="inverse",
                    help=f"Checked against the {coverage['approved']} approved rules "
                         f"(of {coverage['total']} in this session), including derived columns.")
    else:
        k[0].metric("Rows with a rule violation", "no rules evaluated")
    k[1].metric("Quality: S_pMSE mean", report["quality"]["mean"],
                delta=round(report["quality"]["mean"] - before["quality"]["mean"], 2) if before else None,
                delta_color="inverse", help="Pairwise S_pMSE between original and synthetic data. Lower is better.")
    k[2].metric("Rows generated", f"{report['rows']:,}")

    table = h.comparison_table(report, before)
    if not table.empty:
        st.subheader("Rule violations, before and after")
        st.altair_chart(violation_chart(table), width="stretch")
        with st.expander("Show as a table"):
            st.dataframe(table, hide_index=True, width="stretch")
    if before:
        stats = ("mean", "median", "max")
        quality = pd.DataFrame([{"data": "before (no rules)", **{s: before["quality"][s] for s in stats}},
                                {"data": "after (with rules)", **{s: report["quality"][s] for s in stats}}])
        st.subheader("Quality")
        st.caption("Pairwise S_pMSE between the original and the synthetic data. Lower is better.")
        st.dataframe(quality, hide_index=True)

    privacy = report.get("privacy")
    if privacy:
        prior = (before or {}).get("privacy")
        st.subheader("Privacy")
        p = st.columns(3)
        p[0].metric("Exact copies of a real record", f"{privacy['exact_copies']:,}",
                    delta=f"{privacy['exact_copies'] - prior['exact_copies']:,} vs no rules" if prior else None,
                    delta_color="inverse",
                    help=f"{privacy.get('exact_copies_removed', 0):,} copies were generated and replaced by new rows.")
        p[1].metric("Near-copies (one column differs)", f"{privacy['near_copy_percentage']}%",
                    delta=(f"{round(privacy['near_copy_percentage'] - prior['near_copy_percentage'], 3)} pt vs no rules"
                           if prior else None), delta_color="inverse",
                    help=f"{privacy['near_copies']:,} of {privacy['measured_rows']:,} measured rows.")
        p[2].metric("Closest-record distance, 5th pct", privacy["dcr_p05"],
                    delta=round(privacy["dcr_p05"] - prior["dcr_p05"], 4) if prior else None,
                    help="Gower distance to the closest real record. Higher is further away.")
        st.caption(h.PRIVACY_NOTE)
        with st.expander("Show as a table"):
            st.dataframe(h.privacy_table(report, before), hide_index=True, width="stretch")

    st.subheader("Downloads")
    d = st.columns(4)
    stem = f"synthetic_{report['mode']}_n{report['rows']}_seed{report['seed']}"
    if coverage["approved"] and coverage["not_approved"]:
        stem += f"_subset{coverage['approved']}of{coverage['total']}"
    if failed:   # never offer data that fails its own final check; the reports stay available as diagnostics
        st.error(f"{report['rows_with_violation']:,} generated rows break an approved rule, so the synthetic data "
                 "is not offered for download. The reports below show which rules and how often.")
    else:
        d[0].download_button("Synthetic data (CSV)", res["synthetic"].to_csv(index=False), f"{stem}.csv",
                             "text/csv", type="primary", width="stretch")
    d[1].download_button("Approved rules (TOML)", res["rules_toml"], "approved_rules.toml", "application/toml",
                         width="stretch")
    d[2].download_button("Report + audit log (JSON)", h.to_json(res["full"]), f"{stem}_report.json",
                         "application/json", width="stretch")
    d[3].download_button("Report (Markdown)", h.report_markdown(res["full"]), f"{stem}_report.md", "text/markdown",
                         width="stretch")
    audit = res["full"]["audit_log"]
    st.caption(f"The audit log holds {len(audit['events'])} events; its hash chain is "
               f"{'intact' if audit['chain_valid'] else 'BROKEN'}.")

    with st.expander("Preview the synthetic data"):
        st.dataframe(res["synthetic"].head(50), width="stretch")
    with st.expander("How the rules were enforced"):
        st.dataframe(pd.DataFrame(report["details"].get("enforcement", [])), hide_index=True)
    if report["warnings"]:
        with st.expander(f"{len(report['warnings'])} warnings during synthesis"):
            st.write(report["warnings"])
    nav(back=4).button("Start over with other data", on_click=go, args=(1,), width="stretch")


# --- the flow -----------------------------------------------------------------------------------

# never show a step whose input is missing (e.g. after a reload or a change of data)
if ss.step >= 1 and not ss.get("name"):
    ss.step = 0
elif ss.step >= 2 and ss.get("data") is None:
    ss.step = 1
elif ss.step >= 3 and ss.get("session") is None:
    ss.step = 2
elif ss.step >= 4 and not ss.get("results") and ss.session.unresolved():
    ss.step = 3   # every rule needs a decision before anything is generated
elif ss.step >= 5 and not ss.get("results"):
    ss.step = 4

if ss.get("shown_step") != ss.step:  # first load, or a new step
    ss.shown_step = ss.step
    scroll_to_top()
if ss.step:
    step_indicator(ss.step)
with st.container(key=f"page-{ss.step}"):  # a new container per step, so the gentle fade-in runs on each step
    (page_welcome, page_data, page_rules, page_review, page_generate, page_results)[ss.step]()
if h.DEMO:
    st.divider()
    st.caption("**Public demo.** Only synthetic example data, no uploads, nothing is stored: everything is gone when "
               "you close this tab. Hosted on Streamlit Community Cloud (United States). Do not enter personal "
               "data. [Privacy notice](https://github.com/ann1ke/Hackathon-/blob/main/PRIVACY.md) · "
               "[Source code (EUPL-1.2)](https://github.com/ann1ke/Hackathon-)")
