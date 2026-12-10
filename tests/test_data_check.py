"""check_columns: format warnings about uploaded columns. Offline; nothing is changed in the data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import app_helpers as h

N = 40


def frame(**columns) -> pd.DataFrame:
    """The given columns next to two healthy ones (a number and a category)."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({"amount": rng.normal(size=N), "group": rng.choice(["a", "b", "c"], N), **columns})


def problems(df: pd.DataFrame) -> dict[str, str]:
    return {c["column"]: c["problem"] for c in h.check_columns(df)}


def days(fmt: str, step: int = 9) -> list[str]:
    return [d.strftime(fmt) for d in pd.date_range("2025-01-13", periods=N, freq=f"{step}D")]


def test_healthy_columns_give_no_warnings_and_numbers_are_never_flagged():
    rng = np.random.default_rng(1)
    df = frame(ident=np.arange(N), flag=rng.integers(0, 2, N), year=rng.integers(1990, 2025, N),
               truth=rng.random(N) < 0.5, long_number=rng.integers(10**9, 10**10, N).astype(float))
    assert h.check_columns(df) == []


@pytest.mark.parametrize("fmt", ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M"])
def test_iso_dates_stored_as_text(fmt):
    found = h.check_columns(frame(admitted=days(fmt)))
    assert [c["column"] for c in found] == ["admitted"]
    assert found[0]["problem"] == "Dates stored as text (year-month-day)"
    assert "treated as categories" in found[0]["why"] and "numbers" in found[0]["suggestion"]
    assert set(found[0]) == {"column", "problem", "why", "suggestion"}


def test_date_order_clear_or_ambiguous():
    assert "clear: day first" in problems(frame(d=days("%d-%m-%Y")))["d"]
    assert "clear: month first" in problems(frame(d=days("%m/%d/%Y")))["d"]
    first_of_month = [f"{1 + i % 12:02d}-{1 + i % 11:02d}-2025" for i in range(N)]     # no part above 12
    assert "ambiguous" in problems(frame(d=first_of_month))["d"]
    with_gaps = pd.Series(days("%d.%m.%Y")).where(np.arange(N) % 5 > 0)                   # missing values are fine
    assert "clear: day first" in problems(frame(d=with_gaps))["d"]


@pytest.mark.parametrize("values", [["1.234,56", "12,50", "999,00", "20.000,10"], ["€ 4.220", "€ 15", "€ 1.200"],
                                    ["12%", "7,5%", "100%"], ["1 200", "15 000", "3"]])
def test_numbers_stored_as_text(values):
    found = problems(frame(v=[values[i % len(values)] for i in range(N)]))
    assert found == {"v": "Numbers stored as text"}


def test_id_like_column():
    assert problems(frame(code=[f"P-{i:05d}-X" for i in range(N)])) == {"code": "ID-like column"}
    assert problems(frame(code=[f"P-{i % 8}" for i in range(N)])) == {}                  # a category repeats


def test_free_text_and_long_category_labels():
    notes = [f"Patient {i} was seen at the clinic and sent home with advice number {i * 7}" for i in range(N)]
    assert problems(frame(notes=notes)) == {"notes": "Free text"}
    labels = ["The perpetrator and victim are slightly known to each other", "Street, road or another public place"]
    assert problems(frame(kind=[labels[i % 2] for i in range(N)])) == {}                 # long, but categories


def test_inconsistent_yes_no():
    mixed = ["yes", "Yes", "Y", "no", "No", "N", "TRUE", "0"]
    assert problems(frame(ok=[mixed[i % len(mixed)] for i in range(N)])) == {"ok": "Inconsistent yes/no"}
    assert problems(frame(ok=["yes" if i % 3 else "no" for i in range(N)])) == {}        # one spelling each


def test_constant_and_almost_empty_columns_of_any_type():
    mostly_empty = pd.Series([1.0] + [np.nan] * (N - 1))
    found = problems(frame(same="x", same_number=3, empty=mostly_empty, text_empty=[None] * (N - 1) + ["a"]))
    assert found == {"same": "Constant", "same_number": "Constant", "empty": "Almost empty",
                     "text_empty": "Almost empty"}


def test_messages_never_quote_a_value_and_the_data_is_untouched():
    df = frame(code=[f"SECRET{i:04d}" for i in range(N)], d=days("%d-%m-%Y"))
    before = df.copy()
    text = str(h.check_columns(df))
    assert "SECRET" not in text and "2025" not in text
    pd.testing.assert_frame_equal(df, before)


def test_the_built_in_examples():
    assert h.check_columns(h.EXAMPLES["students"].loader()) == []
    if h.find_duo_csv() is None:
        pytest.skip("DUO's dataset is not available (set ONEGOV3_REPO)")
    assert h.check_columns(h.EXAMPLES["duo"].loader()) == []


def test_the_warnings_are_in_the_report():
    session = h.session_from_spec(h.EXAMPLES["students"].loader(),
                                  {"rules": [{"id": "r", "then": "age >= 0"}]}, "students", "data owner")
    check = [{"column": "code", "problem": "ID-like column", "why": "w.", "suggestion": "Consider removing it."}]
    synthesis = {"mode_label": "Fast", "rows": 1, "seed": 1, "seconds": 1, "original_rows": 1,
                 "violations_in_original": [], "violations": [], "rows_with_violation": 0,
                 "quality": {"mean": 1, "median": 1, "max": 1}}
    full = h.build_report(session, synthesis, None, {"dataset": "students"}, {}, check)
    assert full["data_check"] == check
    assert "## Data check" in h.report_markdown(full) and "**code**: ID-like column" in h.report_markdown(full)
    assert "No format problems found." in h.report_markdown(h.build_report(session, synthesis, None, {}, {}))


def test_the_data_step_shows_the_check_and_never_blocks():
    pytest.importorskip("streamlit")
    pytest.importorskip("pydantic")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    at.text_input(key="name_input").input("Ada")
    next(b for b in at.button if b.label == "Get started").click().run()
    at.button(key="ex_students").click().run()
    assert at.session_state["data_check"] == []
    assert any(c.value == "No format problems found." for c in at.caption)
    # as if the uploaded file had a problem column: a table is shown, and Continue still works
    at.session_state["data_check"] = [{"column": "age", "problem": "Constant", "why": "Adds nothing; costs time.",
                                       "suggestion": "Consider removing it."}]
    at.run()
    shown = at.dataframe[-1].value
    assert list(shown.columns) == ["column", "problem", "suggestion"] and shown.iloc[0]["column"] == "age"
    assert any("You can continue" in c.value for c in at.caption)
    continue_button = next(b for b in at.button if b.label == "Continue")
    assert not continue_button.disabled
    continue_button.click().run()
    assert not at.exception and at.header[0].value.startswith("Ada, how would you like")
