import numpy as np
import pandas as pd
import pytest

from synthpop_constraints import Expression, ExpressionError


@pytest.fixture
def df():
    return pd.DataFrame({
        "a": [1.0, 5.0, np.nan, 3.0],
        "b": [2.0, 1.0, 4.0, np.nan],
        "Some col": pd.Series(["x", "y", None, "x"], dtype="str"),
        "k": pd.Series(["NL", "BE", "NL", None], dtype="str"),
    })


def ev(source, df, **kwargs):
    return Expression(source, **kwargs).evaluate(df).tolist()


class TestSafety:
    @pytest.mark.parametrize("source", [
        "__import__('os').system('echo hi')",
        "a.__class__",
        "(lambda: 1)()",
        "[x for x in a]",
        "open('f')",
        "a[0]",
        "a if b",
    ])
    def test_rejects_unsafe_or_invalid(self, source):
        with pytest.raises(ExpressionError):
            Expression(source)

    def test_unknown_function_lists_allowed(self):
        with pytest.raises(ExpressionError, match="allowed"):
            Expression("sqrt(a)")

    def test_missing_column_is_reported(self, df):
        with pytest.raises(KeyError, match="nope"):
            Expression("nope > 1").evaluate(df)

    def test_table_must_be_indexed(self):
        with pytest.raises(ExpressionError, match="indexed"):
            Expression("a in t", tables={"t": {"x": [1]}})


class TestSemantics:
    def test_columns_backticks_and_aliases(self, df):
        e = Expression("`Some col` == 'x' and aa > 0", aliases={"aa": "a"})
        assert e.columns == ("Some col", "a")
        assert e.evaluate(df).tolist() == [True, False, False, True]

    def test_comparison_with_missing_is_false_except_not_equal(self, df):
        assert ev("a < b", df) == [True, False, False, False]
        assert ev("a == a", df) == [True, True, False, True]
        assert ev("a != 1", df) == [False, True, True, True]
        assert ev("`Some col` != 'x'", df) == [False, True, True, False]

    def test_in_list_is_false_for_missing(self, df):
        assert ev("`Some col` in ['x', 'y']", df) == [True, True, False, True]
        assert ev("`Some col` not in ['x']", df) == [False, True, True, False]

    def test_arithmetic_propagates_missing(self, df):
        out = Expression("abs(a - b)").evaluate(df)
        assert out.iloc[0] == 1.0 and out.iloc[1] == 4.0 and out.iloc[2:].isna().all()

    def test_missing_functions(self, df):
        assert ev("isna(a)", df) == [False, False, True, False]
        assert ev("all_notna(a, b)", df) == [True, True, False, False]
        assert ev("any_na(a, `Some col`)", df) == [False, False, True, False]

    def test_boolean_logic_treats_missing_as_false(self, df):
        assert ev("not (a > 2)", df) == [True, False, True, False]
        assert ev("a > 2 or b > 3", df) == [False, True, True, True]

    def test_chained_comparison(self, df):
        assert ev("0 < a <= 3", df) == [True, False, False, True]

    def test_conditional_expression(self, df):
        assert ev("1 if a > 2 else 0", df) == [0, 1, 0, 1]

    def test_round_minimum_maximum(self, df):
        d = pd.DataFrame({"g": [6.44, 7.05], "h": [1.0, np.nan]})
        assert Expression("round(g, 1)").evaluate(d).tolist() == [6.4, 7.0]
        out = Expression("maximum(g, h)").evaluate(d)
        assert out.iloc[0] == 6.44 and np.isnan(out.iloc[1])

    def test_table_membership_and_lookup(self, df):
        tables = {"cities": {"NL": ["x"], "BE": ["y", "x"]}, "max": {"NL": 2, "BE": 9}}
        assert ev("`Some col` in cities[k]", df, tables=tables) == [True, True, False, False]
        assert ev("a <= max[k]", df, tables=tables) == [True, True, False, False]

    def test_constant_expression_broadcasts(self, df):
        assert ev("1 < 2", df) == [True] * 4

    def test_evaluate_bool(self, df):
        assert Expression("a").evaluate_bool(df).tolist() == [True, True, False, True]
