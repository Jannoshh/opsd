from icm_uopsd.extraction import (
    answers_equal,
    canonical_groups,
    extract_boxed,
    normalize_answer,
)


class TestExtractBoxed:
    def test_simple(self):
        assert extract_boxed("The answer is \\boxed{42}.") == "42"

    def test_nested_braces(self):
        assert extract_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"

    def test_last_boxed_wins(self):
        assert extract_boxed("\\boxed{1} then \\boxed{2}") == "2"

    def test_missing(self):
        assert extract_boxed("no answer here") is None
        assert extract_boxed("") is None

    def test_unbalanced(self):
        assert extract_boxed("\\boxed{\\frac{1}{2}") is None

    def test_no_brace_form(self):
        assert extract_boxed("\\boxed 5") == "5"

    def test_deeply_nested(self):
        assert extract_boxed("\\boxed{\\sqrt{\\frac{a}{b}}}") == "\\sqrt{\\frac{a}{b}}"


class TestEquivalence:
    def test_identical(self):
        assert answers_equal("42", "42")

    def test_frac_vs_decimal(self):
        assert answers_equal("\\frac{1}{2}", "0.5")
        assert answers_equal("1/2", "\\frac{1}{2}")

    def test_dfrac(self):
        assert answers_equal("\\dfrac{1}{2}", "\\frac{1}{2}")

    def test_frac_shorthand(self):
        assert answers_equal("\\frac12", "0.5")

    def test_frac_not_equal(self):
        assert not answers_equal("\\frac{1}{2}", "\\frac{1}{3}")

    def test_sqrt_forms(self):
        assert answers_equal("\\sqrt{2}", "\\sqrt2")
        assert answers_equal("2\\sqrt{2}", "\\sqrt{8}")

    def test_left_right(self):
        assert answers_equal("\\left(3, 4\\right)", "(3,4)")

    def test_tuple_mismatch(self):
        assert not answers_equal("(3, 4)", "(3, 5)")
        assert not answers_equal("(3, 4)", "(3, 4, 5)")

    def test_thousands_separator(self):
        assert answers_equal("2,000", "2000")

    def test_text_units(self):
        assert answers_equal("5 \\text{ cm}", "5")

    def test_percent(self):
        assert answers_equal("50\\%", "50")

    def test_power(self):
        assert answers_equal("2^3", "8")

    def test_pi(self):
        assert answers_equal("2\\pi", "2 \\pi")
        assert not answers_equal("\\pi", "3.14")

    def test_trailing_period_and_dollars(self):
        assert answers_equal("$42.$", "42")

    def test_none_and_empty(self):
        assert not answers_equal(None, "42")
        assert not answers_equal("42", None)
        assert not answers_equal("", "")

    def test_symbolic(self):
        assert answers_equal("x + x", "2x")

    def test_unparsable_falls_back_to_string(self):
        assert answers_equal("\\alpha\\beta!!", "\\alpha\\beta!!")
        assert not answers_equal("\\alpha!!", "\\beta!!")


class TestCanonicalGroups:
    def test_grouping(self):
        assign, reps = canonical_groups(["0.5", "\\frac{1}{2}", "3", None, "1/2"])
        assert assign == [0, 0, 1, None, 0]
        assert reps[0] == "0.5"
        assert reps[1] == "3"

    def test_all_invalid(self):
        assign, reps = canonical_groups([None, None])
        assert assign == [None, None]
        assert reps == []

    def test_whitespace_only_invalid(self):
        assign, _ = canonical_groups(["  ", "5"])
        assert assign == [None, 0]


def test_normalize():
    assert normalize_answer(" $\\left( 1,2 \\right)$ ") == "( 1,2 )"
    assert normalize_answer(None) == ""
    assert normalize_answer("45^\\circ") == "45"
