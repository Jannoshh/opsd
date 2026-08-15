from icm_uopsd.report import analyze, band_of, build_report


def test_band_of():
    assert band_of(1.0, 8) == "1.0"
    assert band_of(0.875, 8) == "[0.75,1)"
    assert band_of(0.75, 8) == "[0.75,1)"
    assert band_of(0.625, 8) == "[0.5,0.75)"
    assert band_of(0.5, 8) == "[0.5,0.75)"
    assert band_of(0.375, 8) == "(0,0.5)"
    assert band_of(0.0, 0) == "none"


def _rec(pid, gold, consensus, n_valid, vote_ans, icm_ans, skipped=None):
    return {
        "problem_id": pid,
        "gold_answer": gold,
        "consensus": consensus,
        "n_valid": n_valid,
        "vote": {"answer": vote_ans, "skipped": vote_ans is None},
        "icm": {"answer": icm_ans},
        "claims": [],
    }


def test_analyze_stratification_and_deltas():
    records = [
        # band 1.0: vote correct, icm keeps
        _rec("a", "7", 1.0, 8, "7", "7"),
        # band 1.0: vote wrong, icm drops label entirely
        _rec("b", "7", 1.0, 8, "9", None),
        # band [0.75,1): vote correct, icm breaks it
        _rec("c", "7", 0.75, 8, "7", "9"),
        # band [0.5,0.75): vote wrong, icm flips correct
        _rec("d", "7", 0.625, 8, "9", "7"),
        # band (0,0.5): vote skipped, icm recovers correctly
        _rec("e", "7", 0.375, 6, None, "7"),
        # band (0,0.5): vote skipped, icm recovers incorrectly
        _rec("f", "7", 0.375, 6, None, "9"),
        # band (0,0.5): vote skipped, icm also abstains
        _rec("g", "7", 0.375, 6, None, None),
        # band none: no valid rollouts
        _rec("h", "7", 0.0, 0, None, None),
    ]
    a = analyze(records)
    pb, s = a["per_band"], a["summary"]

    assert pb["1.0"]["n"] == 2
    assert pb["1.0"]["vote_labeled"] == 2
    assert pb["1.0"]["vote_correct"] == 1
    assert pb["1.0"]["icm_labeled"] == 1
    assert pb["1.0"]["icm_correct"] == 1

    assert pb["[0.75,1)"] == {
        "n": 1, "vote_labeled": 1, "vote_correct": 1, "icm_labeled": 1, "icm_correct": 0,
    }
    assert pb["(0,0.5)"]["n"] == 3
    assert pb["(0,0.5)"]["vote_labeled"] == 0
    assert pb["(0,0.5)"]["icm_labeled"] == 2
    assert pb["(0,0.5)"]["icm_correct"] == 1
    assert pb["none"]["n"] == 1

    assert s["recovered_correct"] == 1
    assert s["recovered_incorrect"] == 1
    assert s["wrong_majority_flipped_correct"] == 1
    assert s["wrong_majority_dropped"] == 1
    assert s["correct_majority_broken"] == 1


def test_gold_equivalence_in_scoring():
    records = [_rec("a", "\\frac{1}{2}", 1.0, 8, "0.5", "1/2")]
    a = analyze(records)
    assert a["per_band"]["1.0"]["vote_correct"] == 1
    assert a["per_band"]["1.0"]["icm_correct"] == 1


def test_build_report_renders_all_bands():
    records = [_rec("a", "7", 1.0, 8, "7", "7")]
    text = build_report(records, {"rollout": {"forward_passes": 8, "wall_clock_s": 1.0}})
    for b in ("1.0", "[0.75,1)", "[0.5,0.75)", "(0,0.5)", "none", "**all**"):
        assert b in text
    assert "8 forward passes" in text
