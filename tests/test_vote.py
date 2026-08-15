from icm_uopsd.extraction import canonical_groups
from icm_uopsd.vote import plurality_vote


def _vote(raws, pid="p1", seed=0, tau=0.5):
    assign, reps = canonical_groups(raws)
    return plurality_vote(assign, reps, len(raws), pid, seed=seed, tau=tau)


def test_simple_majority():
    v = _vote(["7"] * 5 + ["8"] * 3)
    assert v.answer == "7"
    assert v.consensus == 5 / 8
    assert not v.skipped


def test_invalids_count_in_denominator():
    # 4 valid agreeing out of 8 rollouts -> consensus 0.5, not 4/4
    v = _vote(["7"] * 4 + [None] * 4)
    assert v.consensus == 0.5
    assert not v.skipped
    # 3 agreeing out of 8 -> skipped
    v = _vote(["7"] * 3 + [None] * 5)
    assert v.consensus == 3 / 8
    assert v.skipped


def test_all_invalid():
    v = _vote([None] * 8)
    assert v.answer is None
    assert v.skipped
    assert v.n_valid == 0


def test_sub_half_skipped():
    v = _vote(["7"] * 3 + ["8"] * 2 + ["9"] * 3)
    assert v.skipped
    assert v.consensus == 3 / 8


def test_tie_break_deterministic():
    raws = ["7"] * 4 + ["8"] * 4
    v1 = _vote(raws, pid="px", seed=3)
    v2 = _vote(raws, pid="px", seed=3)
    assert v1.answer == v2.answer
    assert v1.tie_broken
    assert v1.consensus == 0.5
    assert not v1.skipped
    # different problems may break differently, but each is deterministic
    assert _vote(raws, pid="py", seed=3).answer == _vote(raws, pid="py", seed=3).answer


def test_equivalent_answers_pool_votes():
    v = _vote(["0.5", "\\frac{1}{2}", "1/2", "0.5", "9", "9", "9", None])
    assert v.answer == "0.5"
    assert v.consensus == 0.5
