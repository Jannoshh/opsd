import math
import random

from icm_uopsd.backends import MockBackend
from icm_uopsd.icm import (
    Claim,
    _best_assignment,
    icm_label,
    init_labels_from_vote,
    sample_demos,
)
from icm_uopsd.vote import VoteResult


def _claims(pid, answers, problem=None):
    return [
        Claim(pid, problem or f"problem {pid}", a, g, votes=1)
        for g, a in enumerate(answers)
    ]


def _vote(pid, group_index, skipped=False):
    return VoteResult(
        answer="x", group_index=group_index, consensus=0.6, skipped=skipped, n_valid=8
    )


class FakeBackend:
    """score_labels driven by an explicit {(problem, answer): p_true} table."""

    def __init__(self, p_true):
        self.p_true = p_true
        self.calls = 0

    def score_labels(self, contexts, claims):
        self.calls += len(claims)
        out = []
        for c in claims:
            problem = c.split("\n")[0][len("Problem: ") :]
            answer = c.split("\n")[1][len("Claimed answer: ") :]
            p = self.p_true.get((problem, answer), 0.1)
            out.append({"True": math.log(p), "False": math.log(1 - p)})
        return out


def test_init_labels_from_vote():
    claims = _claims("p1", ["a", "b"]) + _claims("p2", ["c"])
    votes = {"p1": _vote("p1", 0), "p2": _vote("p2", 0, skipped=True)}
    labels = init_labels_from_vote(claims, votes)
    assert labels == {("p1", 0): True, ("p1", 1): False, ("p2", 0): False}


def test_best_assignment_prefers_confident_true():
    claims = _claims("p", ["a", "b"])
    scored = [
        (claims[0], math.log(0.9), math.log(0.1)),
        (claims[1], math.log(0.2), math.log(0.8)),
    ]
    g, _ = _best_assignment(scored)
    assert g == 0


def test_best_assignment_all_false_when_nothing_credible():
    claims = _claims("p", ["a", "b"])
    scored = [
        (claims[0], math.log(0.2), math.log(0.8)),
        (claims[1], math.log(0.15), math.log(0.85)),
    ]
    g, _ = _best_assignment(scored)
    assert g is None


def test_one_true_constraint_promotion_demotes_incumbent():
    # Vote picked "b" but the verifier strongly prefers "a": ICM must flip and
    # never leave two Trues on one problem.
    claims = _claims("p1", ["a", "b"]) + _claims("p2", ["c", "d"])
    votes = {"p1": _vote("p1", 1), "p2": _vote("p2", 0)}
    init = init_labels_from_vote(claims, votes)
    backend = FakeBackend(
        {
            ("problem p1", "a"): 0.9,
            ("problem p1", "b"): 0.8,  # also high: without the constraint both would be True
            ("problem p2", "c"): 0.9,
            ("problem p2", "d"): 0.1,
        }
    )
    labels, margins, chosen, n_forward = icm_label(backend, claims, init, seed=0)
    assert chosen["p1"] == 0  # promoted "a", demoted incumbent "b"
    assert labels[("p1", 0)] and not labels[("p1", 1)]
    for pid in ("p1", "p2"):
        trues = [k for k, v in labels.items() if k[0] == pid and v]
        assert len(trues) <= 1
    assert n_forward == 4
    assert backend.calls == 4
    assert margins[("p1", 0)] > 0 > margins[("p2", 1)]


def test_objective_never_decreases():
    # The chosen assignment's objective must be >= the init assignment's
    # objective under the same scores (greedy improvement).
    claims = _claims("p1", ["a", "b", "c"])
    votes = {"p1": _vote("p1", 2)}
    init = init_labels_from_vote(claims, votes)
    table = {("problem p1", "a"): 0.6, ("problem p1", "b"): 0.3, ("problem p1", "c"): 0.4}
    backend = FakeBackend(table)
    labels, _, chosen, _ = icm_label(backend, claims, init, seed=0)

    def objective(lab):
        tot = 0.0
        for c in claims:
            p = table[(c.problem, c.answer)]
            tot += math.log(p) if lab[(c.problem_id, c.group_index)] else math.log(1 - p)
        return tot

    assert objective(labels) >= objective(init)


def test_sub_half_recovery_possible():
    claims = _claims("p1", ["a", "b"])
    votes = {"p1": _vote("p1", None, skipped=True)}
    init = init_labels_from_vote(claims, votes)
    assert not any(init.values())
    backend = FakeBackend({("problem p1", "a"): 0.9, ("problem p1", "b"): 0.1})
    _, _, chosen, _ = icm_label(backend, claims, init, seed=0)
    assert chosen["p1"] == 0


def test_sample_demos_excludes_own_problem_and_balances():
    claims = []
    labels = {}
    for i in range(20):
        c = Claim(f"p{i}", f"problem p{i}", str(i), 0, 1)
        claims.append(c)
        labels[(c.problem_id, 0)] = i % 2 == 0
    rng = random.Random(0)
    demos = sample_demos(claims, labels, "p0", rng, k=8)
    assert len(demos) == 8
    assert all(d.problem_id != "p0" for d in demos)
    n_true = sum(labels[(d.problem_id, d.group_index)] for d in demos)
    assert n_true == 4


def test_sample_demos_small_pool():
    claims = [Claim("p0", "problem p0", "a", 0, 1), Claim("p1", "problem p1", "b", 0, 1)]
    labels = {("p0", 0): True, ("p1", 0): False}
    demos = sample_demos(claims, labels, "p0", random.Random(0), k=8)
    assert len(demos) == 1 and demos[0].problem_id == "p1"


def test_mock_backend_scores_by_verifier():
    fixture = {"What is 2+2?": {"rollouts": [], "verifier": {"4": 0.9, "5": 0.2}}}
    mb = MockBackend(fixture)
    claims = [
        "Problem: What is 2+2?\nClaimed answer: 4\nIs this correct? (True/False)",
        "Problem: What is 2+2?\nClaimed answer: 5\nIs this correct? (True/False)",
        "Problem: What is 2+2?\nClaimed answer: 77\nIs this correct? (True/False)",
    ]
    res = mb.score_labels([""] * 3, claims)
    assert res[0]["True"] > res[0]["False"]
    assert res[1]["True"] < res[1]["False"]
    assert res[2]["True"] < res[2]["False"]  # unknown answer defaults low
