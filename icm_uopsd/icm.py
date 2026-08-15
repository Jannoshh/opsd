"""ICM-lite labeling: mutual predictability scoring with a hard one-True-per-problem
constraint and a single greedy improvement pass initialized from the vote.

Per the ICM paper, labels are scored by P(label | other labeled claims) using
few-shot demonstrations (K=8 here). The greedy pass is coordinate ascent per
problem: given scores computed against the vote-initialized labeling, each
problem's claims are reassigned to the labeling (all-False, or exactly one True)
that maximizes the summed label logprob. Promotion therefore demotes the
incumbent True automatically, and the constraint can never be violated.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .prompts import CLAIM_TEMPLATE, demo_block


@dataclass
class Claim:
    problem_id: str
    problem: str
    answer: str  # representative raw answer string
    group_index: int
    votes: int  # rollouts agreeing with this answer


def build_claims(problem_id, problem, reps, counts) -> list:
    """One claim per distinct valid answer group of a problem."""
    return [
        Claim(problem_id, problem, reps[g], g, counts.get(g, 0))
        for g in range(len(reps))
    ]


def init_labels_from_vote(claims: list, vote_by_pid: dict) -> dict:
    """(problem_id, group_index) -> bool. Voted answer True unless the vote was
    skipped (consensus < tau), everything else False."""
    labels = {}
    for c in claims:
        v = vote_by_pid[c.problem_id]
        labels[(c.problem_id, c.group_index)] = (
            not v.skipped and v.group_index == c.group_index
        )
    return labels


def sample_demos(
    claims: list, labels: dict, exclude_pid: str, rng: random.Random, k: int = 8
) -> list:
    """Sample up to k demonstration claims from other problems, balanced between
    True and False labels when possible."""
    pool_true, pool_false = [], []
    for c in claims:
        if c.problem_id == exclude_pid:
            continue
        (pool_true if labels[(c.problem_id, c.group_index)] else pool_false).append(c)
    half = k // 2
    take_t = rng.sample(pool_true, min(half, len(pool_true)))
    take_f = rng.sample(pool_false, min(half, len(pool_false)))
    demos = take_t + take_f
    remainder = [c for c in pool_true + pool_false if c not in demos]
    if len(demos) < k and remainder:
        demos += rng.sample(remainder, min(k - len(demos), len(remainder)))
    rng.shuffle(demos)
    return demos


def _best_assignment(scored: list) -> tuple:
    """scored: [(claim, lp_true, lp_false)]. Return (chosen group_index or None,
    objective) maximizing sum of chosen-label logprobs with at most one True."""
    all_false = sum(lf for _, _, lf in scored)
    best_obj, best_g = all_false, None
    for c, lt, lf in scored:
        obj = all_false - lf + lt
        if obj > best_obj:
            best_obj, best_g = obj, c.group_index
    return best_g, best_obj


def icm_label(backend, claims: list, init_labels: dict, seed: int = 0):
    """One greedy improvement pass over all claims.

    Returns (labels, margins, chosen_by_pid, n_forward):
      labels: (pid, group) -> bool, at most one True per problem
      margins: (pid, group) -> lp_true - lp_false
      chosen_by_pid: pid -> group_index or None
    """
    contexts, texts = [], []
    for c in claims:
        rng = random.Random(f"{seed}:demos:{c.problem_id}:{c.group_index}")
        demos = sample_demos(claims, init_labels, c.problem_id, rng)
        contexts.append(
            "".join(
                demo_block(d.problem, d.answer, init_labels[(d.problem_id, d.group_index)])
                for d in demos
            )
        )
        texts.append(CLAIM_TEMPLATE.format(problem=c.problem, answer=c.answer))

    scores = backend.score_labels(contexts, texts) if claims else []
    n_forward = len(claims)

    margins = {}
    by_pid: dict = {}
    for c, s in zip(claims, scores):
        margins[(c.problem_id, c.group_index)] = s["True"] - s["False"]
        by_pid.setdefault(c.problem_id, []).append((c, s["True"], s["False"]))

    labels, chosen_by_pid = {}, {}
    for pid, scored in by_pid.items():
        g, _ = _best_assignment(scored)
        chosen_by_pid[pid] = g
        for c, _, _ in scored:
            labels[(c.problem_id, c.group_index)] = c.group_index == g
    return labels, margins, chosen_by_pid, n_forward
