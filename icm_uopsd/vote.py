"""Plurality vote over canonicalized rollout answers."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VoteResult:
    answer: Optional[str]  # representative raw answer of the winning group (None if no valid rollouts)
    group_index: Optional[int]
    consensus: float  # agreeing / n_rollouts (invalid rollouts count in the denominator)
    skipped: bool  # True if consensus < tau: vote produces no label
    n_valid: int
    counts: dict = field(default_factory=dict)
    tie_broken: bool = False


def plurality_vote(
    assign: list,
    reps: list,
    n_rollouts: int,
    problem_id: str,
    seed: int = 0,
    tau: float = 0.5,
) -> VoteResult:
    counts = Counter(g for g in assign if g is not None)
    n_valid = sum(counts.values())
    if not counts:
        return VoteResult(None, None, 0.0, True, 0, {})
    top = max(counts.values())
    tied = sorted(g for g, c in counts.items() if c == top)
    rng = random.Random(f"{seed}:{problem_id}")
    g = tied[0] if len(tied) == 1 else rng.choice(tied)
    consensus = top / n_rollouts
    return VoteResult(
        answer=reps[g],
        group_index=g,
        consensus=consensus,
        skipped=consensus < tau,
        n_valid=n_valid,
        counts=dict(counts),
        tie_broken=len(tied) > 1,
    )
