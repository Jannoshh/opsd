"""Deterministic synthetic fixture (~33 problems) for local end-to-end runs.

Categories cover every row of the report:
  U: unanimous correct (incl. one latex-variant grouping case)
  W: unanimous wrong (verifier demotes one -> coverage drop)
  H: 6/8 correct (one broken by a confused verifier)
  M: 5/8 correct (incl. a sqrt-equivalence grouping case)
  F: 5/8 wrong with gold in minority (some flipped correct, one kept, one dropped)
  S: sub-0.5 splits with gold present (recoveries correct + incorrect + none)
  I: all rollouts invalid
  T: 4/4 ties (seeded tie-break; ICM lands on gold)

Verifier p_true values are tuned so ICM-lite recovers some (not all) vote
failures under the per-problem argmax with the one-True constraint.
"""
from __future__ import annotations

import json
import sys


def _rollout(ans) -> str:
    if ans is None:
        return "I worked on this but could not settle on a final answer."
    return f"Let me think step by step. Therefore the final answer is \\boxed{{{ans}}}."


def _problem(i: int) -> tuple:
    a, b = 10 + 7 * i, 3 * i + 2
    return f"Compute {a} + {b}.", str(a + b)


def build_problems() -> list:
    """Returns records: {problem_id, problem, gold_answer, _rollout_answers, _verifier}."""
    out = []
    i = 0

    def add(pid, problem, gold, rollout_answers, verifier):
        assert len(rollout_answers) == 8, pid
        out.append(
            {
                "problem_id": pid,
                "problem": problem,
                "gold_answer": gold,
                "_rollout_answers": rollout_answers,
                "_verifier": verifier,
            }
        )

    # U1-U4: unanimous correct, verifier agrees
    for k in range(4):
        p, g = _problem(i); i += 1
        add(f"U{k+1}", p, g, [g] * 8, {g: 0.9})
    # U5: unanimous correct via latex-equivalent variants
    add("U5", "Compute 1/2 + 1/4.", "\\frac{3}{4}",
        ["\\frac{3}{4}"] * 4 + ["0.75"] * 4, {"\\frac{3}{4}": 0.9})

    # W1-W3: unanimous wrong. W1 demoted by verifier; W2, W3 kept wrong.
    for k, p_wrong in enumerate([0.15, 0.8, 0.6]):
        p, g = _problem(i); i += 1
        w = str(int(g) + 3)
        add(f"W{k+1}", p, g, [w] * 8, {w: p_wrong})

    # H1-H4: 6/8 correct. H4's verifier is confused and breaks the correct majority.
    for k in range(4):
        p, g = _problem(i); i += 1
        w = str(int(g) + 1)
        ver = {g: 0.85, w: 0.1} if k < 3 else {g: 0.2, w: 0.7}
        add(f"H{k+1}", p, g, [g] * 6 + [w] * 2, ver)

    # M1-M5: 5/8 correct (2 wrong, 1 invalid). M4 uses sqrt-equivalent variants.
    for k in range(5):
        p, g = _problem(i); i += 1
        w = str(int(g) + 2)
        if k == 3:
            p, g = "Compute \\sqrt{2} \\cdot 2.", "2\\sqrt{2}"
            rolls = ["2\\sqrt{2}"] * 3 + ["\\sqrt{8}"] * 2 + ["3", "3", None]
            add("M4", p, g, rolls, {g: 0.85, "3": 0.1})
            continue
        p_true = 0.55 if k == 4 else 0.85
        add(f"M{k+1}", p, g, [g] * 5 + [w] * 2 + [None], {g: p_true, w: 0.1})

    # F1-F5: 5/8 wrong, gold in 3-rollout minority.
    # F1-F3 flipped correct; F4 kept wrong; F5 dropped to all-False.
    vers = [
        {"g": 0.85, "w": 0.15}, {"g": 0.85, "w": 0.15}, {"g": 0.85, "w": 0.15},
        {"g": 0.3, "w": 0.75}, {"g": 0.4, "w": 0.45},
    ]
    for k, v in enumerate(vers):
        p, g = _problem(i); i += 1
        w = str(int(g) + 5)
        add(f"F{k+1}", p, g, [w] * 5 + [g] * 3, {g: v["g"], w: v["w"]})

    # S1-S6: sub-0.5 splits (3/8 top), gold present, vote skips.
    # S1-S3 recovered correct; S4 recovered incorrect; S5 stays unlabeled;
    # S6 recovered correct from the 2-rollout minority.
    for k in range(6):
        p, g = _problem(i); i += 1
        b_ans, c_ans = str(int(g) + 4), str(int(g) + 9)
        if k == 5:
            rolls = [b_ans] * 3 + [g] * 2 + [c_ans] + [None] * 2
        else:
            rolls = [g] * 3 + [b_ans] * 2 + [c_ans] + [None] * 2
        if k < 3:
            ver = {g: 0.85, b_ans: 0.1, c_ans: 0.1}
        elif k == 3:
            ver = {g: 0.3, b_ans: 0.8, c_ans: 0.1}
        elif k == 4:
            ver = {g: 0.2, b_ans: 0.15, c_ans: 0.1}
        else:
            ver = {g: 0.8, b_ans: 0.15, c_ans: 0.1}
        add(f"S{k+1}", p, g, rolls, ver)

    # I1-I2: all rollouts invalid.
    for k in range(2):
        p, g = _problem(i); i += 1
        add(f"I{k+1}", p, g, [None] * 8, {})

    # T1-T3: 4/4 ties, gold on one side; verifier knows the truth.
    for k in range(3):
        p, g = _problem(i); i += 1
        w = str(int(g) + 6)
        add(f"T{k+1}", p, g, [g] * 4 + [w] * 4, {g: 0.85, w: 0.1})

    return out


def build_fixture() -> dict:
    """MockBackend fixture: problem text -> rollouts + verifier beliefs."""
    fixture = {}
    for rec in build_problems():
        fixture[rec["problem"]] = {
            "rollouts": [_rollout(a) for a in rec["_rollout_answers"]],
            "verifier": dict(rec["_verifier"]),
        }
    return fixture


def write_problems(path: str):
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for rec in build_problems():
            f.write(
                json.dumps(
                    {
                        "problem_id": rec["problem_id"],
                        "problem": rec["problem"],
                        "gold_answer": rec["gold_answer"],
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/mock_problems.jsonl"
    write_problems(path)
    print(f"wrote {path}")
