"""Stage functions: rollout -> label -> report. Each stage checkpoints JSONL
into out_dir and is idempotent/resumable (rollouts resume per problem)."""
from __future__ import annotations

import json
import os
import time
from typing import Optional

from .extraction import canonical_groups, extract_boxed
from .icm import build_claims, icm_label, init_labels_from_vote
from .prompts import ROLLOUT_PROMPT
from .report import build_report
from .vote import VoteResult, plurality_vote

N_ROLLOUTS = 8
SAMPLING = {"n": N_ROLLOUTS, "temperature": 1.1, "top_p": 0.95, "top_k": 20, "max_tokens": 4096}


def read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path: str, records: list):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_text(path: str, text: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def load_problems(path: str, limit: Optional[int] = None) -> list:
    problems = read_jsonl(path)
    if limit:
        problems = problems[:limit]
    return problems


def _bump_stats(out_dir: str, stage: str, wall_clock: float, forward_passes: int, **extra):
    path = os.path.join(out_dir, f"stats_{stage}.json")
    stats = {"wall_clock_s": 0.0, "forward_passes": 0}
    if os.path.exists(path):
        with open(path) as f:
            stats.update(json.load(f))
    stats["wall_clock_s"] += wall_clock
    stats["forward_passes"] += forward_passes
    stats.update(extra)
    write_text(path, json.dumps(stats, indent=2))
    return stats


def stage_rollout(
    backend,
    problems: list,
    out_dir: str,
    chunk_size: int = 16,
    on_checkpoint=None,
) -> str:
    """Generate N_ROLLOUTS rollouts per problem; extract boxed answers.
    Resumes: problems already in rollouts.jsonl are skipped."""
    path = os.path.join(out_dir, "rollouts.jsonl")
    done = {r["problem_id"] for r in read_jsonl(path)}
    todo = [p for p in problems if p["problem_id"] not in done]
    print(f"[rollout] {len(done)} done, {len(todo)} to go")
    t0 = time.time()
    n_forward = 0
    for i in range(0, len(todo), chunk_size):
        chunk = todo[i : i + chunk_size]
        prompts = [ROLLOUT_PROMPT.format(problem=p["problem"]) for p in chunk]
        gens = backend.generate(prompts, dict(SAMPLING))
        records = []
        for p, completions in zip(chunk, gens):
            rollouts = []
            for text in completions:
                raw = extract_boxed(text)
                rollouts.append({"text": text, "answer_raw": raw, "valid": raw is not None})
            records.append(
                {
                    "problem_id": p["problem_id"],
                    "problem": p["problem"],
                    "gold_answer": p["gold_answer"],
                    "rollouts": rollouts,
                }
            )
        append_jsonl(path, records)
        n_forward += len(chunk) * N_ROLLOUTS
        if on_checkpoint:
            on_checkpoint()
        print(f"[rollout] {len(done) + i + len(chunk)}/{len(problems)} problems")
    _bump_stats(out_dir, "rollout", time.time() - t0, n_forward, n_problems=len(problems))
    return path


def stage_label(backend, out_dir: str, seed: int = 0, tau: float = 0.5, on_checkpoint=None) -> str:
    """Canonicalize answers, vote, then ICM-lite. Writes labels.jsonl."""
    rollout_recs = read_jsonl(os.path.join(out_dir, "rollouts.jsonl"))
    if not rollout_recs:
        raise RuntimeError("no rollouts.jsonl found; run --stage rollout first")
    t0 = time.time()

    all_claims, vote_by_pid, meta_by_pid = [], {}, {}
    for rec in rollout_recs:
        pid = rec["problem_id"]
        raws = [r["answer_raw"] for r in rec["rollouts"]]
        assign, reps = canonical_groups(raws)
        vote = plurality_vote(assign, reps, len(raws), pid, seed=seed, tau=tau)
        vote_by_pid[pid] = vote
        claims = build_claims(pid, rec["problem"], reps, vote.counts)
        all_claims.extend(claims)
        meta_by_pid[pid] = {"rec": rec, "reps": reps, "claims": claims}

    init_labels = init_labels_from_vote(all_claims, vote_by_pid)
    final_labels, margins, chosen_by_pid, n_forward = icm_label(
        backend, all_claims, init_labels, seed=seed
    )

    records = []
    for rec in rollout_recs:
        pid = rec["problem_id"]
        vote = vote_by_pid[pid]
        meta = meta_by_pid[pid]
        icm_g = chosen_by_pid.get(pid)
        icm_answer = meta["reps"][icm_g] if icm_g is not None else None
        records.append(
            {
                "problem_id": pid,
                "gold_answer": rec["gold_answer"],
                "consensus": vote.consensus,
                "n_valid": vote.n_valid,
                "tie_broken": vote.tie_broken,
                "vote": {
                    "answer": None if vote.skipped else vote.answer,
                    "raw_answer": vote.answer,
                    "skipped": vote.skipped,
                },
                "icm": {"answer": icm_answer},
                "claims": [
                    {
                        "answer": c.answer,
                        "votes": c.votes,
                        "init_label": init_labels[(pid, c.group_index)],
                        "final_label": final_labels.get((pid, c.group_index), False),
                        "margin": margins.get((pid, c.group_index)),
                    }
                    for c in meta["claims"]
                ],
            }
        )
    path = os.path.join(out_dir, "labels.jsonl")
    if os.path.exists(path):
        os.remove(path)
    append_jsonl(path, records)
    if on_checkpoint:
        on_checkpoint()
    _bump_stats(out_dir, "label", time.time() - t0, n_forward, n_claims=len(all_claims))
    return path


def stage_report(out_dir: str, on_checkpoint=None) -> str:
    labels = read_jsonl(os.path.join(out_dir, "labels.jsonl"))
    if not labels:
        raise RuntimeError("no labels.jsonl found; run --stage label first")
    stats = {}
    for stage in ("rollout", "label"):
        p = os.path.join(out_dir, f"stats_{stage}.json")
        if os.path.exists(p):
            with open(p) as f:
                stats[stage] = json.load(f)
    text = build_report(labels, stats)
    path = os.path.join(out_dir, "report.md")
    write_text(path, text)
    if on_checkpoint:
        on_checkpoint()
    print(text)
    return path
