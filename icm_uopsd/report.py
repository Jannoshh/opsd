"""Stratified accuracy report: vote vs ICM-lite labels against gold answers."""
from __future__ import annotations

from .extraction import answers_equal

BANDS = ["1.0", "[0.75,1)", "[0.5,0.75)", "(0,0.5)", "none"]


def band_of(consensus: float, n_valid: int) -> str:
    if n_valid == 0:
        return "none"
    if consensus >= 1.0:
        return "1.0"
    if consensus >= 0.75:
        return "[0.75,1)"
    if consensus >= 0.5:
        return "[0.5,0.75)"
    return "(0,0.5)"


def _is_correct(answer, gold) -> bool:
    return answer is not None and answers_equal(answer, gold)


def analyze(label_records: list) -> dict:
    per_band = {
        b: {"n": 0, "vote_labeled": 0, "vote_correct": 0, "icm_labeled": 0, "icm_correct": 0}
        for b in BANDS
    }
    summary = {
        "recovered_correct": 0,
        "recovered_incorrect": 0,
        "wrong_majority_flipped_correct": 0,
        "correct_majority_broken": 0,
        "wrong_majority_dropped": 0,
    }
    for rec in label_records:
        gold = rec["gold_answer"]
        b = band_of(rec["consensus"], rec["n_valid"])
        row = per_band[b]
        row["n"] += 1

        vote_ans = rec["vote"]["answer"]
        icm_ans = rec["icm"]["answer"]
        vote_ok = _is_correct(vote_ans, gold)
        icm_ok = _is_correct(icm_ans, gold)

        if vote_ans is not None:
            row["vote_labeled"] += 1
            row["vote_correct"] += int(vote_ok)
        if icm_ans is not None:
            row["icm_labeled"] += 1
            row["icm_correct"] += int(icm_ok)

        if vote_ans is None and rec["n_valid"] > 0 and icm_ans is not None:
            summary["recovered_correct" if icm_ok else "recovered_incorrect"] += 1
        if vote_ans is not None and not vote_ok:
            if icm_ans is not None and icm_ok:
                summary["wrong_majority_flipped_correct"] += 1
            elif icm_ans is None:
                summary["wrong_majority_dropped"] += 1
        if vote_ans is not None and vote_ok and not icm_ok:
            summary["correct_majority_broken"] += 1
    return {"per_band": per_band, "summary": summary}


def _pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den else "—"


def build_report(label_records: list, stats: dict) -> str:
    a = analyze(label_records)
    per_band, summary = a["per_band"], a["summary"]

    lines = [
        "# Vote vs ICM-lite pseudo-labels",
        "",
        f"Problems: {len(label_records)}",
        "",
        "| Consensus band | n | Vote coverage | Vote acc | ICM coverage | ICM acc |",
        "|---|---|---|---|---|---|",
    ]
    total = {"n": 0, "vote_labeled": 0, "vote_correct": 0, "icm_labeled": 0, "icm_correct": 0}
    for b in BANDS:
        r = per_band[b]
        for k in total:
            total[k] += r[k]
        lines.append(
            f"| {b} | {r['n']} | {_pct(r['vote_labeled'], r['n'])} | "
            f"{_pct(r['vote_correct'], r['vote_labeled'])} | "
            f"{_pct(r['icm_labeled'], r['n'])} | {_pct(r['icm_correct'], r['icm_labeled'])} |"
        )
    r = total
    lines.append(
        f"| **all** | {r['n']} | {_pct(r['vote_labeled'], r['n'])} | "
        f"{_pct(r['vote_correct'], r['vote_labeled'])} | "
        f"{_pct(r['icm_labeled'], r['n'])} | {_pct(r['icm_correct'], r['icm_labeled'])} |"
    )
    lines += [
        "",
        "## ICM vs vote deltas",
        "",
        f"- Sub-0.5 recoveries (vote skipped, ICM labeled): "
        f"{summary['recovered_correct']} correct, {summary['recovered_incorrect']} incorrect",
        f"- Wrong majorities flipped correct: {summary['wrong_majority_flipped_correct']}",
        f"- Wrong majorities dropped (ICM removed label, no replacement): "
        f"{summary['wrong_majority_dropped']}",
        f"- Correct majorities broken: {summary['correct_majority_broken']}",
        "",
        "## Cost",
        "",
    ]
    for stage in ("rollout", "label"):
        s = stats.get(stage)
        if s:
            extra = ""
            if s.get("gpu"):
                extra = f", gpu={s['gpu']}"
            lines.append(
                f"- {stage}: {s['forward_passes']} forward passes, "
                f"{s['wall_clock_s']:.1f}s wall-clock{extra}"
            )
    lines.append("")
    return "\n".join(lines)
