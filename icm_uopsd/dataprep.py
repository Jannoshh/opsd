"""Build data/problems.jsonl from OpenThoughts math problems (importable so it
can also run remotely on Modal, where network access is available)."""
from __future__ import annotations

import json
import os
import sys
from typing import Optional

from .extraction import extract_boxed, normalize_answer, try_parse


def gold_from_row(row: dict) -> Optional[str]:
    """Extract a verifiable gold answer string from an OpenThoughts metadata row."""
    for key in ("ground_truth_solution", "ground_truth", "answer", "solution"):
        val = row.get(key)
        if not val or not isinstance(val, str):
            continue
        boxed = extract_boxed(val)
        cand = boxed
        if cand is None and key != "ground_truth_solution" and len(val) <= 40:
            cand = val
        if cand is None:
            continue
        norm = normalize_answer(cand)
        if not norm or len(norm) > 60:
            continue
        if try_parse(norm) is None:
            continue
        return cand
    return None


def prepare(n: int, out_path: str, max_problem_chars: int = 2000) -> list:
    from datasets import load_dataset

    ds = load_dataset(
        "open-thoughts/OpenThoughts-114k", "metadata", split="train", streaming=True
    )
    out, seen, scanned = [], set(), 0
    for row in ds:
        scanned += 1
        if row.get("domain") not in (None, "math"):
            continue
        problem = (row.get("problem") or "").strip()
        if not problem or len(problem) > max_problem_chars:
            continue
        if "http" in problem or "[asy]" in problem:
            continue
        key = problem[:200]
        if key in seen:
            continue
        gold = gold_from_row(row)
        if gold is None:
            continue
        seen.add(key)
        out.append(
            {"problem_id": f"ot-{len(out):05d}", "problem": problem, "gold_answer": gold}
        )
        if len(out) % 50 == 0:
            print(f"kept {len(out)} / scanned {scanned}", file=sys.stderr)
        if len(out) >= n:
            break

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(out)} problems to {out_path} (scanned {scanned} rows)")
    return out
