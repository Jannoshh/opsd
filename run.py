"""CLI for the vote-vs-ICM pseudo-labeling experiment.

Examples:
  python run.py --stage all --backend mock --data data/mock_problems.jsonl --out runs/smoke
  python run.py --stage rollout --backend vllm --data data/problems.jsonl --out runs/full
"""
from __future__ import annotations

import argparse
import os
import shutil


def build_backend(name: str, model: str):
    if name == "mock":
        from icm_uopsd.backends import MockBackend
        from icm_uopsd.mockdata import build_fixture

        return MockBackend(build_fixture())
    if name == "vllm":
        from icm_uopsd.backends import VLLMBackend

        return VLLMBackend(model)
    raise ValueError(f"unknown backend {name}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rollout", "label", "report", "all"], required=True)
    ap.add_argument("--backend", choices=["mock", "vllm"], default="mock")
    ap.add_argument("--data", default="data/problems.jsonl")
    ap.add_argument("--out", default="runs/dev")
    ap.add_argument("--limit", type=int, default=0, help="cap number of problems")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--force", action="store_true", help="delete out dir first")
    args = ap.parse_args(argv)

    if args.force and os.path.isdir(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    from icm_uopsd import pipeline

    stages = [args.stage] if args.stage != "all" else ["rollout", "label", "report"]
    backend = None
    if "rollout" in stages or "label" in stages:
        backend = build_backend(args.backend, args.model)

    for stage in stages:
        if stage == "rollout":
            problems = pipeline.load_problems(args.data, args.limit or None)
            pipeline.stage_rollout(backend, problems, args.out)
        elif stage == "label":
            pipeline.stage_label(backend, args.out, seed=args.seed)
        elif stage == "report":
            pipeline.stage_report(args.out)


if __name__ == "__main__":
    main()
