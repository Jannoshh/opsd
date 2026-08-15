"""Download math problems with verifiable gold answers into data/problems.jsonl.

Usage: python scripts/prepare_data.py --n 300 --out data/problems.jsonl
Requires network access to huggingface.co (also runnable remotely via
`modal run modal_app.py --stage data`).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from icm_uopsd.dataprep import prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="data/problems.jsonl")
    args = ap.parse_args()
    prepare(args.n, args.out)


if __name__ == "__main__":
    main()
