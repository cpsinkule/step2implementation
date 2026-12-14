"""CLI: probe saved signed-area checkpoints, then regenerate REPORT.md.

    python scripts/probe_eval.py results_pp2
    python scripts/probe_eval.py results_pp --no-report

If ``ckpt/*.final.pt`` are absent (gitignored), this exits 0 after printing
why, and ``python -m src.report <dir>`` still rebuilds the log-based table.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.probe import probe_dir
from src.report import write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()
    probe_dir(args.out_dir, torch.device(args.device))
    if not args.no_report:
        write_report(Path(args.out_dir))


if __name__ == "__main__":
    main()
