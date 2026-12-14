"""Summarize signed-area runs, selecting learning rates at the training length."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .train import cell_run_name_from_row

ARM_ORDER = ("step2-gdn2", "step2-gdn", "step2-mamba2", "d1-gdn2", "d1-gdn", "d1-mamba2", "attn")
THRESHOLD = 0.5
EVAL_LENGTHS = (256, 512, 1024)


def _read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _run_key(row):
    return cell_run_name_from_row(row), int(row["steps"])


def _score(value):
    if value in (None, ""):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _annotate(row, root, probes):
    name, steps = _run_key(row)
    log = root / "logs" / f"{name}.jsonl"
    curve = []
    if log.exists():
        with log.open() as stream:
            curve = [json.loads(line) for line in stream if line.strip()]
        curve = [rec for rec in curve if rec["step"] <= steps]

    train = int(row["train_L"])
    key = f"r2_{train}"
    scores = [(rec["step"], rec[key]) for rec in curve if key in rec]
    row["crossing"] = next((str(step) for step, r2 in scores if r2 > THRESHOLD),
                           "never" if scores else "—")

    # The original grids saved transfer scores to CSV and training scores to
    # JSONL. A checkpoint probe can fill gaps in the older logs.
    final = curve[-1] if curve else {}
    for length in {train, *EVAL_LENGTHS}:
        for law, prefix in (("brownian", "r2"), ("same_sigma", "r2ss")):
            metric = f"{prefix}_{length}"
            value = _score(row.get(metric))
            if value is None:
                value = _score(probes.get((name, steps, law, length)))
            if value is None:
                value = _score(final.get(metric))
            row[metric] = value


def _selected(rows, key):
    """Use only training-length scores. Prefer complete runs and lower LR on ties."""
    groups = defaultdict(list)
    for row in rows:
        groups[float(row["lr"])].append(row)
    eligible = [cells for cells in groups.values() if all(c[key] is not None for c in cells)]
    return max(eligible, default=None, key=lambda cells: (
        len(cells), fmean(c[key] for c in cells), -float(cells[0]["lr"])))


def _fmt(value):
    return "—" if value is None else f"{value:+.3f}"


def _table(headers, rows):
    yield "| " + " | ".join(headers) + " |"
    yield "|" + "---|" * len(headers)
    for row in rows:
        yield "| " + " | ".join(row) + " |"
    yield ""


def _section(supervision, steps, train, rows):
    key = f"r2_{train}"
    lengths = [train, *(length for length in EVAL_LENGTHS if length != train)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    arms = [a for a in ARM_ORDER if a in groups] + sorted(groups.keys() - set(ARM_ORDER))
    selected = {arm: _selected(groups[arm], key) for arm in arms}

    label = "Per-position" if supervision == "per_position" else "Final-position"
    yield f"## {label} supervision, {steps:,} steps, L = {train}"
    yield ""
    yield ("Each model uses the learning rate with the highest mean final R² at the training "
           "length. Rates with missing training scores are excluded. If seed counts differ, "
           "the largest group takes priority. Ties favor the lower rate. A dash indicates missing data.")
    yield ""

    def summary(prefix, columns):
        headers = ["Model", "LR", "Seeds", "Parameters", *(f"{prefix}@{n}" for n in columns)]
        body = []
        for arm, cells in selected.items():
            if cells is None:
                continue
            means = []
            for n in columns:
                values = [c[f"{prefix}_{n}"] for c in cells]
                means.append("—" if None in values else _fmt(fmean(values)))
            body.append([arm, cells[0]["lr"], str(len(cells)), cells[0]["params"], *means])
        yield from _table(headers, body)

    yield "### Brownian increments"
    yield ""
    yield "The increment standard deviation is 1/√L. Each column reports the mean final R²."
    yield ""
    yield from summary("r2", lengths)
    transfer = [n for n in lengths[1:] if any(r[f"r2ss_{n}"] is not None for r in rows)]
    if transfer:
        yield "### Fixed increment scale"
        yield ""
        yield f"The standard deviation stays at 1/√{train}. The selected learning rates are unchanged."
        yield ""
        yield from summary("r2ss", transfer)

    yield "### Per-seed results"
    yield ""
    yield f"The last column gives the first logged step with R² > {THRESHOLD} at L = {train}."
    yield ""
    headers = ["Model", "Seed", "LR", *(f"r2@{n}" for n in lengths), "First crossing"]
    body = []
    for arm in arms:
        for row in sorted(groups[arm], key=lambda r: (float(r["lr"]), int(r["seed"]))):
            body.append([arm, row["seed"], row["lr"], *(_fmt(row[f"r2_{n}"]) for n in lengths),
                         row["crossing"]])
    yield from _table(headers, body)


def write_report(out_dir):
    root = Path(out_dir)
    probes = {}
    if (root / "probe.csv").exists():
        for row in _read_csv(root / "probe.csv"):
            probes[(*_run_key(row), row["law"], int(row["L"]))] = row["r2"]

    strata = defaultdict(list)
    for row in _read_csv(root / "results.csv"):
        _annotate(row, root, probes)
        strata[row.get("supervision", "final"), int(row["steps"]), int(row["train_L"])].append(row)

    lines = ["# Signed-area length transfer", "",
             "Each model predicts the signed area of a two-dimensional random walk. "
             "Scores use the final position of held-out sequences.", ""]
    for group, rows in sorted(strata.items()):
        lines.extend(_section(*group, rows))
    lines.append("Source data include [run summaries](results.csv) and [training curves](logs/).")
    if probes:
        lines.append("Additional evaluations are in [probe.csv](probe.csv).")
    path = root / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    write_report(parser.parse_args().out_dir)
