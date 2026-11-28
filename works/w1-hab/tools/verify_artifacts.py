#!/usr/bin/env python3
"""Read-only consistency check for W1-HAB output artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path("."))
    project = parser.parse_args().project.resolve()
    metrics_path = project / "out" / "metrics.json"
    factors_path = project / "out" / "factors.csv"
    if not metrics_path.is_file() or not factors_path.is_file():
        fail("expected out/metrics.json and out/factors.csv")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    required_metrics = {"target", "roc_auc_test", "roc_auc_baseline_test", "seed"}
    missing = required_metrics.difference(metrics)
    if missing:
        fail(f"metrics.json lacks: {', '.join(sorted(missing))}")
    for key in ("roc_auc_test", "roc_auc_baseline_test"):
        if not 0 <= float(metrics[key]) <= 1:
            fail(f"{key} must be in [0, 1]")

    with factors_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required_columns = {
        "factor_block",
        "importance_auc_drop",
        "importance_ci_95_low",
        "importance_ci_95_high",
    }
    if not rows or not required_columns.issubset(rows[0]):
        fail("factors.csv lacks factor-importance columns")
    for row in rows:
        if float(row["importance_ci_95_low"]) > float(row["importance_ci_95_high"]):
            fail(f"invalid confidence interval for {row['factor_block']}")

    try:
        root = subprocess.check_output(
            ["git", "-C", str(project), "rev-parse", "--show-toplevel"], text=True
        ).strip()
        rel = project.relative_to(Path(root))
        tracked = subprocess.check_output(
            ["git", "-C", root, "ls-files", "--", *(str(rel / item) for item in ("data/raw", "data/interim", "data/processed"))],
            text=True,
        ).strip()
        if tracked:
            fail(f"generated data is tracked by Git: {tracked.splitlines()[0]}")
    except subprocess.CalledProcessError:
        pass
    except ValueError:
        pass

    print(f"OK: {metrics['target']}; {len(rows)} blocks; test AUC={metrics['roc_auc_test']}")


if __name__ == "__main__":
    main()
