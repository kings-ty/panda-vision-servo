"""Run directories: runs/<date>_<name>/ with config.yaml, metrics.json and raw.csv."""
import csv
import datetime as dt
import json
import subprocess
from pathlib import Path

import mujoco
import yaml

from . import REPO_ROOT


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout
    # runs/ holds outputs, not code, so a run being written does not count as a dirty tree.
    changed = [ln for ln in git("status", "--porcelain").splitlines() if not ln[3:].startswith("runs/")]
    return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(changed)}


def create_run(name: str, config: dict, root: Path | None = None) -> Path:
    git = git_state()  # before creating the run dir, which would itself make the tree dirty
    root = Path(root or REPO_ROOT / "runs")
    run = root / f"{dt.date.today():%Y-%m-%d}_{name}"
    i = 1
    while run.exists():
        i += 1
        run = root / f"{dt.date.today():%Y-%m-%d}_{name}_{i}"
    run.mkdir(parents=True)
    full = {"name": name, "git": git, "mujoco": mujoco.__version__, **config}
    (run / "config.yaml").write_text(yaml.safe_dump(full, sort_keys=False))
    return run


def write_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def write_rows(run: Path, rows: list[dict], name: str = "raw.csv") -> None:
    with open(run / name, "w", newline="") as f:
        # rows may carry different keys (A3: condition bookkeeping); missing cells are empty
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
