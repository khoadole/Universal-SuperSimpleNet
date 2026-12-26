"""GPU-hour ledger. Every GPU job appends one line, including failed ones."""
import csv
import os
import time
from pathlib import Path

LEDGER = Path(os.environ.get("USSN_LEDGER", "docs/research/gpu_ledger.csv"))
BUDGET_H = 72.0


def used_hours():
    if not LEDGER.exists():
        return 0.0
    with open(LEDGER) as fh:
        return sum(float(r["hours"]) for r in csv.DictReader(fh))


def log_gpu(run, kind, seconds):
    new = not LEDGER.exists()
    with open(LEDGER, "a", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if new:
            w.writerow(["finished", "run", "kind", "hours"])
        w.writerow([time.strftime("%F %T"), run, kind, f"{seconds / 3600:.4f}"])


def check_budget(needed_h):
    used = used_hours()
    if used + needed_h > BUDGET_H:
        raise SystemExit(f"GPU budget: {used:.1f} h used + {needed_h:.1f} h needed > {BUDGET_H} h")
    return used
