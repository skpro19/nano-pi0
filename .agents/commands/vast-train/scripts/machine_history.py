"""Local, machine-scoped evidence from completed Vast provisioning gates."""

import json
import math
import os
from pathlib import Path
import time

from policy import COOLDOWN_SECONDS, SUCCESS_SECONDS
from workflow_common import lock


def record_result(*, directory: Path, machine: int, outcome: str, **measurements: float) -> None:
    """Append only gate outcomes and measurements, never raw provider or SSH output."""
    row = dict(timestamp=time.time(), machine_id=machine, outcome=outcome, **measurements)
    with lock(directory / "history.lock"):
        with (directory / "machine-history.jsonl").open("a") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())


def recent_results(*, directory: Path, epoch: float) -> dict[int, dict]:
    """Use the latest confirmed outcome per machine; ignore corrupt or stale evidence."""
    path = directory / "machine-history.jsonl"
    latest = {}
    totals = {}
    if not path.exists():
        return latest
    with path.open(errors="replace") as file:
        for line in file:
            try:
                row = json.loads(line)
                machine, outcome, timestamp = row["machine_id"], row["outcome"], row["timestamp"]
                if type(machine) is not int or machine <= 0 or type(timestamp) not in (float, int):
                    continue
                if not 0 < timestamp <= epoch:
                    continue
                if outcome == "passed":
                    values = [row[key] for key in ("upload_kbps", "latency_ms", "pcie_gbps", "startup_seconds")]
                    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
                        continue
                elif outcome not in COOLDOWN_SECONDS:
                    continue
                if epoch - timestamp < SUCCESS_SECONDS:
                    counts = totals.setdefault(machine, [0, 0])
                    counts[0] += int(outcome == 'passed')
                    counts[1] += 1
                if timestamp >= latest.get(machine, {}).get("timestamp", 0):
                    latest[machine] = row
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
    # An expired failure must not resurrect an earlier success bonus.
    recent = {machine: row for machine, row in latest.items()
              if epoch - row['timestamp'] < COOLDOWN_SECONDS.get(row['outcome'], SUCCESS_SECONDS)}
    for machine, result in recent.items():
        passed, attempts = totals[machine]
        result['success_rate'] = passed / attempts
    return recent
