#!/usr/bin/env python3
"""Run the end-to-end DataLoader configuration benchmark on one host."""

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime
import html
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event, Thread
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_pi0.benchmarking import dataloader

CONFIG = dataloader.CONFIG_PATH


def parse_args(*, argv=None):
    """Accept the suite manifest and the internal fresh-child case arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case", help="Internal fresh-child case identifier")
    parser.add_argument("--run-name", help="Internal suite run identifier")
    args = parser.parse_args(argv)
    if (args.case is None) != (args.run_name is None):
        parser.error("--case and --run-name must be supplied together")
    return args


def _publish_json(*, path, value):
    temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu_inventory():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
             "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        return [line.strip() for line in output.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _meminfo():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")):
            key, amount, unit = line.split()
            if unit == "kB":
                values[key.removesuffix(":")] = int(amount) / 1024
    used = values.get("MemTotal", 0.0) - values.get("MemAvailable", 0.0)
    swap = values.get("SwapTotal", 0.0) - values.get("SwapFree", 0.0)
    return used, swap


def _shm_free_mib():
    try:
        stats = os.statvfs("/dev/shm")
        return stats.f_bavail * stats.f_frsize / (1024 * 1024)
    except OSError:
        return None


def _process_tree_rss_mib(pid):
    """Sum resident memory for this child and its direct DataLoader workers."""
    total = 0.0
    pids = {pid}
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[1]) == pid:
                    pids.add(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
        for item in pids:
            try:
                for line in Path(f"/proc/{item}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) / 1024
                        break
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return total


class _CaseMemoryMonitor:
    """Sample host and case process-tree memory from the parent while a child runs."""

    def __init__(self, *, pid):
        self.pid = pid
        self.stop = Event()
        used, _ = _meminfo()
        self.baseline_mib = used
        self.peak_host_mib = used
        self.peak_case_mib = _process_tree_rss_mib(pid)
        shm = _shm_free_mib()
        self.min_shm_free_mib = shm
        self.thread = Thread(target=self._run, daemon=True)

    def _sample(self):
        used, _ = _meminfo()
        self.peak_host_mib = max(self.peak_host_mib, used)
        self.peak_case_mib = max(self.peak_case_mib, _process_tree_rss_mib(self.pid))
        shm = _shm_free_mib()
        if shm is not None:
            self.min_shm_free_mib = (
                shm if self.min_shm_free_mib is None
                else min(self.min_shm_free_mib, shm)
            )

    def _run(self):
        while not self.stop.wait(1.0):
            self._sample()

    def start(self):
        self._sample()
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self._sample()
        return {
            "baseline_host_memory_mib": round(self.baseline_mib, 1),
            "peak_host_memory_mib": round(self.peak_host_mib, 1),
            "peak_case_memory_mib": round(self.peak_case_mib, 1),
            "min_shm_free_mib": None if self.min_shm_free_mib is None else round(self.min_shm_free_mib, 1),
        }


def _execute_case(*, config, run_name, case):
    """Run one fresh production training process with timing wrappers."""
    import torch
    from scripts import train

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    workload = copy.deepcopy(config["workload_config"])
    workload["num_workers"] = case["num_workers"]
    workload["pin_memory"] = case["pin_memory"]
    workload["persistent_workers"] = case["persistent_workers"]
    case_relative = f"{config['output_dir']}/{run_name}/cases/{case['id']}"
    workload["checkpoint"]["save_dir"] = f"{case_relative}/checkpoints"
    workload["tensorboard"]["log_dir"] = f"{config['tensorboard_log_dir']}/{run_name}/cases/{case['id']}"

    timings = {
        "validation_s": 0.0,
        "checkpoint_s": 0.0,
        "rollout_s": 0.0,
    }
    counts = {
        "updates": 0,
        "samples": 0,
        "validation_checks": 0,
        "checkpoint_saves": 0,
        "rollout_rounds": 0,
        "rollout_trials": 0,
        "rollout_simulator_steps": 0,
        "rollout_successes": 0,
    }
    metadata = {
        "loop_start": None,
        "loop_end": None,
        "batches_per_epoch": None,
        "epoch_boundaries": [],
    }

    original_build_data = train.build_data
    original_writer = train.tensorboard_writer
    original_validate = train.validate
    original_train_step = train.train_step
    original_evaluate = train.evaluate_rollouts
    original_save_step = train.CheckpointRun.save_step

    def build_data(*args, **kwargs):
        train_loader, val_loader, normalizer = original_build_data(*args, **kwargs)
        metadata["batches_per_epoch"] = len(train_loader)
        metadata["training_samples_per_epoch"] = len(train_loader.dataset)
        return train_loader, val_loader, normalizer

    @contextmanager
    def timed_writer(**kwargs):
        try:
            with original_writer(**kwargs) as writer:
                torch.cuda.synchronize()
                metadata["loop_start"] = time.perf_counter()
                yield writer
        finally:
            torch.cuda.synchronize()
            metadata["loop_end"] = time.perf_counter()

    def timed_validate(**kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original_validate(**kwargs)
        torch.cuda.synchronize()
        timings["validation_s"] += time.perf_counter() - start
        counts["validation_checks"] += 1
        return result

    def timed_train_step(**kwargs):
        batch = kwargs["batch"]
        step_before = kwargs["global_step"]
        batches = metadata["batches_per_epoch"]
        if step_before and batches and step_before % batches == 0:
            metadata["epoch_boundaries"].append(step_before)
        counts["samples"] += int(batch["actions"].shape[0])
        result = original_train_step(**kwargs)
        counts["updates"] += 1
        return result

    def timed_evaluate(**kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original_evaluate(**kwargs)
        torch.cuda.synchronize()
        timings["rollout_s"] += time.perf_counter() - start
        counts["rollout_rounds"] += 1
        counts["rollout_trials"] += len(result)
        counts["rollout_simulator_steps"] += sum(int(trial.get("steps", 0)) for trial in result)
        counts["rollout_successes"] += sum(1 for trial in result if trial.get("success"))
        return result

    def timed_save_step(self, *args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original_save_step(self, *args, **kwargs)
        torch.cuda.synchronize()
        timings["checkpoint_s"] += time.perf_counter() - start
        counts["checkpoint_saves"] += 1
        return result

    start = time.perf_counter()
    try:
        with patch.object(train, "build_data", build_data), \
                patch.object(train, "tensorboard_writer", timed_writer), \
                patch.object(train, "validate", timed_validate), \
                patch.object(train, "train_step", timed_train_step), \
                patch.object(train, "evaluate_rollouts", timed_evaluate), \
                patch.object(train.CheckpointRun, "save_step", timed_save_step):
            train.run_training(config=workload, device=torch.device("cuda"))
            torch.cuda.synchronize()
    finally:
        process_wall_s = time.perf_counter() - start

    if metadata["loop_start"] is None or metadata["loop_end"] is None:
        raise RuntimeError("Training loop did not start")
    setup_s = metadata["loop_start"] - start
    loop_wall_s = metadata["loop_end"] - metadata["loop_start"]
    training_only_s = loop_wall_s - timings["validation_s"] - timings["checkpoint_s"] - timings["rollout_s"]
    if training_only_s <= 0 or counts["updates"] != config["steps_per_case"]:
        raise RuntimeError(
            f"Invalid training measurements: training_only_s={training_only_s}, updates={counts['updates']}"
        )
    return {
        "id": case["id"],
        "status": "complete",
        "triple": {
            "num_workers": case["num_workers"],
            "pin_memory": case["pin_memory"],
            "persistent_workers": case["persistent_workers"],
        },
        "seed": case["seed"],
        "run_name": run_name,
        "total_wall_s": round(loop_wall_s, 6),
        "process_wall_s": round(process_wall_s, 6),
        "setup_s": round(setup_s, 6),
        "training_only_s": round(training_only_s, 6),
        "validation_s": round(timings["validation_s"], 6),
        "checkpoint_s": round(timings["checkpoint_s"], 6),
        "rollout_s": round(timings["rollout_s"], 6),
        **counts,
        "samples_per_s": round(counts["samples"] / training_only_s, 3),
        "updates_per_s": round(counts["updates"] / training_only_s, 3),
        "batches_per_epoch": metadata["batches_per_epoch"],
        "training_samples_per_epoch": metadata.get("training_samples_per_epoch"),
        "epoch_boundaries": metadata["epoch_boundaries"],
        "epochs_crossed": len(metadata["epoch_boundaries"]),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


def _load_records(*, path):
    records = []
    if not Path(path).is_file():
        return records
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _analysis(*, records, config, protocol):
    return dataloader.analyze_records(
        records=records,
        expected_cases=len(config["cases"]),
        run_name=protocol["run_name"],
    )


def _write_report(*, path, analysis, config, protocol):
    lines = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>DataLoader benchmark {html.escape(protocol['run_name'])}</title>",
        "<style>body{font:15px system-ui;margin:2rem}table{border-collapse:collapse}"
        "td,th{border:1px solid #bbb;padding:6px;text-align:right}td:first-child,th:first-child{text-align:left}</style>",
        "</head><body>",
        f"<h1>DataLoader end-to-end benchmark: {html.escape(protocol['run_name'])}</h1>",
        f"<p>Commit: <code>{html.escape(str(protocol.get('commit')))}</code> · "
        f"cases: {analysis['complete_cases']}/{analysis['expected_cases']} complete · "
        f"baseline: <code>{analysis['baseline_id']}</code></p>",
        "<p>Primary ranking: total wall time for 800 optimizer steps, including scheduled "
        "validation, checkpointing and rollouts. Throughput uses training-only elapsed time "
        "and actual sample counts.</p>",
        "<table><thead><tr><th>Case</th><th>Status</th><th>Workers</th><th>Pin</th>"
        "<th>Persist</th><th>Total wall s</th><th>Training s</th><th>Samples/s</th>"
        "<th>Validation s</th><th>Checkpoint s</th><th>Rollout s</th>"
        "<th>Simulator steps</th><th>Peak host MiB</th><th>Epochs crossed</th></tr></thead><tbody>",
    ]
    for row in analysis["ranking"]:
        triple = row["triple"]
        lines.append(
            "<tr>"
            f"<td>{html.escape(row['id'])}</td><td>{html.escape(row['status'])}</td>"
            f"<td>{triple['num_workers']}</td><td>{triple['pin_memory']}</td>"
            f"<td>{triple['persistent_workers']}</td><td>{row['total_wall_s']:.3f}</td>"
            f"<td>{row['training_only_s']:.3f}</td><td>{row['samples_per_s']:.3f}</td>"
            f"<td>{row['validation_s']:.3f}</td><td>{row['checkpoint_s']:.3f}</td>"
            f"<td>{row['rollout_s']:.3f}</td><td>{row['rollout_simulator_steps']}</td>"
            f"<td>{row['peak_host_memory_mib']:.1f}</td><td>{row['epochs_crossed']}</td>"
            "</tr>"
        )
    lines.append("</tbody></table>")
    if analysis["failures"]:
        lines.append("<h2>Failures</h2><ul>")
        for failure in analysis["failures"]:
            lines.append(
                f"<li><code>{html.escape(str(failure['id']))}</code>: "
                f"{html.escape(str(failure['status']))} — {html.escape(str(failure['error']))}</li>")
        lines.append("</ul>")
    lines.append("</body></html>")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_checksums(*, directory):
    """Hash every final evidence file except the checksum index itself."""
    directory = Path(directory)
    entries = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        entries.append(f"{dataloader.file_sha256(path)}  {path.relative_to(directory).as_posix()}")
    (directory / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")


def _run_suite(*, config, config_path):
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    suite_dir = ROOT / config["output_dir"] / run_name
    suite_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "mode": "dataloader",
        "run_name": run_name,
        "commit": _git_commit(),
        "config_path": str(config_path),
        "config_sha256": dataloader.file_sha256(config_path),
        "workload": config["workload"],
        "workload_sha256": config["workload_sha256"],
        "schedule_seed": config["schedule_seed"],
        "steps_per_case": config["steps_per_case"],
        "cases": config["cases"],
        "baseline_id": "w04-pin1-persist1",
        "output_dir": config["output_dir"],
        "tensorboard_log_dir": config["tensorboard_log_dir"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "gpus": _gpu_inventory(),
    }
    _publish_json(path=suite_dir / "protocol.json", value=protocol)
    # Publish immediately so backup discovery and watcher handoff do not wait for case one.
    print(f"Dataloader suite {run_name}: {len(config['cases'])} cases, "
          f"{config['steps_per_case']} steps each; artifacts={suite_dir}", flush=True)

    cases_path = suite_dir / "cases.jsonl"
    records = []
    for index, case in enumerate(config["cases"], start=1):
        print(f"Dataloader case {index}/{len(config['cases'])} {case['id']}: starting", flush=True)
        command = [
            sys.executable,
            str(ROOT / "scripts/benchmark_dataloader.py"),
            "--config", str(config_path),
            "--case", case["id"],
            "--run-name", run_name,
        ]
        result_path = suite_dir / "cases" / case["id"] / "result.json"
        started = time.perf_counter()
        process = subprocess.Popen(command)
        monitor = _CaseMemoryMonitor(pid=process.pid)
        monitor.start()
        returncode = process.wait()
        elapsed = time.perf_counter() - started
        memory = monitor.finish()
        if returncode == 0 and result_path.is_file():
            record = json.loads(result_path.read_text(encoding="utf-8"))
            record.update(memory)
        else:
            record = {
                "id": case["id"],
                "status": "failed",
                "triple": {
                    "num_workers": case["num_workers"],
                    "pin_memory": case["pin_memory"],
                    "persistent_workers": case["persistent_workers"],
                },
                "seed": case["seed"],
                "run_name": run_name,
                "error": f"child exited with code {returncode}; elapsed_s={elapsed:.3f}",
                **memory,
            }
        record["case_index"] = index
        record["phase"] = "end_to_end"
        record["block"] = 1
        with cases_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        records.append(record)
        if record["status"] == "complete":
            print(
                f"Dataloader case {case['id']}: complete total_wall_s={record['total_wall_s']:.3f} "
                f"training_only_s={record['training_only_s']:.3f} samples/s={record['samples_per_s']:.3f} "
                f"rollout_s={record['rollout_s']:.3f} epochs_crossed={record['epochs_crossed']}",
                flush=True,
            )
        else:
            print(f"Dataloader case {case['id']}: failed ({record.get('error')})", flush=True)
            fatal_signal = returncode < 0
            fatal_device = any(
                token in str(record.get("error", "")).lower()
                for token in ("cuda", "device-side", "illegal memory", "xid", "driver")
            )
            if case["id"] == protocol["baseline_id"] or fatal_signal or fatal_device:
                print(
                    f"Dataloader suite stopping after critical failure in {case['id']}",
                    flush=True,
                )
                break

    analysis = _analysis(records=records, config=config, protocol=protocol)
    _publish_json(path=suite_dir / "analysis.json", value=analysis)
    _write_report(path=suite_dir / "report.html", analysis=analysis, config=config, protocol=protocol)
    _write_checksums(directory=suite_dir)
    print(
        f"Dataloader suite {run_name}: {analysis['complete_cases']}/{analysis['expected_cases']} complete; "
        f"analysis={suite_dir / 'analysis.json'}",
        flush=True,
    )
    return 0 if analysis["complete_cases"] == analysis["expected_cases"] else 1


def main(*, argv=None):
    """Run the suite or one internal fresh-child case."""
    args = parse_args(argv=argv)
    if args.config.read_bytes() != CONFIG.read_bytes():
        raise ValueError("Expected the pinned benchmark-dataloader config")
    config = dataloader.load_dataloader_config(path=args.config)
    if args.case is None:
        return _run_suite(config=config, config_path=args.config)
    case = dataloader.find_case(config=config, case_id=args.case)
    case_dir = ROOT / config["output_dir"] / args.run_name / "cases" / case["id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    result_path = case_dir / "result.json"
    try:
        record = _execute_case(config=config, run_name=args.run_name, case=case)
    except BaseException as error:
        record = {
            "id": case["id"],
            "status": "failed",
            "triple": {
                "num_workers": case["num_workers"],
                "pin_memory": case["pin_memory"],
                "persistent_workers": case["persistent_workers"],
            },
            "seed": case["seed"],
            "run_name": args.run_name,
            "error": f"{type(error).__name__}: {error}",
        }
        _publish_json(path=result_path, value=record)
        raise
    _publish_json(path=result_path, value=record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
