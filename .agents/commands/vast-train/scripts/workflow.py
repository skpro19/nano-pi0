#!/usr/bin/env python3
"""Launch one fresh or resumed nano-pi0 training run on Vast.ai with durable local logs.

--resume stages and validates an S3 latest.pt before any rental is authorized.
--plan validates and snapshots the config without any Vast/AWS operations.
Exit 0 means planned or handed off, 1 blocked, 2 invalid input, 130 interrupted.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import sys
import uuid

import yaml

from workflow_common import (
    BUCKET, CHECKPOINT_BASE, DATASET_PATH, DEFAULT_BRANCH, REPO, RUNS_BASE, Blocked, Journal,
    atomic_write, atomic_write_bytes, digest, git_preflight, lock, now, validate_branch, write_json,
)
from provision import (
    check_no_live_resume_writer, cleanup_unlaunched, download_resume_checkpoint,
    local_preflight, provision, validate_resume_id,
)
from setup_run import handoff, launch, setup
from supervisor import check_previous, start_supervisor

sys.path.insert(0, str(REPO))
from nano_pi0.benchmarking import dataloader, evaluation
from nano_pi0.training.checkpoint import FORMAT_VERSION
from nano_pi0.training.resume import read_training_checkpoint
from nano_pi0.training.config import load_config

ROOT = REPO / ".vast-train-local/runs"


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="training YAML config path")
    parser.add_argument("--branch", help=f"Git branch (default: {DEFAULT_BRANCH})")
    parser.add_argument("--expected-commit", help="optional caller-pinned full Git SHA")
    parser.add_argument("--resume", metavar="RUN_ID",
                        help="resume training from s3://.../checkpoints/<RUN_ID>/latest.pt")
    parser.add_argument("--eval-run", metavar="RUN_ID",
                        help="evaluate rollouts only from s3://.../checkpoints/<RUN_ID>/")
    parser.add_argument("--checkpoint-step", type=int, metavar="STEP",
                        help="with --eval-run, evaluate only step_<STEP>.pt from the source run")
    parser.add_argument("--profile-rollouts", action="store_true",
                        help="with --eval-run, run the P0/P1/P2 rollout profiling matrix")
    parser.add_argument("--plan", action="store_true",
                        help="validate and snapshot the config without Vast/AWS operations")
    args = parser.parse_args(argv)
    if args.expected_commit and not re.fullmatch(r"[0-9a-f]{40,64}", args.expected_commit):
        parser.error("--expected-commit must be a full hexadecimal Git SHA")
    if args.branch is not None:
        try:
            validate_branch(args.branch)
        except Blocked as error:
            parser.error(str(error))
    if args.resume is not None:
        try:
            validate_resume_id(args.resume)
        except Blocked as error:
            parser.error(str(error))
    if args.eval_run is not None:
        try:
            validate_resume_id(args.eval_run)
        except Blocked as error:
            parser.error(str(error))
    if args.resume is not None and args.eval_run is not None:
        parser.error("--resume and --eval-run cannot be combined")
    if args.profile_rollouts and args.eval_run is None:
        parser.error("--profile-rollouts requires --eval-run")
    if args.checkpoint_step is not None:
        if args.eval_run is None:
            parser.error("--checkpoint-step requires --eval-run")
        if args.checkpoint_step < 1:
            parser.error("--checkpoint-step must be a positive integer")
        if args.profile_rollouts:
            parser.error("--checkpoint-step cannot be combined with --profile-rollouts")
    return args


def new_directory(*, source: Path, root: Path | None = None) -> Path:
    root = ROOT if root is None else root
    stem = re.sub(r"[^a-zA-Z0-9._-]", "-", source.stem)[:80] or "experiment"
    identity = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = root / stem / identity
    directory.mkdir(parents=True, mode=0o700)
    return directory


def validate_training_config(*, config_path: Path) -> dict:
    """Validate the uploaded snapshot against its exact remote entrypoint."""
    if dataloader.is_dataloader_config(path=config_path):
        try:
            config = dataloader.load_dataloader_config(path=config_path)
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as error:
            raise Blocked(f"Invalid dataloader config: {error}") from error
        if config["dataset"]["root"] != DATASET_PATH:
            raise Blocked(
                f"Vast runs transfer only {DATASET_PATH}; "
                f"dataset.root is {config['dataset']['root']!r}"
            )
        if config_path.read_bytes() != dataloader.CONFIG_PATH.read_bytes():
            raise Blocked(
                "Dataloader runs require byte-identical configs/benchmark-dataloader.yaml"
            )
        return config
    if evaluation.is_evaluation_config(path=config_path):
        try:
            config = evaluation.load_evaluation_config(path=config_path)
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as error:
            raise Blocked(f"Invalid evaluation config: {error}") from error
        if config["dataset"]["root"] != DATASET_PATH:
            raise Blocked(
                f"Vast runs transfer only {DATASET_PATH}; "
                f"dataset.root is {config['dataset']['root']!r}"
            )
        if config_path.read_bytes() != evaluation.CONFIG_PATH.read_bytes():
            raise Blocked(
                "Evaluation runs require byte-identical configs/benchmark-evaluation.yaml"
            )
        return config
    try:
        config = load_config(path=config_path)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as error:
        raise Blocked(f"Invalid training config: {error}") from error
    if config_path.read_bytes() == (REPO / "configs" / "benchmark-rollouts.yaml").read_bytes():
        raise Blocked(
            "benchmark-rollouts.yaml measures removed training-time validation/rollout hooks; "
            "it is not supported on Vast"
        )
    # Remote snapshot verification compares the directory to this literal SHA.
    if not re.fullmatch(r"[0-9a-f]{40}", config["vlm"]["revision"]):
        raise Blocked("vlm.revision must be a full lowercase 40-character commit SHA")
    if not config["checkpoint"]["enabled"]:
        raise Blocked("Vast runs require checkpoint.enabled: true")
    # Only the dedicated benchmark entrypoints depend on TensorBoard artifacts.
    if not config["tensorboard"]["enabled"] and any(
            config_path.read_bytes() == (REPO / "configs" / filename).read_bytes()
            for filename in ("benchmark-rollouts.yaml", "benchmark-followup.yaml")):
        raise Blocked("Vast benchmarks require tensorboard.enabled: true")
    if config["dataset"]["root"] != DATASET_PATH:
        raise Blocked(
            f"Vast runs transfer only {DATASET_PATH}; dataset.root is {config['dataset']['root']!r}"
        )
    for label, value in (
        ("checkpoint.save_dir", config["checkpoint"]["save_dir"]),
        ("tensorboard.log_dir", config["tensorboard"]["log_dir"]),
        ("vlm_feature_cache.directory", config["vlm_feature_cache"]["directory"]),
    ):
        # tmux treats a trailing semicolon as a command separator even with argv.
        if value.endswith(";") or any(char in value for char in "\x00\r\n"):
            raise Blocked(f"{label} contains an unsafe path character")
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] == ".vast-train":
            raise Blocked(f"{label} must be a safe project-relative path")
    return config


def validate_resume_checkpoint(*, state: object, config: dict, run_id: str) -> dict:
    """Reject checkpoints from another run/config or an already completed run."""
    if not isinstance(state, dict):
        raise Blocked("Resume checkpoint payload is not a mapping")
    if state.get("run_id") != run_id:
        raise Blocked(
            f"Resume checkpoint run_id {state.get('run_id')!r} does not match requested {run_id!r}"
        )
    if state.get("config") != config:
        raise Blocked("Resume checkpoint config does not match the selected training config")
    completed = state.get("completed")
    if completed is None:
        global_step = state.get("global_step")
        num_steps = config.get("num_steps")
        completed = (
            type(global_step) is int and type(num_steps) is int and global_step >= num_steps
        )
    if completed:
        raise Blocked("Resume checkpoint is from a completed run; refusing to resume")
    return state


def prepare_resume(
    *,
    journal: Journal,
    directory: Path,
    config: dict,
    run_id: str,
    root: Path | None = None) -> dict:
    """Validate and privately stage one S3 latest.pt before any rental is authorized."""
    validate_resume_id(run_id)
    root = ROOT if root is None else root
    check_no_live_resume_writer(root=root, run_id=run_id, current=directory)
    local_path = download_resume_checkpoint(
        journal=journal, directory=directory / "resume", run_id=run_id)
    try:
        state = read_training_checkpoint(path=local_path, config=config)
    except Exception as error:
        raise Blocked(f"Invalid resume checkpoint latest.pt: {error}") from error
    validate_resume_checkpoint(state=state, config=config, run_id=run_id)
    return {
        "run_id": run_id,
        "s3_uri": f"s3://{BUCKET}/{CHECKPOINT_BASE}/{run_id}/latest.pt",
        "checkpoint": f"resume/{local_path.name}",
        "sha256": digest(local_path),
        "global_step": state.get("global_step"),
    }


def check_benchmark_pin(sha256: str) -> None:
    """Block verified v8 artifacts even when evaluation inputs exist only on S3."""
    v8_pins = {
        "e27c6c38466f7de8fa85feaa0f070c19754e10d1f7eadd188b8273ff7fbd938f",  # best
        "09b35b04a8a1ea62a6e7dcff9ef077dfab6a207961639a8911e485b425a0ab7d",  # best_validation
        "b1ebea4b50d482df2244e835ce78bc7cd5bb1ccfb9ad0a85049ae4f4f0ca88c2",  # latest
        "69ef42844400df41f667aa09ef19a11e80d06b11fc0f1f75fe6a69439d8ff349",  # follow-up
    }
    if FORMAT_VERSION != 8 and sha256 in v8_pins:
        raise Blocked(
            f"Pinned benchmark checkpoint {sha256} has format_version 8; expected {FORMAT_VERSION}"
        )


def verify_eval_source_run(
    *, journal: Journal, run_id: str, checkpoint_step: int | None = None) -> None:
    """Block before provisioning if the requested S3 checkpoint run lacks snapshots."""
    from workflow_common import PROFILE, REGION
    prefix = f"s3://{BUCKET}/{CHECKPOINT_BASE}/{run_id}/"
    result = journal.run(
        args=["aws", "s3", "ls", prefix, "--profile", PROFILE, "--region", REGION],
        timeout=60,
        description=f"Verify S3 source checkpoints for {run_id}",
        console_output=False,
    )
    snapshots = [
        line.split()[-1]
        for line in result.stdout.splitlines()
        if line.split() and re.fullmatch(r"step_\d{8}\.pt", line.split()[-1])
    ]
    if checkpoint_step is not None:
        expected = f"step_{checkpoint_step:08d}.pt"
        if expected not in snapshots:
            raise Blocked(f"Checkpoint {expected} not found at {prefix}")
        return
    if not snapshots:
        raise Blocked(f"No step_XXXXXXXX.pt checkpoints found at {prefix}")


def create_iteration(
    *,
    directory: Path,
    source: Path,
    journal: Journal,
    expected_commit: str | None,
    branch: str,
    resume: str | None = None,
    eval_run: str | None = None,
    checkpoint_step: int | None = None,
    profile_rollouts: bool = False) -> tuple[dict, dict, dict]:
    commit = git_preflight(journal=journal, expected=expected_commit, branch=branch)
    snapshot = directory / "inputs" / f"000-{source.name}"
    atomic_write_bytes(path=snapshot, content=source.read_bytes())
    config = validate_training_config(config_path=snapshot)
    from nano_pi0.benchmarking import candidate
    if config.get("kind") == "evaluation":
        for checkpoint in config["checkpoints"]:
            check_benchmark_pin(checkpoint["sha256"])
    elif snapshot.read_bytes() == candidate.CONFIG.read_bytes():
        check_benchmark_pin(candidate.SHA256)
        candidate.check_policy(candidate.LOCAL_POLICY)
    mode = (
        "dataloader" if dataloader.is_dataloader_config(path=snapshot)
        else "evaluation" if evaluation.is_evaluation_config(path=snapshot)
        else "training"
    )
    if eval_run is not None:
        if mode != "training" or any(
            snapshot.read_bytes() == path.read_bytes()
            for path in (candidate.CONFIG, REPO / "configs/benchmark-rollouts.yaml")
        ):
            raise Blocked("--eval-run requires a standard training config")
        mode = "rollout_eval"
    manifest = {
        "version": 1,
        "id": directory.name,
        "source": str(source),
        "created_at": now(),
        "git_commit": commit,
        "git_branch": branch,
        "config": str(snapshot.relative_to(directory)),
        "config_sha256": digest(snapshot),
        "run_timestamp_suffix": "i" + directory.name.rsplit("-", 1)[1],
        "mode": mode,
    }
    if eval_run is not None:
        manifest["eval_run_id"] = eval_run
        manifest["checkpoint_step"] = checkpoint_step
        manifest["profile_rollouts"] = bool(profile_rollouts)
    if resume is not None:
        if manifest["mode"] != "training" or any(
            snapshot.read_bytes() == path.read_bytes()
            for path in (candidate.CONFIG, REPO / "configs/benchmark-rollouts.yaml")
        ):
            raise Blocked("--resume is supported only for training configs")
        manifest["resume_run_id"] = resume
        manifest["resume"] = {
            "run_id": resume,
            "s3_uri": f"s3://{BUCKET}/{CHECKPOINT_BASE}/{resume}/latest.pt",
        }
    write_json(path=directory / "manifest.json", value=manifest)
    state = {"version": 1, "status": "planned", "driver_status": "planned", "attempts": []}
    if eval_run is not None:
        state["eval_run_id"] = eval_run
        state["checkpoint_step"] = checkpoint_step
        state["profile_rollouts"] = bool(profile_rollouts)
    journal.event(kind="iteration_created", iteration=directory.name, git_commit=commit,
                  config_steps=config.get("num_steps", 0))
    return manifest, state, config


def write_summary(*, directory: Path, manifest: dict, state: dict) -> None:
    dashboard = state.get("lease", {}).get("TB_PORT")
    rows = [
        f"Iteration: {directory.name}",
        f"Directory: {directory}",
        f"Config: {manifest['source']}",
        f"Branch: {manifest['git_branch']}",
        f"Commit: {manifest['git_commit']}",
        f"Status: {state.get('driver_status', state.get('status'))}",
    ]
    if state.get("instance_id") is not None:
        rows.append(f"Instance: {state['instance_id']}")
    if state.get("failure_cleanup"):
        rows.append(f"Failure cleanup: {state['failure_cleanup']}")
    resume = manifest.get("resume") or state.get("resume")
    if resume:
        rows.append(
            f"Resume from: {resume.get('run_id')} "
            f"(global_step={resume.get('global_step', 'unknown')}, "
            f"sha256={resume.get('sha256', 'pending')})"
        )
    if manifest.get("eval_run_id"):
        step = manifest.get("checkpoint_step")
        rows.append(
            f"Eval source run: {manifest['eval_run_id']} "
            f"(step={'all' if step is None else step}, "
            f"profile={'yes' if manifest.get('profile_rollouts') else 'no'})"
        )
    if state.get("run"):
        run = state["run"]
        rows.append(f"Offer price: ${run.get('offer', {}).get('dph_total', 'unknown')}/h; "
                    f"actual: ${run.get('actual_price', 'unknown')}/h")
    if dashboard is not None and state["tensorboard_enabled"]:
        rows.append(f"TensorBoard: http://localhost:{dashboard}/")
    run_name = state.get("remote_run_name")
    if run_name:
        rows.append(f"Run: {run_name}")
        if manifest.get("mode") == "dataloader":
            rows.append(f"S3 dataloader: s3://{BUCKET}/{RUNS_BASE}/{run_name}/dataloader/")
        elif manifest.get("mode") == "rollout_eval":
            rows.append(f"S3 vast-eval: s3://{BUCKET}/{RUNS_BASE}/{run_name}/vast-eval/")
        else:
            rows.append(f"S3 checkpoints: s3://{BUCKET}/{CHECKPOINT_BASE}/{run_name}/")
            rows.append(f"S3 runs: s3://{BUCKET}/{RUNS_BASE}/{run_name}/")
    report = state.get("report", {})
    if report:
        rows.append(f"Outcome: {report.get('outcome')} evidence={report.get('evidence')} "
                    f"cleanup={report.get('final_cleanup_status')}")
    rows.append(f"Logs: {directory / 'driver.log'}; {directory / 'events.jsonl'}")
    atomic_write(path=directory / "summary.txt", text="\n".join(rows) + "\n")


def save_state(*, directory: Path, manifest: dict, state: dict, journal: Journal) -> None:
    write_json(path=directory / "state.json", value=state)
    journal.event(kind="state_saved", status=state.get("status"),
                  instance_id=state.get("instance_id"))
    write_summary(directory=directory, manifest=manifest, state=state)


def main(*, argv: list[str] | None = None) -> int:
    os.umask(0o077)
    args = parse_args(argv=argv)
    source = args.config.expanduser().resolve()
    if not source.is_file():
        print(f"Input does not exist: {source}", file=sys.stderr)
        return 2
    branch = args.branch or DEFAULT_BRANCH
    directory = None
    manifest = None
    state = None
    journal = None
    supervisor = None

    def interrupted(signum: int, frame) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        directory = new_directory(source=source)
        journal = Journal(directory=directory)
        with ExitStack() as locks:
            locks.enter_context(lock(directory / "driver.lock"))
            try:
                journal.progress(text=f"Iteration: {directory.name}\nLogs: {directory}")
                journal.set_stage(text="Git preflight and immutable config snapshot")
                manifest, state, config = create_iteration(
                    directory=directory,
                    source=source,
                    journal=journal,
                    expected_commit=args.expected_commit,
                    branch=branch,
                    resume=args.resume,
                    eval_run=args.eval_run,
                    checkpoint_step=args.checkpoint_step,
                    profile_rollouts=args.profile_rollouts,
                )
                save_state(directory=directory, manifest=manifest, state=state, journal=journal)
                journal.event(kind="driver_started", pid=os.getpid(), plan=args.plan)
                if args.plan:
                    state["driver_status"] = "planned"
                    save_state(directory=directory, manifest=manifest, state=state, journal=journal)
                    journal.finish_stage()
                    print(Path(directory / "summary.txt").read_text(), flush=True)
                    return 0
                # Serialize the prior-run check and all fresh rental requests across configs.
                locks.enter_context(lock(ROOT.parent / "provision.lock"))
                journal.set_stage(text="Local preflight and S3 bucket")
                local_preflight(journal, config=config)
                if args.eval_run is not None:
                    verify_eval_source_run(
                        journal=journal,
                        run_id=args.eval_run,
                        checkpoint_step=args.checkpoint_step,
                    )
                if args.resume is not None:
                    journal.set_stage(text="Downloading and validating resume checkpoint")
                    resume = prepare_resume(
                        journal=journal, directory=directory, config=config,
                        run_id=args.resume, root=ROOT)
                    manifest["resume_run_id"] = resume["run_id"]
                    manifest["resume"] = resume
                    write_json(path=directory / "manifest.json", value=manifest)
                    state["resume"] = resume
                    save_state(directory=directory, manifest=manifest, state=state, journal=journal)
                check_previous(root=ROOT, journal=journal)
                supervisor = start_supervisor(journal)
                journal.supervisor = supervisor
                state["status"] = "provisioning"
                state["driver_status"] = "running"
                save_state(directory=directory, manifest=manifest, state=state, journal=journal)
                journal.set_stage(text="Provisioning and hardware/network checks")
                provision(journal=journal, state=state, directory=directory / "combos/0000",
                          commit=manifest["git_commit"], save=lambda: save_state(
                              directory=directory, manifest=manifest, state=state, journal=journal),
                          branch=manifest["git_branch"])
                config_path = directory / manifest["config"]
                journal.set_stage(text="Remote setup, dataset, and VLM verification")
                setup(journal=journal, state=state, config_path=config_path,
                      config_sha256=manifest["config_sha256"],
                      commit=manifest["git_commit"], branch=manifest["git_branch"],
                      save=lambda: save_state(directory=directory, manifest=manifest, state=state,
                                              journal=journal))
                journal.set_stage(text="Launching training, backup, and watcher")
                journal.require_supervisor()
                launch(journal=journal, state=state, save=lambda: save_state(
                    directory=directory, manifest=manifest, state=state, journal=journal))
                journal.set_stage(text="Waiting for handoff")
                code = handoff(journal=journal, state=state, save=lambda: save_state(
                    directory=directory, manifest=manifest, state=state, journal=journal))
                if code == 0:
                    code = handoff(journal=journal, state=state, wait_seconds=0, save=lambda: save_state(
                        directory=directory, manifest=manifest, state=state, journal=journal))
                if code != 0:
                    raise Blocked("Handoff was not confirmed; watcher owns cleanup and report")
                state["status"] = "handed_off"
                state["driver_status"] = "handed_off"
                save_state(directory=directory, manifest=manifest, state=state, journal=journal)
                journal.event(kind="driver_finished", status="handed_off")
                print(Path(directory / "summary.txt").read_text(), flush=True)
                return 0
            except (Exception, KeyboardInterrupt) as error:
                # Interruptions and unexpected setup errors also leave a billable rental.
                was_interrupted = isinstance(error, KeyboardInterrupt)
                journal.supervisor = None  # Cleanup must remain available after a watchdog failure.
                cleanup_note = ""
                if state is not None and not state.get("training_launch_requested"):
                    try:
                        state["failure_cleanup"] = cleanup_unlaunched(
                            journal=journal, state=state,
                            save=lambda: save_state(directory=directory, manifest=manifest,
                                                    state=state, journal=journal))
                    except (Blocked, OSError) as cleanup_error:
                        cleanup_note = f" Provisional cleanup blocked: {cleanup_error}"
                        journal.event(kind="failure_cleanup_blocked", reason=str(cleanup_error))
                journal.event(kind="driver_interrupted" if was_interrupted else "driver_blocked", reason=str(error),
                              failure_cleanup=state.get("failure_cleanup") if state else None)
                if state is not None:
                    state["driver_status"] = "interrupted" if was_interrupted else "blocked"
                    save_state(directory=directory, manifest=manifest, state=state, journal=journal)
                    print(Path(directory / "summary.txt").read_text(), flush=True)
                if was_interrupted:
                    print(f"Driver interrupted; inspect cleanup status in {directory}.{cleanup_note}", file=sys.stderr)
                    return 130
                if not isinstance(error, (Blocked, ValueError, KeyError, TypeError, IndexError, OSError)):
                    raise
                print(f"Blocked: {error}\nLogs: {directory}\n"
                      "No automatic retry was attempted; inspect diagnostics and any running instance manually."
                      + cleanup_note, file=sys.stderr)
                return 1
    except (Blocked, OSError) as error:
        print(f"Blocked: {error}", file=sys.stderr)
        return 1
    finally:
        # Release driver.lock first. A slow reconciliation stays detached.
        if supervisor is not None:
            import subprocess
            try:
                if supervisor.wait(timeout=2):
                    journal.progress(text=f"Supervisor blocked; inspect {directory / 'supervisor.log'}")
            except subprocess.TimeoutExpired:
                journal.progress(text=f"Supervisor still reconciling; see {directory / 'supervisor.log'}")


if __name__ == "__main__":
    raise SystemExit(main())
