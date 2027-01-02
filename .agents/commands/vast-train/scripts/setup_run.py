"""Bounded setup, dataset/credential transfer, launch, and handoff for one rental."""

from collections.abc import Callable
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

from workflow_common import (
    BUCKET, CHECKPOINT_BASE, DATASET_PATH, HEARTBEAT_SECONDS, HELPERS, LIBERO_COMMIT, LIBERO_URL,
    PROFILE, REGION, REPO, RUNS_BASE, Blocked, Journal, atomic_write, digest,
    load_hf_token, load_wandb_key, scp_args, ssh_args, write_env, write_json,
)

sys.path.insert(0, str(REPO))
from nano_pi0.benchmarking import dataloader, evaluation
from nano_pi0.training.config import dataset_paths, load_config


def dataset_manifest(
    configured_files: dict[str, Path],
    *,
    local_root: Path,
    journal: Journal | None = None) -> dict:
    """Build a deterministic size/SHA-256 manifest for only the configured task files."""
    if not configured_files:
        raise Blocked("No dataset task files are configured")
    entries = []
    for task, path in configured_files.items():
        try:
            relative = path.relative_to(local_root).as_posix()
        except ValueError as error:
            raise Blocked(f"Configured task {task!r} falls outside dataset root") from error
        if not path.is_file():
            raise Blocked(f"Configured dataset task file is missing: {task} ({path})")
        entries.append((relative, path))
    entries.sort()
    files = {}
    if journal:
        journal.progress(text=f"Hashing {len(entries):,} configured dataset files (SHA-256)")
    next_update = time.monotonic() + HEARTBEAT_SECONDS
    for relative, path in entries:
        files[relative] = {
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        if journal and time.monotonic() >= next_update:
            journal.progress(text=f"Hashed {len(files):,}/{len(entries):,} dataset files")
            next_update = time.monotonic() + HEARTBEAT_SECONDS
    if journal:
        size = sum(entry["bytes"] for entry in files.values())
        journal.progress(text=f"Dataset manifest ready: {len(files):,} files, {size / 2**30:.2f} GiB")
    return {"root": DATASET_PATH, "files": files}


def upload_dataset(
    *,
    journal: Journal,
    local_root: Path,
    manifest: dict,
    manifest_path: Path) -> None:
    """Publish only configured dataset files and the manifest to S3."""
    write_json(path=manifest_path, value=manifest)
    sync_args = ["aws", "s3", "sync", str(local_root),
                 f"s3://{BUCKET}/{DATASET_PATH}/", "--profile", PROFILE,
                 "--region", REGION, "--only-show-errors", "--exclude", "*"]
    for relative in sorted(manifest["files"]):
        sync_args.extend(["--include", relative])
    journal.run(args=sync_args,
                timeout=7200, log_path=journal.directory / "dataset-upload.log",
                description="Sync configured dataset files to S3", console_output=False)
    journal.run(args=["aws", "s3", "cp", str(manifest_path),
                      f"s3://{BUCKET}/{DATASET_PATH}.manifest.json", "--profile", PROFILE,
                      "--region", REGION, "--only-show-errors"],
                timeout=300, log_path=journal.directory / "dataset-upload.log",
                description="Upload dataset manifest to S3", console_output=False)


def transfer_secrets(*, journal: Journal, run: dict, wandb_enabled: bool) -> None:
    """Transfer private credential files without recording their contents or command output."""
    wandb_key = load_wandb_key() if wandb_enabled else None
    exported = journal.run(args=["aws", "configure", "export-credentials", "--profile", PROFILE,
                                 "--format", "env-no-export"], sensitive=True,
                           description="Export AWS credentials").stdout
    allowed = {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
    values = {}
    for line in exported.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in allowed:
            parts = shlex.split(value)
            if len(parts) == 1:
                values[key] = parts[0]
    if not values.get("AWS_ACCESS_KEY_ID") or not values.get("AWS_SECRET_ACCESS_KEY"):
        raise Blocked("AWS credential export is incomplete")
    values.update(AWS_REGION=REGION, AWS_DEFAULT_REGION=REGION, S3_BUCKET=BUCKET)
    token = load_hf_token(journal)

    def transfer(*, text: str, destination: str, service: str) -> None:
        fd, name = tempfile.mkstemp(prefix="nano-pi0-secret-")
        os.close(fd)
        path = Path(name)
        try:
            path.write_text(text)
            path.chmod(0o600)
            journal.run(args=scp_args(run=run, source=path, destination=destination),
                        timeout=120, sensitive=True, description=f"Transfer {service} credentials")
            journal.run(args=ssh_args(run=run, command=f"chmod 600 {shlex.quote(destination)}"),
                        sensitive=True, description=f"Restrict {service} credential permissions")
        finally:
            path.unlink(missing_ok=True)

    transfer(text="".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items()),
             destination="/workspace/nano-pi0/.vast-train/s3-env.env", service="AWS")
    transfer(text=f"HF_TOKEN={shlex.quote(token)}\n",
             destination="/workspace/nano-pi0/.vast-train/hf.env", service="Hugging Face")
    if wandb_key:
        # The runner reads this file as data, never as executable shell syntax.
        transfer(text=wandb_key + "\n", destination="/workspace/nano-pi0/.vast-train/wandb.key",
                 service="W&B")


def prepare_dataset(*, journal: Journal, run: dict, directory: Path, config: dict) -> None:
    """Sync and independently verify the configured dataset without exposing AWS credentials."""
    local_root = REPO / DATASET_PATH
    manifest = dataset_manifest(
        dataset_paths(config["dataset"]), local_root=local_root, journal=journal)
    manifest_path = directory / "dataset-manifest.json"
    upload_dataset(journal=journal, local_root=local_root, manifest=manifest,
                   manifest_path=manifest_path)
    journal.run(args=scp_args(run=run, source=manifest_path,
                              destination="/workspace/nano-pi0/.vast-train/dataset-manifest.json"),
                timeout=120, description="Copy dataset manifest to instance")
    script_lines = [
        "set -euo pipefail",
        "cd /workspace/nano-pi0",
        "set -a",
        "source .vast-train/s3-env.env",
        "set +a",
        f"mkdir -p {shlex.quote(DATASET_PATH)}",
    ]
    # Fetch only manifest-listed files so unrelated S3 objects are never downloaded.
    for relative in sorted(manifest["files"]):
        destination = f"{DATASET_PATH}/{relative}"
        script_lines.append(f"mkdir -p {shlex.quote(str(Path(destination).parent))}")
        script_lines.append(
            "AWS_MAX_ATTEMPTS=10 AWS_RETRY_MODE=adaptive aws s3 cp "
            f"{shlex.quote(f's3://{BUCKET}/{DATASET_PATH}/{relative}')} "
            f"{shlex.quote(destination)} --only-show-errors"
        )
    script = "\n".join(script_lines) + "\n"
    journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                timeout=7200, log_path=Path(run["run_dir"]) / "setup.log", sensitive=True,
                description="Download configured dataset files from S3 to instance")
    script = (
        f"export DATASET_PATH={shlex.quote(DATASET_PATH)}\n"
        "export DATASET_MANIFEST=.vast-train/dataset-manifest.json\n"
        + (HELPERS / "verify-dataset.sh").read_text()
    )
    journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                timeout=7200, log_path=Path(run["run_dir"]) / "setup.log",
                description="Verify dataset sizes, SHA-256 checksums and schema")


def verify_vlm(*, journal: Journal, run: dict, revision: str) -> None:
    """Suppress authenticated download diagnostics, including signed model URLs."""
    script = (
        "set -euo pipefail\n"
        "cd /workspace/nano-pi0\n"
        "set -a\n"
        "source .vast-train/hf.env\n"
        "set +a\n"
        "export HF_TOKEN\n"
        "/root/.local/bin/uv run --locked python "
        ".agents/commands/vast-train/scripts/verify-vlm.py "
        f"--revision {shlex.quote(revision)}\n"
    )
    journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                timeout=1800, log_path=Path(run["run_dir"]) / "setup.log", sensitive=True,
                description="Download and verify pinned SmolVLM2 snapshot")


def prepare_features(*, journal: Journal, run: dict, config: dict, log_path: Path) -> None:
    """Extract and verify the frozen-VLM feature cache on the instance before launch."""
    if not config.get("vlm_feature_cache", {}).get("enabled", False):
        return
    directory = config["vlm_feature_cache"]["directory"]
    # The model snapshot excludes the separate FlashAttention kernel selected by Transformers.
    warmup = (
        "set -euo pipefail\n"
        "cd /workspace/nano-pi0\n"
        "source .vast-train/hf.env\n"
        "export HF_TOKEN\n"
        "/root/.local/bin/uv run --locked python -c "
        "'import sys; from nano_pi0.vlm import SmolVLM2Wrapper; "
        "SmolVLM2Wrapper(revision=sys.argv[1])' "
        f"{shlex.quote(config['vlm']['revision'])}\n"
    )
    journal.run(
        args=ssh_args(run=run, command="bash -s"),
        input_text=warmup,
        timeout=1800,
        log_path=log_path,
        sensitive=True,
        description="Prefetch pinned SmolVLM2 runtime and FlashAttention kernel",
    )

    # Start a fresh, unauthenticated offline process so tracebacks can go to setup.log.
    script = (
        "set -euo pipefail\n"
        "cd /workspace/nano-pi0\n"
        "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN\n"
        "export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1\n"
        "echo 'Extracting frozen-VLM features'\n"
        "/root/.local/bin/uv run --locked python scripts/extract_features.py "
        "--config /workspace/nano-pi0/.vast-train/train-config.yaml\n"
        "echo 'Verifying frozen-VLM features'\n"
        "/root/.local/bin/uv run --locked python scripts/verify_features.py "
        "--config /workspace/nano-pi0/.vast-train/train-config.yaml\n"
    )
    journal.run(
        args=ssh_args(run=run, command="bash -s"),
        input_text=script,
        timeout=7200,
        log_path=log_path,
        description=f"Extract and verify frozen-VLM feature cache at {directory}; log: {log_path}",
    )


REMOTE_RESUME_CHECKPOINT = "/workspace/nano-pi0/.vast-train/resume.pt"


def upload_resume_checkpoint(
    *,
    journal: Journal,
    run: dict,
    resume: dict,
    directory: Path,
    log_path: Path) -> None:
    """Upload the validated private latest.pt outside outputs and verify its SHA-256."""
    run_id = resume.get("run_id")
    relative = resume.get("checkpoint")
    expected = resume.get("sha256")
    if (not isinstance(run_id, str) or not run_id or not isinstance(relative, str)
            or not relative or not isinstance(expected, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected)):
        raise Blocked("Resume checkpoint metadata is incomplete or invalid")
    base = Path(directory).resolve()
    candidate = Path(directory) / relative
    if candidate.is_symlink():
        raise Blocked("Resume checkpoint path must not be a symlink")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise Blocked("Local resume checkpoint is missing") from error
    if base not in resolved.parents or not resolved.is_file():
        raise Blocked("Local resume checkpoint is outside the private iteration directory")
    if digest(resolved) != expected:
        raise Blocked("Local resume checkpoint checksum does not match manifest")
    journal.run(
        args=scp_args(run=run, source=resolved, destination=REMOTE_RESUME_CHECKPOINT),
        timeout=900,
        log_path=log_path,
        description="Upload validated resume checkpoint outside outputs",
    )
    uploaded = journal.run(
        args=ssh_args(run=run, command=f"sha256sum {REMOTE_RESUME_CHECKPOINT}"),
        timeout=60,
        log_path=log_path,
        description="Verify uploaded resume checkpoint SHA-256",
    )
    uploaded_sha256 = uploaded.stdout.split()[0] if uploaded.stdout.split() else ""
    if uploaded_sha256 != expected:
        raise Blocked("Uploaded resume checkpoint checksum does not match manifest")


def allocate_lease(*, journal: Journal, run: dict) -> dict:
    """Reuse an existing instance lease or allocate local forwarding ports."""
    owner = f"nano-pi0-{run['instance_id']}"
    existing = []
    for path in Path("/tmp").glob("nano-pi0-local-wrapper-*.owner"):
        try:
            if path.read_text().strip() == owner:
                existing.append(path)
        except FileNotFoundError:
            continue
    if len(existing) > 1:
        raise Blocked("Multiple local leases for the same instance")
    if existing:
        index = int(existing[0].name.removeprefix("nano-pi0-local-wrapper-").removesuffix(".owner"))
        return {"INDEX": index, "SSH_SESSION": f"nano-pi0-ssh-{index}",
                "TB_SESSION": f"nano-pi0-tb-{index}", "TB_PORT": 6006 + index,
                "LOCAL_OWNER_FILE": str(existing[0])}
    result = journal.run(args=["bash", str(HELPERS / "local-wrapper-lease.sh"), "allocate", owner],
                         timeout=30, description="Allocate local forwarding ports")
    fields = result.stdout.splitlines()
    if len(fields) != 4 or not fields[0].isdigit() or not fields[3].isdigit():
        raise Blocked("Invalid local wrapper allocation")
    index, ssh, tb, port = fields
    return {"INDEX": int(index), "SSH_SESSION": ssh, "TB_SESSION": tb, "TB_PORT": int(port),
            "LOCAL_OWNER_FILE": f"/tmp/nano-pi0-local-wrapper-{index}.owner"}


def setup(
    *,
    journal: Journal,
    state: dict,
    config_path: Path,
    config_sha256: str,
    commit: str,
    save: Callable[[], None],
    branch: str,
    resume: dict | None = None) -> None:
    """Complete and verify remote prerequisites before allowing launch."""
    if digest(config_path) != config_sha256:
        raise Blocked("Training config snapshot digest does not match manifest")
    run = state["run"]
    run_dir = Path(run["run_dir"])
    evaluation_only = evaluation.is_evaluation_config(path=config_path)
    dataloader_suite = dataloader.is_dataloader_config(path=config_path)
    eval_run_id = state.get("eval_run_id")
    rollout_eval = eval_run_id is not None
    if evaluation_only:
        config = evaluation.load_evaluation_config(path=config_path)
    elif dataloader_suite:
        config = dataloader.load_dataloader_config(path=config_path)
    else:
        config = load_config(path=config_path)
    log_path = run_dir / "setup.log"
    script = (
        f"export GIT_COMMIT={shlex.quote(commit)}\n"
        f"export GIT_BRANCH={shlex.quote(branch)}\n"
        f"export REPO_URL={shlex.quote('https://github.com/skpro19/nano-pi0.git')}\n"
        f"export LIBERO_URL={shlex.quote(LIBERO_URL)}\n"
        f"export LIBERO_COMMIT={shlex.quote(LIBERO_COMMIT)}\n"
        + (HELPERS / "remote-setup.sh").read_text()
    )
    journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                timeout=3600, log_path=log_path, description="Prepare remote repository and environment")
    journal.run(args=scp_args(run=run, source=config_path,
                              destination="/workspace/nano-pi0/.vast-train/train-config.yaml"),
                timeout=120, log_path=log_path, description="Copy training configuration")
    uploaded = journal.run(
        args=ssh_args(
            run=run,
            command="sha256sum /workspace/nano-pi0/.vast-train/train-config.yaml"),
        timeout=60,
        log_path=log_path,
        description="Verify uploaded training configuration checksum")
    uploaded_sha256 = uploaded.stdout.split()[0] if uploaded.stdout.split() else ""
    if uploaded_sha256 != config_sha256:
        raise Blocked("Uploaded training configuration checksum does not match manifest")
    resume = state.get("resume") if resume is None else resume
    if resume is not None:
        if not isinstance(resume, dict):
            raise Blocked("Resume metadata must be a mapping")
        upload_resume_checkpoint(
            journal=journal, run=run, resume=resume, directory=journal.directory,
            log_path=log_path)
        state["resume"] = {**resume, "remote_path": REMOTE_RESUME_CHECKPOINT}
    # Dataloader suites always use their per-case dashboard; evaluation modes have none.
    state["tensorboard_enabled"] = dataloader_suite or (
        not evaluation_only and not rollout_eval and config["tensorboard"]["enabled"])
    state["wandb_enabled"] = (
        not (evaluation_only or dataloader_suite)
        and not (rollout_eval and state.get("profile_rollouts"))
        and config["wandb"]["enabled"]
    )
    transfer_secrets(journal=journal, run=run, wandb_enabled=state["wandb_enabled"])
    # Send only the pinned policy, never the production run's mutable latest file.
    from nano_pi0.benchmarking import candidate
    if config_sha256 == digest(candidate.CONFIG):
        candidate.check_policy(candidate.LOCAL_POLICY)
        destination = str(candidate.REMOTE_POLICY)
        journal.run(args=scp_args(run=run, source=candidate.LOCAL_POLICY, destination=destination),
                    timeout=300, log_path=log_path, description='Upload evaluation policy')
        command = f'test "$(sha256sum {destination} | cut -d" " -f1)" = {candidate.SHA256}'
        journal.run(args=ssh_args(run=run, command=command), timeout=60, log_path=log_path,
                    description='Verify evaluation policy SHA-256')
    prepare_dataset(journal=journal, run=run, directory=journal.directory, config=config)
    verify_vlm(journal=journal, run=run, revision=config["vlm"]["revision"])
    if not evaluation_only and not dataloader_suite and not rollout_eval:
        prepare_features(journal=journal, run=run, config=config, log_path=log_path)
    state["lease"] = allocate_lease(journal=journal, run=run)
    save()
    values = {
        "REPO": str(REPO), "INSTANCE_ID": run["instance_id"], "INSTANCE_LABEL": run["label"],
        "SSH_HOST": run["host"], "SSH_PORT": run["port"], "SSH_KNOWN_HOSTS": run["known_hosts"],
        "GIT_COMMIT": commit, "GIT_BRANCH": branch, "OFFER_ID": run["offer"]["id"],
        "MACHINE_ID": run["offer"]["machine_id"], "OFFER_DPH_TOTAL": run["offer"]["dph_total"],
        "ACTUAL_DPH_TOTAL": run["actual_price"], "CONFIG_SLUG": config_path.stem, "RUN_NAME": "",
        "ITERATION_DIR": str(journal.directory),
        "RESOLVED_CONFIG": str(config_path), "DATASET_PATH": DATASET_PATH,
        "EVALUATION_ONLY": "yes" if (evaluation_only or rollout_eval) else "no",
        "BENCHMARK_MODE": (
            "rollout_eval" if rollout_eval
            else "dataloader" if dataloader_suite
            else "evaluation" if evaluation_only
            else "training"
        ),
        "CHECKPOINT_EVERY": (
            config["workload_config"]["checkpoint"]["save_every_n_steps"]
            if dataloader_suite
            else config["checkpoint"]["save_every_n_steps"] if not (evaluation_only or rollout_eval) else 0
        ),
        "STEPS": (
            config["steps_per_case"] if dataloader_suite
            else config["num_steps"] if not (evaluation_only or rollout_eval) else 0
        ),
        "S3_BUCKET": BUCKET,
        "S3_CHECKPOINT_BASE": CHECKPOINT_BASE, "S3_RUNS_BASE": RUNS_BASE,
        "AWS_PROFILE": PROFILE, "AWS_REGION": REGION, "WATCHER_ASSUME_STARTED": "yes",
        "WATCHER_PID": str(run_dir / "watcher.pid"), "WATCHER_LOG": str(run_dir / "watcher.log"),
        "REPORT": str(run_dir / "report.txt"), "REMOTE_PROJECT": "/workspace/nano-pi0",
        "REMOTE_STATE": "/workspace/nano-pi0/.vast-train/state",
        "TRAIN_SESSION": "train", **state["lease"],
    }
    if rollout_eval:
        values["EVAL_RUN_ID"] = eval_run_id
        checkpoint_step = state.get("checkpoint_step")
        values["EVAL_CHECKPOINT_STEP"] = "" if checkpoint_step is None else str(checkpoint_step)
        values["PROFILE_ROLLOUTS"] = "yes" if state.get("profile_rollouts") else "no"
    if resume is not None:
        global_step = resume.get("global_step")
        values.update({
            "RESUME_RUN_ID": resume.get("run_id", ""),
            "RESUME_S3_URI": resume.get("s3_uri", ""),
            "RESUME_SHA256": resume.get("sha256", ""),
            "RESUME_GLOBAL_STEP": "" if global_step is None else str(global_step),
        })
    values["TB_ENABLED"] = "yes" if state["tensorboard_enabled"] else "no"
    values["TB_URL"] = f"http://localhost:{values['TB_PORT']}/" if state["tensorboard_enabled"] else "disabled"
    write_env(path=run_dir / "setup.env", values=values)
    state["setup_sha256"] = digest(run_dir / "setup.env")
    watcher = run_dir / "watcher.sh"
    atomic_write(path=watcher, text=(HELPERS / "local-watcher.sh").read_text())
    state["watcher_sha256"] = digest(watcher)
    state["status"] = "ready_to_launch"
    save()


def ensure_forwarding(*, journal: Journal, state: dict) -> None:
    """Restore the recorded lease before starting SSH and TensorBoard sessions."""
    run, lease = state["run"], state["lease"]
    restored = journal.run(args=["bash", str(HELPERS / "local-wrapper-lease.sh"), "restore",
                                 f"nano-pi0-{run['instance_id']}", str(lease["INDEX"])], timeout=30,
                           description="Restore local forwarding lease")
    if restored.stdout.splitlines() != [str(lease["INDEX"]), lease["SSH_SESSION"],
                                       lease["TB_SESSION"], str(lease["TB_PORT"])]:
        raise Blocked("Recorded forwarding lease metadata does not match restored ownership")
    base = ssh_args(run=run, command="")[:-1]
    for session, command in (
        (lease["SSH_SESSION"], base),
        (lease["TB_SESSION"], base[:-1] + ["-o", "ExitOnForwardFailure=yes", "-N", "-L",
                                         f"{lease['TB_PORT']}:127.0.0.1:6006", base[-1]]),
    ):
        if session == lease["TB_SESSION"] and not state["tensorboard_enabled"]:
            continue
        result = journal.run(args=["tmux", "has-session", "-t", "=" + session], check=False,
                             description=f"Check local session {session}")
        if result.returncode:
            journal.run(args=["tmux", "new-session", "-d", "-s", session, shlex.join(command)],
                        description=f"Start local session {session}")


def ensure_watcher(*, journal: Journal, state: dict, retained: str | None = None) -> subprocess.Popen:
    """Require a fresh, live, lock-owning watcher before recording launch intent."""
    run_dir = Path(state["run"]["run_dir"])
    if not (run_dir / "setup.env").is_file() or digest(run_dir / "setup.env") != state.get("setup_sha256"):
        raise Blocked("Saved watcher setup is missing/modified; refusing restart")
    with (run_dir / "watcher.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Blocked("Watcher lock already held; refusing a duplicate launch") from error
        script = run_dir / "watcher.sh"
        if not script.is_file() or digest(script) != state.get("watcher_sha256"):
            raise Blocked("Saved watcher snapshot is missing/modified; refusing replacement")
        report = run_dir / "report.txt"
        if retained is not None:
            # Preserve the original refusal before the recovered watcher writes its report.
            if (os.environ.get("DESTROY_ON_BACKUP_FAILURE") != "yes" or report.is_symlink()
                    or report.read_text() != retained):
                raise Blocked("Retained watcher report or authorization changed")
            with (run_dir / f"report-retained-{time.time_ns()}.txt").open("x") as archive:
                archive.write(retained)
        elif report.exists() or report.is_symlink():
            raise Blocked("Watcher already produced a report; refusing restart")
        initialized = run_dir / "watcher.initialized"
        initialized.unlink(missing_ok=True)
    with (run_dir / "watcher.out").open("a") as output:
        process = subprocess.Popen(["bash", str(script), str(run_dir)], cwd=REPO,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                   start_new_session=True, close_fds=True)
    try:
        journal.event(kind="watcher_spawned", pid=process.pid)
        expected = f"{process.pid} {state['run']['instance_id']}"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise Blocked(f"Watcher exited during initialization; see {run_dir / 'watcher.out'}")
            if initialized.is_file() and initialized.read_text().strip() == expected:
                with (run_dir / "watcher.lock").open("a") as file:
                    try:
                        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        if process.poll() is None:
                            return process
                raise Blocked("Watcher did not retain its lock")
            time.sleep(0.05)
        raise Blocked("Watcher initialization timed out")
    except BaseException:
        process.kill()
        process.wait()
        raise


def launch(*, journal: Journal, state: dict, save: Callable[[], None]) -> None:
    """Start the watcher before transferring cleanup responsibility to remote services."""
    ensure_forwarding(journal=journal, state=state)
    script = (HELPERS / "start-services.sh").read_text()
    watcher = ensure_watcher(journal=journal, state=state)
    try:
        # Pass only dashboard flags, never credentials, through the launch script.
        wandb_enabled = "yes" if state["wandb_enabled"] else "no"
        tb_enabled = "yes" if state["tensorboard_enabled"] else "no"
        resume_enabled = "yes" if state.get("resume") else "no"
        eval_run_id = state.get("eval_run_id") or ""
        checkpoint_step = state.get("checkpoint_step")
        eval_checkpoint_step = "" if checkpoint_step is None else str(checkpoint_step)
        profile_rollouts = "yes" if state.get("profile_rollouts") else "no"
        benchmark_mode = "rollout_eval" if eval_run_id else ""
        script = (
            f"WANDB_ENABLED={wandb_enabled}\nTB_ENABLED={tb_enabled}\n"
            f"RESUME_ENABLED={resume_enabled}\n"
            f"EVAL_RUN_ID={shlex.quote(eval_run_id)}\n"
            f"EVAL_CHECKPOINT_STEP={shlex.quote(eval_checkpoint_step)}\n"
            f"PROFILE_ROLLOUTS={profile_rollouts}\n"
            f"BENCHMARK_MODE={shlex.quote(benchmark_mode)}\n" + script
        )
        journal.require_supervisor()
        if watcher.poll() is not None:
            raise Blocked("Watcher exited before launch")
        state["status"] = "awaiting_handoff"
        state["training_launch_requested"] = True
        save()
    except BaseException:
        # save() may have atomically published intent before a later logging failure.
        # Never roll back durable ownership, even if SSH was not yet dispatched.
        saved = json.loads((journal.directory / 'state.json').read_text())
        if not saved.get('training_launch_requested'):
            state['training_launch_requested'] = False
            watcher.kill()
            watcher.wait()
        raise
    if watcher.poll() is not None:
        raise Blocked('Watcher exited after launch intent; use /vast-recover')
    try:
        journal.run(args=ssh_args(run=state["run"], command="bash -s"),
                    input_text=script, timeout=120, description="Start training and backup services",
                    log_path=Path(state["run"]["run_dir"]) / "setup.log")
    except (Blocked, OSError, KeyboardInterrupt):
        # Serialize with the launcher. Lost SSH replies must not mark live runs failed.
        try:
            journal.run(args=ssh_args(
                run=state["run"],
                command="cd /workspace/nano-pi0/.vast-train/state && "
                        "exec 9>launch.lock && flock -w 20 9 && "
                        "test ! -e runner-requested && test ! -e run-status && "
                        "test ! -e completed && test ! -e failed && "
                        "printf 'failed launch driver\\n' > failed.tmp && mv failed.tmp failed"),
                timeout=30, check=False, description="Reconcile remote launch status")
        except Blocked:
            pass
        raise
    state["services_started"] = True
    save()


def handoff(
    *,
    journal: Journal,
    state: dict,
    save: Callable[[], None],
    wait_seconds: int = 690) -> int:
    """Keep the machine-readable handoff report local while reporting readiness checks."""
    run_dir = Path(state["run"]["run_dir"])
    result = journal.run(args=[sys.executable, str(HELPERS / "check-handoff.py"),
                               str(run_dir), "--wait-seconds", str(wait_seconds)],
                         timeout=max(wait_seconds, 35) + 15, check=False,
                         description="Check training, backup and watcher readiness", console_output=False)
    try:
        report = json.loads(result.stdout)
    except ValueError as error:
        raise Blocked("Handoff checker returned invalid output") from error
    write_json(path=run_dir / "handoff.json", value=report)
    if result.returncode == 0 and report.get("status") == "ready":
        state["status"] = "running"
        if report.get("run_name"):
            state["remote_run_name"] = report["run_name"]
        save()
        journal.event(kind="handoff_passed", instance_id=state["instance_id"])
    else:
        state["status"] = "awaiting_handoff"
        save()
        if result.returncode != 3:
            raise Blocked(f"Handoff not ready (exit {result.returncode}); watcher owns cleanup; "
                          f"see {run_dir / 'handoff.json'}")
    return result.returncode
