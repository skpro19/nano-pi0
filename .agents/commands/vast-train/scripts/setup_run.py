"""Bounded setup, dataset/credential transfer, launch, and handoff for one rental."""

from collections.abc import Callable
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

import yaml

from workflow_common import (
    BUCKET, CHECKPOINT_BASE, DATASET_PATH, HELPERS, LIBERO_COMMIT, LIBERO_URL,
    PROFILE, REGION, REPO, RUNS_BASE, Blocked, Journal, atomic_write, digest,
    load_hf_token, scp_args, ssh_args, write_env, write_json,
)


def dataset_manifest(local_root: Path) -> dict:
    """Build a deterministic size/SHA-256 manifest for every dataset file."""
    files = {}
    for path in sorted(item for item in local_root.rglob("*") if item.is_file()):
        files[path.relative_to(local_root).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
    if not files:
        raise Blocked(f"Dataset directory is empty: {local_root}")
    return {"root": DATASET_PATH, "files": files}


def upload_dataset(*, journal: Journal, local_root: Path, manifest: dict,
                   manifest_path: Path) -> None:
    write_json(path=manifest_path, value=manifest)
    journal.run(args=["aws", "s3", "sync", str(local_root),
                      f"s3://{BUCKET}/{DATASET_PATH}/", "--profile", PROFILE,
                      "--region", REGION, "--only-show-errors"],
                timeout=7200, log_path=journal.directory / "dataset-upload.log")
    journal.run(args=["aws", "s3", "cp", str(manifest_path),
                      f"s3://{BUCKET}/{DATASET_PATH}.manifest.json", "--profile", PROFILE,
                      "--region", REGION, "--only-show-errors"],
                timeout=300, log_path=journal.directory / "dataset-upload.log")


def transfer_secrets(*, journal: Journal, run: dict) -> None:
    exported = journal.run(args=["aws", "configure", "export-credentials", "--profile", PROFILE,
                                 "--format", "env-no-export"], sensitive=True).stdout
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

    def transfer(*, text: str, destination: str) -> None:
        fd, name = tempfile.mkstemp(prefix="nano-pi0-secret-")
        os.close(fd)
        path = Path(name)
        try:
            path.write_text(text)
            path.chmod(0o600)
            journal.run(args=scp_args(run=run, source=path, destination=destination),
                        timeout=120, sensitive=True)
            journal.run(args=ssh_args(run=run, command=f"chmod 600 {shlex.quote(destination)}"))
        finally:
            path.unlink(missing_ok=True)

    transfer(text="".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items()),
             destination="/workspace/nano-pi0/.vast-train/s3-env.env")
    transfer(text=f"HF_TOKEN={shlex.quote(token)}\n",
             destination="/workspace/nano-pi0/.vast-train/hf.env")


def prepare_dataset(*, journal: Journal, run: dict, directory: Path) -> None:
    local_root = REPO / DATASET_PATH
    manifest = dataset_manifest(local_root)
    manifest_path = directory / "dataset-manifest.json"
    upload_dataset(journal=journal, local_root=local_root, manifest=manifest,
                   manifest_path=manifest_path)
    journal.run(args=scp_args(run=run, source=manifest_path,
                              destination="/workspace/nano-pi0/.vast-train/dataset-manifest.json"),
                timeout=120)
    script = (
        "set -euo pipefail\n"
        "cd /workspace/nano-pi0\n"
        "set -a\n"
        "source .vast-train/s3-env.env\n"
        "set +a\n"
        f"mkdir -p {shlex.quote(DATASET_PATH)}\n"
        "AWS_MAX_ATTEMPTS=10 AWS_RETRY_MODE=adaptive aws s3 sync "
        f"s3://{BUCKET}/{DATASET_PATH}/ {shlex.quote(DATASET_PATH)}/ --only-show-errors\n"
        f"export DATASET_PATH={shlex.quote(DATASET_PATH)}\n"
        "export DATASET_MANIFEST=.vast-train/dataset-manifest.json\n"
        + (HELPERS / "verify-dataset.sh").read_text()
    )
    journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                timeout=7200, log_path=Path(run["run_dir"]) / "setup.log")


def verify_vlm(*, journal: Journal, run: dict, revision: str) -> None:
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
                timeout=1800, log_path=Path(run["run_dir"]) / "setup.log")


def allocate_lease(*, journal: Journal, run: dict) -> dict:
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
                         timeout=30)
    fields = result.stdout.splitlines()
    if len(fields) != 4 or not fields[0].isdigit() or not fields[3].isdigit():
        raise Blocked("Invalid local wrapper allocation")
    index, ssh, tb, port = fields
    return {"INDEX": int(index), "SSH_SESSION": ssh, "TB_SESSION": tb, "TB_PORT": int(port),
            "LOCAL_OWNER_FILE": f"/tmp/nano-pi0-local-wrapper-{index}.owner"}


def setup(*, journal: Journal, state: dict, config_path: Path,
          commit: str, save: Callable[[], None], branch: str) -> None:
    run = state["run"]
    run_dir = Path(run["run_dir"])
    config = yaml.safe_load(config_path.read_text())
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
                timeout=3600, log_path=log_path)
    journal.run(args=scp_args(run=run, source=config_path,
                              destination="/workspace/nano-pi0/.vast-train/train-config.yaml"),
                timeout=120, log_path=log_path)
    transfer_secrets(journal=journal, run=run)
    prepare_dataset(journal=journal, run=run, directory=journal.directory)
    verify_vlm(journal=journal, run=run, revision=config["vlm"]["revision"])
    state["lease"] = allocate_lease(journal=journal, run=run)
    save()
    values = {
        "REPO": str(REPO), "INSTANCE_ID": run["instance_id"], "INSTANCE_LABEL": run["label"],
        "SSH_HOST": run["host"], "SSH_PORT": run["port"], "SSH_KNOWN_HOSTS": run["known_hosts"],
        "GIT_COMMIT": commit, "GIT_BRANCH": branch, "OFFER_ID": run["offer"]["id"],
        "MACHINE_ID": run["offer"]["machine_id"], "OFFER_DPH_TOTAL": run["offer"]["dph_total"],
        "ACTUAL_DPH_TOTAL": run["actual_price"], "CONFIG_SLUG": config_path.stem, "RUN_NAME": "",
        "RESOLVED_CONFIG": str(config_path), "DATASET_PATH": DATASET_PATH,
        "CHECKPOINT_EVERY": config["checkpoint"]["save_every_n_steps"],
        "STEPS": config["num_steps"], "S3_BUCKET": BUCKET,
        "S3_CHECKPOINT_BASE": CHECKPOINT_BASE, "S3_RUNS_BASE": RUNS_BASE,
        "AWS_PROFILE": PROFILE, "AWS_REGION": REGION, "WATCHER_ASSUME_STARTED": "yes",
        "WATCHER_PID": str(run_dir / "watcher.pid"), "WATCHER_LOG": str(run_dir / "watcher.log"),
        "REPORT": str(run_dir / "report.txt"), "REMOTE_PROJECT": "/workspace/nano-pi0",
        "REMOTE_STATE": "/workspace/nano-pi0/.vast-train/state",
        "TRAIN_SESSION": "train", **state["lease"],
    }
    values["TB_URL"] = f"http://localhost:{values['TB_PORT']}/"
    write_env(path=run_dir / "setup.env", values=values)
    state["setup_sha256"] = digest(run_dir / "setup.env")
    watcher = run_dir / "watcher.sh"
    atomic_write(path=watcher, text=(HELPERS / "local-watcher.sh").read_text())
    state["watcher_sha256"] = digest(watcher)
    state["status"] = "ready_to_launch"
    save()


def ensure_forwarding(*, journal: Journal, state: dict) -> None:
    run, lease = state["run"], state["lease"]
    restored = journal.run(args=["bash", str(HELPERS / "local-wrapper-lease.sh"), "restore",
                                 f"nano-pi0-{run['instance_id']}", str(lease["INDEX"])], timeout=30)
    if restored.stdout.splitlines() != [str(lease["INDEX"]), lease["SSH_SESSION"],
                                       lease["TB_SESSION"], str(lease["TB_PORT"])]:
        raise Blocked("Recorded forwarding lease metadata does not match restored ownership")
    base = ssh_args(run=run, command="")[:-1]
    for session, command in (
        (lease["SSH_SESSION"], base),
        (lease["TB_SESSION"], base[:-1] + ["-o", "ExitOnForwardFailure=yes", "-N", "-L",
                                         f"{lease['TB_PORT']}:127.0.0.1:6006", base[-1]]),
    ):
        result = journal.run(args=["tmux", "has-session", "-t", "=" + session], check=False)
        if result.returncode:
            journal.run(args=["tmux", "new-session", "-d", "-s", session, shlex.join(command)])


def ensure_watcher(*, journal: Journal, state: dict) -> subprocess.Popen:
    """Require a fresh, live, lock-owning watcher before recording launch intent."""
    run_dir = Path(state["run"]["run_dir"])
    if not (run_dir / "setup.env").is_file() or digest(run_dir / "setup.env") != state.get("setup_sha256"):
        raise Blocked("Saved watcher setup is missing/modified; refusing restart")
    with (run_dir / "watcher.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Blocked("Watcher lock already held; refusing a duplicate launch") from error
        initialized = run_dir / "watcher.initialized"
        initialized.unlink(missing_ok=True)
        if (run_dir / "report.txt").exists():
            raise Blocked("Watcher already produced a report; refusing restart")
        script = run_dir / "watcher.sh"
        if not script.is_file() or digest(script) != state.get("watcher_sha256"):
            raise Blocked("Saved watcher snapshot is missing/modified; refusing replacement")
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
    ensure_forwarding(journal=journal, state=state)
    script = (HELPERS / "start-services.sh").read_text()
    watcher = ensure_watcher(journal=journal, state=state)
    try:
        state["status"] = "awaiting_handoff"
        state["training_launch_requested"] = True
        save()
        if watcher.poll() is not None:
            raise Blocked("Watcher exited before launch")
    except BaseException:
        # No remote launch was attempted; return cleanup ownership to the driver.
        state["training_launch_requested"] = False
        watcher.kill()
        watcher.wait()
        raise
    try:
        journal.run(args=ssh_args(run=state["run"], command="bash -s"),
                    input_text=script, timeout=120,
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
                timeout=30, check=False)
        except Blocked:
            pass
        raise
    state["services_started"] = True
    save()


def handoff(*, journal: Journal, state: dict, save: Callable[[], None],
            wait_seconds: int = 690) -> int:
    run_dir = Path(state["run"]["run_dir"])
    result = journal.run(args=[sys.executable, str(HELPERS / "check-handoff.py"),
                               str(run_dir), "--wait-seconds", str(wait_seconds)],
                         timeout=max(wait_seconds, 35) + 15, check=False)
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
