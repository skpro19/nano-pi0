"""Offer selection, hardware/network gates, and provisional rentals for one fresh run."""

from collections.abc import Callable
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid

from create_request import DISK_GB
from hardware_gate import cpu_rank, evaluate, evaluate_compute
from machine_history import recent_results, record_result
import policy
from policy import MAX_PRICE
from s3_presign import export_credentials, presign
from ssh_endpoint import select_endpoint
from workflow_common import (
    BUCKET, CHECKPOINT_BASE, DATASET_PATH, Blocked, HELPERS, PROFILE, REGION, REPO, Journal,
    git_preflight, instances, load_hf_token, load_wandb_key, lock, now, ssh_args, write_json,
)

OFFER_QUERY = (
    "gpu_name=RTX_4090 num_gpus=1 gpu_ram>=24 gpu_max_power>=400 compute_cap>=890 "
    "cpu_cores_effective>=24 cpu_ram>=64 pci_gen>=4 pcie_bw>=20 inet_down>=500 "
    f"inet_up>=200 reliability>=0.99 rentable=true verification=verified gpu_display_active=false disk_space>={DISK_GB}"
)

# Vast search syntax uses GB; raw RAM fields are reported in MB by the CLI.
OFFER_MINIMUMS = {
    "gpu_ram": 24000, "gpu_max_power": 400, "compute_cap": 890,
    "cpu_cores_effective": 24, "cpu_ram": 64000, "pci_gen": 4,
    "pcie_bw": 20, "inet_down": 500, "inet_up": 200,
    "reliability": 0.99, "disk_space": DISK_GB,
}
RESUME_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
ACTIVE_RUN_STATUSES = {
    "provisioning", "setup", "ready_to_launch", "awaiting_handoff", "running", "handed_off",
}


def validate_resume_id(run_id: str) -> str:
    """Accept only a single safe run identifier for an S3 checkpoint prefix."""
    if (not isinstance(run_id, str) or not RESUME_ID_PATTERN.fullmatch(run_id)
            or ".." in run_id):
        raise Blocked("Invalid resume run ID; expected a safe single path segment")
    return run_id


def resume_checkpoint_uri(*, run_id: str, name: str = "latest.pt") -> str:
    """Build the exact S3 object URI for one file in a resumable run."""
    validate_resume_id(run_id)
    return f"s3://{BUCKET}/{CHECKPOINT_BASE}/{run_id}/{name}"


def download_resume_checkpoint(*, journal: Journal, directory: Path, run_id: str) -> Path:
    """Download latest.pt into a private local iteration directory without touching S3 best files."""
    validate_resume_id(run_id)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    destination = directory / "latest.pt"
    temporary = directory / f".{run_id}-latest.pt.tmp"
    temporary.unlink(missing_ok=True)
    uri = resume_checkpoint_uri(run_id=run_id, name="latest.pt")
    log_directory = getattr(journal, "directory", None)
    log_path = (
        Path(log_directory) if isinstance(log_directory, (str, Path)) else directory
    ) / "resume.log"
    try:
        journal.run(
            args=[
                "aws", "s3", "cp", uri, str(temporary), "--profile", PROFILE,
                "--region", REGION, "--only-show-errors",
            ],
            timeout=900,
            log_path=log_path,
            description="Download resume checkpoint latest.pt from S3",
            console_output=False,
        )
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise Blocked("Downloaded resume checkpoint is missing or empty")
        temporary.chmod(0o600)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def require_s3_checkpoint_file(*, journal: Journal, run_id: str, name: str) -> None:
    """Verify a required S3 object exists using read-only metadata, preserving its contents."""
    uri = resume_checkpoint_uri(run_id=run_id, name=name)
    key = f"{CHECKPOINT_BASE}/{run_id}/{name}"
    result = journal.run(
        args=[
            "aws", "s3api", "head-object", "--bucket", BUCKET, "--key", key,
            "--profile", PROFILE, "--region", REGION,
        ],
        check=False,
        sensitive=True,
        description=f"Verify S3 resume artifact {name} exists",
    )
    if result.returncode == 0:
        return
    details = f"{getattr(result, 'stderr', '')} {getattr(result, 'stdout', '')}"
    if "(404)" in details or "Not Found" in details or "404" in details:
        raise Blocked(f"Required S3 resume checkpoint file is missing: {uri}")
    raise Blocked(f"Cannot verify S3 resume checkpoint file {uri}; check AWS access")


def check_no_live_resume_writer(*, root: Path, run_id: str, current: Path) -> None:
    """Refuse to resume a run that may still have another live or unclosed writer."""
    from training_control import watcher_status

    for state_path in sorted(root.glob("*/*/state.json")):
        iteration = state_path.parent
        if iteration.resolve() == current.resolve():
            continue
        try:
            state = json.loads(state_path.read_text())
            manifest_path = iteration / "manifest.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        except (OSError, ValueError) as error:
            raise Blocked(f"Cannot inspect existing iteration state: {iteration}") from error
        if not isinstance(state, dict) or not isinstance(manifest, dict):
            raise Blocked(f"Malformed existing iteration state: {iteration}")
        resume = manifest.get("resume") if isinstance(manifest.get("resume"), dict) else {}
        matches = (
            state.get("remote_run_name") == run_id
            or manifest.get("resume_run_id") == run_id
            or resume.get("run_id") == run_id
        )
        # A watcher can already be backing up a fresh run before handoff learns its ID.
        unidentified = state.get("training_launch_requested") and not (
            state.get("remote_run_name") or resume.get("run_id")
        )
        if not matches and not unidentified:
            continue
        identity = state.get("instance_id")
        run_dir = None
        watcher = "missing"
        if type(identity) is int and identity > 0 and not isinstance(identity, bool):
            run_dir = REPO / f".vast-train-local/nano-pi0-{identity}"
            watcher = watcher_status(directory=run_dir, identity=identity)
        report = run_dir / "report.txt" if run_dir is not None else None
        launched = (
            state.get("training_launch_requested") is True
            or state.get("status") in ACTIVE_RUN_STATUSES
        )
        if watcher != "missing" or (launched and (report is None or not report.is_file())):
            raise Blocked(
                f"Concurrent or unresolved live writer for run {run_id} in {iteration}; "
                "wait for terminal cleanup before resuming"
            )


def validate_local_dataset(config: dict) -> None:
    """Require the configured Vast dataset root and every selected task file locally."""
    from nano_pi0.training.config import dataset_paths

    settings = config["dataset"]
    if settings["root"] != DATASET_PATH:
        raise Blocked(
            f"Vast runs transfer only {DATASET_PATH}; dataset.root is {settings['root']!r}"
        )
    local_dataset = REPO / DATASET_PATH
    if not local_dataset.is_dir():
        raise Blocked(f"Local dataset directory is missing: {DATASET_PATH}")
    for task, path in dataset_paths(settings).items():
        if not path.is_file():
            raise Blocked(f"Configured dataset task file is missing: {task} ({path})")


def local_preflight(journal: Journal, *, config: dict) -> None:
    """Verify local tools, Vast access, the S3 bucket, and the locked environment."""
    # Reject missing credentials before any cloud operations or paid rental.
    if config.get("wandb", {}).get("enabled"):
        load_wandb_key()
    for command in ("vastai", "aws", "jq", "ssh", "ssh-keyscan", "scp", "git", "tmux",
                    "flock", "ss", "curl", "uv", "timeout"):
        if shutil.which(command) is None:
            raise Blocked(f"Missing required command: {command}")
    instances(journal)
    journal.run(args=["aws", "sts", "get-caller-identity", "--profile", PROFILE], sensitive=True)
    head = journal.run(args=["aws", "s3api", "head-bucket", "--bucket", BUCKET,
                             "--profile", PROFILE, "--region", REGION],
                       check=False, sensitive=True)
    if head.returncode:
        if "(404)" in head.stderr or "Not Found" in head.stderr:
            raise Blocked(
                f"S3 bucket s3://{BUCKET} does not exist. Create it first with an account "
                "that has s3:CreateBucket; the configured backup profile cannot create buckets")
        raise Blocked(f"Cannot access S3 bucket s3://{BUCKET} with profile {PROFILE}; "
                      "check AWS permissions")
    verify_s3_access()
    load_hf_token(journal)
    validate_local_dataset(config)
    journal.run(args=["uv", "lock", "--check"], log_path=journal.directory / "preflight.log")


def verify_s3_access() -> None:
    """Exercise the same presigned PUT/DELETE path used by the remote network gate."""
    credentials = export_credentials(profile=PROFILE)
    key = f"runs/.netgate/preflight-{uuid.uuid4().hex}"
    urls = {
        "PUT": presign(method="PUT", bucket=BUCKET, key=key, region=REGION, credentials=credentials),
        "DELETE": presign(method="DELETE", bucket=BUCKET, key=key, region=REGION,
                          credentials=credentials),
    }
    cleanup_needed = False
    try:
        try:
            request = urllib.request.Request(urls["PUT"], data=b"", method="PUT")
            with urllib.request.urlopen(request, timeout=30) as response:
                cleanup_needed = 200 <= response.status < 300
        except urllib.error.HTTPError as error:
            raise Blocked(f"S3 preflight PUT failed for s3://{BUCKET} (HTTP {error.code}); "
                          f"check bucket region and {PROFILE} PutObject permission") from error
        except (urllib.error.URLError, OSError) as error:
            raise Blocked(f"S3 preflight PUT network error for s3://{BUCKET}") from error
        if not cleanup_needed:
            raise Blocked(f"S3 preflight PUT was not accepted for s3://{BUCKET}")
        try:
            request = urllib.request.Request(urls["DELETE"], method="DELETE")
            with urllib.request.urlopen(request, timeout=30) as response:
                if not 200 <= response.status < 300:
                    raise Blocked(f"S3 preflight DELETE was not accepted for s3://{BUCKET}")
                cleanup_needed = False
        except urllib.error.HTTPError as error:
            raise Blocked(f"S3 preflight DELETE failed for s3://{BUCKET} (HTTP {error.code}); "
                          f"check {PROFILE} DeleteObject permission") from error
        except (urllib.error.URLError, OSError) as error:
            raise Blocked(f"S3 preflight DELETE network error for s3://{BUCKET}") from error
    finally:
        # Retry only if the first DELETE was not confirmed.
        if cleanup_needed:
            try:
                urllib.request.urlopen(urllib.request.Request(urls["DELETE"], method="DELETE"),
                                       timeout=30).close()
            except (urllib.error.HTTPError, urllib.error.URLError, OSError):
                pass


def shortlist(
    *,
    offers: list,
    quarantine: dict[str, float],
    epoch: float,
    history: dict[int, dict] | None = None) -> list[dict]:
    """Enforce every hard gate before ranking eligible, distinct machines."""
    ranked = []
    for offer in offers:
        try:
            rank = cpu_rank(offer["cpu_name"])
            if (offer["gpu_name"] != "RTX 4090" or type(offer["num_gpus"]) is not int
                    or offer["num_gpus"] != 1
                    or offer["rentable"] is not True or offer["verification"] != "verified"
                    or offer["gpu_display_active"] is not False):
                continue
            if any(isinstance(offer[key], bool) or not math.isfinite(float(offer[key]))
                   or float(offer[key]) < minimum
                   for key, minimum in OFFER_MINIMUMS.items()):
                continue
            if rank is None or any(isinstance(offer[key], bool) or not math.isfinite(float(offer[key]))
                                   or float(offer[key]) < 0 for key in ("dph_total", "disk_bw")):
                continue
            if float(offer["dph_total"]) > MAX_PRICE:
                continue
            if quarantine.get(str(offer["machine_id"]), -math.inf) > epoch - policy.GPU_QUARANTINE_SECONDS:
                continue
            if (type(offer["id"]) is not int or offer["id"] <= 0
                    or type(offer["machine_id"]) is not int or offer["machine_id"] <= 0):
                continue
            evidence = (history or {}).get(offer["machine_id"])
            if evidence and evidence["outcome"] != "passed":
                continue
            key = policy.ranking_key(offer=offer, cpu_rank=rank, success=evidence)
            ranked.append((key, offer))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    chosen = {}
    for _, offer in sorted(ranked, key=lambda entry: entry[0]):
        chosen.setdefault(offer["machine_id"], offer)
    return list(chosen.values())[:policy.MAX_ATTEMPTS]


def search_offers(*, journal: Journal, directory: Path, excluded: set[int]) -> list[dict]:
    """Keep provider JSON in the attempt log and print only a compact shortlist."""
    result = journal.run(args=["vastai", "search", "offers", OFFER_QUERY, "--order", "dph_total+",
                               "--storage", str(DISK_GB), "--raw"], log_path=directory / "offers.log",
                         description="Search verified RTX 4090 offers", console_output=False)
    try:
        offers = json.loads(result.stdout)
        if not isinstance(offers, list):
            raise ValueError("Not a list")
    except ValueError as error:
        raise Blocked("Invalid offer search output") from error
    quarantine = {}
    path = REPO / ".vast-train-local/failed-machines.tsv"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                timestamp, machine, reason = line.split("\t")
                if reason == "gpu-start-error":
                    quarantine[machine] = max(float(timestamp), quarantine.get(machine, 0))
            except ValueError:
                continue
    epoch = time.time()
    history = recent_results(directory=path.parent, epoch=epoch)
    available = [offer for offer in offers if isinstance(offer, dict)
                 and type(offer.get("machine_id")) is int and offer["machine_id"] not in excluded]
    chosen = shortlist(offers=available, quarantine=quarantine, epoch=epoch, history=history)
    write_json(path=directory / "offers.json", value={"captured_at": now(), "offers": chosen})
    journal.progress(text=f"Offers: {len(offers)} returned; {len(chosen)} shortlisted; "
                          f"cap ${MAX_PRICE:.2f}/h; logs: {directory}")
    for index, offer in enumerate(chosen, start=1):
        machine = offer["machine_id"]
        evidence = history.get(machine)
        summary = (f"prior pass: {evidence['latency_ms']}ms, {evidence['upload_kbps']} KB/s, "
                   f"{evidence['pcie_gbps']} GB/s H2D" if evidence else "no recent pass")
        journal.progress(text=f"#{index} offer={offer['id']} machine={machine} "
                              f"${float(offer['dph_total']):.3f}/h {offer['cpu_name']} "
                              f"PCIe={offer['pcie_bw']} GB/s down/up={offer['inet_down']}/"
                              f"{offer['inet_up']} Mbps; {summary}")
    if not chosen:
        raise Blocked("No supported, non-quarantined offers under the price cap")
    return chosen


def _actual_price(record: dict) -> float:
    """Require a finite, nonnegative hourly price from the running instance."""
    value = record.get("dph_total")
    try:
        if isinstance(value, bool):
            raise ValueError
        price = float(value)
        if not math.isfinite(price) or price < 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise Blocked("Running instance has missing or invalid actual price (dph_total)") from error
    return price


def _gpu_start_failure(message: str) -> bool:
    """Require both a GPU reference and a startup failure before quarantining."""
    return bool(re.search(
        r"\bgpus?\b.*(?:error|fail|unable to start)|(?:error|fail).*\bgpus?\b"
        r"|unable to start (?:the )?gpus?\b", message, re.IGNORECASE))


def quarantine_machine(machine: int) -> None:
    path = REPO / ".vast-train-local/failed-machines.tsv"
    with lock(REPO / ".vast-train-local/quarantine.lock"):
        with path.open("a") as file:
            file.write(f"{int(time.time())}\t{machine}\tgpu-start-error\n")
            file.flush()
            os.fsync(file.fileno())


def destroy_provisional(*, journal: Journal, attempt: dict, save: Callable[[], None]) -> None:
    """Destroy only an exact, unlaunched provisioning rental after verified absence."""
    identity = attempt["instance_id"]
    matches = [item for item in instances(journal)
               if item['id'] == identity or item.get('label') == attempt['label']]
    if len(matches) > 1 or (matches and (matches[0]['id'] != identity or matches[0].get('label') != attempt['label'])):
        raise Blocked("Provisional instance identity mismatch; refusing destruction")
    if matches:
        journal.run(args=["vastai", "destroy", "instance", str(identity), "-y"], check=False,
                    log_path=journal.directory / "provision.log")
    for _ in range(24):
        # A failed or malformed query raises; it never proves absence.
        if not any(item['id'] == identity or item.get('label') == attempt['label'] for item in instances(journal)):
            attempt["status"] = "removed"
            save()
            journal.event(kind="provisional_removed", instance_id=identity)
            return
        time.sleep(5)
    raise Blocked(f"Removal of provisional instance {identity} unverified; no replacement rented")


def cleanup_unlaunched(
    *,
    journal: Journal,
    state: dict,
    save: Callable[[], None]) -> str:
    """Destroy the exact known provisional rental after a pre-launch failure."""
    if state.get("training_launch_requested"):
        raise Blocked("Training launch intent is set; watcher owns cleanup")
    candidates = [attempt for attempt in state.get("attempts", [])
                  if attempt.get("status") in {"created", "accepted"}]
    if any(attempt.get('status') == 'create_requested' for attempt in state.get('attempts', [])):
        raise Blocked('Create unresolved; supervisor must reconcile the durable receipt')
    if not candidates:
        return "nothing_to_cleanup"
    if len(candidates) != 1:
        raise Blocked("Multiple provisional rentals; refusing to guess which to destroy")
    attempt = candidates[0]
    identity = attempt.get("instance_id")
    label = attempt.get("label")
    if (type(identity) is not int or identity <= 0 or not isinstance(label, str)
            or not label.strip() or state.get("instance_id", identity) != identity):
        raise Blocked("Missing or inconsistent provisional identity; refusing destruction")
    destroy_provisional(journal=journal, attempt=attempt, save=save)
    # A watcher startup failure can leave both local forwarding sessions behind.
    if state.get("lease"):
        journal.run(args=["bash", str(HELPERS / "local-wrapper-lease.sh"), "release-unstarted",
                          f"nano-pi0-{identity}", str(state["lease"]["INDEX"])], timeout=30)
    return "removed_and_verified"


def compute_gate(*, journal: Journal, run: dict, directory: Path) -> dict:
    """Benchmark every candidate before S3, separating bad evidence from a measured rejection."""
    identity = run['instance_id']
    command = (f'/opt/conda/bin/python - --warmup {policy.COMPUTE_WARMUP_SECONDS} '
               f'--duration {policy.COMPUTE_DURATION_SECONDS} --interval-ms {policy.COMPUTE_SAMPLE_INTERVAL_MS}')
    log = directory / f'compute-{identity}.log'
    result = journal.run(args=ssh_args(run=run, command=command),
                         input_text=(HELPERS / 'compute_probe.py').read_text(),
                         timeout=90, check=False, log_path=log,
                         description=f'Measure sustained BF16 throughput on instance {identity}')
    try:
        probe = json.loads(result.stdout) if not result.returncode else {}
    except ValueError:
        probe = {}
    report = evaluate_compute(probe=probe)
    write_json(path=directory / f'compute-{identity}.json', value=report)
    if any(reason.startswith('Incomplete or malformed') for reason in report['failures']):
        raise Blocked(f'Incomplete compute probe; inspect {log}')
    journal.progress(text=f"GPU compute: {probe['bf16_tflops']['median']:.1f} BF16 TFLOPS, "
                          f"{probe['clock_mhz']['median']:.0f} MHz, "
                          f"{probe['utilization_pct']['median']:.1f}% utilization, "
                          f"peak {probe['temperature_c']['max']:.1f} C")
    return report


def network_gate(*, journal: Journal, run: dict, directory: Path) -> dict:
    """Measure S3 PUT latency and upload speed on the instance before setup."""
    key = f"runs/.netgate/{uuid.uuid4().hex}"
    urls = journal.run(args=[sys.executable, str(HELPERS / "s3_presign.py"),
                             "--bucket", BUCKET, "--key", key, "--profile", PROFILE,
                             "--region", REGION], sensitive=True, timeout=60)
    try:
        signed = json.loads(urls.stdout)
        script = (f"export S3_PRESIGNED_PUT={shlex.quote(signed['put_object'])}\n"
                  f"export S3_PRESIGNED_DELETE={shlex.quote(signed['delete_object'])}\n"
                  + (HELPERS / "network-gate.sh").read_text())
    except (ValueError, KeyError, TypeError) as error:
        raise Blocked("Could not generate network-gate credentials") from error
    result = journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                         timeout=700, check=False, log_path=directory / "network.log",
                         description="Measure S3 PUT latency and upload speed")
    # Only a complete, unambiguous report is evidence about this machine.
    verdicts = [line for line in result.stdout.splitlines() if line.startswith(("PASSED", "REJECTED"))]
    verdict = verdicts[0] if len(verdicts) == 1 else ""
    passed = re.fullmatch(r"PASSED +latency=(\d+)ms +upload=(\d+) KB/s", verdict)
    if result.returncode == 0 and passed:
        return {"passed": True, "latency_ms": int(passed[1]), "upload_kbps": int(passed[2])}
    if result.returncode == 1 and verdict.startswith("REJECTED: "):
        # Missing samples can be caused by credentials or transport, not poor routing.
        confirmed = verdict.endswith("median cannot pass") or verdict.startswith("REJECTED: median ")
        return {"passed": False, "confirmed": confirmed, "reason": verdict}
    raise Blocked(f"Incomplete network probe (exit {result.returncode}); see {directory / 'network.log'}")


def _read_receipt(*, path: Path) -> dict:
    if not path.is_file():
        raise Blocked("Create request did not produce a receipt; state is unknown")
    try:
        receipt = json.loads(path.read_text())
        if not isinstance(receipt, dict) or receipt.get("label") != path.name.removeprefix("create-").removesuffix(".json"):
            raise ValueError("Receipt label mismatch")
        return receipt
    except (ValueError, OSError) as error:
        raise Blocked("Malformed create receipt; state is unknown") from error


class BoundedJournal:
    """Cap commands in nested helpers without mutating the journal used for cleanup."""

    def __init__(self, *, journal: Journal, deadline: float, stage: str):
        self.journal = journal
        self.deadline = min(deadline, journal.deadline) if isinstance(journal, BoundedJournal) else deadline
        self.stage = stage

    def __getattr__(self, name: str):
        return getattr(self.journal, name)

    def remaining(self) -> float:
        """Stop before another operation when the monotonic budget is spent."""
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise Blocked(f"{self.stage} deadline expired; no replacement rented")
        return seconds

    def run(self, *, timeout: float = 60, **kwargs):
        """Apply this stage's remaining time as an upper bound, not a new timeout."""
        return self.journal.run(timeout=min(timeout, self.remaining()), **kwargs)


def _wait_for_created_instance(*, journal: Journal, attempt: dict, identity: int | None) -> dict:
    """Wait only for exact identity; unknown creation must never permit retry."""
    deadline = time.monotonic() + policy.CREATE_VISIBILITY_SECONDS
    journal = BoundedJournal(journal=journal, deadline=deadline, stage="Create visibility")
    while True:
        records = instances(journal)
        by_label = [item for item in records if item.get("label") == attempt["label"]]
        if len(by_label) > 1:
            raise Blocked(f"Multiple instances match {attempt['label']}; refusing adoption")
        if by_label:
            record = by_label[0]
            if identity is not None and record["id"] != identity:
                raise Blocked("Created instance identity differs from exact-label instance")
            attempt.update(instance_id=record["id"], status="created")
            return record
        if identity is not None:
            by_id = [item for item in records if item["id"] == identity]
            if by_id:
                if by_id[0].get("label") != attempt["label"]:
                    raise Blocked("Created instance label differs from the exact create label; refusing adoption")
                attempt.update(instance_id=identity, status="created")
                return by_id[0]
        if time.monotonic() >= deadline:
            raise Blocked(f"Create outcome unknown for {attempt['label']}; no replacement rented")
        journal.progress(text=f"Waiting for exact create label {attempt['label']} to become visible")
        time.sleep(min(2, journal.remaining()))


def wait_for_start(*, journal: BoundedJournal, record: dict, attempt: dict) -> dict:
    """Poll provider state with a real elapsed-time limit and reject terminal states early."""
    started = time.monotonic()
    polls = BoundedJournal(journal=journal, deadline=started + policy.STARTUP_SECONDS, stage="Startup")
    identity = attempt["instance_id"]
    while True:
        elapsed = time.monotonic() - started
        status = str(record.get("actual_status", "unknown")).lower()
        message = str(record.get("status_msg", ""))
        journal.progress(text=f"Instance {identity}: {status} ({elapsed:.0f}s since creation)")
        if _gpu_start_failure(message):
            quarantine_machine(attempt["offer"]["machine_id"])
            return {"rejected": "GPU startup error; quarantined for 24h"}
        if "unable to start" in message.lower() or status in {"error", "failed", "exited", "offline", "stopped"}:
            return {"rejected": f"provider startup failure (status={status})", "cooldown": "startup"}
        journal.remaining()
        if elapsed >= policy.STARTUP_SECONDS:
            return {"rejected": f"startup timed out after {elapsed:.0f}s (status={status})"}
        if status == "running":
            return {"record": record}
        time.sleep(min(policy.poll_seconds(status=status, elapsed=elapsed), polls.remaining()))
        if time.monotonic() >= polls.deadline:
            journal.remaining()
            return {"rejected": f"startup timed out (status={status})"}
        record = next((item for item in instances(polls) if item["id"] == identity), None)
        if record is None or record.get("label") != attempt["label"]:
            raise Blocked("Created instance disappeared or label changed during startup; state is unknown")


def reject(
    *,
    journal: Journal,
    attempt: dict,
    save: Callable[[], None],
    reason: str,
    cooldown: str | None = None) -> None:
    """Save rejection evidence and verify destruction before allowing another offer."""
    attempt["rejected"] = reason
    save()
    machine = attempt["offer"]["machine_id"]
    journal.progress(text=f"Rejected machine {machine}: {reason}; verifying removal")
    journal.event(kind="provisional_rejected", instance_id=attempt["instance_id"], reason=reason)
    destroy_provisional(journal=journal, attempt=attempt, save=save)
    if cooldown:
        record_result(directory=REPO / ".vast-train-local", machine=machine, outcome=cooldown)
        journal.progress(text=f"Machine {machine}: {cooldown} cooldown {policy.COOLDOWN_SECONDS[cooldown] // 60} min")


def provision(
    *,
    journal: Journal,
    state: dict,
    directory: Path,
    commit: str,
    save: Callable[[], None],
    branch: str) -> dict:
    """Try distinct rentals within one monotonic budget, leaving cleanup unbounded by it."""
    cleanup_journal = journal
    journal = BoundedJournal(journal=journal, deadline=time.monotonic() + policy.PROVISION_SECONDS,
                             stage="Provisioning")
    root = directory
    attempts = state.setdefault("attempts", [])
    while True:
        if len(attempts) >= policy.MAX_ATTEMPTS:
            raise Blocked("All three provisioning attempts failed; no filters were weakened")
        remaining = journal.remaining()
        number = len(attempts) + 1
        directory = root / f"attempt-{number:02d}"
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        journal.progress(text=f"Provisioning attempt {number}/{policy.MAX_ATTEMPTS}; {remaining:.0f}s remaining")
        excluded = {attempt["offer"]["machine_id"] for attempt in attempts}
        offer = search_offers(journal=journal, directory=directory, excluded=excluded)[0]
        journal.progress(text=f"Selected offer={offer['id']} machine={offer['machine_id']} "
                              f"location={offer.get('geolocation', 'unknown')}; ${float(offer['dph_total']):.3f}/h")
        git_preflight(journal=journal, expected=commit, branch=branch)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        label = f"nano-pi0-train-{timestamp}-{uuid.uuid4().hex[:12]}"
        attempt = {"label": label, "offer": offer, "status": "create_requested", "created_at": now()}
        if any(record.get("label") == label for record in instances(journal)):
            raise Blocked("Instance label existed before create; refusing to rent or adopt it")
        # Never initiate a rental without time for the full request and visibility window.
        if journal.remaining() < policy.CREATE_SECONDS + policy.CREATE_VISIBILITY_SECONDS:
            raise Blocked("Provisioning deadline too close to create and verify a rental")
        journal.require_supervisor()
        attempts.append(attempt)
        state["status"] = "provisioning"
        save()  # Durable intent before any create request.
        journal.event(kind="create_requested", label=label, offer_id=offer["id"])
        receipt_path = directory / f"create-{label}.json"
        result = journal.run(args=[sys.executable, str(HELPERS / "create_request.py"),
                                   "--offer-id", str(offer["id"]), "--label", label,
                                   "--result", str(receipt_path)],
                             check=False, sensitive=True, timeout=policy.CREATE_SECONDS,
                             description=f"Rent offer {offer['id']} on machine {offer['machine_id']}")
        journal.event(kind="create_returned", exit_code=result.returncode)
        if result.returncode != 0 and not receipt_path.exists():
            raise Blocked("Create transport failed without a receipt; state is unknown")
        receipt = _read_receipt(path=receipt_path)
        if receipt.get('offer_id') != offer['id']:
            raise Blocked('Create receipt offer mismatch; refusing adoption')
        outcome = receipt.get("outcome")
        if outcome == "rejected":
            if any(record.get("label") == label for record in instances(journal)):
                raise Blocked("Rejection receipt conflicts with an exact-label instance; no replacement rented")
            attempt["status"] = "removed"
            attempt["rejected"] = f"Create rejected: {receipt.get('reason', 'unknown')}"
            journal.progress(text=attempt["rejected"])
            save()
            journal.event(kind="create_explicitly_rejected", label=label,
                          reason=receipt.get("reason", "unknown"))
            continue
        if outcome != "created":
            raise Blocked(f"Create outcome unknown for {label} (reason={receipt.get('reason', 'unknown')}); "
                          f"receipt={receipt_path}; no replacement rented")
        identity = receipt.get("instance_id")
        if type(identity) is not int or identity <= 0:
            raise Blocked("Created receipt lacks a valid instance ID; state is unknown")
        record = _wait_for_created_instance(journal=journal, attempt=attempt, identity=identity)
        save()
        identity = record["id"]
        run_dir = REPO / f".vast-train-local/nano-pi0-{identity}"
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(path=run_dir / "instance.json", value=record)
        started = time.monotonic()
        startup = wait_for_start(journal=journal, record=record, attempt=attempt)
        startup_seconds = round(time.monotonic() - started, 1)
        if "rejected" in startup:
            reject(journal=cleanup_journal, attempt=attempt, save=save,
                   reason=startup["rejected"], cooldown=startup.get("cooldown"))
            continue
        record = startup["record"]
        write_json(path=run_dir / "instance.json", value=record)  # Sensitive, mode 600.
        actual_price = _actual_price(record)
        journal.progress(text=f"Instance {identity} running at ${actual_price:.3f}/h; checking SSH")
        ssh_journal = BoundedJournal(journal=journal, deadline=time.monotonic() + policy.SSH_SECONDS,
                                     stage="SSH readiness")
        selected = select_endpoint(journal=ssh_journal, record=record, attempt=attempt,
                                   known_hosts=run_dir / "known_hosts", save=save)
        run = {**selected, "known_hosts": str(run_dir / "known_hosts"),
               "instance_id": identity, "label": label, "run_dir": str(run_dir),
               "offer": attempt["offer"], "actual_price": actual_price}
        probe_result = journal.run(args=ssh_args(run=run, command="bash -s"),
                                   input_text=(HELPERS / "hardware-probe.sh").read_text(),
                                   timeout=120, check=False, log_path=directory / f"hardware-{identity}.log",
                                   description=f"Probe CPU, memory, GPU and PCIe on instance {identity}")
        try:
            probe = json.loads(probe_result.stdout) if not probe_result.returncode else {}
        except ValueError:
            probe = {}
        report = evaluate(probe=probe, offer=attempt["offer"])
        write_json(path=directory / f"hardware-{identity}.json", value=report)
        if not report["passed"]:
            failures = report["failures"]
            if any(reason.startswith('Incomplete or malformed') for reason in failures):
                raise Blocked(f'Incomplete hardware probe; inspect {directory / f"hardware-{identity}.log"}')
            reject(journal=cleanup_journal, attempt=attempt, save=save,
                   reason="Hardware: " + "; ".join(failures), cooldown="hardware")
            continue
        pcie = probe["gpus"][0]["pcie_h2d_gbps"]
        journal.progress(text=f"Hardware passed: {probe['physical_cores']} physical cores, "
                              f"{probe['memory_bytes'] / 1e9:.1f} GB RAM, {pcie:.1f} GB/s PCIe H2D")
        compute = compute_gate(journal=journal, run=run, directory=directory)
        if not compute['passed']:
            reject(journal=cleanup_journal, attempt=attempt, save=save,
                   reason='GPU compute: ' + '; '.join(compute['failures']), cooldown='hardware')
            continue
        network = network_gate(journal=journal, run=run, directory=directory)
        write_json(path=directory / "network.json", value=network)
        if not network["passed"]:
            reject(journal=cleanup_journal, attempt=attempt, save=save, reason=network["reason"],
                   cooldown="network" if network["confirmed"] else None)
            continue
        journal.remaining()
        journal.progress(text=f"S3 passed: latency={network['latency_ms']}ms, upload={network['upload_kbps']} KB/s")
        record_result(directory=REPO / ".vast-train-local", machine=offer["machine_id"], outcome="passed",
                      pcie_gbps=pcie, latency_ms=network["latency_ms"], upload_kbps=network["upload_kbps"],
                      actual_price=actual_price, startup_seconds=startup_seconds)
        state["run"] = run
        state["instance_id"] = identity
        state["status"] = "setup"
        attempt["status"] = "accepted"
        save()
        journal.event(kind="provisioned", instance_id=identity)
        return run
