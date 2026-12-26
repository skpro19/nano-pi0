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
from hardware_gate import cpu_rank, evaluate
from s3_presign import export_credentials, presign
from ssh_endpoint import select_endpoint
from workflow_common import (
    BUCKET, DATASET_PATH, Blocked, HELPERS, MAX_PRICE, PROFILE, REGION, REPO, Journal,
    git_preflight, instances, load_hf_token, lock, now, ssh_args, write_json,
)

OFFER_QUERY = (
    "gpu_name=RTX_4090 num_gpus=1 gpu_ram>=24 gpu_max_power>=400 compute_cap>=890 "
    "cpu_cores_effective>=24 cpu_ram>=64 pci_gen>=4 pcie_bw>=20 inet_down>=500 "
    f"inet_up>=200 reliability>=0.99 rentable=true verification=verified gpu_display_active=false disk_space>={DISK_GB}"
)
CREATE_VISIBILITY_SECONDS = 60

# Vast search syntax uses GB; raw RAM fields are reported in MB by the CLI.
OFFER_MINIMUMS = {
    "gpu_ram": 24000, "gpu_max_power": 400, "compute_cap": 890,
    "cpu_cores_effective": 24, "cpu_ram": 64000, "pci_gen": 4,
    "pcie_bw": 20, "inet_down": 500, "inet_up": 200,
    "reliability": 0.99, "disk_space": DISK_GB,
}


def local_preflight(journal: Journal) -> None:
    """Verify local tools, Vast access, the S3 bucket, and the locked environment."""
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
    local_dataset = REPO / DATASET_PATH
    if not local_dataset.is_dir() or not any(local_dataset.rglob("*.hdf5")):
        raise Blocked(f"Local dataset directory is missing or empty: {DATASET_PATH}")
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


def shortlist(*, offers: list, quarantine: dict[str, float], epoch: float) -> list[dict]:
    ranked = []
    for offer in offers:
        try:
            rank = cpu_rank(offer["cpu_name"])
            if (offer["gpu_name"] != "RTX 4090" or offer["num_gpus"] != 1
                    or offer["rentable"] is not True or offer["verification"] != "verified"
                    or offer["gpu_display_active"] is not False):
                continue
            if any(not math.isfinite(float(offer[key])) or float(offer[key]) < minimum
                   for key, minimum in OFFER_MINIMUMS.items()):
                continue
            numeric = {key: float(offer[key]) for key in (
                "dph_total", "disk_bw", "reliability", "cpu_cores_effective", "cpu_ram", "pcie_bw")}
            if rank is None or any(not math.isfinite(value) for value in numeric.values()):
                continue
            if not 0 <= numeric["dph_total"] <= MAX_PRICE:
                continue
            if quarantine.get(str(offer["machine_id"]), 0) > epoch - 86400:
                continue
            if (type(offer["id"]) is not int or offer["id"] <= 0
                    or type(offer["machine_id"]) is not int or offer["machine_id"] <= 0):
                continue
            ranked.append((rank, numeric["dph_total"], -numeric["disk_bw"], -numeric["reliability"], offer))
        except (KeyError, TypeError, ValueError):
            continue
    ranked.sort(key=lambda entry: entry[:4])
    return [entry[-1] for entry in ranked[:3]]


def search_offers(*, journal: Journal, directory: Path, excluded: set[int]) -> list[dict]:
    result = journal.run(args=["vastai", "search", "offers", OFFER_QUERY, "--order", "dph_total+",
                               "--storage", str(DISK_GB), "--raw"], log_path=directory / "offers.log")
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
    chosen = shortlist(offers=[offer for offer in offers if offer.get("machine_id") not in excluded],
                       quarantine=quarantine, epoch=time.time())
    write_json(path=directory / "offers.json", value={"captured_at": now(), "offers": chosen})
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
    record = next((item for item in instances(journal) if item["id"] == identity), None)
    if record is not None and record.get("label") != attempt["label"]:
        raise Blocked("Provisional instance identity mismatch; refusing destruction")
    if record is not None:
        journal.run(args=["vastai", "destroy", "instance", str(identity), "-y"], check=False,
                    log_path=journal.directory / "provision.log")
    for _ in range(24):
        # A failed or malformed query raises; it never proves absence.
        if not any(item["id"] == identity for item in instances(journal)):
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


def network_gate(*, journal: Journal, run: dict, directory: Path) -> bool:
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
    except (ValueError, KeyError) as error:
        raise Blocked("Could not generate network-gate credentials") from error
    result = journal.run(args=ssh_args(run=run, command="bash -s"), input_text=script,
                         timeout=700, check=False, log_path=directory / "network.log")
    return result.returncode == 0 and any(line.startswith("PASSED") for line in result.stdout.splitlines())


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


def _wait_for_created_instance(*, journal: Journal, attempt: dict, identity: int | None) -> dict:
    deadline = time.monotonic() + CREATE_VISIBILITY_SECONDS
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
        time.sleep(min(5, max(0, deadline - time.monotonic())))


def provision(*, journal: Journal, state: dict, directory: Path,
              commit: str, save: Callable[[], None], branch: str) -> dict:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    attempts = state.setdefault("attempts", [])
    while True:
        if len(attempts) >= 3:
            raise Blocked("All three provisioning attempts failed; no filters were weakened")
        excluded = {attempt["offer"]["machine_id"] for attempt in attempts}
        offer = search_offers(journal=journal, directory=directory, excluded=excluded)[0]
        git_preflight(journal=journal, expected=commit, branch=branch)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        label = f"nano-pi0-train-{timestamp}-{uuid.uuid4().hex[:12]}"
        attempt = {"label": label, "offer": offer, "status": "create_requested", "created_at": now()}
        attempts.append(attempt)
        state["status"] = "provisioning"
        save()  # Durable intent before any create request.
        journal.event(kind="create_requested", label=label, offer_id=offer["id"])
        if any(record.get("label") == label for record in instances(journal)):
            raise Blocked("Instance label existed before create; refusing to rent or adopt it")
        receipt_path = directory / f"create-{label}.json"
        result = journal.run(args=[sys.executable, str(HELPERS / "create_request.py"),
                                   "--offer-id", str(offer["id"]), "--label", label,
                                   "--result", str(receipt_path)],
                             check=False, sensitive=True, timeout=120)
        journal.event(kind="create_returned", exit_code=result.returncode)
        if result.returncode != 0 and not receipt_path.exists():
            raise Blocked("Create transport failed without a receipt; state is unknown")
        receipt = _read_receipt(path=receipt_path)
        outcome = receipt.get("outcome")
        if outcome == "rejected":
            if any(record.get("label") == label for record in instances(journal)):
                raise Blocked("Rejection receipt conflicts with an exact-label instance; no replacement rented")
            attempt["status"] = "removed"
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
        rejected = False
        for _ in range(60):
            message = str(record.get("status_msg", ""))
            gpu_failure = _gpu_start_failure(message)
            if gpu_failure or "unable to start" in message.lower():
                if gpu_failure:
                    quarantine_machine(attempt["offer"]["machine_id"])
                rejected = True
                break
            if record.get("actual_status") == "running":
                break
            time.sleep(10)
            records = instances(journal)
            record = next((item for item in records if item["id"] == identity), None)
            if record is None:
                raise Blocked("Created instance disappeared while starting; state is unknown")
        else:
            rejected = True
        if rejected:
            attempt["rejected"] = "instance did not start"
            save()
            destroy_provisional(journal=journal, attempt=attempt, save=save)
            continue
        write_json(path=run_dir / "instance.json", value=record)  # Sensitive, mode 600.
        actual_price = _actual_price(record)
        selected = select_endpoint(journal=journal, record=record, attempt=attempt,
                                   known_hosts=run_dir / "known_hosts", save=save)
        run = {**selected, "known_hosts": str(run_dir / "known_hosts"),
               "instance_id": identity, "label": label, "run_dir": str(run_dir),
               "offer": attempt["offer"], "actual_price": actual_price}
        probe_result = journal.run(args=ssh_args(run=run, command="bash -s"),
                                   input_text=(HELPERS / "hardware-probe.sh").read_text(),
                                   timeout=120, check=False, log_path=directory / f"hardware-{identity}.log")
        try:
            probe = json.loads(probe_result.stdout) if not probe_result.returncode else {}
        except ValueError:
            probe = {}
        report = evaluate(probe=probe, offer=attempt["offer"])
        write_json(path=directory / f"hardware-{identity}.json", value=report)
        if not report["passed"] or not network_gate(journal=journal, run=run, directory=directory):
            attempt["rejected"] = "hardware/network gate rejected"
            save()
            destroy_provisional(journal=journal, attempt=attempt, save=save)
            continue
        state["run"] = run
        state["instance_id"] = identity
        state["status"] = "setup"
        attempt["status"] = "accepted"
        save()
        journal.event(kind="provisioned", instance_id=identity)
        return run
