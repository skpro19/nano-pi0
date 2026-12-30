"""Run the evaluation-only paired sequential versus batched rollout study."""

import copy
import hashlib
import json
import math
import random
from time import perf_counter, time
from pathlib import Path

from nano_pi0 import inference
from nano_pi0.benchmarking import inputs, scaling
from nano_pi0.benchmarking.paired_core import (
    BASE_SEEDS,
    BLOCK_ORDER_SEED,
    CONTROL_WIDTH,
    DEFAULT_TOLERANCES,
    EXPECTED_TASKS,
    EXPECTED_TRIALS,
    JOB_KEYS,
    METHODS,
    PROTOCOL_FORMAT,
    REPEATS_PER_START,
    REQUIRED_ACTION_CHUNK_SIZE,
    REQUIRED_EXECUTE_ACTION_STEPS,
    REQUIRED_MAX_ENV_STEPS,
    REQUIRED_NUM_ACTION_STEPS,
    STARTS_PER_TASK,
    TIE_RULE,
    TREATMENT_BATCH_SIZE,
    TREATMENT_WIDTH,
    TRIALS_PER_TASK,
    block_coverage_issues as block_coverage_issues,
    canonical_job as canonical_job,
    method_width as _method_width,
    protocol_fingerprint as protocol_fingerprint,
    trial_key as trial_key,
)
from nano_pi0.benchmarking.workload import _workload_jobs
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.rollout import _trial_seed

PROVENANCE_KEYS = (
    "commit",
    "gpu",
    "torch",
    "cuda",
    "manifest_sha256",
    "source_sha256",
)


def _resolve_tolerances(*, tolerances):
    """Require a complete, finite tolerance table so gates cannot silently default."""
    if tolerances is None:
        values = copy.deepcopy(DEFAULT_TOLERANCES)
    else:
        unknown = [key for key in tolerances if key not in DEFAULT_TOLERANCES]
        missing = [key for key in DEFAULT_TOLERANCES if key not in tolerances]
        if missing or unknown:
            raise ValueError(
                f"Tolerance keys must match planning table (missing={missing}, unknown={unknown})"
            )
        values = copy.deepcopy(tolerances)
    for key in ("mean_bias_pp", "checkpoint_bias_pp", "selection_regret_pp", "rank_tau_b"):
        value = values[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"tolerance {key} must be a positive finite number")
    confidence = values["confidence"]
    if type(confidence) not in (int, float) or not 0 < confidence < 1:
        raise ValueError("tolerance confidence must be between 0 and 1")
    if type(values["min_checkpoints_for_tau"]) is not int or values["min_checkpoints_for_tau"] < 2:
        raise ValueError("min_checkpoints_for_tau must be an integer of at least 2")
    if type(values["bootstrap_replicates"]) is not int or values["bootstrap_replicates"] < 1:
        raise ValueError("bootstrap_replicates must be a positive integer")
    if type(values["bootstrap_seed"]) is not int:
        raise ValueError("bootstrap_seed must be an integer")
    return values


def _validate_jobs(*, jobs, config):
    """Reject any schedule that is not the frozen 4 x 5 x 2 = 40 paired-trial workload."""
    rollout = config["rollout"]
    if config["model"]["action_chunk_size"] != REQUIRED_ACTION_CHUNK_SIZE:
        raise ValueError("Expected a 50-action prediction chunk")
    if rollout["max_env_steps"] != REQUIRED_MAX_ENV_STEPS:
        raise ValueError("Expected a 300-step episode cap")
    if rollout["execute_action_steps"] != REQUIRED_EXECUTE_ACTION_STEPS:
        raise ValueError("Expected 20-action executed prefixes")
    if (
        type(rollout["num_action_steps"]) is not int
        or rollout["num_action_steps"] != REQUIRED_NUM_ACTION_STEPS
    ):
        raise ValueError("Expected 10-action refinement steps")
    if rollout["trials_per_task"] != TRIALS_PER_TASK:
        raise ValueError(f"Expected {TRIALS_PER_TASK} trials per task")
    tasks = config["dataset"]["tasks"]
    if len(tasks) != EXPECTED_TASKS:
        raise ValueError(f"Expected {EXPECTED_TASKS} configured tasks")
    if len(jobs) != EXPECTED_TRIALS:
        raise ValueError(f"Expected {EXPECTED_TRIALS} workload trials, received {len(jobs)}")
    keys = [trial_key(trial=job) for job in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Workload contains duplicate seeded jobs")
    for task in tasks:
        task_jobs = [job for job in jobs if job["task"] == task]
        starts = {(job["task"], job["episode"]) for job in task_jobs}
        if len(task_jobs) != TRIALS_PER_TASK or len(starts) != STARTS_PER_TASK:
            raise ValueError(
                f"Task {task} must have {STARTS_PER_TASK} starts and {TRIALS_PER_TASK} trials"
            )
        for job in task_jobs:
            if job["repeat"] not in range(REPEATS_PER_START):
                raise ValueError(f"Unexpected repeat index for {task}/{job['episode']}")
            env_seed = _trial_seed(
                base_seed=rollout["seed"],
                task=job["task"],
                episode=job["episode"],
                repeat=0,
                stream="env",
            )
            policy_seed = _trial_seed(
                base_seed=rollout["seed"],
                task=job["task"],
                episode=job["episode"],
                repeat=job["repeat"],
                stream="policy",
            )
            if job["env_seed"] != env_seed or job["policy_seed"] != policy_seed:
                raise ValueError("Trial seed derivation does not match production evaluation")


def schedule_jobs(*, state, base_seed):
    """Deep-copy config, replace the rollout seed and regenerate the paired job schedule."""
    if type(base_seed) is not int:
        raise ValueError("base_seed must be an integer")
    config = copy.deepcopy(state["config"])
    if "rollout" not in config or "seed" not in config["rollout"]:
        raise ValueError("Checkpoint config is missing rollout.seed")
    config["rollout"]["seed"] = base_seed
    jobs = _workload_jobs(config=config, split=state["episode_split"])
    _validate_jobs(jobs=jobs, config=config)
    return config, jobs


def build_protocol(
    *,
    checkpoints,
    base_seeds=BASE_SEEDS,
    block_order_seed=BLOCK_ORDER_SEED,
    tolerances=None):
    """Freeze checkpoint pins, regenerated jobs, block order and decision tolerances."""
    if not checkpoints:
        raise ValueError("Protocol requires at least one pinned checkpoint")
    if type(block_order_seed) is not int:
        raise ValueError("block_order_seed must be an integer")
    seeds = tuple(base_seeds)
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("base_seeds must be nonempty integers")
    if len(seeds) != len(set(seeds)):
        raise ValueError("base_seeds must be unique")
    names = [entry["name"] for entry in checkpoints]
    if len(names) != len(set(names)):
        raise ValueError("Checkpoint names must be unique")
    public_checkpoints = []
    states = {}
    for entry in checkpoints:
        path = Path(entry["path"])
        filename = entry.get("filename") or path.name
        measured = inputs.file_sha256(path=path)
        if entry["sha256"] != measured:
            raise ValueError(f"Pinned SHA-256 mismatch for checkpoint {entry['name']}")
        state = read_checkpoint(path)
        states[entry["name"]] = state
        public_checkpoints.append({
            "name": entry["name"],
            "filename": filename,
            "sha256": entry["sha256"],
            "step": entry.get("step", state.get("global_step")),
            "run_id": entry.get("run_id", state.get("run_id")),
        })

    pairs = [(entry, seed) for entry in public_checkpoints for seed in seeds]
    random.Random(block_order_seed).shuffle(pairs)
    blocks = []
    for index, (entry, seed) in enumerate(pairs):
        state = states[entry["name"]]
        config, jobs = schedule_jobs(state=state, base_seed=seed)
        # Counterbalance which method runs first while keeping randomized block order.
        first = "sequential" if index % 2 == 0 else "batched"
        order = [first, "batched" if first == "sequential" else "sequential"]
        blocks.append({
            "block": index,
            "checkpoint": entry["name"],
            "checkpoint_filename": entry["filename"],
            "checkpoint_sha256": entry["sha256"],
            "checkpoint_step": entry["step"],
            "base_seed": seed,
            "order": order,
            "jobs": [canonical_job(job=job) for job in jobs],
        })

    protocol = {
        "protocol_format": PROTOCOL_FORMAT,
        "study": "paired sequential versus batched rollout evaluation",
        "control": {"method": "sequential", "width": CONTROL_WIDTH, "batch_size": 1},
        "treatment": {
            "method": "batched",
            "width": TREATMENT_WIDTH,
            "batch_size": TREATMENT_BATCH_SIZE,
        },
        "base_seeds": list(seeds),
        "block_order_seed": block_order_seed,
        "trials_per_task": TRIALS_PER_TASK,
        "num_action_steps": REQUIRED_NUM_ACTION_STEPS,
        "expected_trials": EXPECTED_TRIALS,
        "warmup_note": "one identical full-settings single-job warmup per method per checkpoint, outside timed trials",
        "tie_rule": TIE_RULE,
        "tolerances_status": "proposed_from_planning_not_approved",
        "tolerances": _resolve_tolerances(tolerances=tolerances),
        "checkpoints": public_checkpoints,
        "blocks": blocks,
    }
    protocol["fingerprint"] = protocol_fingerprint(protocol=protocol)
    return protocol


def publish_json(*, path, data):
    """Publish complete JSON atomically so backups never observe a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_protocol(*, protocol, output_dir):
    """Freeze the protocol on disk and reject a mismatched existing protocol."""
    if protocol.get("fingerprint") != protocol_fingerprint(protocol=protocol):
        raise ValueError("Protocol fingerprint does not match its contents")
    output_dir = Path(output_dir)
    path = output_dir / "protocol.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != protocol_fingerprint(protocol=existing):
            raise ValueError("Existing protocol fingerprint does not match its contents")
        if existing.get("fingerprint") != protocol["fingerprint"]:
            raise ValueError("Existing protocol does not match this frozen protocol")
    else:
        publish_json(path=path, data=protocol)
    return path


def _load_policy(*, path):
    return inference.load_policy(ckpt_path=Path(path))


def _require_provenance(*, execution):
    """Require every execution provenance field to be present and non-null."""
    if not isinstance(execution, dict):
        raise ValueError("missing execution provenance")
    missing = [
        key for key in PROVENANCE_KEYS
        if execution.get(key) is None or execution.get(key) == ""
    ]
    if missing:
        raise ValueError(
            f"missing execution provenance key(s): {', '.join(missing)}"
        )
    return execution


def _snapshot_checkpoint(*, source, directory, sha256):
    """Copy the source bytes into a hash-named snapshot and verify the pinned digest."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / f"{sha256}.pt"
    if snapshot.exists():
        if inputs.file_sha256(path=snapshot) != sha256:
            raise ValueError("Checkpoint snapshot SHA-256 mismatch")
        return snapshot
    temporary = directory / f"{sha256}.tmp"
    digest = hashlib.sha256()
    try:
        with Path(source).open("rb") as stream, temporary.open("wb") as target:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError("Checkpoint SHA-256 mismatch for pinned snapshot")
        temporary.replace(snapshot)
    finally:
        temporary.unlink(missing_ok=True)
    return snapshot


def _run_case(*, block, width, config, policy, jobs, batch_log=None):
    return scaling._run_case(
        block=block,
        width=width,
        config=config,
        policy=policy,
        jobs=jobs,
        batch_log=batch_log,
    )


def _warmup(*, config, policy, jobs):
    """Warm both methods with the same single job outside all timed trials."""
    settings = config["rollout"]
    started = perf_counter()
    scaling.sequential(policy=policy, jobs=jobs, settings=settings)
    sequential_s = perf_counter() - started
    started = perf_counter()
    scaling.evaluate_parallel(
        policy=policy,
        jobs=jobs,
        settings=settings,
        width=TREATMENT_WIDTH,
        batch_size=TREATMENT_BATCH_SIZE,
        capture_first=False,
    )
    batched_s = perf_counter() - started
    return {
        "job": canonical_job(job=jobs[0]),
        "sequential_s": sequential_s,
        "batched_s": batched_s,
    }


def _enrich_case(*, case, block, method, batch_log, jobs):
    """Make every raw trial self-describing and attach the actual batch trace."""
    case["method"] = method
    case["checkpoint"] = block["checkpoint"]
    case["checkpoint_sha256"] = block["checkpoint_sha256"]
    case["checkpoint_step"] = block["checkpoint_step"]
    case["base_seed"] = block["base_seed"]
    case["order"] = list(block["order"])
    case["batch_log"] = list(batch_log)
    if case.get("complete"):
        for trial, job in zip(case["trials"], jobs, strict=True):
            if trial_key(trial=trial) != trial_key(trial=job):
                raise RuntimeError("Trial order changed while enriching raw records")
            trial["checkpoint"] = block["checkpoint"]
            trial["checkpoint_sha256"] = block["checkpoint_sha256"]
            trial["base_seed"] = block["base_seed"]
            trial["method"] = method
            trial["block"] = block["block"]
    return case


def run_paired(
    *,
    protocol,
    directory,
    output_dir,
    record=None,
    warmup=True,
    metadata=None):
    """Run all missing paired blocks atomically, then verify and checksum the results."""
    if protocol.get("fingerprint") != protocol_fingerprint(protocol=protocol):
        raise ValueError("Protocol fingerprint does not match its contents")
    directory = Path(directory)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_protocol(protocol=protocol, output_dir=output_dir)
    progress_path = output_dir / "progress.jsonl"
    blocks_dir = output_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    warmup_path = output_dir / "warmup.json"

    def notify(label, payload):
        event = {"time": time(), "label": label, "data": payload}
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        if record is not None:
            record(label, payload)

    block_checksums_path = output_dir / "block_checksums.json"
    block_digests = {}
    if block_checksums_path.exists():
        block_digests = json.loads(block_checksums_path.read_text(encoding="utf-8"))["files"]
    execution = copy.deepcopy(metadata or {})
    _require_provenance(execution=execution)
    existing = {}
    for block in protocol["blocks"]:
        path = blocks_dir / f"block-{block['block']:02d}.json"
        relative = f"blocks/block-{block['block']:02d}.json"
        if not path.exists():
            if relative in block_digests:
                raise ValueError(
                    f"Committed block file is missing for block {block['block']}"
                )
            continue
        # A file without a committed digest was interrupted before checksum publish.
        if relative not in block_digests:
            continue
        if inputs.file_sha256(path=path) != block_digests[relative]:
            raise ValueError(f"Checksum mismatch for existing block {block['block']}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("protocol_fingerprint") != protocol["fingerprint"]:
            raise ValueError(f"Saved block {block['block']} belongs to another protocol")
        if saved.get("complete") and not block_coverage_issues(
            protocol_block=block,
            block=saved,
        ):
            existing[block["block"]] = saved
    for block_index, saved in existing.items():
        if "execution" not in saved:
            raise ValueError(f"Committed block {block_index} is missing execution provenance")
        saved_execution = saved.get("execution")
        _require_provenance(execution=saved_execution)
        for key in PROVENANCE_KEYS:
            if saved_execution[key] != execution[key]:
                raise ValueError(
                    f"Resume environment {key} differs from committed block {block_index}"
                )

    warmup_records = []
    if warmup_path.exists():
        warmup_records = json.loads(warmup_path.read_text(encoding="utf-8"))
    warmed = {item["checkpoint"] for item in warmup_records}

    for block in protocol["blocks"]:
        if block["block"] in existing:
            continue
        checkpoint_path = directory / block["checkpoint_filename"]
        snapshot = _snapshot_checkpoint(
            source=checkpoint_path,
            directory=output_dir / "checkpoints",
            sha256=block["checkpoint_sha256"],
        )
        state = read_checkpoint(snapshot)
        config, jobs = schedule_jobs(state=state, base_seed=block["base_seed"])
        if [canonical_job(job=job) for job in jobs] != block["jobs"]:
            raise ValueError(f"Regenerated jobs differ from protocol block {block['block']}")
        notified_start = perf_counter()
        policy = _load_policy(path=snapshot)
        load_s = perf_counter() - notified_start
        if warmup and block["checkpoint"] not in warmed:
            warm_record = _warmup(config=config, policy=policy, jobs=jobs[:1])
            warm_record["checkpoint"] = block["checkpoint"]
            warmup_records.append(warm_record)
            warmed.add(block["checkpoint"])
            publish_json(path=warmup_path, data=warmup_records)
            notify("warmup_complete", {
                "checkpoint": block["checkpoint"],
                "sequential_s": warm_record["sequential_s"],
                "batched_s": warm_record["batched_s"],
            })

        cases = {}
        for method in block["order"]:
            width = _method_width(method=method)
            batch_log = []
            notify("case_start", {
                "block": block["block"],
                "checkpoint": block["checkpoint"],
                "base_seed": block["base_seed"],
                "method": method,
                "width": width,
                "batch_size": 1 if method == "sequential" else TREATMENT_BATCH_SIZE,
            })
            case = _run_case(
                block=block["block"],
                width=width,
                config=config,
                policy=policy,
                jobs=jobs,
                batch_log=batch_log,
            )
            _enrich_case(
                case=case,
                block=block,
                method=method,
                batch_log=batch_log,
                jobs=jobs,
            )
            cases[method] = case
            notify("case_complete" if case.get("complete") else "case_error", {
                "block": block["block"],
                "checkpoint": block["checkpoint"],
                "base_seed": block["base_seed"],
                "method": method,
                "elapsed_s": case.get("elapsed_s"),
                "successes": case.get("successes"),
                "error": case.get("error"),
            })

        block_record = {
            "protocol_fingerprint": protocol["fingerprint"],
            "block": block["block"],
            "checkpoint": block["checkpoint"],
            "checkpoint_sha256": block["checkpoint_sha256"],
            "checkpoint_step": block["checkpoint_step"],
            "base_seed": block["base_seed"],
            "order": list(block["order"]),
            "load_s": load_s,
            "execution": copy.deepcopy(execution),
            "cases": cases,
        }
        issues = block_coverage_issues(protocol_block=block, block=block_record)
        block_record["complete"] = not issues
        block_record["coverage_issues"] = issues
        block_path = blocks_dir / f"block-{block['block']:02d}.json"
        relative = f"blocks/block-{block['block']:02d}.json"
        if relative in block_digests:
            # Drop the prior digest first so an interrupted replacement is recoverable.
            del block_digests[relative]
            publish_json(
                path=block_checksums_path,
                data={"algorithm": "sha256", "files": block_digests},
            )
        publish_json(path=block_path, data=block_record)
        block_digests[relative] = inputs.file_sha256(path=block_path)
        publish_json(
            path=block_checksums_path,
            data={"algorithm": "sha256", "files": block_digests},
        )
        existing[block["block"]] = block_record
        notify("block_complete", {
            "block": block["block"],
            "checkpoint": block["checkpoint"],
            "base_seed": block["base_seed"],
            "complete": block_record["complete"],
            "issues": issues,
            "elapsed_s": {
                method: cases[method].get("elapsed_s") for method in block["order"]
            },
        })

    ordered = [existing[block["block"]] for block in protocol["blocks"]]
    coverage_issues = []
    pairs = 0
    for block, saved in zip(protocol["blocks"], ordered):
        coverage_issues.extend(block_coverage_issues(protocol_block=block, block=saved))
        arm_keys = {}
        for method in METHODS:
            case = saved.get("cases", {}).get(method, {})
            if not case.get("complete") or not isinstance(case.get("trials"), list):
                continue
            keys = [trial_key(trial=trial) for trial in case["trials"]]
            if len(keys) == len(set(keys)):
                arm_keys[method] = set(keys)
        if len(arm_keys) == 2:
            pairs += len(arm_keys["sequential"] & arm_keys["batched"])
    complete_blocks = sum(bool(saved.get("complete")) for saved in ordered)
    results_metadata = dict(metadata or {})
    results_metadata["finished"] = time()
    results = {
        "protocol_fingerprint": protocol["fingerprint"],
        "protocol": protocol,
        "status": (
            "complete"
            if not coverage_issues and complete_blocks == len(protocol["blocks"])
            else "incomplete"
        ),
        "coverage": {
            "ok": not coverage_issues and complete_blocks == len(protocol["blocks"]),
            "issues": coverage_issues,
            "blocks_expected": len(protocol["blocks"]),
            "blocks_complete": complete_blocks,
            "pairs": pairs,
        },
        "warmup": warmup_records,
        "metadata": results_metadata,
        "blocks": ordered,
    }
    results_path = output_dir / "results.json"
    publish_json(path=results_path, data=results)
    files = {}
    for block in protocol["blocks"]:
        relative = f"blocks/block-{block['block']:02d}.json"
        block_path = blocks_dir / f"block-{block['block']:02d}.json"
        measured = inputs.file_sha256(path=block_path)
        if relative not in block_digests or measured != block_digests[relative]:
            raise RuntimeError(f"Committed block checksum disagrees for {relative}")
        files[relative] = block_digests[relative]
    files["results.json"] = inputs.file_sha256(path=results_path)
    if warmup_path.exists():
        files["warmup.json"] = inputs.file_sha256(path=warmup_path)
    checksums = {"algorithm": "sha256", "files": files}
    publish_json(path=output_dir / "checksums.json", data=checksums)
    for relative, expected in files.items():
        if inputs.file_sha256(path=output_dir / relative) != expected:
            raise RuntimeError(f"Checksum verification failed for {relative}")
    notify("results_written", {
        "status": results["status"],
        "coverage_ok": results["coverage"]["ok"],
        "blocks": complete_blocks,
        "results_sha256": files["results.json"],
    })
    return results
