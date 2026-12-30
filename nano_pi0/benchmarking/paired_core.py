"""Pure-stdlib paired protocol constants and coverage checks shared by runtime and backup."""

import hashlib
import json

PROTOCOL_FORMAT = 1
CONTROL_WIDTH = 1
TREATMENT_WIDTH = 16
TREATMENT_BATCH_SIZE = 16
BASE_SEEDS = (43, 44, 45)
BLOCK_ORDER_SEED = 0
EXPECTED_TASKS = 4
STARTS_PER_TASK = 5
REPEATS_PER_START = 2
TRIALS_PER_TASK = 10
EXPECTED_TRIALS = 40
REQUIRED_ACTION_CHUNK_SIZE = 50
REQUIRED_MAX_ENV_STEPS = 300
REQUIRED_EXECUTE_ACTION_STEPS = 20
REQUIRED_NUM_ACTION_STEPS = 10
METHODS = ("sequential", "batched")
JOB_KEYS = ("task", "episode", "repeat", "env_seed", "policy_seed")
TIE_RULE = "highest score, then higher checkpoint global_step, then checkpoint name"
PROVENANCE_KEYS = (
    "commit",
    "gpu",
    "torch",
    "cuda",
    "manifest_sha256",
    "source_sha256",
)

# Planning tolerances from the handoff, frozen into the protocol before any run.
DEFAULT_TOLERANCES = {
    "mean_bias_pp": 5.0,
    "checkpoint_bias_pp": 10.0,
    "selection_regret_pp": 5.0,
    "rank_tau_b": 0.8,
    "min_checkpoints_for_tau": 4,
    "confidence": 0.95,
    "bootstrap_replicates": 2000,
    "bootstrap_seed": 0,
}



def trial_key(*, trial):
    """Return the seeded trial identity used for pairing across methods and checkpoints."""
    return tuple(trial.get(key) for key in JOB_KEYS)


def canonical_job(*, job):
    """Drop host-specific demo paths so a frozen protocol stays portable across hosts."""
    return {key: job[key] for key in JOB_KEYS}


def method_width(*, method):
    if method == "sequential":
        return CONTROL_WIDTH
    if method == "batched":
        return TREATMENT_WIDTH
    raise ValueError(f"Unknown method: {method}")


def protocol_fingerprint(*, protocol):
    """Hash the canonical protocol so a resumed or edited study cannot drift silently."""
    payload = {key: value for key, value in protocol.items() if key != "fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()




def block_coverage_issues(*, protocol_block, block):
    """Validate one saved block against frozen jobs, arm provenance and boolean outcomes."""
    issues = []
    index = protocol_block.get("block")
    for field in (
        "block",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_step",
        "base_seed",
        "order",
    ):
        if block.get(field) != protocol_block.get(field):
            issues.append(
                f"block {index} metadata {field} does not match protocol"
            )
    expected_jobs = protocol_block.get("jobs", [])
    expected = [trial_key(trial=job) for job in expected_jobs]
    if len(expected) != EXPECTED_TRIALS or len(set(expected)) != len(expected):
        issues.append(f"block {index} protocol jobs are not 40 unique trials")
    expected_by_key = {trial_key(trial=job): job for job in expected_jobs}
    arm_keys = {}
    for method in METHODS:
        case = block.get("cases", {}).get(method)
        if case is None:
            issues.append(f"block {index} missing {method} case")
            continue
        if not case.get("complete") or case.get("status") != "complete":
            issues.append(
                f"block {index} {method} incomplete: {case.get('error')}"
            )
            continue
        expected_width = method_width(method=method)
        expected_batch = 1 if method == "sequential" else TREATMENT_BATCH_SIZE
        if case.get("method") != method:
            issues.append(f"block {index} case method mismatch for {method}")
        if case.get("width") != expected_width:
            issues.append(f"block {index} {method} width mismatch")
        if case.get("batch_size") != expected_batch:
            issues.append(f"block {index} {method} batch_size mismatch")
        if case.get("block") != index:
            issues.append(f"block {index} {method} case block mismatch")
        for field in ("checkpoint", "checkpoint_sha256", "base_seed", "order"):
            if case.get(field) != protocol_block.get(field):
                issues.append(f"block {index} {method} case provenance {field} mismatch")
        trials = case.get("trials")
        if not isinstance(trials, list):
            issues.append(f"block {index} {method} trials missing")
            continue
        keys = []
        for position, trial in enumerate(trials):
            if not isinstance(trial, dict):
                issues.append(f"block {index} {method} trial {position} is not a mapping")
                continue
            key = trial_key(trial=trial)
            keys.append(key)
            if type(trial.get("success")) is not bool:
                issues.append(
                    f"block {index} {method} trial {position} success is not a strict boolean"
                )
            if trial.get("method") != method:
                issues.append(f"block {index} {method} trial {position} method mismatch")
            if trial.get("block") != index:
                issues.append(f"block {index} {method} trial {position} block mismatch")
            for field in ("checkpoint", "checkpoint_sha256", "base_seed"):
                if trial.get(field) != protocol_block.get(field):
                    issues.append(
                        f"block {index} {method} trial {position} provenance {field} mismatch"
                    )
            expected_job = expected_by_key.get(key)
            if expected_job is not None:
                for field in JOB_KEYS:
                    if trial.get(field) != expected_job.get(field):
                        issues.append(
                            f"block {index} {method} trial {position} seed identity mismatch"
                        )
                        break
        if len(keys) != len(set(keys)):
            issues.append(f"block {index} {method} has duplicate trials")
        missing = set(expected) - set(keys)
        extra = set(keys) - set(expected)
        if missing or extra:
            issues.append(
                f"block {index} {method} jobs mismatch "
                f"(missing={len(missing)}, extra={len(extra)})"
            )
        arm_keys[method] = set(keys)
    if len(arm_keys) == 2 and arm_keys["sequential"] != arm_keys["batched"]:
        issues.append(f"block {index} arms do not pair the same trial identities")
    return issues
