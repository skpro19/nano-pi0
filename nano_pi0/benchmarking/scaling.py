"""Measure sequential and parallel rollout scaling on one compatible checkpoint."""

from contextlib import ExitStack, contextmanager
import math
import random
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np

from nano_pi0 import rollout, rollout_parallel
from nano_pi0.benchmarking import resources, workload
from scripts import compare_rollouts

SEQUENTIAL_WIDTH = 1
PARALLEL_WIDTHS = (2, 4, 8, 16)
CASE_WIDTHS = (SEQUENTIAL_WIDTH, *PARALLEL_WIDTHS)
BLOCK_COUNT = 2
BLOCK_ORDER_SEED = 0
WARMUP_STEPS = 10
EXPECTED_TRIALS = 40
ACTION_PREFIX_STEPS = 20


def load_workload(*, checkpoint):
    """Load the candidate policy and its full seeded rollout schedule."""
    return workload.load_workload(checkpoint=checkpoint)


def sequential(*, policy, jobs, settings):
    """Run the reference sequential schedule through the shared comparison helper."""
    return compare_rollouts.sequential(policy=policy, jobs=jobs, settings=settings)


def evaluate_parallel(
    *,
    policy,
    jobs,
    settings,
    width,
    batch_size,
    capture_first=False,
    batch_log=None):
    """Run one parallel schedule, optionally returning each job's first prefix."""
    kwargs = {
        "policy": policy,
        "jobs": jobs,
        "settings": settings,
        "width": width,
        "batch_size": batch_size,
        "capture_first": capture_first,
    }
    if batch_log is not None:
        kwargs["batch_log"] = batch_log
    return rollout_parallel.evaluate_parallel(**kwargs)


def sample_resources():
    """Sample host and GPU resources for one measured case."""
    return resources.sample_resources()


def _case_label(*, width):
    return "sequential" if width == SEQUENTIAL_WIDTH else f"parallel_{width}"


def _synchronize():
    """Include queued device work in wall-clock measurements when CUDA is live."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _clean(value):
    """Convert NumPy and torch containers into strict JSON-compatible values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return [_clean(item) for item in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return str(value)


def _action_prefix(*, value, steps=ACTION_PREFIX_STEPS):
    """Keep the first executed twenty-by-action-width prefix as nested plain lists."""
    if value is None:
        return None
    array = value
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    try:
        array = np.asarray(array, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2 or array.shape[0] < steps:
        return _clean(array)
    return _clean(array[:steps])


def _trial_identity(*, trial):
    """Use the workload's seeded trial fields as the pairing identity."""
    return (
        trial.get("task"),
        trial.get("episode"),
        trial.get("repeat"),
        trial.get("env_seed"),
        trial.get("policy_seed"),
    )


def _trial_id(*, trial):
    """Format a stable human-readable trial identity for disagreement reports."""
    task = trial.get("task")
    episode = trial.get("episode")
    repeat = trial.get("repeat")
    if task is not None or episode is not None or repeat is not None:
        return f"{task}/{episode}/repeat={repeat}"
    return str(_trial_identity(trial=trial))


def _verify_job_coverage(*, jobs, results):
    """Require every case to cover the complete, unique seeded job schedule."""
    if len(results) != len(jobs):
        raise RuntimeError(f"Expected {len(jobs)} trials, received {len(results)}")
    job_ids = [_trial_identity(trial=job) for job in jobs]
    result_ids = [_trial_identity(trial=result) for result in results]
    if len(set(job_ids)) != len(job_ids) or set(result_ids) != set(job_ids):
        missing = len(set(job_ids) - set(result_ids))
        extra = len(set(result_ids) - set(job_ids))
        raise RuntimeError(
            f"Trial identities do not match the workload (missing={missing}, extra={extra})"
        )


def _resolve_captured_prefixes(*, state, results, jobs):
    """Prefer episode-scoped first calls, with a direct-call fallback for instrumentation."""
    if state["boundary"]:
        prefixes = state["first"]
    elif len(state["all"]) == len(jobs):
        prefixes = state["all"]
    else:
        prefixes = state["first"]
    if len(prefixes) == len(results):
        return prefixes
    return None


def _run_sequential(*, policy, jobs, settings, batch_log=None):
    """Instrument only this sequential call and return results plus first prefixes."""
    original_predict = rollout.predict_action_chunk
    original_open = getattr(rollout, "open_episode", None)
    original_run = getattr(rollout, "run_episode", None)
    state = {"first": [], "all": [], "boundary": False, "take": True, "job_index": -1}

    def predict_wrapper(*args, **kwargs):
        result = original_predict(*args, **kwargs)
        if batch_log is not None:
            batch_log.append({
                "call": len(batch_log),
                "batch_size": 1,
                "job_indices": [max(state["job_index"], 0)],
            })
        # Do not copy subsequent GPU predictions to the host for instrumentation.
        if state["boundary"] and not state["take"]:
            return result
        prefix = _action_prefix(value=result)
        state["all"].append(prefix)
        if state["take"]:
            state["first"].append(prefix)
            state["take"] = False
        return result

    def open_wrapper(*args, **kwargs):
        state["boundary"] = True
        state["take"] = True
        if original_run is None:
            state["job_index"] += 1
        return original_open(*args, **kwargs)

    def run_wrapper(*args, **kwargs):
        state["boundary"] = True
        state["take"] = True
        state["job_index"] += 1
        return original_run(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(rollout, "predict_action_chunk", predict_wrapper))
        if original_open is not None:
            stack.enter_context(patch.object(rollout, "open_episode", open_wrapper))
        if original_run is not None:
            stack.enter_context(patch.object(rollout, "run_episode", run_wrapper))
        results = sequential(policy=policy, jobs=jobs, settings=settings)
    results = list(results)
    return results, _resolve_captured_prefixes(state=state, results=results, jobs=jobs)


def _normalize_trials(*, results, captured):
    """Attach normalized first prefixes and reject non-JSON simulator payloads."""
    normalized = []
    for index, result in enumerate(results):
        trial = {key: _clean(value) for key, value in result.items() if key != "first_actions"}
        if captured is not None and index < len(captured):
            prefix = captured[index]
        else:
            prefix = _action_prefix(value=result.get("first_actions"))
        trial["first_actions"] = prefix
        normalized.append(trial)
    return normalized


def _summarize_resources(*, samples):
    """Summarize sampled GPU and host memory while preserving raw samples separately."""
    ram = [
        float(sample["ram_used_mib"])
        for sample in samples
        if isinstance(sample, dict) and sample.get("ram_used_mib") is not None
    ]
    totals = [
        float(sample["ram_total_mib"])
        for sample in samples
        if isinstance(sample, dict) and sample.get("ram_total_mib") is not None
    ]
    gpu_utilization = []
    gpu_memory = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        for gpu in sample.get("gpus", ()):
            if not isinstance(gpu, dict):
                continue
            if gpu.get("utilization_percent") is not None:
                gpu_utilization.append(float(gpu["utilization_percent"]))
            if gpu.get("memory_used_mib") is not None:
                gpu_memory.append(float(gpu["memory_used_mib"]))
    return {
        "sample_count": len(samples),
        "peak_ram_used_mib": max(ram) if ram else None,
        "ram_total_mib": max(totals) if totals else None,
        "mean_gpu_utilization_percent": (
            sum(gpu_utilization) / len(gpu_utilization) if gpu_utilization else None
        ),
        "peak_gpu_memory_mib": max(gpu_memory) if gpu_memory else None,
    }


def _run_case(*, block, width, config, policy, jobs, batch_log=None):
    """Measure one full case and convert failures into complete error records."""
    mode = "sequential" if width == SEQUENTIAL_WIDTH else "parallel"
    batch_size = 1 if width == SEQUENTIAL_WIDTH else width
    label = _case_label(width=width)
    settings = config["rollout"]
    started = perf_counter()
    samples = []
    error = None
    results = None
    try:
        with sample_resources() as live_samples:
            samples = live_samples
            _synchronize()
            if mode == "sequential":
                raw_results, captured = _run_sequential(
                    policy=policy,
                    jobs=jobs,
                    settings=settings,
                    batch_log=batch_log,
                )
            else:
                kwargs = {
                    "policy": policy,
                    "jobs": jobs,
                    "settings": settings,
                    "width": width,
                    "batch_size": batch_size,
                    "capture_first": True,
                }
                if batch_log is not None:
                    kwargs["batch_log"] = batch_log
                raw_results = evaluate_parallel(**kwargs)
                captured = None
                raw_results = list(raw_results)
            _synchronize()
        _verify_job_coverage(jobs=jobs, results=raw_results)
        results = _normalize_trials(results=raw_results, captured=captured)
    except Exception as exc:  # Keep remaining widths comparable after worker failures.
        error = f"{type(exc).__name__}: {exc}"
    elapsed = perf_counter() - started
    if error is not None or results is None:
        return {
            "block": block,
            "case": label,
            "width": width,
            "mode": mode,
            "batch_size": batch_size,
            "status": "error",
            "complete": False,
            "error": error or "Unknown rollout failure",
            "elapsed_s": elapsed,
            "env_steps": None,
            "throughput_steps_per_s": None,
            "successes": None,
            "success_rate": None,
            "zero_successes": None,
            "trials": [],
            "resources": _summarize_resources(samples=samples),
            "samples": _clean(samples),
            "comparison": None,
        }
    env_steps = sum(int(trial.get("steps", 0) or 0) for trial in results)
    successes = sum(bool(trial.get("success")) for trial in results)
    complete = len(results) == len(jobs)
    if not complete:
        error = "Incomplete trial results"
    return {
        "block": block,
        "case": label,
        "width": width,
        "mode": mode,
        "batch_size": batch_size,
        "status": "complete" if complete else "error",
        "complete": complete,
        "error": error,
        "elapsed_s": elapsed,
        "env_steps": env_steps,
        "throughput_steps_per_s": env_steps / elapsed if elapsed > 0 else None,
        "successes": successes,
        "success_rate": successes / len(results) if results else 0.0,
        "zero_successes": successes == 0,
        "trials": results,
        "resources": _summarize_resources(samples=samples),
        "samples": _clean(samples),
        "comparison": None,
    }


def _compare_trials(*, reference, candidate):
    """Pair trials by seed identity and measure action, success and step differences."""
    reference_index = {}
    for index, trial in enumerate(reference):
        key = _trial_identity(trial=trial)
        if key in reference_index:
            raise ValueError(f"Duplicate reference trial: {_trial_id(trial=trial)}")
        reference_index[key] = (index, trial)
    candidate_index = {}
    for index, trial in enumerate(candidate):
        key = _trial_identity(trial=trial)
        if key in candidate_index:
            raise ValueError(f"Duplicate candidate trial: {_trial_id(trial=trial)}")
        candidate_index[key] = (index, trial)

    missing_keys = [key for key in reference_index if key not in candidate_index]
    extra_keys = [key for key in candidate_index if key not in reference_index]
    missing_ids = [_trial_id(trial=reference_index[key][1]) for key in missing_keys]
    extra_ids = [_trial_id(trial=candidate_index[key][1]) for key in extra_keys]

    paired_count = 0
    first_action_max = None
    first_action_abs_sum = 0.0
    first_action_count = 0
    first_action_per_trial = []
    first_action_missing_ids = []
    first_action_mismatch_ids = []
    success_disagreement_ids = []
    success_disagreements = []
    termination_changes = []
    termination_abs_sum = 0.0
    termination_count = 0

    for key, (reference_position, reference_trial) in reference_index.items():
        if key not in candidate_index:
            continue
        candidate_position, candidate_trial = candidate_index[key]
        paired_count += 1
        trial_id = _trial_id(trial=reference_trial)

        reference_actions = reference_trial.get("first_actions")
        candidate_actions = candidate_trial.get("first_actions")
        if reference_actions is None or candidate_actions is None:
            first_action_missing_ids.append(trial_id)
        else:
            try:
                reference_array = np.asarray(reference_actions, dtype=float)
                candidate_array = np.asarray(candidate_actions, dtype=float)
            except (TypeError, ValueError):
                first_action_mismatch_ids.append(trial_id)
            else:
                if reference_array.shape != candidate_array.shape:
                    first_action_mismatch_ids.append(trial_id)
                else:
                    delta = np.abs(reference_array - candidate_array)
                    trial_max = float(delta.max()) if delta.size else 0.0
                    trial_mean = float(delta.mean()) if delta.size else 0.0
                    first_action_max = (
                        trial_max
                        if first_action_max is None
                        else max(first_action_max, trial_max)
                    )
                    first_action_abs_sum += float(delta.sum())
                    first_action_count += delta.size
                    first_action_per_trial.append({
                        "id": trial_id,
                        "index": candidate_position,
                        "max_abs_delta": trial_max,
                        "mean_abs_delta": trial_mean,
                    })

        reference_success = bool(reference_trial.get("success"))
        candidate_success = bool(candidate_trial.get("success"))
        if reference_success != candidate_success:
            success_disagreement_ids.append(trial_id)
            success_disagreements.append({
                "id": trial_id,
                "index": candidate_position,
                "reference": reference_success,
                "candidate": candidate_success,
            })

        reference_steps = reference_trial.get("steps")
        candidate_steps = candidate_trial.get("steps")
        if reference_steps != candidate_steps:
            delta_steps = None
            if isinstance(reference_steps, (int, float)) and isinstance(
                candidate_steps, (int, float)
            ):
                delta_steps = candidate_steps - reference_steps
                termination_abs_sum += abs(delta_steps)
                termination_count += 1
            termination_changes.append({
                "id": trial_id,
                "index": candidate_position,
                "reference": reference_steps,
                "candidate": candidate_steps,
                "delta": delta_steps,
            })

    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "paired_count": paired_count,
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "first_action_max_abs_delta": first_action_max,
        "first_action_mean_abs_delta": (
            first_action_abs_sum / first_action_count if first_action_count else None
        ),
        "first_action_compared_trials": len(first_action_per_trial),
        "first_action_missing_ids": first_action_missing_ids,
        "first_action_shape_mismatch_ids": first_action_mismatch_ids,
        "first_action_per_trial": first_action_per_trial,
        "success_counts": {
            "reference": sum(bool(trial.get("success")) for trial in reference),
            "candidate": sum(bool(trial.get("success")) for trial in candidate),
        },
        "success_disagreement_ids": success_disagreement_ids,
        "success_disagreements": success_disagreements,
        "termination_step_changes": termination_changes,
        "termination_step_changed_count": len(termination_changes),
        "termination_step_max_abs_delta": (
            max(abs(change["delta"]) for change in termination_changes
                if change["delta"] is not None)
            if any(change["delta"] is not None for change in termination_changes)
            else None
        ),
        "termination_step_mean_abs_delta": (
            termination_abs_sum / termination_count if termination_count else None
        ),
    }


def _sequential_repeat_drift(*, first, second):
    """Compare both sequential blocks to expose installation timing or behavior drift."""
    if first is None or second is None:
        return {"available": False, "error": "Missing sequential block result"}
    if first["status"] != "complete" or second["status"] != "complete":
        return {"available": False, "error": "Sequential block did not complete"}
    try:
        comparison = _compare_trials(reference=first["trials"], candidate=second["trials"])
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    elapsed_first = first["elapsed_s"]
    elapsed_second = second["elapsed_s"]
    return {
        "available": True,
        **comparison,
        "elapsed_s": {
            "block_0": elapsed_first,
            "block_1": elapsed_second,
            "delta_s": elapsed_second - elapsed_first,
            "ratio": elapsed_second / elapsed_first if elapsed_first else None,
            "percent_change": (
                100 * (elapsed_second - elapsed_first) / elapsed_first
                if elapsed_first
                else None
            ),
        },
        "throughput_steps_per_s": {
            "block_0": first["throughput_steps_per_s"],
            "block_1": second["throughput_steps_per_s"],
        },
    }


def _select_width(*, cases):
    """Choose the lowest median elapsed width, requiring both blocks and full trials."""
    by_width = {width: [] for width in CASE_WIDTHS}
    for case in cases:
        by_width.setdefault(case["width"], []).append(case)
    rows = []
    complete = []
    incomplete = []
    for width in CASE_WIDTHS:
        measured = by_width.get(width, [])
        is_complete = (
            len(measured) == BLOCK_COUNT
            and all(case["complete"] for case in measured)
            and all(case["elapsed_s"] is not None for case in measured)
        )
        elapsed_values = [
            case["elapsed_s"] for case in measured if case["elapsed_s"] is not None
        ]
        median_elapsed = statistics.median(elapsed_values) if is_complete else None
        throughputs = [
            case["throughput_steps_per_s"]
            for case in measured
            if case["throughput_steps_per_s"] is not None
        ]
        row = {
            "width": width,
            "case": _case_label(width=width),
            "complete": is_complete,
            "elapsed_s": elapsed_values,
            "median_elapsed_s": median_elapsed,
            "median_throughput_steps_per_s": (
                statistics.median(throughputs) if is_complete and throughputs else None
            ),
            "successes": [
                case["successes"] for case in measured if case["successes"] is not None
            ],
            "errors": [
                case["error"] for case in measured if case["error"] is not None
            ],
        }
        rows.append(row)
        if is_complete:
            complete.append(row)
        else:
            incomplete.append(row["width"])
    selected = (
        min(complete, key=lambda row: (row["median_elapsed_s"], row["width"]))["width"]
        if complete
        else None
    )
    return selected, rows, complete, incomplete


def run_scaling(*, checkpoint, record):
    """Run two randomized scaling blocks and return provisional measured metrics."""
    def notify(label, payload):
        if record is not None:
            record(label, _clean(payload))

    config, policy, jobs = load_workload(checkpoint=checkpoint)
    jobs = list(jobs)
    if len(jobs) != EXPECTED_TRIALS:
        raise ValueError(
            f"Expected {EXPECTED_TRIALS} workload trials, received {len(jobs)}"
        )
    notify("checkpoint_loaded", {
        "checkpoint": str(checkpoint),
        "trial_count": len(jobs),
        "settings": config["rollout"],
    })

    # Warm the policy once with the same ten-step prefix used by the baseline suite.
    warmup_settings = {**config["rollout"], "max_env_steps": WARMUP_STEPS}
    warmup_started = perf_counter()
    sequential(policy=policy, jobs=jobs[:1], settings=warmup_settings)
    _synchronize()
    warmup_elapsed = perf_counter() - warmup_started
    notify("warmup_complete", {
        "steps": WARMUP_STEPS,
        "trial_count": 1,
        "elapsed_s": warmup_elapsed,
    })

    rng = random.Random(BLOCK_ORDER_SEED)
    blocks = []
    all_cases = []
    for block_index in range(BLOCK_COUNT):
        order = list(CASE_WIDTHS)
        rng.shuffle(order)
        notify("block_start", {"block": block_index, "order": order})
        block_cases = []
        for width in order:
            label = _case_label(width=width)
            notify("case_start", {
                "block": block_index,
                "case": label,
                "width": width,
                "batch_size": 1 if width == SEQUENTIAL_WIDTH else width,
            })
            case = _run_case(
                block=block_index,
                width=width,
                config=config,
                policy=policy,
                jobs=jobs,
            )
            block_cases.append(case)
            all_cases.append(case)
            if case["status"] == "complete":
                notify("case_complete", {
                    "block": block_index,
                    "case": label,
                    "width": width,
                    "elapsed_s": case["elapsed_s"],
                    "env_steps": case["env_steps"],
                    "throughput_steps_per_s": case["throughput_steps_per_s"],
                    "successes": case["successes"],
                    "zero_successes": case["zero_successes"],
                    "resources": case["resources"],
                })
            else:
                notify("case_error", {
                    "block": block_index,
                    "case": label,
                    "width": width,
                    "elapsed_s": case["elapsed_s"],
                    "error": case["error"],
                })

        reference_case = next(
            (case for case in block_cases if case["width"] == SEQUENTIAL_WIDTH),
            None,
        )
        if reference_case is not None and reference_case["complete"]:
            for case in block_cases:
                if case is reference_case or not case["complete"]:
                    continue
                try:
                    case["comparison"] = _compare_trials(
                        reference=reference_case["trials"],
                        candidate=case["trials"],
                    )
                except Exception as exc:
                    case["comparison"] = {
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        blocks.append({
            "block": block_index,
            "order": order,
            "cases": block_cases,
            "comparison_reference": (
                reference_case["case"]
                if reference_case is not None and reference_case["complete"]
                else None
            ),
        })
        notify("block_complete", {
            "block": block_index,
            "order": order,
            "complete": sum(case["complete"] for case in block_cases),
            "errors": [
                {"case": case["case"], "error": case["error"]}
                for case in block_cases
                if not case["complete"]
            ],
        })

    sequential_cases = [
        case for case in all_cases
        if case["width"] == SEQUENTIAL_WIDTH and case["block"] in (0, 1)
    ]
    sequential_by_block = {case["block"]: case for case in sequential_cases}
    drift = _sequential_repeat_drift(
        first=sequential_by_block.get(0),
        second=sequential_by_block.get(1),
    )

    selected_width, width_rows, complete_rows, incomplete_widths = _select_width(
        cases=all_cases
    )
    complete_cases = [case for case in all_cases if case["complete"]]
    all_zero = bool(complete_cases) and all(
        case["successes"] == 0 for case in complete_cases
    )
    sequential_successes = [
        case["successes"] for case in sequential_cases
        if case["successes"] is not None
    ]
    zero_detail = {
        "all_complete_cases_zero": all_zero,
        "any_complete_case_zero": any(
            case["zero_successes"] for case in complete_cases
        ),
        "sequential_zero": bool(
            sequential_successes and all(value == 0 for value in sequential_successes)
        ),
        "widths_with_zero_successes": [
            row["width"] for row in width_rows
            if row["successes"] and all(value == 0 for value in row["successes"])
        ],
    }
    notes = [
        "Width selection is provisional: it uses timing medians only and does not "
        "establish behavioral correctness.",
    ]
    if all_zero:
        notes.append(
            "All complete cases reported zero successes; repeated failures do not "
            "demonstrate behavioral equivalence."
        )
    elif zero_detail["sequential_zero"]:
        notes.append("The sequential reference reported zero successes.")
    if incomplete_widths:
        notes.append(
            "Excluded incomplete widths from selection: "
            + ", ".join(str(width) for width in incomplete_widths)
        )
    selection = {
        "label": "provisional",
        "provisional": True,
        "criterion": "lowest median elapsed_s over complete widths",
        "selected_width": selected_width,
        "complete_widths": [row["width"] for row in complete_rows],
        "incomplete_widths": incomplete_widths,
        "widths": width_rows,
        "median_elapsed_s_by_width": {
            str(row["width"]): row["median_elapsed_s"] for row in width_rows
        },
        "notes": notes,
    }
    result = {
        "status": "provisional",
        "provisional": True,
        "selected_width": selected_width,
        "selection": selection,
        "checkpoint": str(checkpoint),
        "trial_count": len(jobs),
        "block_count": BLOCK_COUNT,
        "warmup": {
            "steps": WARMUP_STEPS,
            "trial_count": 1,
            "elapsed_s": warmup_elapsed,
        },
        "blocks": blocks,
        "cases": all_cases,
        "sequential_repeat_drift": drift,
        "zero_successes": all_zero,
        "zero_successes_detail": zero_detail,
        "notes": notes,
    }
    result = _clean(result)
    notify("selection", selection)
    notify("complete", {
        "selected_width": selected_width,
        "provisional": True,
        "zero_successes": all_zero,
        "complete_widths": selection["complete_widths"],
        "incomplete_widths": incomplete_widths,
    })
    return result
