"""Select the best evaluated checkpoint from LIBERO rollout scores only."""

import hashlib
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

CHECKPOINT_FILENAME = re.compile(r"^step_(\d{8})\.pt$")


def evaluation_snapshots(*, snapshots: list, num_evaluations: int) -> list:
    """Divide ordered snapshots into near-equal groups and take each group's last save."""
    if type(num_evaluations) is not int or num_evaluations < 1:
        raise ValueError("rollout.num_evaluations must be a positive integer")
    count = min(num_evaluations, len(snapshots))
    return [snapshots[i * len(snapshots) // count - 1] for i in range(1, count + 1)]


def checkpoint_step_from_filename(*, filename: str) -> int:
    """Parse one canonical step_XXXXXXXX.pt checkpoint filename."""
    match = CHECKPOINT_FILENAME.fullmatch(filename)
    if match is None:
        raise ValueError(f"Invalid checkpoint filename: {filename}")
    return int(match.group(1))


def select_evaluation_snapshots(
    *,
    snapshots: dict[int, object],
    final_step: int,
    save_every_n_steps: int,
    num_evaluations: int) -> list:
    """Select a run's evaluation snapshots using the training auto-eval policy."""
    if type(final_step) is not int or final_step < 1:
        raise ValueError("final_step must be a positive integer")
    if type(save_every_n_steps) is not int or save_every_n_steps < 1:
        raise ValueError("save_every_n_steps must be a positive integer")
    steps = sorted(snapshots)
    outside = [step for step in steps if not 1 <= step <= final_step]
    if outside:
        raise ValueError(
            f"Evaluation snapshot step {outside[0]} is outside 1..{final_step}")
    # CheckpointRun publishes step 1 early; only evaluate it when due by cadence or final.
    eligible = [
        step for step in steps
        if not (step == 1 and save_every_n_steps != 1 and final_step != 1)
    ]
    if final_step not in eligible:
        raise ValueError(f"Missing final checkpoint for step {final_step}")
    selected = evaluation_snapshots(snapshots=eligible, num_evaluations=num_evaluations)
    return [snapshots[step] for step in selected]


def _checkpoint_scores(*, record: dict) -> dict:
    """Validate and flatten one checkpoint's overall and per-task scores."""
    summary = record.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Checkpoint record is missing summary scores")
    overall = summary.get("overall")
    per_task = summary.get("per_task")
    if not isinstance(overall, dict) or not isinstance(per_task, dict) or not per_task:
        raise ValueError("Checkpoint record must contain overall and per-task scores")
    for scope, metrics in (("overall", overall), *per_task.items()):
        if not isinstance(metrics, dict):
            raise ValueError(f"Invalid score block for {scope}")
        success_rate = metrics.get("success_rate")
        successes = metrics.get("successes")
        trials = metrics.get("trials")
        if (
            isinstance(success_rate, bool)
            or not isinstance(success_rate, (int, float))
            or type(successes) is not int
            or type(trials) is not int
            or trials < 1
            or not 0 <= successes <= trials
            or not 0 <= success_rate <= 1
        ):
            raise ValueError(f"Invalid score values for {scope}")
    return {
        "overall": {
            "success_rate": float(overall["success_rate"]),
            "successes": int(overall["successes"]),
            "trials": int(overall["trials"]),
        },
        "per_task": {
            str(task): {
                "success_rate": float(metrics["success_rate"]),
                "successes": int(metrics["successes"]),
                "trials": int(metrics["trials"]),
            }
            for task, metrics in sorted(per_task.items())
        },
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_checkpoint(*, results: dict) -> dict:
    """Rank evaluated checkpoints by rollout success and pick the earliest best step."""
    if not isinstance(results, dict):
        raise ValueError("Evaluation results must be a JSON object")
    checkpoints = results.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("Evaluation results contain no checkpoints")
    protocol = results.get("protocol")
    candidates = []
    task_sets = set()
    for index, record in enumerate(checkpoints):
        if not isinstance(record, dict):
            raise ValueError("Malformed checkpoint evaluation record")
        step = record.get("step")
        checkpoint = record.get("checkpoint")
        sha256 = record.get("sha256")
        if type(step) is not int or step < 1:
            raise ValueError("Checkpoint record has an invalid step")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("Checkpoint record is missing its path")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("Checkpoint record is missing its SHA-256")
        if record.get("protocol") != protocol:
            raise ValueError("Checkpoint records do not share one evaluation protocol")
        scores = _checkpoint_scores(record=record)
        task_sets.add(tuple(sorted(scores["per_task"].keys())))
        candidates.append({
            "order": index,
            "step": step,
            "checkpoint": checkpoint,
            "filename": record.get("filename", Path(checkpoint).name),
            "checkpoint_run_id": record.get("checkpoint_run_id"),
            "sha256": sha256,
            "trials_file": record.get("trials_file"),
            **scores,
        })
    if len(task_sets) != 1:
        raise ValueError("Checkpoints were not evaluated on the same task set")

    # Highest rollout success wins; equal scores keep the earliest/lower checkpoint step.
    ranked = sorted(
        candidates,
        key=lambda item: (-item["overall"]["success_rate"], item["step"], item["order"]),
    )
    selected = ranked[0]
    ranking = []
    for rank, item in enumerate(ranked, start=1):
        ranking.append({
            "rank": rank,
            "selected": item is selected,
            "checkpoint": item["checkpoint"],
            "filename": item["filename"],
            "checkpoint_run_id": item["checkpoint_run_id"],
            "step": item["step"],
            "sha256": item["sha256"],
            "trials_file": item["trials_file"],
            "overall": item["overall"],
            "per_task": item["per_task"],
        })
    return {
        "evaluation_run_id": results.get("run_id"),
        "protocol": protocol,
        "criteria": {
            "metric": "overall_rollout_success_rate",
            "direction": "maximize",
            "tie_break": "lowest_checkpoint_step",
        },
        "selected": {
            key: selected[key]
            for key in (
                "checkpoint", "filename", "checkpoint_run_id", "step",
                "sha256", "trials_file", "overall", "per_task",
            )
        },
        "ranking": ranking,
    }


def publish_selected_checkpoint(*, selection: dict, destination: Path) -> Path:
    """Atomically copy the selected checkpoint and verify its recorded SHA-256."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = Path(selection["selected"]["checkpoint"])
    expected = selection["selected"]["sha256"]
    if not source.is_file():
        raise FileNotFoundError(f"Selected checkpoint is missing: {source}")
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        with source.open("rb") as reader, temporary.open("wb") as writer:
            for chunk in iter(lambda: reader.read(1 << 20), b""):
                writer.write(chunk)
        if _sha256_file(temporary) != expected:
            raise ValueError("Selected checkpoint checksum differs from evaluation record")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
