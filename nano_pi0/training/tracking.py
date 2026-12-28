"""Send existing training scalars to W&B without a second GPU read or event parser."""

from contextlib import contextmanager

from nano_pi0.training.config import PROJECT_ROOT


class _ScalarStream:
    """Mirror one split into a shared W&B row, retaining TensorBoard's original tags."""

    def __init__(self, *, split, pending, tensorboard):
        self.split = split
        self.pending = pending
        self.tensorboard = tensorboard

    def add_scalar(self, tag, value, step):
        """Disambiguate interval losses; other scalar names are already unique."""
        if self.tensorboard is not None:
            self.tensorboard.add_scalar(tag, value, step)
        if tag == "step/loss":
            tag = f"{self.split}/interval_loss"
        self.pending["global_step"] = step
        self.pending[tag] = value


class WandbWriter:
    """Batch all metrics from one optimizer step into a single history record."""

    def __init__(self, *, run, tensorboard, last_committed_step=None):
        self.run = run
        self.pending = {}
        self.best_success = None
        # A resumed run suppresses replayed rows at or below this cloud/checkpoint step.
        self.last_committed_step = last_committed_step
        self.train = _ScalarStream(
            split="train", pending=self.pending, tensorboard=tensorboard.train if tensorboard else None,
        )
        self.val = _ScalarStream(
            split="val", pending=self.pending, tensorboard=tensorboard.val if tensorboard else None,
        )

    def commit(self):
        """Skip replayed steps and retain the first step reaching the best rollout score."""
        if not self.pending:
            return
        row = self.pending.copy()
        self.pending.clear()
        step = row.get("global_step")
        # Replayed training may be behind the last successfully synced cloud row.
        if self.last_committed_step is not None and step <= self.last_committed_step:
            score = row.get("rollout/overall/success_rate")
            if score is not None and (self.best_success is None or score > self.best_success):
                self.best_success = score
            return
        self.run.log(row)
        self.last_committed_step = step
        score = row.get("rollout/overall/success_rate")
        if score is not None and (self.best_success is None or score > self.best_success):
            self.best_success = score
            self.run.summary["best_success_step"] = row["global_step"]


def _cloud_last_global_step(*, wandb, run):
    """Read the newest global_step already present in the cloud run's history."""
    path = getattr(run, "path", None)
    if not isinstance(path, str):
        path = f"{run.entity}/{run.project}/{run.id}"
    remote_run = wandb.Api().run(path)
    last_step = None
    # Bypass the local history cache so a run resumed on another host sees cloud progress.
    for row in remote_run.scan_history(keys=["global_step"], use_cache=False):
        value = row.get("global_step")
        if value is None:
            continue
        step = int(value)
        if last_step is None or step > last_step:
            last_step = step
    return last_step


def _validate_resume_state(*, resume_state):
    """Reject incomplete checkpoint tracking state before opening the W&B run."""
    missing = [
        key
        for key in ("global_step", "rollout_pending", "best_success_rate", "best_success_step")
        if key not in resume_state
    ]
    if missing:
        raise ValueError(f"Missing W&B resume state key(s): {', '.join(missing)}")


def _restore_resume_state(*, writer, resume_state):
    """Restore local best tracking, summary and the pre-rollout pending row."""
    writer.best_success = resume_state["best_success_rate"]
    best_step = resume_state["best_success_step"]
    last = writer.last_committed_step
    if best_step is not None and (last is None or last <= resume_state["global_step"]):
        writer.run.summary["best_success_step"] = best_step

    # A crash can occur after publishing latest.pt but before committing its metric row.
    if last is None or last < resume_state["global_step"]:
        writer.pending.update(resume_state["pending_metrics"])


@contextmanager
def wandb_writer(*, config, run_id, tensorboard, resume_state=None):
    """Use the checkpoint identity and close the native run on success or failure.

    A fresh run (``resume_state is None``) keeps the original behavior. With resume
    state, the existing cloud run is continued under the same ID; rows at or below
    the latest cloud global_step are dropped before
    ``run.log`` so only new history rows are committed. The saved best-success
    summary, local best score and pending pre-rollout metrics are restored.
    """
    settings = config["wandb"]
    if not settings["enabled"]:
        yield None
        return
    if resume_state is not None:
        _validate_resume_state(resume_state=resume_state)

    import wandb

    directory = PROJECT_ROOT / "outputs"
    directory.mkdir(exist_ok=True)
    init_kwargs = {
        "project": settings["project"],
        "id": run_id,
        "name": run_id,
        "config": config,
        "dir": str(directory),
        "settings": wandb.Settings(console="off", disable_code=True, save_code=False, finish_timeout=60),
    }
    if resume_state is not None:
        # Native continuation must fail if the run ID does not exist in the cloud.
        init_kwargs["resume"] = "must"
    with wandb.init(**init_kwargs) as run:
        run.define_metric("global_step")
        run.define_metric("*", step_metric="global_step")
        run.define_metric("val/interval_loss", step_metric="global_step", summary="min,last")
        run.define_metric("rollout/overall/success_rate", step_metric="global_step", summary="max,last")
        run.define_metric("perf/train_steps_per_sec", step_metric="global_step", summary="mean")
        last_committed_step = None
        if resume_state is not None:
            last_committed_step = _cloud_last_global_step(wandb=wandb, run=run)
        writer = WandbWriter(
            run=run,
            tensorboard=tensorboard,
            last_committed_step=last_committed_step,
        )
        if resume_state is not None:
            _restore_resume_state(writer=writer, resume_state=resume_state)
        yield writer
