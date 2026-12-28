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

    def __init__(self, *, run, tensorboard):
        self.run = run
        self.pending = {}
        self.best_success = None
        self.train = _ScalarStream(
            split="train", pending=self.pending, tensorboard=tensorboard.train if tensorboard else None,
        )
        self.val = _ScalarStream(
            split="val", pending=self.pending, tensorboard=tensorboard.val if tensorboard else None,
        )

    def commit(self):
        """Skip unlogged steps and retain the first step reaching the best rollout score."""
        if not self.pending:
            return
        row = self.pending.copy()
        self.pending.clear()
        self.run.log(row)
        score = row.get("rollout/overall/success_rate")
        if score is not None and (self.best_success is None or score > self.best_success):
            self.best_success = score
            self.run.summary["best_success_step"] = row["global_step"]


@contextmanager
def wandb_writer(*, config, run_id, tensorboard):
    """Use the checkpoint identity and close the native run on success or failure."""
    settings = config["wandb"]
    if not settings["enabled"]:
        yield None
        return

    import wandb

    directory = PROJECT_ROOT / "outputs"
    directory.mkdir(exist_ok=True)
    with wandb.init(
        project=settings["project"],
        id=run_id,
        name=run_id,
        config=config,
        dir=str(directory),
        settings=wandb.Settings(console="off", disable_code=True, save_code=False, finish_timeout=60),
    ) as run:
        run.define_metric("global_step")
        run.define_metric("*", step_metric="global_step")
        run.define_metric("val/interval_loss", step_metric="global_step", summary="min,last")
        run.define_metric("rollout/overall/success_rate", step_metric="global_step", summary="max,last")
        run.define_metric("perf/train_steps_per_sec", step_metric="global_step", summary="mean")
        yield WandbWriter(run=run, tensorboard=tensorboard)
